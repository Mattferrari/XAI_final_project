"""Neural models (extension approved by Matteo on 2026-11-19).

Three architectures, trained with PyTorch (GPU if available):
- ``mlp``: multilayer perceptron on the 34 classical features (median imputation + standardisation).
- ``cnn``: 1D residual CNN with dilations on the RAW 10-min window (5 signals x 300 samples at 2 s),
  i.e. the network learns its own features from the monitor signals.
- ``gru``: bidirectional GRU on the same raw window (average-pooled to 4 s, 150 steps).

Raw inputs: per-signal standardisation with TRAIN statistics (levels are kept: the MAP level is
information, and it is exactly what the A/B comparison is about), NaN -> 0 plus one missing-value
mask channel per signal (10 channels in total). No information after t is used: the window is
``x[t-300:t]`` as for the classical features.

Training: AdamW + BCE, early stopping on validation AUROC (patience 4, max 30 epochs), a small
search over 3 capacities per architecture on validation (1 seed), then 3 seeds with the chosen one;
the reported score is the mean probability of the 3 seeds.

Explanations: Integrated Gradients (Sundararajan et al., 2017), own implementation, with the
all-zeros input as baseline (= train mean of every signal, no missing values).
"""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn

log = logging.getLogger(__name__)
SIGNALS = ["MAP", "SBP", "DBP", "HR", "SPO2"]
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True  # ~7x faster dilated convolutions on this GPU


# ------------------------------------------------------------------ raw windows
def _case_windows(caseid: int, t_idx: np.ndarray, cfg: dict) -> np.ndarray:
    from src.dataset import load_clean
    W = int(cfg["windows"]["obs_window_min"] * 60 // cfg["data"]["interval_s"])
    df = load_clean(caseid, cfg)
    X = np.stack([df[s].to_numpy(dtype=np.float32) for s in SIGNALS])  # (5, n)
    return np.stack([X[:, t - W:t] for t in t_idx]).astype(np.float16)


def raw_windows(N: pd.DataFrame, cfg: dict) -> np.ndarray:
    """(n, 5, 300) float16 windows for the rows of the N table (row order kept), cached on disk."""
    path = cfg["paths"]["processed"] / "raw_windows_N.npy"
    if path.exists():
        X = np.load(path)
        if len(X) == len(N):
            return X
    t0 = time.time()
    groups = list(N.groupby("caseid", sort=False).t_idx)
    parts = Parallel(n_jobs=-2)(delayed(_case_windows)(c, g.to_numpy(), cfg) for c, g in groups)
    order = np.concatenate([g.index.to_numpy() for _, g in groups])
    X = np.empty((len(N), len(SIGNALS), parts[0].shape[2]), np.float16)
    X[order] = np.concatenate(parts)
    np.save(path, X)
    log.info("raw windows %s in %.1fs", X.shape, time.time() - t0)
    return X


class RawScaler:
    """Per-signal standardisation (train stats) + missing masks -> (n, 10, T) float16."""

    def fit(self, X):
        x = X.astype(np.float32)
        self.mu = np.nanmean(x, axis=(0, 2))
        self.sd = np.nanstd(x, axis=(0, 2))
        return self

    def transform(self, X):
        out = np.empty((len(X), 2 * len(SIGNALS), X.shape[2]), np.float16)
        for i in range(0, len(X), 20000):  # chunks to bound memory
            x = X[i:i + 20000].astype(np.float32)
            miss = np.isnan(x)
            z = (x - self.mu[None, :, None]) / self.sd[None, :, None]
            z[miss] = 0.0
            out[i:i + 20000] = np.concatenate([z, miss.astype(np.float32)], axis=1)
        return out


# ------------------------------------------------------------------ architectures
class MLP(nn.Module):
    def __init__(self, n_in, width=128, drop=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, width), nn.ReLU(), nn.Dropout(drop),
                                 nn.Linear(width, width // 2), nn.ReLU(), nn.Dropout(drop),
                                 nn.Linear(width // 2, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class ResBlock(nn.Module):
    def __init__(self, c, dil, drop):
        super().__init__()
        self.body = nn.Sequential(nn.Conv1d(c, c, 5, padding=2 * dil, dilation=dil), nn.BatchNorm1d(c), nn.ReLU(),
                                  nn.Dropout(drop), nn.Conv1d(c, c, 5, padding=2 * dil, dilation=dil),
                                  nn.BatchNorm1d(c))

    def forward(self, x):
        return torch.relu(x + self.body(x))


class CNN(nn.Module):
    def __init__(self, n_ch=10, width=32, drop=0.2):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(n_ch, width, 7, padding=3), nn.BatchNorm1d(width), nn.ReLU())
        self.blocks = nn.Sequential(ResBlock(width, 1, drop), nn.MaxPool1d(2), ResBlock(width, 2, drop),
                                    nn.MaxPool1d(2), ResBlock(width, 4, drop), ResBlock(width, 8, drop))
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(2 * width, 1))

    def forward(self, x):
        h = self.blocks(self.stem(x))
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], 1)).squeeze(-1)


class GRU(nn.Module):
    def __init__(self, n_ch=10, width=64, drop=0.2):
        super().__init__()
        self.pool = nn.AvgPool1d(2)
        self.gru = nn.GRU(n_ch, width, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(4 * width, 1))

    def forward(self, x):
        h, _ = self.gru(self.pool(x).transpose(1, 2))
        return self.head(torch.cat([h[:, -1], h.mean(1)], 1)).squeeze(-1)


GRIDS = {  # 3 capacities per architecture, chosen on validation AUROC
    "mlp": [dict(width=64, drop=0.1), dict(width=128, drop=0.2), dict(width=256, drop=0.3)],
    "cnn": [dict(width=16, drop=0.1), dict(width=32, drop=0.2), dict(width=64, drop=0.3)],
    "gru": [dict(width=32, drop=0.1), dict(width=64, drop=0.2), dict(width=96, drop=0.3)],
}


def build(arch, n_in, hp):
    return {"mlp": lambda: MLP(n_in, **hp), "cnn": lambda: CNN(n_in, **hp), "gru": lambda: GRU(n_in, **hp)}[arch]()


# ------------------------------------------------------------------ training
@torch.no_grad()
def predict_logits(model, X, bs=2048):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = torch.as_tensor(X[i:i + bs], device=DEV).float()
        out.append(model(xb).float().cpu())
    return torch.cat(out).numpy()


def fit_one(arch, hp, Xtr, ytr, Xva, yva, seed, max_epochs=30, patience=4, bs=512, lr=1e-3):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build(arch, Xtr.shape[1], hp).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    Xg = torch.as_tensor(Xtr, device=DEV)  # float16 on GPU, cast per batch
    yg = torch.as_tensor(ytr, device=DEV, dtype=torch.float32)
    rng = np.random.default_rng(seed)
    best, best_state, wait, hist = -1, None, 0, []
    for ep in range(max_epochs):
        model.train()
        perm = torch.as_tensor(rng.permutation(len(Xtr)), device=DEV)
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = lossf(model(Xg[idx].float()), yg[idx])
            loss.backward()
            opt.step()
        auc = roc_auc_score(yva, predict_logits(model, Xva))
        hist.append(float(auc))
        if auc > best:
            best, wait = auc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model, best, hist


def prepare_inputs(arch, N, Xraw, feats, train_mask):
    """Inputs for all rows of N: standardized features (mlp) or scaled raw windows (cnn/gru)."""
    if arch == "mlp":
        imp = SimpleImputer(strategy="median").fit(N.loc[train_mask, feats])
        sc = StandardScaler().fit(imp.transform(N.loc[train_mask, feats]))
        return sc.transform(imp.transform(N[feats])).astype(np.float32), (imp, sc)
    rs = RawScaler().fit(Xraw[train_mask][::5])  # every 5th train window is plenty for mean/sd
    return rs.transform(Xraw), rs


def train_arch(arch, scen, N, X, feats, seeds=(0, 1, 2)):
    """Train one architecture on scenario ``scen`` (rows of N flagged with in_A/in_B/in_N + matched B)."""
    tr, va = scen["train"], scen["val"]
    Xtr, ytr = X[tr], N.label.to_numpy()[tr]
    Xva, yva = X[va], N.label.to_numpy()[va]
    trials, fitted = [], []
    for hp in GRIDS[arch]:
        t0 = time.time()
        m, auc, hist = fit_one(arch, hp, Xtr, ytr, Xva, yva, seed=seeds[0])
        trials.append({"hp": hp, "val_auroc": float(auc), "epochs": len(hist), "val_history": hist,
                       "train_auroc": float(roc_auc_score(ytr, predict_logits(m, Xtr)))})
        fitted.append(m)
        log.info("  %s %s val %.3f train %.3f (%d ep, %.0fs)", arch, hp, auc, trials[-1]["train_auroc"],
                 len(hist), time.time() - t0)
    b = int(np.argmax([t["val_auroc"] for t in trials]))
    # the search model (first seed) is reused as the first member of the seed ensemble
    models = [fitted[b]] + [fit_one(arch, trials[b]["hp"], Xtr, ytr, Xva, yva, seed=s)[0] for s in seeds[1:]]
    return models, {"best": trials[b], "trials": trials}


def predict_proba(models, X):
    return np.mean([1 / (1 + np.exp(-predict_logits(m, X))) for m in models], axis=0)


# ------------------------------------------------------------------ Integrated Gradients
def integrated_gradients(model, X, steps=32, bs=128):
    """IG attributions (same shape as X) w.r.t. the logit, baseline = zeros.

    Completeness check: attributions sum to logit(x) - logit(0) up to the Riemann-sum error.
    """
    model.eval()
    alphas = (torch.arange(steps, device=DEV, dtype=torch.float32) + 0.5) / steps
    out = []
    for i in range(0, len(X), bs):
        x = torch.as_tensor(X[i:i + bs], device=DEV).float()
        g = torch.zeros_like(x)
        for a in alphas:
            xi = (a * x).requires_grad_(True)
            model(xi).sum().backward()
            g += xi.grad
        out.append((x * g / steps).detach().cpu().numpy())
    return np.concatenate(out)
