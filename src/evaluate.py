"""Metrics, operating point, false alarms per hour and patient-level bootstrap CIs."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def threshold_for_sensitivity(y: np.ndarray, p: np.ndarray, target: float) -> float:
    """Largest threshold whose sensitivity (alarm if p >= thr) is >= target. Chosen on VALIDATION."""
    pos = np.sort(p[y == 1])[::-1]
    k = int(np.ceil(target * len(pos)))
    return float(pos[max(k - 1, 0)])


def point_metrics(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    yhat = p >= thr
    tp = int((yhat & (y == 1)).sum()); fp = int((yhat & (y == 0)).sum())
    fn = int((~yhat & (y == 1)).sum()); tn = int((~yhat & (y == 0)).sum())
    sens = tp / (tp + fn) if tp + fn else np.nan
    ppv = tp / (tp + fp) if tp + fp else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan

    def fbeta(b):
        if not (sens > 0 and ppv > 0):
            return 0.0
        return (1 + b * b) * ppv * sens / (b * b * ppv + sens)

    return {"sens": sens, "ppv": ppv, "spec": spec, "fpr": 1 - spec, "f1": fbeta(1), "f2": fbeta(2),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def all_metrics(y, p, thr) -> dict:
    y = np.asarray(y); p = np.asarray(p)
    out = {"auroc": roc_auc_score(y, p), "auprc": average_precision_score(y, p),
           "prevalence": float(y.mean()), "n": int(len(y))}
    if p.min() >= 0 and p.max() <= 1:
        out["brier"] = brier_score_loss(y, p)
    out.update(point_metrics(y, p, thr))
    return out


def bootstrap_ci(df: pd.DataFrame, score_col: str, thr: float, n_boot: int, seed: int,
                 keys=("auroc", "auprc", "sens", "ppv", "f1", "f2", "fpr")) -> dict:
    """95 % percentile CIs resampling PATIENTS (caseid) with replacement."""
    rng = np.random.default_rng(seed)
    groups = [g.index.to_numpy() for _, g in df.groupby("caseid")]
    y_all = df.label.to_numpy(); p_all = df[score_col].to_numpy()
    pos_idx = {i: idx for i, idx in enumerate(groups)}
    res = {k: [] for k in keys}
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([pos_idx[i] for i in pick])
        y, p = y_all[idx], p_all[idx]
        if y.min() == y.max():
            continue
        m = {"auroc": roc_auc_score(y, p), "auprc": average_precision_score(y, p)}
        m.update(point_metrics(y, p, thr))
        for k in keys:
            res[k].append(m[k])
    return {f"{k}_lo": float(np.nanpercentile(v, 2.5)) for k, v in res.items()} | \
           {f"{k}_hi": float(np.nanpercentile(v, 97.5)) for k, v in res.items()}


def reliability(y, p, n_bins: int = 10):
    """Quantile-binned reliability curve: (mean predicted, observed frequency, count)."""
    df = pd.DataFrame({"y": y, "p": p})
    df["bin"] = pd.qcut(df.p, n_bins, duplicates="drop")
    g = df.groupby("bin", observed=True).agg(pred=("p", "mean"), obs=("y", "mean"), n=("y", "size"))
    return g.reset_index(drop=True)
