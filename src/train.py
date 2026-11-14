"""Models, hyper-parameter search on validation, experiment matrix and metrics.

Models (CLAUDE.md section 6):
- MAP threshold: score = -MAP_now (mandatory baseline, roughly what HPI does in practice).
- Logistic regression (L2, median imputation + standardisation) on classical features.
- LightGBM on classical features; LightGBM on classical + TDA (only scenario B: ablation).
LightGBM: short random search on validation (early stopping), then 5 seeds with the best params.
The reported LightGBM score is the mean probability of the 5 seeds; per-seed results are kept for
stability analyses. The test set is only touched in ``evaluate_all``.
"""
from __future__ import annotations

import json
import logging

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluate import all_metrics, bootstrap_ci, threshold_for_sensitivity
from src.features import feature_columns

log = logging.getLogger(__name__)
N_THREADS = 8


def load_tables(cfg):
    proc = cfg["paths"]["processed"]
    A = pd.read_parquet(proc / "samples_A.parquet")
    B = pd.read_parquet(proc / "samples_B.parquet")
    classical, _ = feature_columns(A)
    _, tda = feature_columns(B)
    return A, B, classical, tda


def models_dir(cfg):
    d = cfg["paths"]["metrics"].parent / "models"
    d.mkdir(exist_ok=True)
    return d


# ------------------------------------------------------------------ fitting
def lgbm_search(Xtr, ytr, Xva, yva, seed: int, n_iter: int = 20) -> dict:
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_iter):
        params = dict(num_leaves=int(rng.choice([7, 15, 31, 63])),
                      min_child_samples=int(rng.choice([20, 50, 100, 200])),
                      learning_rate=0.03,
                      subsample=float(rng.choice([0.7, 0.85, 1.0])), subsample_freq=1,
                      colsample_bytree=float(rng.choice([0.5, 0.7, 0.9])),
                      reg_lambda=float(rng.choice([0.0, 1.0, 5.0, 20.0])),
                      max_depth=-1)
        m = lgb.LGBMClassifier(n_estimators=3000, random_state=seed, n_jobs=N_THREADS, verbose=-1, **params)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="binary_logloss",
              callbacks=[lgb.early_stopping(100, verbose=False)])
        auc = roc_auc_score(yva, m.predict_proba(Xva)[:, 1])
        if best is None or auc > best["val_auroc"]:
            best = {"params": params, "n_estimators": int(m.best_iteration_ or 3000), "val_auroc": float(auc)}
    return best


def fit_lgbm(X, y, best: dict, seed: int):
    m = lgb.LGBMClassifier(n_estimators=best["n_estimators"], random_state=seed, n_jobs=N_THREADS,
                           verbose=-1, **best["params"])
    return m.fit(X, y)


def fit_lr(Xtr, ytr, Xva, yva):
    best = None
    for C in [0.001, 0.01, 0.1, 1.0, 10.0]:
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(C=C, max_iter=5000))
        m.fit(Xtr, ytr)
        auc = roc_auc_score(yva, m.predict_proba(Xva)[:, 1])
        if best is None or auc > best[1]:
            best = (m, auc, C)
    return best


def train_scenario(name: str, df: pd.DataFrame, feats: list[str], cfg: dict, with_lr: bool = True) -> dict:
    """Fit LR + LightGBM (5 seeds) on the train split of one scenario, tuned on its val split."""
    tr, va = df[df.split == "train"], df[df.split == "val"]
    Xtr, ytr, Xva, yva = tr[feats], tr.label.to_numpy(), va[feats], va.label.to_numpy()
    out = {"features": feats}
    best = lgbm_search(Xtr, ytr, Xva, yva, cfg["seed"])
    log.info("[%s] LightGBM best: %s", name, best)
    out["lgbm_best"] = best
    out["lgbm"] = [fit_lgbm(Xtr, ytr, best, s) for s in cfg["models"]["lgbm_seeds"]]
    if with_lr:
        lr, auc, C = fit_lr(Xtr, ytr, Xva, yva)
        log.info("[%s] LR best C=%s val AUROC=%.3f", name, C, auc)
        out["lr"], out["lr_C"] = lr, C
    joblib.dump(out, models_dir(cfg) / f"{name}.joblib")
    return out


def predict(bundle: dict, df: pd.DataFrame, kind: str, per_seed: bool = False):
    X = df[bundle["features"]]
    if kind == "lr":
        return bundle["lr"].predict_proba(X)[:, 1]
    P = np.stack([m.predict_proba(X)[:, 1] for m in bundle["lgbm"]])
    return P if per_seed else P.mean(0)


# ------------------------------------------------------------------ experiments
MODEL_LABEL = {"map": "Umbral MAP", "lr": "Reg. logística", "lgbm": "LightGBM", "lgbm_tda": "LightGBM + TDA"}


def run_experiments(cfg: dict):
    A, B, classical, tda = load_tables(cfg)
    log.info("A: %d samples, B: %d samples, %d classical + %d TDA features", len(A), len(B), len(classical), len(tda))
    bundles = {"A": train_scenario("A", A, classical, cfg),
               "B": train_scenario("B", B, classical, cfg),
               "BT": train_scenario("BT", B, classical + tda, cfg, with_lr=False)}
    evaluate_all(cfg, A, B, bundles)


def _scores(bundles, df):
    """All model scores for a table (val or test)."""
    s = {"map": -df.MAP_now.to_numpy()}
    for tr in ["A", "B"]:
        s[f"{tr}_lr"] = predict(bundles[tr], df, "lr")
        s[f"{tr}_lgbm"] = predict(bundles[tr], df, "lgbm")
    if set(bundles["BT"]["features"]).issubset(df.columns):
        s["BT_lgbm"] = predict(bundles["BT"], df, "lgbm")
    return pd.DataFrame(s, index=df.index)


def evaluate_all(cfg: dict, A=None, B=None, bundles=None):
    if A is None:
        A, B, _, _ = load_tables(cfg)
        bundles = {k: joblib.load(models_dir(cfg) / f"{k}.joblib") for k in ["A", "B", "BT"]}
    mdir = cfg["paths"]["metrics"]
    stats = json.loads((mdir / "dataset_stats.json").read_text())
    target = cfg["models"]["target_sensitivity"]
    nb = cfg["evaluation"]["n_bootstrap"]

    # ---- overfitting check: train vs val
    rows = []
    for tr_name, df in [("A", A), ("B", B)]:
        for part in ["train", "val"]:
            d = df[df.split == part]
            sc = _scores(bundles, d)
            for col in [f"{tr_name}_lr", f"{tr_name}_lgbm"] + (["BT_lgbm"] if tr_name == "B" else []):
                rows.append({"modelo": col, "conjunto": part, "auroc": roc_auc_score(d.label, sc[col]),
                             "auprc": average_precision_score(d.label, sc[col])})
    pd.DataFrame(rows).to_csv(mdir / "overfitting_train_vs_val.csv", index=False)

    # ---- predictions on val/test of both scenarios
    preds = {}
    for scen, df in [("A", A), ("B", B)]:
        for part in ["val", "test"]:
            d = df[df.split == part]
            preds[(scen, part)] = pd.concat([d[["caseid", "t_idx", "label", "MAP_now"]], _scores(bundles, d)], axis=1)
            preds[(scen, part)].to_parquet(mdir / f"preds_{scen}_{part}.parquet")

    # ---- experiment matrix
    exps = [  # (train scenario, test scenario, score column, model key, threshold source)
        ("—", "A", "map", "map", "A"), ("A", "A", "A_lr", "lr", "A"), ("A", "A", "A_lgbm", "lgbm", "A"),
        ("—", "B", "map", "map", "B"),
        ("A", "B", "A_lr", "lr", "A"), ("A", "B", "A_lgbm", "lgbm", "A"),
        ("A", "B", "A_lgbm", "lgbm", "B"),
        ("B", "B", "B_lr", "lr", "B"), ("B", "B", "B_lgbm", "lgbm", "B"), ("B", "B", "BT_lgbm", "lgbm_tda", "B"),
    ]
    rows = []
    for tr, te, col, key, thr_src in exps:
        val, test = preds[(thr_src, "val")], preds[(te, "test")]
        thr = threshold_for_sensitivity(val.label.to_numpy(), val[col].to_numpy(), target)
        m = all_metrics(test.label, test[col], thr)
        m.update(bootstrap_ci(test.reset_index(drop=True), col, thr, nb, cfg["seed"]))
        nat = stats[f"{te}_test_natural"]
        n_neg_nat = nat["n"] * (1 - nat["prevalence"])
        m["fa_per_hour"] = m["fpr"] * n_neg_nat / stats["hours_test"]
        m["fa_per_hour_lo"] = m["fpr_lo"] * n_neg_nat / stats["hours_test"]
        m["fa_per_hour_hi"] = m["fpr_hi"] * n_neg_nat / stats["hours_test"]
        rows.append({"entrena": tr, "evalua": te, "modelo": MODEL_LABEL[key], "score": col,
                     "umbral_de_val": thr_src, "umbral": thr} | m)
        log.info("%s->%s %-15s AUROC %.3f [%.3f-%.3f] AUPRC %.3f sens %.2f ppv %.2f FA/h %.1f",
                 tr, te, MODEL_LABEL[key], m["auroc"], m["auroc_lo"], m["auroc_hi"], m["auprc"], m["sens"],
                 m["ppv"], m["fa_per_hour"])
    res = pd.DataFrame(rows)
    res.to_csv(mdir / "main_metrics.csv", index=False)

    # ---- per-seed test AUROC (stability of metrics)
    rows = []
    for tr, te in [("A", "A"), ("A", "B"), ("B", "B"), ("BT", "B")]:
        d = (A if te == "A" else B)
        d = d[d.split == "test"]
        P = predict(bundles[tr], d, "lgbm", per_seed=True)
        for s, p in zip(cfg["models"]["lgbm_seeds"], P):
            rows.append({"entrena": tr, "evalua": te, "seed": s, "auroc": roc_auc_score(d.label, p),
                         "auprc": average_precision_score(d.label, p)})
    pd.DataFrame(rows).to_csv(mdir / "per_seed_metrics.csv", index=False)
    json.dump({k: {"lgbm_best": v["lgbm_best"], "lr_C": v.get("lr_C")} for k, v in bundles.items()},
              open(mdir / "best_params.json", "w"), indent=1)

    from src.plots import performance_figures
    performance_figures(cfg, preds, res)
    return res
