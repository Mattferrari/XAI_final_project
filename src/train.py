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
def lgbm_search(Xtr, ytr, Xva, yva, seed: int, n_iter: int = 30, tol: float = 0.005) -> dict:
    """Random search with early stopping on validation.

    Selection rule (to avoid an overfitted main model, as the assignment requires): among the configs
    whose validation AUROC is within ``tol`` of the best one, keep the one with the SMALLEST
    train-validation AUROC gap (a "one-standard-error"-style rule favouring simpler models).
    """
    rng = np.random.default_rng(seed)
    trials = []
    for _ in range(n_iter):
        params = dict(num_leaves=int(rng.choice([3, 7, 15, 31, 63])),
                      min_child_samples=int(rng.choice([50, 100, 200, 400, 800])),
                      learning_rate=0.03,
                      subsample=float(rng.choice([0.7, 0.85, 1.0])), subsample_freq=1,
                      colsample_bytree=float(rng.choice([0.5, 0.7, 0.9])),
                      reg_lambda=float(rng.choice([0.0, 1.0, 5.0, 20.0, 50.0])),
                      max_depth=-1)
        m = lgb.LGBMClassifier(n_estimators=3000, random_state=seed, n_jobs=N_THREADS, verbose=-1, **params)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="binary_logloss",
              callbacks=[lgb.early_stopping(100, verbose=False)])
        auc_va = roc_auc_score(yva, m.predict_proba(Xva)[:, 1])
        auc_tr = roc_auc_score(ytr, m.predict_proba(Xtr)[:, 1])
        trials.append({"params": params, "n_estimators": int(m.best_iteration_ or 3000), "val_auroc": float(auc_va),
                       "train_auroc": float(auc_tr), "gap": float(auc_tr - auc_va)})
    best_val = max(t["val_auroc"] for t in trials)
    ok = [t for t in trials if t["val_auroc"] >= best_val - tol]
    best = dict(min(ok, key=lambda t: t["gap"]))  # copy: avoids a self-reference inside "trials"
    best["best_val_auroc_any"] = best_val
    best["trials"] = trials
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
    log.info("[%s] LightGBM chosen: %s", name, {k: v for k, v in best.items() if k != "trials"})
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
    a_to_b_sensitivity(cfg)      # critique: model selection on A says nothing about B
    parsimonious_models(cfg)     # action 4.1: reduced model from SHAP ranking (validation)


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
    json.dump({k: {"lgbm_best": {a: b for a, b in v["lgbm_best"].items() if a != "trials"},
                   "lgbm_trials": [{a: b for a, b in t.items() if a != "trials"} for t in v["lgbm_best"].get("trials", [])],
                   "lr_C": v.get("lr_C")} for k, v in bundles.items()},
              open(mdir / "best_params.json", "w", encoding="utf-8"), indent=1)

    from src.plots import performance_figures
    performance_figures(cfg, preds, res)
    return res


def a_to_b_sensitivity(cfg: dict):
    """Critical check: for every LightGBM config tried in scenario A, AUROC on val A vs val B.
    Shows whether the usual model selection (on easy negatives) says anything about performance in
    the gray zone. Uses validation sets only."""
    import lightgbm as lgb  # noqa: F811
    A, B, classical, _ = load_tables(cfg)
    trials = json.loads((cfg["paths"]["metrics"] / "best_params.json").read_text())["A"]["lgbm_trials"]
    tr, vaA, vaB = A[A.split == "train"], A[A.split == "val"], B[B.split == "val"]
    rows = []
    for i, t in enumerate(trials):
        m = lgb.LGBMClassifier(n_estimators=t["n_estimators"], random_state=cfg["seed"], n_jobs=N_THREADS,
                               verbose=-1, **t["params"]).fit(tr[classical], tr.label)
        rows.append({"config": i, "num_leaves": t["params"]["num_leaves"],
                     "min_child_samples": t["params"]["min_child_samples"], "n_estimators": t["n_estimators"],
                     "auroc_val_A": roc_auc_score(vaA.label, m.predict_proba(vaA[classical])[:, 1]),
                     "auroc_val_B": roc_auc_score(vaB.label, m.predict_proba(vaB[classical])[:, 1])})
    d = pd.DataFrame(rows)
    d.to_csv(cfg["paths"]["metrics"] / "sensitivity_A_configs_on_B.csv", index=False)
    from src.plots import BLUE, INK2, plt, savefig
    fig, ax = plt.subplots(figsize=(6, 4.4))
    sc = ax.scatter(d.auroc_val_A, d.auroc_val_B, c=np.log2(d.num_leaves), cmap="Blues", vmin=0, s=45,
                    edgecolors=INK2, linewidths=0.5)
    cb = fig.colorbar(sc, ax=ax)
    cb.set_ticks(np.log2([3, 7, 15, 31, 63]), labels=["3", "7", "15", "31", "63"])
    cb.set_label("num_leaves")
    ax.axhline(0.5, color="#cccccc", lw=1)
    ax.set(xlabel="AUROC validación A (negativos fáciles)", ylabel="AUROC validación B (zona gris)",
           title="30 configuraciones de LightGBM entrenadas en A:\nsu ranking en A no predice su utilidad en B")
    savefig(fig, "04_sensibilidad_configs_A_en_B", cfg)
    return d


def parsimonious_models(cfg: dict, ks=(3, 5, 8, 12, 20)):
    """Action 4.1 (remove redundant features): retrain model B on the top-k features ranked by mean
    |SHAP| on the VALIDATION set (the test set is not used for the ranking), and compare test AUROC
    and AUPRC (patient bootstrap CIs) with the full model and with the TDA model."""
    import shap
    A, B, classical, tda = load_tables(cfg)
    full = joblib.load(models_dir(cfg) / "B.joblib")
    tr, va, te = B[B.split == "train"], B[B.split == "val"], B[B.split == "test"].reset_index(drop=True)
    sv = np.mean([np.abs(shap.TreeExplainer(m).shap_values(va[classical])).mean(0) for m in full["lgbm"]], axis=0)
    rank = list(pd.Series(sv, index=classical).sort_values(ascending=False).index)
    rows = []
    for k in list(ks) + [len(classical)]:
        feats = rank[:k]
        P = np.mean([fit_lgbm(tr[feats], tr.label, full["lgbm_best"], s).predict_proba(te[feats])[:, 1]
                     for s in cfg["models"]["lgbm_seeds"]], axis=0)
        d = te.assign(score=P)
        ci = bootstrap_ci(d, "score", 0.5, cfg["evaluation"]["n_bootstrap"], cfg["seed"], keys=("auroc", "auprc"))
        rows.append({"k": k, "features": ", ".join(feats), "auroc": roc_auc_score(te.label, P),
                     "auprc": average_precision_score(te.label, P)} | ci)
        log.info("parsimonious k=%d AUROC %.3f", k, rows[-1]["auroc"])
    d = pd.DataFrame(rows)
    d.to_csv(cfg["paths"]["metrics"] / "parsimonious_B.csv", index=False)
    from src.plots import AQUA, INK2, plt, savefig
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.fill_between(d.k, d.auroc_lo, d.auroc_hi, color=AQUA, alpha=0.2, lw=0)
    ax.plot(d.k, d.auroc, marker="o", color=AQUA, label="LightGBM B con top-k features (SHAP en validación)")
    ax.set_xscale("log")
    ax.set_xticks(d.k, [str(k) for k in d.k])
    ax.set(xlabel="Número de features (top-k según |SHAP| en validación)", ylabel="AUROC test B (IC 95 %)",
           title="Modelo reducido: ¿cuántas features hacen falta?")
    ax.legend(fontsize=8, loc="lower right")
    savefig(fig, "05_modelo_reducido_B", cfg)
    return d
