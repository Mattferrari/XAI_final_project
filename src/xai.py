"""XAI: TreeSHAP (global + local), own ALE implementation, permutation importance, and evaluation of
the explanations (label randomisation, ROAR-style removal with retraining, seed stability, agreement
between methods).

SHAP values are in log-odds (TreeExplainer raw output). For the 5-seed ensemble we average the
per-seed SHAP values; this is exact for the mean of the raw (log-odds) outputs, which we use as the
ensemble's explanation target.
"""
from __future__ import annotations

import json
import logging

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from src import plots_xai as P
from src.evaluate import threshold_for_sensitivity
from src.train import fit_lgbm, load_tables, models_dir, predict

log = logging.getLogger(__name__)

SIG_ES = {"MAP": "MAP", "SBP": "PAS", "DBP": "PAD", "HR": "FC", "SPO2": "SpO₂", "PP": "Presión pulso",
          "SI": "Índice shock"}


def pretty(f: str) -> str:
    """Human-readable Spanish feature name for figures."""
    if f.startswith("TDA_"):
        _, sig, *rest = f.split("_")
        nm = "_".join(rest)
        d = {"h1_max": "vida máx. H1", "h1_total": "persistencia total H1", "h1_nlong": "nº barras H1 largas",
             "h0_entropy": "entropía H0", "h1_entropy": "entropía H1"}
        return f"TDA {SIG_ES.get(sig, sig)}: {d.get(nm, nm)}"
    sig, _, stat = f.partition("_")
    s = SIG_ES.get(sig, sig)
    if stat.startswith("slope"):
        return f"Pendiente {s} {stat[5:]} min"
    d = {"now": "actual (último min)", "mean": "media 10 min", "min": "mínimo 10 min", "max": "máximo 10 min",
         "std": "desv. típica 10 min", "range": "rango 10 min", "frac_below70": "% tiempo < 70"}
    return f"{s} {d.get(stat, stat)}"


# ------------------------------------------------------------------ SHAP
def shap_per_seed(bundle: dict, X: pd.DataFrame) -> tuple[np.ndarray, float]:
    """SHAP (log-odds) per seed: array (n_seeds, n, f) and the mean expected value."""
    vals, base = [], []
    for m in bundle["lgbm"]:
        ex = shap.TreeExplainer(m)
        sv = ex.shap_values(X)
        sv = sv[1] if isinstance(sv, list) else sv
        vals.append(sv)
        ev = ex.expected_value
        base.append(float(ev[1] if np.ndim(ev) else ev))
    return np.stack(vals), float(np.mean(base))


def ens_logit(bundle, X):
    """Mean raw (log-odds) score of the seed ensemble - what the averaged SHAP values explain."""
    return np.mean([m.predict(X, raw_score=True) for m in bundle["lgbm"]], axis=0)


def mean_abs(sv: np.ndarray, feats) -> pd.Series:
    return pd.Series(np.abs(sv).mean(0), index=feats).sort_values(ascending=False)


# ------------------------------------------------------------------ ALE (own implementation)
def ale_1d(predict_fn, X: pd.DataFrame, feature: str, n_bins: int = 20):
    """First-order ALE (Apley & Zhu, 2020), following the course slides:
    1. bins from quantiles of the feature; 2. for the samples in each bin, local difference
    f(upper edge) - f(lower edge) with all other features at their observed values; 3. average per
    bin and accumulate; 4. centre so that the (count-weighted) mean effect is zero.

    Why ALE and not PDP: the pressure features (MAP_now, MAP_mean, MAP_min, SBP, DBP...) are strongly
    correlated. A PDP forces every sample to every grid value (e.g. MAP_now = 90 with MAP_min = 60),
    evaluating the model on impossible combinations. ALE only moves each sample inside its own small
    bin, so it stays on the data manifold and isolates the feature's effect.
    """
    x = X[feature].to_numpy()
    ok = ~np.isnan(x)
    Xo, x = X[ok], x[ok]
    edges = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)))
    idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
    lo, hi = Xo.copy(), Xo.copy()
    lo[feature] = edges[idx]
    hi[feature] = edges[idx + 1]
    diff = predict_fn(hi) - predict_fn(lo)
    k = len(edges) - 1
    counts = np.bincount(idx, minlength=k)
    mean_diff = np.bincount(idx, weights=diff, minlength=k) / np.maximum(counts, 1)
    ale = np.concatenate([[0], np.cumsum(mean_diff)])
    centers = (ale[:-1] + ale[1:]) / 2
    ale -= np.sum(centers * counts) / counts.sum()
    return edges, ale, counts


def pdp_1d(predict_fn, X: pd.DataFrame, feature: str, grid: np.ndarray, n_max: int = 1000, seed: int = 0):
    Xs = X.sample(min(n_max, len(X)), random_state=seed)
    out = []
    for g in grid:
        Xg = Xs.copy()
        Xg[feature] = g
        out.append(predict_fn(Xg).mean())
    out = np.array(out)
    return out - out.mean()


# ------------------------------------------------------------------ permutation importance
def permutation_importance_auc(predict_fn, X: pd.DataFrame, y: np.ndarray, n_repeats: int = 5, seed: int = 0):
    rng = np.random.default_rng(seed)
    base = roc_auc_score(y, predict_fn(X))
    rows = []
    for f in X.columns:
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[f] = rng.permutation(Xp[f].to_numpy())
            drops.append(base - roc_auc_score(y, predict_fn(Xp)))
        rows.append({"feature": f, "importance": np.mean(drops), "sd": np.std(drops)})
    return pd.DataFrame(rows).sort_values("importance", ascending=False).reset_index(drop=True)


# ================================================================== main XAI stage
def load_bundles(cfg):
    return {k: joblib.load(models_dir(cfg) / f"{k}.joblib") for k in ["A", "B", "BT"]}


def run_xai(cfg: dict):
    A, B, classical, tda = load_tables(cfg)
    bundles = load_bundles(cfg)
    mdir = cfg["paths"]["metrics"]
    xdir = mdir / "xai"
    xdir.mkdir(exist_ok=True)
    tests = {"A": A[A.split == "test"].reset_index(drop=True), "B": B[B.split == "test"].reset_index(drop=True)}
    vals = {"A": A[A.split == "val"].reset_index(drop=True), "B": B[B.split == "val"].reset_index(drop=True)}

    # ---- SHAP (test of the model's own scenario)
    shap_res = {}
    for name, scen in [("A", "A"), ("B", "B"), ("BT", "B")]:
        feats = bundles[name]["features"]
        X = tests[scen][feats]
        sv_seeds, base = shap_per_seed(bundles[name], X)
        sv = sv_seeds.mean(0)
        shap_res[name] = {"X": X, "sv": sv, "sv_seeds": sv_seeds, "base": base, "feats": feats}
        np.save(xdir / f"shap_{name}_test.npy", sv_seeds)
        imp = pd.DataFrame({"feature": feats, "mean_abs_shap": np.abs(sv).mean(0)})
        for s, svs in enumerate(sv_seeds):
            imp[f"seed{s}"] = np.abs(svs).mean(0)
        imp.sort_values("mean_abs_shap", ascending=False).to_csv(xdir / f"shap_importance_{name}.csv", index=False)
        # additivity check: base + sum(shap) == ensemble log-odds
        err = np.abs(base + sv.sum(1) - ens_logit(bundles[name], X)).max()
        log.info("SHAP %s: additivity max error %.2e", name, err)
    # the A model applied to B test (does it still lean on MAP_now?)
    svAB, baseAB = shap_per_seed(bundles["A"], tests["B"][classical])
    shap_res["A_on_B"] = {"X": tests["B"][classical], "sv": svAB.mean(0), "base": baseAB, "feats": classical}
    pd.DataFrame({"feature": classical, "mean_abs_shap": np.abs(svAB.mean(0)).mean(0)}) \
        .sort_values("mean_abs_shap", ascending=False).to_csv(xdir / "shap_importance_A_on_B.csv", index=False)

    P.shap_beeswarm_pair(cfg, shap_res, pretty)
    P.shap_ranking_A_vs_B(cfg, shap_res, pretty)
    top_tda = mean_abs(shap_res["BT"]["sv"], shap_res["BT"]["feats"]).loc[lambda s: s.index.str.startswith("TDA_")].index[0]
    P.shap_dependence(cfg, shap_res, ["MAP_now", "MAP_slope5", "MAP_slope2", "SI_now"], top_tda, pretty)

    # ---- ALE (+ PDP for contrast) on validation data, probability scale
    ale_rows = []
    # CLAUDE.md features + the 3 most important features of model B (by mean |SHAP|) not already listed
    ale_feats = ["MAP_now", "MAP_slope5", "SI_now", top_tda]
    top_B = [f for f in mean_abs(shap_res["B"]["sv"], shap_res["B"]["feats"]).index if f not in ale_feats][:3]
    ale_feats += top_B
    curves = {}
    for name, scen in [("A", "A"), ("B", "B"), ("BT", "B")]:
        feats = bundles[name]["features"]
        Xv = vals[scen][feats]
        fn = (lambda b: (lambda Z: predict(b, Z, "lgbm")))(bundles[name])
        for f in ale_feats:
            if f not in feats:
                continue
            edges, ale, counts = ale_1d(fn, Xv, f)
            pdp = pdp_1d(fn, Xv, f, edges, seed=cfg["seed"])
            curves[(name, f)] = (edges, ale, pdp, Xv[f].dropna().to_numpy())
            ale_rows += [{"modelo": name, "feature": f, "x": e, "ale": a, "pdp": p}
                         for e, a, p in zip(edges, ale, pdp)]
    pd.DataFrame(ale_rows).to_csv(xdir / "ale_pdp_curves.csv", index=False)
    P.ale_figure(cfg, curves, ale_feats, pretty)

    # ---- permutation importance on validation
    perm = {}
    for name, scen in [("A", "A"), ("B", "B"), ("BT", "B")]:
        feats = bundles[name]["features"]
        fn = (lambda b: (lambda Z: predict(b, Z, "lgbm")))(bundles[name])
        pi = permutation_importance_auc(fn, vals[scen][feats], vals[scen].label.to_numpy(), seed=cfg["seed"])
        pi.to_csv(xdir / f"permutation_importance_{name}.csv", index=False)
        perm[name] = pi
    P.permutation_figure(cfg, perm, pretty)

    # ---- local explanations: 3 cases from test B with the B model
    local_cases(cfg, bundles["B"], tests["B"], vals["B"], shap_res["B"], xdir)


def local_cases(cfg, bundle, test, val, sres, xdir):
    """Representative TP / FP / FN of the B model at the validation operating point (sens ~ 0.80).
    'Representative' = the instance with the median score inside each group (extremes tend to be
    artefacts and are less useful to discuss with a clinician)."""
    from src.dataset import load_clean
    thr = threshold_for_sensitivity(val.label.to_numpy(), predict(bundle, val, "lgbm"), cfg["models"]["target_sensitivity"])
    p = predict(bundle, test, "lgbm")
    y = test.label.to_numpy()
    groups = {"Acierto anticipado (VP)": (y == 1) & (p >= thr), "Falsa alarma (FP)": (y == 0) & (p >= thr),
              "Hipotensión no detectada (FN)": (y == 1) & (p < thr)}
    picks = []
    for title, mask in groups.items():
        idx = np.where(mask)[0]
        if len(idx) == 0:
            continue
        i = idx[np.argsort(p[idx])[len(idx) // 2]]
        row = test.iloc[i]
        df = load_clean(int(row.caseid), cfg)
        picks.append({"title": title, "i": int(i), "row": row, "p": float(p[i]), "series": df,
                      "sv": sres["sv"][i], "x": sres["X"].iloc[i]})
    json.dump([{"title": c["title"], "caseid": int(c["row"].caseid), "t_s": int(c["row"].t_s), "p": c["p"],
                "label": int(c["row"].label), "thr": thr} for c in picks],
              open(xdir / "local_cases.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    P.local_figure(cfg, picks, sres["base"], thr, pretty)


# ================================================================== evaluation of explanations
def run_xai_eval(cfg: dict):
    A, B, classical, tda = load_tables(cfg)
    bundles = load_bundles(cfg)
    xdir = cfg["paths"]["metrics"] / "xai"
    xdir.mkdir(exist_ok=True)
    out = {}

    # ---- 1) label randomisation (model re-initialised = trained from scratch on permuted labels)
    rng = np.random.default_rng(cfg["seed"])
    rand_rows = []
    for name, df in [("A", A), ("B", B)]:
        feats = bundles[name]["features"]
        tr, te = df[df.split == "train"], df[df.split == "test"]
        real = pd.read_csv(xdir / f"shap_importance_{name}.csv").set_index("feature").mean_abs_shap
        for r in range(3):
            yperm = rng.permutation(tr.label.to_numpy())
            m = fit_lgbm(tr[feats], yperm, bundles[name]["lgbm_best"], seed=100 + r)
            sv = shap.TreeExplainer(m).shap_values(te[feats])
            sv = sv[1] if isinstance(sv, list) else sv
            imp = pd.Series(np.abs(sv).mean(0), index=feats)
            rho = spearmanr(real.reindex(feats), imp).statistic
            auc = roc_auc_score(te.label, m.predict_proba(te[feats])[:, 1])
            rand_rows.append({"modelo": name, "rep": r, "spearman_vs_real": rho, "auroc_test": auc,
                              "sum_mean_abs_shap": imp.sum(), "sum_mean_abs_shap_real": real.sum()})
            if r == 0:
                imp.rename("mean_abs_shap").rename_axis("feature").to_csv(xdir / f"shap_importance_{name}_randomized.csv")
    rand = pd.DataFrame(rand_rows)
    rand.to_csv(xdir / "sanity_randomization.csv", index=False)
    P.randomization_figure(cfg, xdir, pretty)

    # ---- 2) ROAR-style: remove top-k SHAP features and retrain vs remove k random features
    roar_rows = []
    for name, df in [("A", A), ("B", B), ("BT", B)]:
        feats = bundles[name]["features"]
        tr, te = df[df.split == "train"], df[df.split == "test"]
        rank = pd.read_csv(xdir / f"shap_importance_{name}.csv").feature.tolist()
        best = bundles[name]["lgbm_best"]

        def auc_without(drop, seed=0):
            keep = [f for f in feats if f not in drop]
            m = fit_lgbm(tr[keep], tr.label, best, seed)
            return roc_auc_score(te.label, m.predict_proba(te[keep])[:, 1])

        base = auc_without([])
        roar_rows.append({"modelo": name, "k": 0, "tipo": "top-SHAP", "rep": 0, "auroc": base})
        roar_rows.append({"modelo": name, "k": 0, "tipo": "aleatorio", "rep": 0, "auroc": base})
        for k in [1, 3, 5, 10]:
            roar_rows.append({"modelo": name, "k": k, "tipo": "top-SHAP", "rep": 0, "auroc": auc_without(rank[:k])})
            for r in range(5):
                drop = list(rng.choice(feats, k, replace=False))
                roar_rows.append({"modelo": name, "k": k, "tipo": "aleatorio", "rep": r, "auroc": auc_without(drop)})
        log.info("ROAR %s done", name)
    roar = pd.DataFrame(roar_rows)
    roar.to_csv(xdir / "roar.csv", index=False)
    P.roar_figure(cfg, roar)

    # ---- 3) stability across the 5 seeds
    stab_rows = []
    for name in ["A", "B", "BT"]:
        imp = pd.read_csv(xdir / f"shap_importance_{name}.csv")
        seeds = [c for c in imp.columns if c.startswith("seed")]
        for i in range(len(seeds)):
            for j in range(i + 1, len(seeds)):
                a, b = imp[seeds[i]], imp[seeds[j]]
                top_a = set(imp.feature[np.argsort(-a.to_numpy())[:5]])
                top_b = set(imp.feature[np.argsort(-b.to_numpy())[:5]])
                stab_rows.append({"modelo": name, "seed_i": i, "seed_j": j, "spearman": spearmanr(a, b).statistic,
                                  "top5_overlap": len(top_a & top_b) / 5})
    stab = pd.DataFrame(stab_rows)
    stab.to_csv(xdir / "stability_seeds.csv", index=False)
    # local stability: per-instance Spearman of |SHAP| between seeds (B model)
    sv_seeds = np.load(xdir / "shap_B_test.npy")
    loc = [spearmanr(np.abs(sv_seeds[i, n]), np.abs(sv_seeds[j, n])).statistic
           for n in range(0, sv_seeds.shape[1], max(1, sv_seeds.shape[1] // 300))
           for i in range(len(sv_seeds)) for j in range(i + 1, len(sv_seeds))]
    out["local_stability_B_median_spearman"] = float(np.nanmedian(loc))
    out["local_stability_B_p10_spearman"] = float(np.nanpercentile(loc, 10))

    # ---- 4) agreement SHAP vs permutation importance (both on validation)
    agree_rows = []
    for name, df in [("A", A), ("B", B), ("BT", B)]:
        feats = bundles[name]["features"]
        va = df[df.split == "val"]
        sv, _ = shap_per_seed(bundles[name], va[feats])
        s = pd.Series(np.abs(sv.mean(0)).mean(0), index=feats)
        pi = pd.read_csv(xdir / f"permutation_importance_{name}.csv").set_index("feature").importance.reindex(feats)
        top_s, top_p = set(s.nlargest(5).index), set(pi.nlargest(5).index)
        agree_rows.append({"modelo": name, "spearman": spearmanr(s, pi).statistic,
                           "top5_overlap": len(top_s & top_p) / 5,
                           "top5_shap": ", ".join(s.nlargest(5).index), "top5_perm": ", ".join(pi.nlargest(5).index)})
        pd.DataFrame({"feature": feats, "shap_val": s.values, "perm_val": pi.values}) \
            .to_csv(xdir / f"agreement_{name}.csv", index=False)
    agree = pd.DataFrame(agree_rows)
    agree.to_csv(xdir / "agreement_shap_perm.csv", index=False)
    P.stability_agreement_figure(cfg, stab, xdir, pretty)
    out["randomization"] = rand.groupby("modelo")[["spearman_vs_real", "auroc_test"]].mean().to_dict()
    out["stability"] = stab.groupby("modelo")[["spearman", "top5_overlap"]].mean().to_dict()
    out["agreement"] = agree.set_index("modelo")[["spearman", "top5_overlap"]].to_dict()
    json.dump(out, open(xdir / "xai_eval_summary.json", "w", encoding="utf-8"), indent=1)
    log.info("XAI eval summary: %s", out)
