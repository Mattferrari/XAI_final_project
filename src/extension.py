"""Extension (approved by Matteo on 2026-11-19): natural scenario N and neural models.

Questions:
1. A single model trained on ALL samples (scenario N, natural prevalence) — the one that would be
   deployed — how does it perform overall, on the easy cases and in the gray zone?
2. Do more powerful models (MLP on features; CNN / GRU on the raw 10-min signals) beat LightGBM,
   in particular in the gray zone (B)?
3. What do these models look at? (TreeSHAP stratified by MAP band for N; Integrated Gradients for the CNN)

Every model is trained on A, B and N and evaluated on the test sets of A, B, N and on two strata of
the N test: gray zone (65 <= MAP_now <= 75, natural prevalence) and MAP_now > 75. Thresholds are
always chosen on the validation set of the TRAINING scenario (sensitivity ~0.80), as in the main
analysis. Outputs go to ``results/metrics/ext/`` and figures 30-35.
"""
from __future__ import annotations

import json
import logging
import time

import joblib
import numpy as np
import pandas as pd
import torch

from src import deep
from src.evaluate import all_metrics, bootstrap_ci, threshold_for_sensitivity
from src.features import feature_columns
from src.train import fit_lr, models_dir, predict, train_scenario

log = logging.getLogger(__name__)
SCENS = ["A", "B", "N"]
ARCHS = ["mlp", "cnn", "gru"]
LABEL = {"map": "Umbral MAP", "lr": "Reg. logística", "lgbm": "LightGBM", "mlp": "MLP (features)",
         "cnn": "CNN 1D (señal cruda)", "gru": "GRU (señal cruda)"}
TESTS = {"A": "Test A", "B": "Test B", "N": "Test N (todo)", "N_gris": "Test N · zona gris 65–75",
         "N_alta": "Test N · MAP > 75"}


def ext_dir(cfg):
    d = cfg["paths"]["metrics"] / "ext"
    d.mkdir(exist_ok=True)
    return d


def load_all(cfg):
    proc = cfg["paths"]["processed"]
    N = pd.read_parquet(proc / "samples_N.parquet").reset_index(drop=True)
    A = pd.read_parquet(proc / "samples_A.parquet")
    B = pd.read_parquet(proc / "samples_B.parquet")
    classical, _ = feature_columns(A)
    key = N[["caseid", "t_idx"]].reset_index().rename(columns={"index": "row"})
    sets = {}
    for name, T in [("A", A), ("B", B)]:
        rows = T[["caseid", "t_idx", "split"]].merge(key, on=["caseid", "t_idx"], how="left", validate="one_to_one")
        assert rows.row.notna().all()
        for sp in ["train", "val", "test"]:
            sets[(name, sp)] = rows.row[rows.split == sp].to_numpy()
    for sp in ["train", "val", "test"]:
        sets[("N", sp)] = np.where(N.split == sp)[0]
    te = N.split == "test"
    sets[("N_gris", "test")] = np.where(te & (N.MAP_now >= 65) & (N.MAP_now <= 75))[0]
    sets[("N_alta", "test")] = np.where(te & (N.MAP_now > 75))[0]
    sets[("N_gris", "val")] = np.where((N.split == "val") & (N.MAP_now >= 65) & (N.MAP_now <= 75))[0]
    sets[("N_alta", "val")] = np.where((N.split == "val") & (N.MAP_now > 75))[0]
    return N, classical, sets


# ------------------------------------------------------------------ training
def train_all(cfg):
    N, classical, sets = load_all(cfg)
    out = ext_dir(cfg)
    scores = pd.DataFrame({"map": -N.MAP_now.to_numpy()})

    # tabular: reuse the main A/B bundles, train the same pipeline on N
    bundles = {s: joblib.load(models_dir(cfg) / f"{s}.joblib") for s in ["A", "B"]}
    t0 = time.time()
    if (models_dir(cfg) / "N.joblib").exists():  # resumable: reuse the already trained N bundle
        bundles["N"] = joblib.load(models_dir(cfg) / "N.joblib")
        log.info("N tabular models loaded from disk")
    else:
        bundles["N"] = train_scenario("N", N.iloc[np.concatenate([sets[("N", "train")], sets[("N", "val")]])]
                                      .reset_index(drop=True), classical, cfg)
        log.info("N tabular models in %.0fs", time.time() - t0)
    for s in SCENS:
        scores[f"{s}_lr"] = predict(bundles[s], N, "lr")
        scores[f"{s}_lgbm"] = predict(bundles[s], N, "lgbm")

    # neural
    info_path = out / "deep_training.json"
    info = json.load(open(info_path, encoding="utf-8")) if info_path.exists() else {}
    Xraw = deep.raw_windows(N, cfg)
    for arch in ARCHS:
        X, _ = deep.prepare_inputs(arch, N, Xraw, classical, (N.split == "train").to_numpy())
        for s in SCENS:
            t0 = time.time()
            files = [models_dir(cfg) / f"deep_{s}_{arch}_{i}.pt" for i in range(3)]
            if f"{s}_{arch}" in info and all(f.exists() for f in files):  # resumable
                hp = info[f"{s}_{arch}"]["best"]["hp"]
                models = []
                for f in files:
                    m = deep.build(arch, X.shape[1], hp).to(deep.DEV)
                    m.load_state_dict(torch.load(f, map_location=deep.DEV))
                    models.append(m)
                scores[f"{s}_{arch}"] = deep.predict_proba(models, X)
                log.info("[%s] %s loaded from disk", s, arch)
                continue
            log.info("[%s] %s ...", s, arch)
            idx = {"train": sets[(s, "train")], "val": sets[(s, "val")]}
            models, inf = deep.train_arch(arch, idx, N, X, classical)
            scores[f"{s}_{arch}"] = deep.predict_proba(models, X)
            for i, m in enumerate(models):
                torch.save(m.state_dict(), models_dir(cfg) / f"deep_{s}_{arch}_{i}.pt")
            inf["seconds"] = time.time() - t0
            info[f"{s}_{arch}"] = inf
            log.info("[%s] %s chosen %s val %.3f (%.0fs)", s, arch, inf["best"]["hp"], inf["best"]["val_auroc"],
                     inf["seconds"])
            json.dump(info, open(out / "deep_training.json", "w", encoding="utf-8"), indent=1)
        del X
    keep = np.concatenate([sets[(s, sp)] for s in SCENS for sp in ["val", "test"]])
    keep = np.unique(keep)
    P = pd.concat([N.loc[keep, ["caseid", "t_idx", "label", "MAP_now", "split"]], scores.loc[keep]], axis=1)
    P.to_parquet(out / "preds_ext.parquet")
    return P


# ------------------------------------------------------------------ evaluation
def evaluate(cfg, n_boot=None):
    N, classical, sets = load_all(cfg)
    out = ext_dir(cfg)
    P = pd.read_parquet(out / "preds_ext.parquet")
    stats = json.loads((cfg["paths"]["metrics"] / "dataset_stats.json").read_text())
    hours = stats["hours_test"]
    nb = n_boot or cfg["evaluation"]["n_bootstrap"]
    target = cfg["models"]["target_sensitivity"]

    def rows_of(name, split):
        return P.loc[sets[(name, split)]].reset_index(drop=True)

    def n_neg_natural(test):
        if test in ("A", "B"):
            nat = stats[f"{test}_test_natural"]
            return nat["n"] * (1 - nat["prevalence"])
        return float((rows_of(test, "test").label == 0).sum())

    exps = [("—", t, "map", "map", "N" if t.startswith("N") else t) for t in TESTS]
    for s in SCENS:
        for m in ["lr", "lgbm"] + ARCHS:
            for t in TESTS:
                exps.append((s, t, f"{s}_{m}", m, s))
    rows = []
    for tr, te, col, key, thr_src in exps:
        val, test = rows_of(thr_src, "val"), rows_of(te, "test")
        thr = threshold_for_sensitivity(val.label.to_numpy(), val[col].to_numpy(), target)
        m = all_metrics(test.label, test[col], thr)
        m.update(bootstrap_ci(test, col, thr, nb, cfg["seed"], keys=("auroc", "auprc", "sens", "ppv", "fpr")))
        nn_ = n_neg_natural(te)
        m["fa_per_hour"] = m["fpr"] * nn_ / hours
        rows.append({"entrena": tr, "evalua": te, "modelo": LABEL[key], "clave": key, "score": col,
                     "umbral": thr} | m)
        log.info("%s->%-6s %-22s AUROC %.3f [%.3f-%.3f] AUPRC %.3f (prev %.3f) sens %.2f ppv %.2f FA/h %.1f",
                 tr, te, LABEL[key], m["auroc"], m["auroc_lo"], m["auroc_hi"], m["auprc"], m["prevalence"],
                 m["sens"], m["ppv"], m["fa_per_hour"])
    res = pd.DataFrame(rows)
    res.to_csv(out / "ext_metrics.csv", index=False)
    return res


# ------------------------------------------------------------------ explanations
def explain(cfg, n_ig=1500):
    """(1) TreeSHAP of LightGBM-N by MAP stratum; (2) Integrated Gradients of the CNNs (B and N) with a
    model-randomisation sanity check; (3) CNN attribution per signal vs LightGBM-B SHAP per signal."""
    import shap
    from scipy.stats import spearmanr

    N, classical, sets = load_all(cfg)
    out = ext_dir(cfg)
    rng = np.random.default_rng(cfg["seed"])
    res = {}

    # (1) SHAP of the natural model, stratified
    bN = joblib.load(models_dir(cfg) / "N.joblib")
    rows = []
    for st in ["N_alta", "N_gris"]:
        idx = sets[(st, "test")]
        idx = rng.choice(idx, min(4000, len(idx)), replace=False)
        sv = np.mean([np.abs(shap.TreeExplainer(m).shap_values(N.loc[idx, classical])) for m in bN["lgbm"]], axis=0)
        imp = sv.mean(0)
        for f, v in zip(classical, imp):
            rows.append({"estrato": st, "feature": f, "mean_abs_shap": v, "share": v / imp.sum()})
    shapN = pd.DataFrame(rows)
    shapN.to_csv(out / "shap_N_by_stratum.csv", index=False)
    piv = shapN.pivot(index="feature", columns="estrato", values="share")
    res["shap_N_MAP_now_share"] = piv.loc["MAP_now"].to_dict()

    # (2) Integrated Gradients for the CNN trained on B and on N
    Xraw = deep.raw_windows(N, cfg)
    X, _ = deep.prepare_inputs("cnn", N, Xraw, classical, (N.split == "train").to_numpy())
    info = json.load(open(out / "deep_training.json", encoding="utf-8"))
    ig_rows, maps = [], {}
    for s, st in [("B", "B"), ("N", "N_gris"), ("N", "N_alta")]:
        hp = info[f"{s}_cnn"]["best"]["hp"]
        model = deep.build("cnn", X.shape[1], hp).to(deep.DEV)
        model.load_state_dict(torch.load(models_dir(cfg) / f"deep_{s}_cnn_0.pt", map_location=deep.DEV))
        idx = sets[(st, "test")]
        idx = rng.choice(idx, min(n_ig, len(idx)), replace=False)
        ig = deep.integrated_gradients(model, X[idx])
        # completeness check
        with torch.no_grad():
            f_x = deep.predict_logits(model, X[idx])
            f_0 = deep.predict_logits(model, np.zeros_like(X[idx[:1]]))[0]
        err = np.abs(ig.reshape(len(idx), -1).sum(1) - (f_x - f_0))
        res[f"ig_completeness_{s}_{st}_median_abs_err"] = float(np.median(err))
        res[f"ig_completeness_{s}_{st}_median_abs_delta"] = float(np.median(np.abs(f_x - f_0)))
        A = np.abs(ig[:, :5] + ig[:, 5:])  # value channel + its missing mask -> one map per signal
        maps[(s, st)] = A.mean(0)          # (5, 300)
        # randomisation sanity check: same architecture, random weights
        rnd = deep.build("cnn", X.shape[1], hp).to(deep.DEV)
        ig_r = deep.integrated_gradients(rnd, X[idx])
        Ar = np.abs(ig_r[:, :5] + ig_r[:, 5:]).mean(0)
        res[f"ig_randomization_spearman_{s}_{st}"] = float(spearmanr(maps[(s, st)].ravel(), Ar.ravel()).statistic)
        tot = maps[(s, st)].sum(1)
        for sig, v in zip(deep.SIGNALS, tot / tot.sum()):
            ig_rows.append({"modelo": f"CNN {s}", "estrato": st, "signal": sig, "share": v})
        last2 = maps[(s, st)][:, -60:].sum() / maps[(s, st)].sum()
        res[f"ig_share_last2min_{s}_{st}"] = float(last2)
    np.save(out / "ig_maps.npy", {f"{k[0]}|{k[1]}": v for k, v in maps.items()}, allow_pickle=True)

    # (3) LightGBM-B SHAP grouped by signal, for comparison with the CNN-B IG shares
    shB = pd.read_csv(cfg["paths"]["metrics"] / "xai" / "shap_importance_B.csv").set_index("feature").mean_abs_shap
    groups = {"MAP": [], "SBP": [], "DBP": [], "HR": [], "SPO2": []}
    for f, v in shB.items():
        if f.startswith(("MAP", "SBP", "DBP", "HR", "SPO2")):
            groups[f.split("_")[0]].append(v)
        elif f.startswith("PP"):          # pulse pressure = SBP - DBP: split equally
            groups["SBP"].append(v / 2); groups["DBP"].append(v / 2)
        elif f.startswith("SI"):          # shock index = HR / SBP
            groups["HR"].append(v / 2); groups["SBP"].append(v / 2)
    tot = sum(sum(g) for g in groups.values())
    for sig, g in groups.items():
        ig_rows.append({"modelo": "LightGBM B (SHAP)", "estrato": "B", "signal": sig, "share": sum(g) / tot})
    pd.DataFrame(ig_rows).to_csv(out / "attribution_by_signal.csv", index=False)
    json.dump(res, open(out / "ext_xai_summary.json", "w", encoding="utf-8"), indent=1)
    return res
