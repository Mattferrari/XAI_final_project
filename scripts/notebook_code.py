# Code cells of the notebook, separated by "# %%" lines. Paired 1:1 with blocks of notebook_text.md.
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import Image, display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
from src.config import load_config  # noqa: E402

cfg = load_config()
MET = cfg["paths"]["metrics"]
FIG = cfg["paths"]["figures"]
XAI = MET / "xai"
pd.set_option("display.precision", 3)
pd.set_option("display.width", 160)
pd.set_option("display.max_colwidth", 120)


def fig(name, width=1000):
    display(Image(filename=str(FIG / f"{name}.png"), width=width))
# %%
stats = json.loads((MET / "dataset_stats.json").read_text())
print(f"Cases: {stats['n_cases']} | monitored hours: train {stats['hours_train']:.0f} h, "
      f"val {stats['hours_val']:.0f} h, test {stats['hours_test']:.0f} h")
rows = []
for scen in ["A", "B"]:
    for split in ["train", "val", "test"]:
        nat, fin = stats[f"{scen}_{split}_natural"], stats[f"{scen}_{split}_final"]
        rows.append({"scenario": scen, "split": split, "n natural": nat["n"], "natural prevalence": nat["prevalence"],
                     "n final": fin["n"], "positives": fin["n_pos"], "final prevalence": fin["prevalence"],
                     "patients": fin["n_cases"]})
pd.DataFrame(rows)
# %%
fig("00_labeling_check")
# %%
A = pd.read_parquet(cfg["paths"]["processed"] / "samples_A.parquet")
B = pd.read_parquet(cfg["paths"]["processed"] / "samples_B.parquet")
h = B.assign(bin=np.floor(B.MAP_now)).groupby(["bin", "label"]).size().unstack()
print("B: negatives/positives in each 1-mmHg MAP_now bin:", sorted((h[0] / h[1]).round(2).unique()))
print("A: mean MAP_now  positives = %.1f | negatives = %.1f" % tuple(A.groupby("label").MAP_now.mean()[[1, 0]]))
print("B: mean MAP_now  positives = %.1f | negatives = %.1f" % tuple(B.groupby("label").MAP_now.mean()[[1, 0]]))
print("A: % of samples with MAP_now ≤ 75 that are positive:",
      round(100 * A[A.MAP_now <= 75].label.mean(), 1))
# %%
res = pd.read_csv(MET / "main_metrics.csv")
cols = ["train", "test", "model", "threshold_from", "auroc", "auroc_lo", "auroc_hi", "auprc", "auprc_lo",
        "auprc_hi", "prevalence", "brier", "sens", "ppv", "f1", "f2", "fa_per_hour"]
res[cols]
# %%
fig("02_experiment_matrix_ci")
fig("01_roc_pr_curves", 850)
# %%
ov = pd.read_csv(MET / "overfitting_train_vs_val.csv").pivot(index="model", columns="split", values="auroc")
ov["gap"] = ov["train"] - ov["val"]
display(ov)
display(pd.read_csv(MET / "per_seed_metrics.csv").groupby(["train", "test"])[["auroc", "auprc"]].agg(["mean", "std"]))
bp = json.loads((MET / "best_params.json").read_text())
{k: {kk: vv for kk, vv in v["lgbm_best"].items()} for k, v in bp.items()}
# %%
fig("03_calibration", 900)
# %%
from src.xai import pretty  # noqa: E402

fig("11_shap_ranking_A_vs_B", 800)
for k in ["A", "A_on_B", "B", "BT"]:
    d = pd.read_csv(XAI / f"shap_importance_{k}.csv")
    s = d.mean_abs_shap / d.mean_abs_shap.sum()
    print(f"{k:7s}", " | ".join(f"{pretty(f)} {v:.0%}" for f, v in zip(d.feature[:6], s[:6])))
# %%
fig("10_shap_beeswarm_A_B_BT", 1100)
fig("12_shap_dependence", 1100)
# %%
# The ALE is our own implementation (src/xai.py::ale_1d). Recomputed live here for model B's top feature.
import joblib  # noqa: E402
from src.train import models_dir, predict  # noqa: E402
from src.xai import ale_1d  # noqa: E402

bB = joblib.load(models_dir(cfg) / "B.joblib")
Xv = B[B.split == "val"][bB["features"]]
edges, ale, counts = ale_1d(lambda Z: predict(bB, Z, "lgbm"), Xv, "DBP_slope2")
print(pd.DataFrame({"2-min DBP slope (mmHg/min), lower bin edge": edges[:-1].round(2),
                    "ALE (prob., centered)": ale[:-1].round(3), "n in bin": counts}).to_string(index=False))
fig("13_ale_vs_pdp", 1100)
# %%
fig("14_permutation_importance", 1100)
# %%
print(json.dumps(json.load(open(XAI / "local_cases.json", encoding="utf-8")), indent=1, ensure_ascii=False))
fig("15_local_cases_B", 1100)
# %%
r = res.set_index(["train", "test", "model", "threshold_from"])
r.loc[[("—", "B", "MAP threshold", "B"), ("A", "B", "LightGBM", "A"), ("A", "B", "LightGBM", "B"),
       ("B", "B", "LightGBM", "B"), ("B", "B", "LightGBM + TDA", "B")],
      ["auroc", "auroc_lo", "auroc_hi", "auprc", "brier", "sens", "ppv", "f2", "fa_per_hour"]]
# %%
pars = pd.read_csv(MET / "parsimonious_B.csv")
display(pars[["k", "auroc", "auroc_lo", "auroc_hi", "auprc", "features"]])
fig("05_reduced_model_B", 600)
# %%
ale_tab = pd.read_csv(XAI / "ale_pdp_curves.csv")
for f in ["DBP_slope2", "MAP_min"]:
    g = ale_tab[(ale_tab.model == "B") & (ale_tab.feature == f)]
    print(f, "→ ALE range in probability: %.3f" % (g.ale.max() - g.ale.min()))
# %%
fig("20_sanity_randomization", 1000)
pd.read_csv(XAI / "sanity_randomization.csv")
# %%
fig("21_roar", 1000)
roar = pd.read_csv(XAI / "roar.csv")
roar.groupby(["model", "kind", "k"]).auroc.agg(["mean", "std"]).unstack("kind").round(3)
# %%
fig("22_stability_agreement", 1100)
display(pd.read_csv(XAI / "agreement_shap_perm.csv"))
print(json.dumps(json.load(open(XAI / "xai_eval_summary.json")), indent=1))
# %%
fig("04_sensitivity_A_configs_on_B", 550)
sens = pd.read_csv(MET / "sensitivity_A_configs_on_B.csv")
from scipy.stats import spearmanr  # noqa: E402
print("AUROC val A: %.3f–%.3f | AUROC val B: %.3f–%.3f | Spearman = %.2f" % (
    sens.auroc_val_A.min(), sens.auroc_val_A.max(), sens.auroc_val_B.min(), sens.auroc_val_B.max(),
    spearmanr(sens.auroc_val_A, sens.auroc_val_B).statistic))
# %%

# %%
ext = MET / "ext"
print(json.dumps(json.loads((ext / "dataset_stats_N.json").read_text()), indent=1))
fig("30_extension_auroc_matrix", 900)
# %%
fig("31_gray_zone_all_models", 1100)
em = pd.read_csv(ext / "ext_metrics.csv")
display(em[em.test.isin(["B", "N", "N_gray"])][["train", "model", "test", "auroc", "auroc_lo", "auroc_hi",
                                                  "auprc", "prevalence", "sens", "ppv", "fa_per_hour"]])
pd.read_csv(ext / "paired_differences.csv")
# %%
fig("32_shap_natural_model_by_band", 750)
# %%
fig("33_ig_cnn_maps", 1000)
fig("34_attribution_by_signal_cnn_vs_lgbm", 700)
print(json.dumps(json.load(open(ext / "ext_xai_summary.json", encoding="utf-8")), indent=1))
