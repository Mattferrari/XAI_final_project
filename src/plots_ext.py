"""Figures of the extension (scenario N + neural models). Text in English. Figures 30-34."""
from __future__ import annotations

import json

import matplotlib
import numpy as np
import pandas as pd

from src.plots import AQUA, BLUE, GRAY, INK, INK2, ORANGE, VIOLET, YELLOW, plt, savefig
from src.xai import pretty

EXT_COLORS = {"MAP threshold": GRAY, "Logistic reg.": AQUA, "LightGBM": BLUE, "MLP (features)": YELLOW,
              "1D CNN (raw signal)": ORANGE, "GRU (raw signal)": VIOLET}
TEST_ORDER = ["A", "B", "N", "N_gray", "N_high"]
TEST_LABEL = {"A": "Test A\n(easy negatives)", "B": "Test B\n(matched gray zone)",
              "N": "Test N\n(natural population)", "N_gray": "Test N\nonly MAP 65–75",
              "N_high": "Test N\nonly MAP > 75"}
SIG_LABEL = {"MAP": "MAP", "SBP": "SBP", "DBP": "DBP", "HR": "HR", "SPO2": "SpO₂"}


def auroc_heatmap(cfg, res):
    """Fig 30: AUROC of every (training scenario, model) on every test set."""
    rows = [("—", "MAP threshold")] + [(s, m) for s in ["A", "B", "N"] for m in
                                     ["Logistic reg.", "LightGBM", "MLP (features)", "1D CNN (raw signal)",
                                      "GRU (raw signal)"]]
    M = np.full((len(rows), len(TEST_ORDER)), np.nan)
    for i, (s, m) in enumerate(rows):
        for j, t in enumerate(TEST_ORDER):
            r = res[(res.train == s) & (res.model == m) & (res.test == t)]
            if len(r):
                M[i, j] = r.auroc.iloc[0]
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f4f7fb", BLUE])
    fig, ax = plt.subplots(figsize=(8.6, 7.4))
    ax.imshow(M, cmap=cmap, vmin=0.5, vmax=1.0, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=8.5,
                    color="white" if M[i, j] > 0.85 else INK)
    ax.set_xticks(range(len(TEST_ORDER)), [TEST_LABEL[t] for t in TEST_ORDER], fontsize=8.5)
    ax.set_yticks(range(len(rows)), [f"{'train ' + s if s != '—' else 'no training'} · {m}" for s, m in rows],
                  fontsize=8.5)
    for y in [0.5, 5.5, 10.5]:
        ax.axhline(y, color="white", lw=3)
    ax.axvline(2.5, color="white", lw=3)
    ax.grid(False)
    ax.xaxis.tick_top()
    ax.set_title("Test AUROC of every model and training scenario\n"
                 "(the gray zone shows whether the model anticipates; darker blue = better; 0.5 = chance)",
                 fontsize=10)
    savefig(fig, "30_extension_auroc_matrix", cfg)


def gray_zone_forest(cfg, res):
    """Fig 31: AUROC with 95 % CI on the two gray-zone test sets for every model."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.2), sharey=True)
    rows = [("—", "MAP threshold")] + [(s, m) for s in ["A", "B", "N"] for m in
                                     ["Logistic reg.", "LightGBM", "MLP (features)", "1D CNN (raw signal)",
                                      "GRU (raw signal)"]]
    for ax, t in zip(axes, ["B", "N_gray"]):
        for i, (s, m) in enumerate(rows):
            r = res[(res.train == s) & (res.model == m) & (res.test == t)].iloc[0]
            y = len(rows) - 1 - i
            ax.plot([r.auroc_lo, r.auroc_hi], [y, y], color=EXT_COLORS[m], lw=2, solid_capstyle="round")
            ax.plot(r.auroc, y, "o", color=EXT_COLORS[m], ms=6, mec="white", mew=1)
            ax.text(r.auroc_hi + 0.005, y, f"{r.auroc:.3f}", va="center", fontsize=7.5, color=INK2)
        ax.axvline(0.5, color="#cccccc", lw=1)
        for yy in [len(rows) - 1.5, len(rows) - 6.5, len(rows) - 11.5]:
            ax.axhline(yy, color="#bbbbbb", lw=0.8)
        ax.set_xlim(0.42, 0.8)
        ax.set_xlabel("AUROC (95% CI, patient bootstrap)")
        prev = res[(res.test == t)].prevalence.iloc[0]
        ax.set_title(f"{TEST_LABEL[t].replace(chr(10), ' ')} · prevalence {prev:.2f}", fontsize=10)
    axes[0].set_yticks(range(len(rows)), [f"{s} · {m}" if s != "—" else m for s, m in rows][::-1], fontsize=8.5)
    fig.suptitle("Gray zone: do more powerful models anticipate better than LightGBM?", fontsize=11)
    savefig(fig, "31_gray_zone_all_models", cfg)


def shap_n_by_stratum(cfg, n=12):
    """Fig 32: what the natural model (LightGBM-N) uses with MAP > 75 vs in the gray zone."""
    d = pd.read_csv(cfg["paths"]["metrics"] / "ext" / "shap_N_by_stratum.csv")
    piv = d.pivot(index="feature", columns="stratum", values="share")
    top = piv.max(1).sort_values(ascending=False).index[:n][::-1]
    fig, ax = plt.subplots(figsize=(7.4, 5.6))
    y = np.arange(len(top))
    ax.barh(y + 0.2, piv.loc[top, "N_high"], height=0.38, color=BLUE, label="Samples with current MAP > 75")
    ax.barh(y - 0.2, piv.loc[top, "N_gray"], height=0.38, color=ORANGE, label="Samples in the gray zone (65–75)")
    ax.set_yticks(y, [pretty(f) for f in top], fontsize=8.5)
    ax.set_xlabel("Share of total mean |SHAP| in that stratum")
    ax.set_title("Single model trained on the natural population (LightGBM-N):\n"
                 "what does it look at in each pressure band?", fontsize=10)
    ax.legend(loc="lower right", fontsize=8)
    savefig(fig, "32_shap_natural_model_by_band", cfg)


def ig_maps(cfg):
    """Fig 33: Integrated Gradients of the CNN over the 10-min window (mean |IG| per signal and time)."""
    maps = np.load(cfg["paths"]["metrics"] / "ext" / "ig_maps.npy", allow_pickle=True).item()
    keys = [("B|B", "CNN trained on B · test B"), ("N|N_gray", "CNN trained on N · gray zone"),
            ("N|N_high", "CNN trained on N · MAP > 75")]
    fig, axes = plt.subplots(len(keys), 1, figsize=(9, 7.2), sharex=True)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("o", ["#fbf8f5", ORANGE])
    t = np.linspace(-10, 0, 300)
    for ax, (k, title) in zip(axes, keys):
        M = maps[k]
        M = M / M.max()
        ax.imshow(M, aspect="auto", cmap=cmap, extent=[-10, 0, 4.5, -0.5], vmin=0, vmax=1)
        ax.set_yticks(range(5), [SIG_LABEL[s] for s in ["MAP", "SBP", "DBP", "HR", "SPO2"]], fontsize=8.5)
        share = M.sum(1) / M.sum()
        for i, s in enumerate(share):
            ax.text(0.15, i, f"{s:.0%}", va="center", fontsize=8, color=INK2, clip_on=False)
        ax.set_title(title, fontsize=9.5, loc="left")
        ax.grid(False)
    axes[-1].set_xlabel("Minutes before prediction time t (0 = now)")
    fig.suptitle("Integrated Gradients of the CNN: which signal and which moment of the window matter most\n"
                 "(normalized mean |attribution|; % on the right = share of each signal)", fontsize=10.5)
    savefig(fig, "33_ig_cnn_maps", cfg)


def attribution_by_signal(cfg):
    """Fig 34: share of attribution per monitor signal: CNN-B (IG) vs LightGBM-B (SHAP grouped)."""
    d = pd.read_csv(cfg["paths"]["metrics"] / "ext" / "attribution_by_signal.csv")
    d = d[(d.model.isin(["CNN B", "LightGBM B (SHAP)"]))]
    sigs = ["MAP", "SBP", "DBP", "HR", "SPO2"]
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    x = np.arange(len(sigs))
    for k, (m, c, lab) in enumerate([("LightGBM B (SHAP)", BLUE, "LightGBM-B, features (grouped SHAP)"),
                                     ("CNN B", ORANGE, "CNN-B, raw signal (Integrated Gradients)")]):
        v = d[d.model == m].set_index("signal").share.reindex(sigs)
        ax.bar(x + (k - 0.5) * 0.38, v, width=0.36, color=c, label=lab)
    ax.set_xticks(x, [SIG_LABEL[s] for s in sigs])
    ax.set_ylabel("Share of total attribution")
    ax.set_title("Do the feature model and the raw-signal network look at the same signals? (gray zone)",
                 fontsize=9.5)
    ax.legend(fontsize=8)
    savefig(fig, "34_attribution_by_signal_cnn_vs_lgbm", cfg)


def ext_figures(cfg):
    res = pd.read_csv(cfg["paths"]["metrics"] / "ext" / "ext_metrics.csv")
    auroc_heatmap(cfg, res)
    gray_zone_forest(cfg, res)
    shap_n_by_stratum(cfg)
    ig_maps(cfg)
    attribution_by_signal(cfg)
