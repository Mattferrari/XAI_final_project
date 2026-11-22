"""Figures of the extension (scenario N + neural models). Text in Spanish. Figures 30-34."""
from __future__ import annotations

import json

import matplotlib
import numpy as np
import pandas as pd

from src.plots import AQUA, BLUE, GRAY, INK, INK2, ORANGE, VIOLET, YELLOW, plt, savefig
from src.xai import pretty

EXT_COLORS = {"Umbral MAP": GRAY, "Reg. logística": AQUA, "LightGBM": BLUE, "MLP (features)": YELLOW,
              "CNN 1D (señal cruda)": ORANGE, "GRU (señal cruda)": VIOLET}
TEST_ORDER = ["A", "B", "N", "N_gris", "N_alta"]
TEST_LABEL = {"A": "Test A\n(negativos fáciles)", "B": "Test B\n(zona gris emparejada)",
              "N": "Test N\n(población natural)", "N_gris": "Test N\nsolo MAP 65–75",
              "N_alta": "Test N\nsolo MAP > 75"}
SIG_LABEL = {"MAP": "MAP", "SBP": "PAS", "DBP": "PAD", "HR": "FC", "SPO2": "SpO₂"}


def auroc_heatmap(cfg, res):
    """Fig 30: AUROC of every (training scenario, model) on every test set."""
    rows = [("—", "Umbral MAP")] + [(s, m) for s in ["A", "B", "N"] for m in
                                     ["Reg. logística", "LightGBM", "MLP (features)", "CNN 1D (señal cruda)",
                                      "GRU (señal cruda)"]]
    M = np.full((len(rows), len(TEST_ORDER)), np.nan)
    for i, (s, m) in enumerate(rows):
        for j, t in enumerate(TEST_ORDER):
            r = res[(res.entrena == s) & (res.modelo == m) & (res.evalua == t)]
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
    ax.set_yticks(range(len(rows)), [f"{'entrena ' + s if s != '—' else 'sin entrenar'} · {m}" for s, m in rows],
                  fontsize=8.5)
    for y in [0.5, 5.5, 10.5]:
        ax.axhline(y, color="white", lw=3)
    ax.axvline(2.5, color="white", lw=3)
    ax.grid(False)
    ax.xaxis.tick_top()
    ax.set_title("AUROC en test de todos los modelos y escenarios de entrenamiento\n"
                 "(la zona gris es donde se ve si el modelo anticipa; azul más intenso = mejor; 0,5 = azar)",
                 fontsize=10)
    savefig(fig, "30_matriz_auroc_extension", cfg)


def gray_zone_forest(cfg, res):
    """Fig 31: AUROC with 95 % CI on the two gray-zone test sets for every model."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.2), sharey=True)
    rows = [("—", "Umbral MAP")] + [(s, m) for s in ["A", "B", "N"] for m in
                                     ["Reg. logística", "LightGBM", "MLP (features)", "CNN 1D (señal cruda)",
                                      "GRU (señal cruda)"]]
    for ax, t in zip(axes, ["B", "N_gris"]):
        for i, (s, m) in enumerate(rows):
            r = res[(res.entrena == s) & (res.modelo == m) & (res.evalua == t)].iloc[0]
            y = len(rows) - 1 - i
            ax.plot([r.auroc_lo, r.auroc_hi], [y, y], color=EXT_COLORS[m], lw=2, solid_capstyle="round")
            ax.plot(r.auroc, y, "o", color=EXT_COLORS[m], ms=6, mec="white", mew=1)
            ax.text(r.auroc_hi + 0.005, y, f"{r.auroc:.3f}", va="center", fontsize=7.5, color=INK2)
        ax.axvline(0.5, color="#cccccc", lw=1)
        for yy in [len(rows) - 1.5, len(rows) - 6.5, len(rows) - 11.5]:
            ax.axhline(yy, color="#bbbbbb", lw=0.8)
        ax.set_xlim(0.42, 0.8)
        ax.set_xlabel("AUROC (IC 95 %, bootstrap por paciente)")
        prev = res[(res.evalua == t)].prevalence.iloc[0]
        ax.set_title(f"{TEST_LABEL[t].replace(chr(10), ' ')} · prevalencia {prev:.2f}", fontsize=10)
    axes[0].set_yticks(range(len(rows)), [f"{s} · {m}" if s != "—" else m for s, m in rows][::-1], fontsize=8.5)
    fig.suptitle("Zona gris: ¿los modelos más potentes anticipan mejor que LightGBM?", fontsize=11)
    savefig(fig, "31_zona_gris_todos_los_modelos", cfg)


def shap_n_by_stratum(cfg, n=12):
    """Fig 32: what the natural model (LightGBM-N) uses with MAP > 75 vs in the gray zone."""
    d = pd.read_csv(cfg["paths"]["metrics"] / "ext" / "shap_N_by_stratum.csv")
    piv = d.pivot(index="feature", columns="estrato", values="share")
    top = piv.max(1).sort_values(ascending=False).index[:n][::-1]
    fig, ax = plt.subplots(figsize=(7.4, 5.6))
    y = np.arange(len(top))
    ax.barh(y + 0.2, piv.loc[top, "N_alta"], height=0.38, color=BLUE, label="Muestras con MAP actual > 75")
    ax.barh(y - 0.2, piv.loc[top, "N_gris"], height=0.38, color=ORANGE, label="Muestras en zona gris (65–75)")
    ax.set_yticks(y, [pretty(f) for f in top], fontsize=8.5)
    ax.set_xlabel("Proporción del |SHAP| medio total en ese estrato")
    ax.set_title("Modelo único entrenado en la población natural (LightGBM-N):\n"
                 "¿qué mira según la franja de tensión?", fontsize=10)
    ax.legend(loc="lower right", fontsize=8)
    savefig(fig, "32_shap_modelo_natural_por_franja", cfg)


def ig_maps(cfg):
    """Fig 33: Integrated Gradients of the CNN over the 10-min window (mean |IG| per signal and time)."""
    maps = np.load(cfg["paths"]["metrics"] / "ext" / "ig_maps.npy", allow_pickle=True).item()
    keys = [("B|B", "CNN entrenada en B · test B"), ("N|N_gris", "CNN entrenada en N · zona gris"),
            ("N|N_alta", "CNN entrenada en N · MAP > 75")]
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
    axes[-1].set_xlabel("Minutos antes del instante de predicción t (0 = ahora)")
    fig.suptitle("Integrated Gradients de la CNN: qué señal y qué momento de la ventana pesan más\n"
                 "(|atribución| media normalizada; % a la derecha = cuota de cada señal)", fontsize=10.5)
    savefig(fig, "33_ig_cnn_mapas", cfg)


def attribution_by_signal(cfg):
    """Fig 34: share of attribution per monitor signal: CNN-B (IG) vs LightGBM-B (SHAP grouped)."""
    d = pd.read_csv(cfg["paths"]["metrics"] / "ext" / "attribution_by_signal.csv")
    d = d[(d.modelo.isin(["CNN B", "LightGBM B (SHAP)"]))]
    sigs = ["MAP", "SBP", "DBP", "HR", "SPO2"]
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    x = np.arange(len(sigs))
    for k, (m, c, lab) in enumerate([("LightGBM B (SHAP)", BLUE, "LightGBM-B, features (SHAP agrupado)"),
                                     ("CNN B", ORANGE, "CNN-B, señal cruda (Integrated Gradients)")]):
        v = d[d.modelo == m].set_index("signal").share.reindex(sigs)
        ax.bar(x + (k - 0.5) * 0.38, v, width=0.36, color=c, label=lab)
    ax.set_xticks(x, [SIG_LABEL[s] for s in sigs])
    ax.set_ylabel("Cuota de la atribución total")
    ax.set_title("¿Miran las mismas señales el modelo de features y la red sobre la señal cruda? (zona gris)",
                 fontsize=9.5)
    ax.legend(fontsize=8)
    savefig(fig, "34_atribucion_por_senal_cnn_vs_lgbm", cfg)


def ext_figures(cfg):
    res = pd.read_csv(cfg["paths"]["metrics"] / "ext" / "ext_metrics.csv")
    auroc_heatmap(cfg, res)
    gray_zone_forest(cfg, res)
    shap_n_by_stratum(cfg)
    ig_maps(cfg)
    attribution_by_signal(cfg)
