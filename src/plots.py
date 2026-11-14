"""Shared figure style and plotting helpers. All figure text is in Spanish.

Palette: validated categorical order (blue, orange, aqua, ...) from the dataviz reference palette;
red is reserved for hypotension / alarms.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
GRAY, INK, INK2 = "#9a9893", "#0b0b0b", "#52514e"
MODEL_COLORS = {"Umbral MAP": GRAY, "Reg. logística": AQUA, "LightGBM": BLUE, "LightGBM + TDA": ORANGE}

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 200, "font.size": 10, "axes.titlesize": 11,
    "axes.labelsize": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "lines.linewidth": 2,
    "legend.frameon": False, "figure.constrained_layout.use": True,
})

PRETTY = {}  # optional feature-name prettifier (filled from xai if needed)


def savefig(fig, name: str, cfg: dict):
    out = Path(cfg["paths"]["figures"])
    fig.savefig(out / f"{name}.png", dpi=200)
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)


def labeling_check_figure(cfg: dict, n_cases: int = 3):
    """MAP of 2-3 real cases with events shaded and A/B samples marked at their instant t."""
    from src.dataset import load_clean
    from src.windows import detect_events

    proc = cfg["paths"]["processed"]
    A = pd.read_parquet(proc / "samples_A.parquet")
    B = pd.read_parquet(proc / "samples_B.parquet")
    top = B[B.label == 1].caseid.value_counts().index[:n_cases]
    fig, axes = plt.subplots(len(top), 1, figsize=(11, 3.0 * len(top)), sharex=False)
    axes = np.atleast_1d(axes)
    dt = cfg["data"]["interval_s"]
    for ax, cid in zip(axes, top):
        df = load_clean(int(cid), cfg)
        m = df.MAP.to_numpy()
        tmin = np.arange(len(m)) * dt / 60
        ax.plot(tmin, m, color=INK2, lw=0.8, label="MAP (limpia)")
        for s, e in detect_events(m, 65, 30):
            ax.axvspan(s * dt / 60, (e + 1) * dt / 60, color=RED, alpha=0.18, lw=0)
        ax.axhline(65, color=RED, lw=1, ls="--")
        ax.axhspan(65, 75, color=YELLOW, alpha=0.08, lw=0)
        for d, mk, yoff, nm in [(A, "o", 0, "A"), (B, "s", 0, "B")]:
            g = d[d.caseid == cid]
            for lab, col in [(1, RED), (0, BLUE)]:
                gg = g[g.label == lab]
                ax.scatter(gg.t_s / 60, gg.MAP_now, s=14 if nm == "A" else 22, marker=mk,
                           facecolors=col if nm == "A" else "none", edgecolors=col, linewidths=1,
                           alpha=0.8, zorder=3,
                           label=f"{nm} {'positivo' if lab else 'negativo'}")
        ax.set_title(f"Caso {cid}: MAP y muestras etiquetadas (franja amarilla = zona gris 65–75 mmHg; "
                     f"rojo = evento de hipotensión)")
        ax.set_ylabel("MAP (mmHg)")
        ax.set_ylim(30, 140)
    axes[-1].set_xlabel("Tiempo desde el inicio del registro (min)")
    axes[0].legend(ncol=5, loc="upper right", fontsize=8)
    savefig(fig, "00_comprobacion_etiquetado", cfg)
