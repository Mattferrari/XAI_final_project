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
        # A: small filled dots. B: large hollow squares drawn ON TOP, so that B samples stay visible even
        # where they coincide with A samples (every B positive is also an A positive).
        for d, nm in [(A, "A"), (B, "B")]:
            g = d[d.caseid == cid]
            for lab, col in [(1, RED), (0, BLUE)]:
                gg = g[g.label == lab]
                if nm == "A":
                    ax.scatter(gg.t_s / 60, gg.MAP_now, s=12, marker="o", color=col, alpha=0.75, lw=0,
                               zorder=3, label=f"A {'positivo' if lab else 'negativo'} (punto)")
                else:
                    ax.scatter(gg.t_s / 60, gg.MAP_now, s=38, marker="s", facecolors="none", edgecolors=col,
                               linewidths=1.2, zorder=4, label=f"B {'positivo' if lab else 'negativo'} (cuadrado)")
        ax.set_title(f"Caso {cid}: MAP y muestras etiquetadas (franja amarilla = zona gris 65–75 mmHg; "
                     f"rojo = evento de hipotensión)")
        ax.set_ylabel("MAP (mmHg)")
        ax.set_ylim(30, 140)
    axes[-1].set_xlabel("Tiempo desde el inicio del registro (min)")
    axes[0].legend(ncol=5, loc="upper right", fontsize=7.5, framealpha=0.9, frameon=True)
    savefig(fig, "00_comprobacion_etiquetado", cfg)


SCORE_STYLE = {  # score column -> (label, color, linestyle)
    "map": ("Umbral MAP (−MAP_now)", GRAY, "-"),
    "A_lr": ("Reg. logística entrenada en A", AQUA, "--"),
    "A_lgbm": ("LightGBM entrenado en A", BLUE, "--"),
    "B_lr": ("Reg. logística entrenada en B", AQUA, "-"),
    "B_lgbm": ("LightGBM entrenado en B", BLUE, "-"),
    "BT_lgbm": ("LightGBM + TDA entrenado en B", ORANGE, "-"),
}


def performance_figures(cfg, preds: dict, res: pd.DataFrame):
    from sklearn.metrics import precision_recall_curve, roc_curve
    from src.evaluate import reliability

    # 1) ROC + PR on test A and test B
    fig, axes = plt.subplots(2, 2, figsize=(10, 8.5))
    for row, scen in enumerate(["A", "B"]):
        d = preds[(scen, "test")]
        cols = ["map", "A_lr", "A_lgbm"] + (["B_lr", "B_lgbm", "BT_lgbm"] if scen == "B" else [])
        prev = d.label.mean()
        for c in cols:
            lab, col, ls = SCORE_STYLE[c]
            fpr, tpr, _ = roc_curve(d.label, d[c])
            pr, rc, _ = precision_recall_curve(d.label, d[c])
            axes[row, 0].plot(fpr, tpr, color=col, ls=ls, label=lab)
            axes[row, 1].plot(rc, pr, color=col, ls=ls, label=lab)
        axes[row, 0].plot([0, 1], [0, 1], color="#cccccc", lw=1)
        axes[row, 1].axhline(prev, color="#cccccc", lw=1)
        axes[row, 1].text(0.99, prev + 0.01, f"prevalencia = {prev:.2f}", ha="right", va="bottom", fontsize=8, color=INK2)
        axes[row, 0].set(title=f"ROC — test escenario {scen}", xlabel="1 − especificidad", ylabel="Sensibilidad")
        axes[row, 1].set(title=f"Precisión-exhaustividad — test escenario {scen}", xlabel="Sensibilidad (recall)",
                         ylabel="Precisión (VPP)", ylim=(0, 1.02))
        axes[row, 0].legend(fontsize=7.5, loc="lower right")
    savefig(fig, "01_curvas_roc_pr", cfg)

    # 2) forest plot of AUROC / AUPRC with patient-bootstrap CIs
    r = res.copy()
    r["etiqueta"] = r.apply(lambda x: f"{x.entrena}→{x.evalua} · {x.modelo}"
                            + (" (umbral val B)" if x.entrena == "A" and x.evalua == "B" and x.umbral_de_val == "B" else ""), axis=1)
    r = r[~((r.entrena == "A") & (r.evalua == "B") & (r.umbral_de_val == "B"))]  # same AUROC/AUPRC
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.45 * len(r) + 1.5), sharey=True)
    ypos = np.arange(len(r))[::-1]
    for ax, met, ttl in [(axes[0], "auroc", "AUROC"), (axes[1], "auprc", "AUPRC")]:
        for yv, (_, x) in zip(ypos, r.iterrows()):
            c = MODEL_COLORS.get(x.modelo, INK2)
            ax.plot([x[f"{met}_lo"], x[f"{met}_hi"]], [yv, yv], color=c, lw=2, solid_capstyle="round")
            ax.scatter([x[met]], [yv], color=c, s=40, zorder=3, edgecolors="white", linewidths=1.5)
            ax.text(x[f"{met}_hi"] + 0.01, yv, f"{x[met]:.3f}", va="center", fontsize=8, color=INK2)
        ax.set_title(ttl + (" (prevalencia de test = 0,20; línea gris = azar)" if met == "auprc" else " (línea gris = azar)"))
        ax.axvline(0.5 if met == "auroc" else 0.2, color="#cccccc", lw=1)
        lo = min(r[f"{met}_lo"].min(), 0.5 if met == "auroc" else 0.2) - 0.05
        ax.set_xlim(max(lo, 0), 1.08)
    axes[0].set_yticks(ypos, r.etiqueta)
    for yv, (_, x) in zip(ypos, r.iterrows()):
        if x.evalua == "B" and x.entrena == "—":
            for ax in axes:
                ax.axhline(yv + 0.5, color=INK2, lw=0.8)
    fig.suptitle("Matriz de experimentos (entrena→evalúa) · IC 95 % por bootstrap a nivel de paciente")
    savefig(fig, "02_matriz_experimentos_ic", cfg)

    # 3) calibration
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    for ax, scen, cols in [(axes[0], "A", ["A_lr", "A_lgbm"]), (axes[1], "B", ["A_lgbm", "B_lr", "B_lgbm", "BT_lgbm"])]:
        d = preds[(scen, "test")]
        for c in cols:
            lab, col, ls = SCORE_STYLE[c]
            rel = reliability(d.label.to_numpy(), d[c].to_numpy())
            from sklearn.metrics import brier_score_loss
            ax.plot(rel.pred, rel.obs, marker="o", ms=4, color=col, ls=ls,
                    label=f"{lab} (Brier {brier_score_loss(d.label, d[c]):.3f})")
        ax.plot([0, 1], [0, 1], color="#cccccc", lw=1)
        ax.set(title=f"Calibración — test escenario {scen}", xlabel="Probabilidad predicha (media del bin)",
               ylabel="Frecuencia observada", xlim=(0, 1), ylim=(0, 1))
        ax.legend(fontsize=7.5, loc="upper left")
    savefig(fig, "03_calibracion", cfg)
