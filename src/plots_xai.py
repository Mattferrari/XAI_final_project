"""XAI figures (SHAP, ALE, permutation, local cases, sanity checks). Text in Spanish."""
from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.plots import AQUA, BLUE, GRAY, INK, INK2, ORANGE, RED, VIOLET, YELLOW, plt, savefig

CMAP = matplotlib.colors.LinearSegmentedColormap.from_list("bgr_", [BLUE, "#d9d8d3", RED])


def _beeswarm(ax, sv, X, feats, pretty, n=12, title=""):
    """Own beeswarm (so several models fit side by side): rows = features by mean |SHAP|, dots
    coloured by the feature value's within-feature percentile (blue = low, red = high)."""
    order = np.argsort(-np.abs(sv).mean(0))[:n]
    rng = np.random.default_rng(0)
    for r, j in enumerate(order[::-1]):
        v = sv[:, j]
        x = X.iloc[:, j].to_numpy(dtype=float)
        q = pd.Series(x).rank(pct=True).to_numpy()
        hist, edges = np.histogram(v, bins=60)
        dens = hist[np.clip(np.searchsorted(edges, v) - 1, 0, len(hist) - 1)] / max(hist.max(), 1)
        jit = (rng.random(len(v)) - 0.5) * 0.8 * dens
        ax.scatter(v, r + jit, c=np.nan_to_num(q, nan=0.5), cmap=CMAP, vmin=0, vmax=1, s=4, alpha=0.6,
                   linewidths=0, rasterized=True)
    ax.set_yticks(range(len(order)), [pretty(feats[j]) for j in order[::-1]], fontsize=8)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlabel("Valor SHAP (log-odds de hipotensión)")
    ax.set_title(title, fontsize=10)
    ax.grid(axis="y", visible=False)


def shap_beeswarm_pair(cfg, res, pretty):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    _beeswarm(axes[0], res["A"]["sv"], res["A"]["X"], res["A"]["feats"], pretty,
              title="Modelo A (negativos fáciles) · test A")
    _beeswarm(axes[1], res["B"]["sv"], res["B"]["X"], res["B"]["feats"], pretty,
              title="Modelo B (zona gris emparejada) · test B")
    _beeswarm(axes[2], res["BT"]["sv"], res["BT"]["X"], res["BT"]["feats"], pretty,
              title="Modelo B + TDA · test B")
    sm = matplotlib.cm.ScalarMappable(cmap=CMAP)
    cb = fig.colorbar(sm, ax=axes, shrink=0.6, pad=0.01)
    cb.set_label("Valor de la feature (percentil)")
    cb.set_ticks([0, 1], labels=["bajo", "alto"])
    savefig(fig, "10_shap_beeswarm_A_B_BT", cfg)


def shap_ranking_A_vs_B(cfg, res, pretty, n=12):
    """Central figure: share of total mean |SHAP| per feature, model A vs model B (and A applied to B)."""
    def share(key):
        s = pd.Series(np.abs(res[key]["sv"]).mean(0), index=res[key]["feats"])
        return s / s.sum()
    sA, sB, sAB = share("A"), share("B"), share("A_on_B")
    feats = list(dict.fromkeys(list(sA.nlargest(8).index) + list(sB.nlargest(8).index)))[:n]
    feats = sorted(feats, key=lambda f: sB.get(f, 0))
    y = np.arange(len(feats))
    fig, ax = plt.subplots(figsize=(9.5, 0.45 * len(feats) + 1.8))
    h = 0.27
    ax.barh(y + h, [sA[f] for f in feats], h, color=BLUE, label="Modelo A en test A")
    ax.barh(y, [sAB[f] for f in feats], h, color="#9fc3ee", label="Modelo A aplicado a test B")
    ax.barh(y - h, [sB[f] for f in feats], h, color=ORANGE, label="Modelo B en test B")
    ax.set_yticks(y, [pretty(f) for f in feats])
    ax.set_xlabel("Proporción del |SHAP| medio total")
    ax.set_title("¿Qué mira el modelo? Importancia SHAP relativa:\nentrenado con negativos fáciles (A) "
                 "frente a zona gris emparejada (B)", fontsize=10.5)
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    savefig(fig, "11_shap_ranking_A_vs_B", cfg)


def shap_dependence(cfg, res, feats, tda_feat, pretty):
    cols = feats + [tda_feat]
    fig, axes = plt.subplots(2, len(cols), figsize=(3.3 * len(cols), 6.4), squeeze=False)
    for r, key in enumerate(["A", "BT"]):
        R = res[key]
        for c, f in enumerate(cols):
            ax = axes[r, c]
            if f not in R["feats"]:
                ax.axis("off")
                ax.text(0.5, 0.5, "feature no disponible\nen este modelo", ha="center", va="center", color=INK2)
                continue
            j = R["feats"].index(f)
            x = R["X"][f].to_numpy(dtype=float)
            lo, hi = np.nanpercentile(x, [1, 99])
            m = (x >= lo) & (x <= hi)
            ax.scatter(x[m], R["sv"][m, j], s=4, alpha=0.35, color=BLUE if key == "A" else ORANGE, linewidths=0,
                       rasterized=True)
            ax.axhline(0, color=INK2, lw=0.8)
            ax.set_xlabel(pretty(f), fontsize=8.5)
            if c == 0:
                ax.set_ylabel("SHAP · " + ("modelo A (test A)" if key == "A" else "modelo B+TDA (test B)"))
    fig.suptitle("Gráficos de dependencia SHAP")
    savefig(fig, "12_shap_dependence", cfg)


def ale_figure(cfg, curves, feats, pretty):
    ncol = 4
    nrow = int(np.ceil(len(feats) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.8 * ncol, 3.6 * nrow), squeeze=False)
    axes = axes.ravel()
    for ax in axes[len(feats):]:
        ax.axis("off")
    style = {"A": (BLUE, "Modelo A"), "B": (AQUA, "Modelo B"), "BT": (ORANGE, "Modelo B+TDA")}
    for ax, f in zip(axes, feats):
        keys = [k for k in curves if k[1] == f]
        for name, (col, lab) in style.items():
            if (name, f) not in curves:
                continue
            edges, ale, pdp, xs = curves[(name, f)]
            ax.plot(edges, ale, color=col, label=f"ALE · {lab}")
            ax.plot(edges, pdp, color=col, ls=":", lw=1.3, label=f"PDP · {lab}")
        ax.set_xlim(min(curves[k][0][0] for k in keys), max(curves[k][0][-1] for k in keys))
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xlabel(pretty(f), fontsize=9)
        ax.set_title(pretty(f), fontsize=9.5)
    for r in range(nrow):
        axes[r * ncol].set_ylabel("Efecto en P(hipotensión), centrado")
    axes[0].legend(fontsize=7)
    fig.suptitle("ALE propio (continua) frente a PDP (punteada), sobre validación. Fila 1: features fijadas a priori; "
                 "fila 2: las 3 más importantes del modelo B según SHAP")
    savefig(fig, "13_ale_vs_pdp", cfg)


def permutation_figure(cfg, perm, pretty, n=12):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax, (name, ttl, col) in zip(axes, [("A", "Modelo A · val A", BLUE), ("B", "Modelo B · val B", AQUA),
                                           ("BT", "Modelo B+TDA · val B", ORANGE)]):
        pi = perm[name].head(n)[::-1]
        ax.barh(range(len(pi)), pi.importance, xerr=pi.sd, color=col, error_kw={"ecolor": INK2, "lw": 1})
        ax.set_yticks(range(len(pi)), [pretty(f) for f in pi.feature], fontsize=8)
        ax.set_xlabel("Caída de AUROC al permutar")
        ax.set_title(ttl)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.grid(axis="y", visible=False)
    fig.suptitle("Permutation importance (5 repeticiones, validación)")
    savefig(fig, "14_permutation_importance", cfg)


def local_figure(cfg, picks, base, thr, pretty, n_feats=8):
    dt = cfg["data"]["interval_s"]
    fig = plt.figure(figsize=(15, 3.9 * len(picks)))
    gs = fig.add_gridspec(len(picks) * 2, 2, width_ratios=[1.5, 1], height_ratios=[3, 1.2] * len(picks))
    for k, c in enumerate(picks):
        t = int(c["row"].t_idx)
        df = c["series"]
        sl = slice(t - 300, min(t + 150, len(df)))
        tt = (np.arange(sl.start, sl.stop) - t) * dt / 60
        ax = fig.add_subplot(gs[2 * k, 0])
        ax.plot(tt, df.MAP.to_numpy()[sl], color=INK, lw=1.2, label="MAP")
        ax.plot(tt, df.SBP.to_numpy()[sl], color=INK2, lw=0.7, alpha=0.6, label="PAS / PAD")
        ax.plot(tt, df.DBP.to_numpy()[sl], color=INK2, lw=0.7, alpha=0.6)
        ax.axvspan(0, 5, color=YELLOW, alpha=0.12, lw=0)
        ax.axvline(0, color=INK2, lw=1)
        ax.axhline(65, color=RED, ls="--", lw=1)
        ax.set_ylabel("mmHg")
        ax.set_title(f"{c['title']} · caso {int(c['row'].caseid)} · P(hipotensión) = {c['p']:.2f} "
                     f"(umbral {thr:.2f}) · etiqueta real = {int(c['row'].label)}", fontsize=9.5)
        ax.legend(fontsize=7, loc="upper left")
        ax.set_xlim(-10, 5)
        ax.text(2.5, 0.97, "horizonte 5 min\n(no visto por el modelo)", ha="center", va="top", fontsize=7.5,
                color=INK2, transform=ax.get_xaxis_transform())
        ax2 = fig.add_subplot(gs[2 * k + 1, 0], sharex=ax)
        ax2.plot(tt, df.HR.to_numpy()[sl], color=VIOLET, lw=1)
        ax2.axvline(0, color=INK2, lw=1)
        ax2.axvspan(0, 5, color=YELLOW, alpha=0.12, lw=0)
        ax2.set_ylabel("FC (lpm)")
        ax2.set_xlabel("Minutos respecto al instante de predicción t")
        axw = fig.add_subplot(gs[2 * k:2 * k + 2, 1])
        sv = pd.Series(c["sv"], index=c["x"].index)
        top = sv.abs().nlargest(n_feats).index
        rest = sv.drop(top).sum()
        items = [(f"{pretty(f)} = {c['x'][f]:.2f}", sv[f]) for f in top] + [("resto de features", rest)]
        items = items[::-1]
        cum = base
        for i, (lab, v) in enumerate(items):
            axw.barh(i, v, left=cum, color=RED if v > 0 else BLUE, height=0.7)
            axw.text(cum + v, i, f" {v:+.2f} " , va="center", ha="left" if v > 0 else "right", fontsize=7,
                     color=INK2)
            cum += v
        lefts = np.cumsum([base] + [v for _, v in items])
        span = lefts.max() - lefts.min()
        axw.set_xlim(lefts.min() - 0.18 * span, lefts.max() + 0.18 * span)
        axw.axvline(base, color=INK2, lw=0.8, ls=":")
        axw.axvline(cum, color=INK, lw=1)
        axw.set_yticks(range(len(items)), [lab for lab, _ in items], fontsize=7.5)
        axw.set_xlabel(f"log-odds (base E[f(x)] = {base:.2f} → f(x) = {cum:.2f})")
        axw.set_title("Contribuciones SHAP (rojo = empuja hacia la alarma)", fontsize=9)
        axw.grid(axis="y", visible=False)
    savefig(fig, "15_casos_locales_B", cfg)


def randomization_figure(cfg, xdir, pretty, n=12):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    for ax, name in zip(axes, ["A", "B"]):
        real = pd.read_csv(xdir / f"shap_importance_{name}.csv").set_index("feature").mean_abs_shap
        rnd = pd.read_csv(xdir / f"shap_importance_{name}_randomized.csv").set_index("feature").mean_abs_shap
        feats = real.nlargest(n).index[::-1]
        y = np.arange(len(feats))
        ax.barh(y + 0.2, real[feats], 0.4, color=BLUE if name == "A" else AQUA, label="Modelo real")
        ax.barh(y - 0.2, rnd[feats], 0.4, color=GRAY, label="Etiquetas permutadas")
        ax.set_yticks(y, [pretty(f) for f in feats], fontsize=8)
        ax.set_xlabel("|SHAP| medio (log-odds)")
        ax.set_title(f"Modelo {name}: explicación real frente a modelo con etiquetas permutadas", fontsize=10)
        ax.legend(loc="lower right")
        ax.grid(axis="y", visible=False)
    savefig(fig, "20_sanity_aleatorizacion", cfg)


def roar_figure(cfg, roar):
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9))
    for ax, (name, col) in zip(axes, [("A", BLUE), ("B", AQUA), ("BT", ORANGE)]):
        d = roar[roar.modelo == name]
        top = d[d.tipo == "top-SHAP"].groupby("k").auroc.mean()
        rnd = d[d.tipo == "aleatorio"].groupby("k").auroc
        ax.plot(top.index, top.values, marker="o", color=col, label="quitar top-k según SHAP")
        m, s = rnd.mean(), rnd.std().fillna(0)
        ax.plot(m.index, m.values, marker="s", color=GRAY, label="quitar k al azar (media ± DE)")
        ax.fill_between(m.index, m - s, m + s, color=GRAY, alpha=0.2, lw=0)
        ax.set(title={"A": "Modelo A · test A", "B": "Modelo B · test B", "BT": "Modelo B+TDA · test B"}[name],
               xlabel="k features eliminadas (con reentrenamiento)", ylabel="AUROC test")
        ax.set_xticks([0, 1, 3, 5, 10])
    axes[0].legend(fontsize=8)
    fig.suptitle("Eliminación con reentrenamiento (estilo ROAR)")
    savefig(fig, "21_roar", cfg)


def stability_agreement_figure(cfg, stab, xdir, pretty):
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.4))
    names, cols = ["A", "B", "BT"], [BLUE, AQUA, ORANGE]
    for i, (n, c) in enumerate(zip(names, cols)):
        dv = stab[stab.modelo == n].spearman.to_numpy()
        axes[0].scatter(np.full(len(dv), i) + np.random.default_rng(i).uniform(-0.1, 0.1, len(dv)), dv, color=c, s=25)
        axes[0].plot([i - 0.25, i + 0.25], [np.mean(dv)] * 2, color=INK, lw=2)
    axes[0].set_xticks(range(3), ["A", "B", "B+TDA"])
    axes[0].set(title="Estabilidad entre semillas\n(Spearman del ranking |SHAP|, 10 pares)", ylabel="ρ de Spearman")
    for ax, name, c in zip(axes[1:], names, cols):
        d = pd.read_csv(xdir / f"agreement_{name}.csv")
        rs, rp = d.shap_val.rank(ascending=False), d.perm_val.rank(ascending=False)
        ax.scatter(rs, rp, color=c, s=18)
        mx = len(d) + 1
        ax.plot([1, mx], [1, mx], color="#cccccc", lw=1)
        for _, r in d.assign(rs=rs, rp=rp).nsmallest(5, "rs").iterrows():
            ax.annotate(pretty(r.feature), (r.rs, r.rp), fontsize=6.5, color=INK2, xytext=(4, 2),
                        textcoords="offset points")
        rho = spearmanr(d.shap_val, d.perm_val).statistic
        ax.set(title=f"{'B+TDA' if name == 'BT' else name}: SHAP frente a permutación (ρ = {rho:.2f})",
               xlabel="Rango SHAP (1 = más importante)", ylabel="Rango permutación")
        ax.invert_xaxis()
        ax.invert_yaxis()
    savefig(fig, "22_estabilidad_y_acuerdo", cfg)
