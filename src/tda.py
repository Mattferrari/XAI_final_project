"""Topological features: z-score -> Takens embedding -> Vietoris-Rips persistent homology (ripser).

For each 10-min window and each signal (MAP, HR):
1. Remaining NaNs inside the window are linearly interpolated (window data only, no leakage) and
   the series is z-scored, so TDA describes the *shape* of the oscillation and not its level.
2. Takens embedding with d = 3 and tau = 5 samples (10 s) -> 300 - 2*5 = 290 points in R^3.
   If there were more than 300 points they would be subsampled to 300 with a fixed seed.
3. ripser, maxdim = 1.
4. Summaries: longest H1 lifetime, total H1 persistence, number of H1 bars with lifetime above a
   global threshold (75th percentile of H1 lifetimes over a sample of TRAINING windows), and the
   persistence entropy of H0 (finite bars) and H1.
"""
from __future__ import annotations

import numpy as np
from ripser import ripser

TDA_NAMES = ["h1_max", "h1_total", "h1_nlong", "h0_entropy", "h1_entropy"]


def prepare(x: np.ndarray) -> np.ndarray | None:
    x = np.asarray(x, dtype=float)
    ok = ~np.isnan(x)
    if ok.sum() < 0.8 * len(x):
        return None
    if not ok.all():
        idx = np.arange(len(x))
        x = np.interp(idx, idx[ok], x[ok])
    sd = x.std()
    if sd < 1e-6:
        return None
    return (x - x.mean()) / sd


def takens(x: np.ndarray, d: int, tau: int) -> np.ndarray:
    n = len(x) - (d - 1) * tau
    return np.stack([x[i * tau: i * tau + n] for i in range(d)], axis=1)


def diagrams(x: np.ndarray, d: int, tau: int, max_points: int, maxdim: int, seed: int = 0):
    z = prepare(x)
    if z is None:
        return None
    P = takens(z, d, tau)
    if len(P) > max_points:
        P = P[np.sort(np.random.default_rng(seed).choice(len(P), max_points, replace=False))]
    return ripser(P, maxdim=maxdim)["dgms"]


def _entropy(life: np.ndarray) -> float:
    life = life[life > 0]
    if len(life) == 0:
        return 0.0
    p = life / life.sum()
    return float(-(p * np.log(p)).sum())


def h1_lifetimes(dgms) -> np.ndarray:
    h1 = dgms[1]
    return (h1[:, 1] - h1[:, 0]) if len(h1) else np.zeros(0)


def summarize(dgms, long_thr: float) -> list[float]:
    if dgms is None:
        return [np.nan] * len(TDA_NAMES)
    h0 = dgms[0]
    l0 = (h0[:, 1] - h0[:, 0])
    l0 = l0[np.isfinite(l0)]
    l1 = h1_lifetimes(dgms)
    return [float(l1.max()) if len(l1) else 0.0, float(l1.sum()), float((l1 > long_thr).sum()),
            _entropy(l0), _entropy(l1)]
