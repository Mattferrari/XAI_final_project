"""Artifact cleaning of the 2-s numeric monitor tracks.

Rules (CLAUDE.md section 3), applied in this order:
1. Out of physiological range -> NaN:
   MAP < 20 or > 200; HR < 20 or > 250; SpO2 < 50 (or > 100).
   SBP / DBP use the same plausibility idea (SBP outside [20, 300], DBP outside [5, 200]) - an
   addition of ours, needed because SBP/DBP feed pulse pressure and shock index.
2. Pulse pressure (SBP - DBP) < 5 mmHg -> arterial line flush or over-damping -> MAP, SBP, DBP = NaN.
3. Spike rule (our addition, after inspecting the labeling-check figure): a sample of MAP/SBP/DBP
   that deviates more than 30 mmHg from the median of the previous 60 s (causal, trailing window,
   so no future information is used) -> NaN. Catches arterial-line flushes and blood sampling
   that rule 2 misses.
4. Linear interpolation of gaps of at most 10 s (5 samples) that are bounded by valid values.
   Longer gaps stay NaN.
(Rule 5, dropping windows with > 20 % missing values, is applied in ``windows.py``.)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SIGNALS = ["MAP", "SBP", "DBP", "HR", "SPO2"]


def fill_short_gaps(x: np.ndarray, max_gap: int) -> np.ndarray:
    """Linearly interpolate interior NaN runs of length <= max_gap; leave longer runs as NaN."""
    x = x.astype("float64").copy()
    isnan = np.isnan(x)
    if not isnan.any() or isnan.all():
        return x
    # boundaries of NaN runs
    d = np.diff(np.concatenate([[0], isnan.astype(np.int8), [0]]))
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]  # run = [start, end)
    idx = np.arange(len(x))
    for s, e in zip(starts, ends):
        if s == 0 or e == len(x) or (e - s) > max_gap:
            continue  # edge run or long gap: keep NaN
        x[s:e] = np.interp(idx[s:e], [s - 1, e], [x[s - 1], x[e]])
    return x


def clean_case(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    c = cfg["cleaning"]
    out = df[SIGNALS].astype("float64").copy()

    def mask_range(col, lo, hi):
        v = out[col]
        out.loc[(v < lo) | (v > hi), col] = np.nan

    mask_range("MAP", *c["map_range"])
    mask_range("HR", *c["hr_range"])
    mask_range("SPO2", c["spo2_min"], 100)
    mask_range("SBP", 20, 300)
    mask_range("DBP", 5, 200)

    pp = out["SBP"] - out["DBP"]
    bad_pp = pp < c["min_pulse_pressure"]
    out.loc[bad_pp, ["MAP", "SBP", "DBP"]] = np.nan

    for col in ["MAP", "SBP", "DBP"]:
        v = out[col]
        med = v.rolling(30, min_periods=5).median().shift(1)  # strictly past 60 s
        out.loc[(v - med).abs() > 30, col] = np.nan
    out.loc[out["MAP"].isna(), ["SBP", "DBP"]] = np.nan

    max_gap = int(c["max_interp_gap_s"] // cfg["data"]["interval_s"])
    for col in SIGNALS:
        out[col] = fill_short_gaps(out[col].to_numpy(), max_gap)
    return out
