"""Prediction grid, hypotension events, labels, scenarios A/B and MAP_now matching.

Index conventions (all in samples of 2 s, per case):
- A prediction instant ``t`` is a sample index. The observation window is ``[t - W, t)`` (W = 300
  samples = 10 min) and the horizon is ``[t, t + H)`` (H = 150 samples = 5 min).
  Features are computed ONLY from ``x[t - W : t]``.
- An event is a run of >= 30 consecutive samples with MAP < 65 (NaN breaks a run). Its start is
  the first sample of the run and its end the last one.

Exclusions (all samples): window overlaps an event; t within 15 min after the end of an event;
MAP_now < 65 or undefined; > 20 % missing MAP in the window or in the horizon (the horizon check
is ours: without it we cannot assert that no event happens).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def detect_events(map_: np.ndarray, thr: float, min_len: int) -> np.ndarray:
    """Return an (n_events, 2) int array with [start, end] (inclusive) sample indices."""
    below = np.nan_to_num(map_, nan=np.inf) < thr
    d = np.diff(np.concatenate([[0], below.astype(np.int8), [0]]))
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    keep = (ends - starts) >= min_len
    return np.stack([starts[keep], ends[keep] - 1], axis=1) if keep.any() else np.zeros((0, 2), int)


def label_case(caseid: int, df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """All candidate samples of one case with label and scenario-membership flags."""
    w = cfg["windows"]
    dt = cfg["data"]["interval_s"]
    W = int(w["obs_window_min"] * 60 // dt)
    H = int(w["horizon_min"] * 60 // dt)
    N_now = int(w["map_now_min"] * 60 // dt)
    step = int(w["grid_step_s"] // dt)
    rec = int(w["recovery_exclusion_min"] * 60 // dt)
    thr = w["event_map_threshold"]
    max_miss = cfg["cleaning"]["max_missing_frac"]

    m = df["MAP"].to_numpy()
    n = len(m)
    events = detect_events(m, thr, int(w["event_min_duration_s"] // dt))
    ts = np.arange(W, n - H + 1, step)
    if len(ts) == 0:
        return pd.DataFrame()

    nan = np.isnan(m)
    cnan = np.concatenate([[0], np.cumsum(nan)])
    miss_win = (cnan[ts] - cnan[ts - W]) / W
    miss_hor = (cnan[ts + H] - cnan[ts]) / H

    with np.errstate(all="ignore"):
        csum = np.concatenate([[0], np.cumsum(np.nan_to_num(m))])
        cnt = np.concatenate([[0], np.cumsum(~nan)])
        map_now = (csum[ts] - csum[ts - N_now]) / (cnt[ts] - cnt[ts - N_now])
        hor_min = np.array([np.nanmin(m[t:t + H]) if miss_hor[i] < 1 else np.nan for i, t in enumerate(ts)])

    in_window = np.zeros(len(ts), bool)
    recovering = np.zeros(len(ts), bool)
    positive = np.zeros(len(ts), bool)
    for s, e in events:
        in_window |= (s < ts) & (e >= ts - W)            # event overlaps [t-W, t)
        recovering |= (ts > e) & (ts <= e + rec)          # within 15 min after its end
        positive |= (s >= ts) & (s < ts + H)              # event starts in the horizon

    excluded = (in_window | recovering | ~(map_now >= thr) |
                (miss_win > max_miss) | (miss_hor > max_miss))
    lo, hi = w["gray_zone"]
    gray = (map_now >= lo) & (map_now <= hi)
    in_A = ~excluded & (positive | ((map_now > w["easy_negative_map"]) & (hor_min > w["easy_negative_map"])))
    in_B = ~excluded & gray

    # Scenario N ("natural", extension approved by Matteo on 2026-11-19): every non-excluded sample,
    # no selection of negatives. A and B are subsets of N.
    in_N = ~excluded

    out = pd.DataFrame({
        "caseid": caseid, "t_idx": ts, "t_s": ts * dt, "label": positive.astype(int),
        "MAP_now": map_now, "in_A": in_A, "in_B": in_B, "in_N": in_N,
    })
    return out[out.in_N].reset_index(drop=True)


def make_splits(caseids: list[int], cfg: dict) -> dict:
    """Patient-level 70/15/15 split with a fixed seed, saved to data/splits.json."""
    rng = np.random.default_rng(cfg["seed"])
    ids = np.array(sorted(caseids))
    perm = rng.permutation(ids)
    n = len(ids)
    n_tr = int(round(cfg["split"]["train"] * n))
    n_va = int(round(cfg["split"]["val"] * n))
    splits = {"train": sorted(map(int, perm[:n_tr])), "val": sorted(map(int, perm[n_tr:n_tr + n_va])),
              "test": sorted(map(int, perm[n_tr + n_va:]))}
    Path(cfg["paths"]["splits"]).write_text(json.dumps(splits, indent=1))
    return splits


def match_map_now(df: pd.DataFrame, ratio: float, rng: np.random.Generator) -> pd.DataFrame:
    """Resample so that, in every 1-mmHg MAP_now bin, #neg = ratio * #pos.

    Negatives are subsampled without replacement; if a bin has too few negatives, positives of that
    bin are subsampled instead. The result has identical MAP_now histograms for both classes (up to
    rounding) and prevalence 1 / (1 + ratio).
    """
    df = df.assign(_bin=np.floor(df.MAP_now).astype(int))
    keep = []
    for _, g in df.groupby("_bin"):
        pos, neg = g[g.label == 1], g[g.label == 0]
        if len(pos) == 0 or len(neg) == 0:
            continue
        n_pos = min(len(pos), int(np.floor(len(neg) / ratio)))
        if n_pos == 0:
            continue
        n_neg = int(round(n_pos * ratio))
        keep.append(pos.sample(n_pos, random_state=int(rng.integers(1e9))))
        keep.append(neg.sample(n_neg, random_state=int(rng.integers(1e9))))
    return pd.concat(keep).drop(columns="_bin").sort_values(["caseid", "t_idx"]).reset_index(drop=True)


def subsample_prevalence(df: pd.DataFrame, prevalence: float, rng: np.random.Generator) -> pd.DataFrame:
    """Subsample negatives (or positives if needed) to a fixed prevalence."""
    pos, neg = df[df.label == 1], df[df.label == 0]
    ratio = (1 - prevalence) / prevalence
    n_neg = int(round(len(pos) * ratio))
    if n_neg > len(neg):
        n_pos = int(np.floor(len(neg) / ratio))
        pos = pos.sample(n_pos, random_state=int(rng.integers(1e9)))
        n_neg = int(round(n_pos * ratio))
    neg = neg.sample(n_neg, random_state=int(rng.integers(1e9)))
    return pd.concat([pos, neg]).sort_values(["caseid", "t_idx"]).reset_index(drop=True)


def build_scenarios(samples: pd.DataFrame, splits: dict, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Build scenario A and B sample tables.

    A: train keeps all samples (natural prevalence); val/test are subsampled to 20 % prevalence.
    B: in every split, MAP_now matched between classes with ratio 4:1 (=> 20 % prevalence).
    Returns (A, B, stats) where stats holds natural prevalences before subsampling.
    """
    rng = np.random.default_rng(cfg["seed"])
    prev = cfg["windows"]["test_prevalence"]
    ratio = (1 - prev) / prev
    split_of = {c: s for s, ids in splits.items() for c in ids}
    samples = samples.assign(split=samples.caseid.map(split_of))
    stats = {}
    A_parts, B_parts = [], []
    for split in ["train", "val", "test"]:
        a = samples[(samples.split == split) & samples.in_A]
        b = samples[(samples.split == split) & samples.in_B]
        stats[f"A_{split}_natural"] = {"n": int(len(a)), "prevalence": float(a.label.mean()) if len(a) else None}
        stats[f"B_{split}_natural"] = {"n": int(len(b)), "prevalence": float(b.label.mean()) if len(b) else None}
        A_parts.append(a if split == "train" else subsample_prevalence(a, prev, rng))
        B_parts.append(match_map_now(b, ratio, rng))
    flags = [c for c in ["in_A", "in_B", "in_N"] if c in samples.columns]
    A = pd.concat(A_parts).assign(scenario="A").drop(columns=flags).reset_index(drop=True)
    B = pd.concat(B_parts).assign(scenario="B").drop(columns=flags).reset_index(drop=True)
    for name, d in [("A", A), ("B", B)]:
        for split in ["train", "val", "test"]:
            s = d[d.split == split]
            stats[f"{name}_{split}_final"] = {"n": int(len(s)), "n_pos": int(s.label.sum()),
                                              "prevalence": float(s.label.mean()) if len(s) else None,
                                              "n_cases": int(s.caseid.nunique())}
    return A, B, stats
