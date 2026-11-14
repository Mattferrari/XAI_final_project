"""Classical features computed ONLY from the 10-min observation window x[t-W : t].

All slopes are ordinary least-squares slopes in units per minute, NaN-aware.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

SLOPE_MIN = [2, 5, 10]


def windows_matrix(x: np.ndarray, ts: np.ndarray, W: int) -> np.ndarray:
    """Rows = observation windows x[t-W:t] for each t in ts (a view, no copy)."""
    return sliding_window_view(x, W)[ts - W]


def nan_slope(Y: np.ndarray, dt_min: float) -> np.ndarray:
    """Row-wise OLS slope of Y against time (minutes), ignoring NaNs."""
    n = Y.shape[1]
    tt = np.arange(n, dtype=float) * dt_min
    valid = ~np.isnan(Y)
    T = np.where(valid, tt, np.nan)
    with np.errstate(all="ignore"):
        tm = np.nanmean(T, axis=1, keepdims=True)
        ym = np.nanmean(Y, axis=1, keepdims=True)
        num = np.nansum((T - tm) * (Y - ym), axis=1)
        den = np.nansum((T - tm) ** 2, axis=1)
        s = num / den
    s[valid.sum(1) < 3] = np.nan
    return s


def classical_features(df: pd.DataFrame, ts: np.ndarray, cfg: dict) -> pd.DataFrame:
    dt = cfg["data"]["interval_s"]
    W = int(cfg["windows"]["obs_window_min"] * 60 // dt)
    N_now = int(cfg["windows"]["map_now_min"] * 60 // dt)
    dt_min = dt / 60
    feats = {}
    sig = {c: windows_matrix(df[c].to_numpy(dtype=float), ts, W) for c in ["MAP", "SBP", "DBP", "HR", "SPO2"]}

    with np.errstate(all="ignore"):
        import warnings
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        M = sig["MAP"]
        feats["MAP_now"] = np.nanmean(M[:, -N_now:], axis=1)
        feats["MAP_mean"] = np.nanmean(M, axis=1)
        feats["MAP_min"] = np.nanmin(M, axis=1)
        feats["MAP_max"] = np.nanmax(M, axis=1)
        feats["MAP_std"] = np.nanstd(M, axis=1)
        feats["MAP_range"] = feats["MAP_max"] - feats["MAP_min"]
        feats["MAP_frac_below70"] = np.nansum(M < 70, axis=1) / np.sum(~np.isnan(M), axis=1)
        for name in ["MAP", "SBP", "DBP", "HR", "SPO2"]:
            X = sig[name]
            if name != "MAP":
                feats[f"{name}_mean"] = np.nanmean(X, axis=1)
                feats[f"{name}_std"] = np.nanstd(X, axis=1)
            for k in SLOPE_MIN:
                n = int(k * 60 // dt)
                feats[f"{name}_slope{k}"] = nan_slope(X[:, -n:], dt_min)
        PP = sig["SBP"] - sig["DBP"]
        feats["PP_mean"] = np.nanmean(PP, axis=1)
        feats["PP_slope5"] = nan_slope(PP[:, -int(5 * 60 // dt):], dt_min)
        SI = sig["HR"] / sig["SBP"]
        feats["SI_now"] = np.nanmean(SI[:, -N_now:], axis=1)
        feats["SI_slope5"] = nan_slope(SI[:, -int(5 * 60 // dt):], dt_min)
    return pd.DataFrame(feats)


CLASSICAL = None  # filled lazily by feature_columns()


def feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """(classical, tda) feature column names present in a sample table."""
    tda = [c for c in df.columns if c.startswith("TDA_")]
    meta = {"caseid", "t_idx", "t_s", "label", "scenario", "split"}
    classical = [c for c in df.columns if c not in meta and c not in tda]
    return classical, tda
