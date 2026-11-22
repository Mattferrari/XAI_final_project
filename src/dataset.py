"""Build the sample tables of scenarios A and B (labels + classical features + TDA for B)."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src import tda
from src.download import candidate_cases, downloaded_cases
from src.features import classical_features
from src.preprocess import clean_case
from src.windows import build_scenarios, label_case, make_splits

log = logging.getLogger(__name__)

# Bump when cleaning or TDA code changes, so stale cached TDA values are never reused.
CACHE_VERSION = "v2"


def load_clean(caseid: int, cfg: dict) -> pd.DataFrame:
    return clean_case(pd.read_parquet(cfg["paths"]["raw"] / f"case_{caseid}.parquet"), cfg)


def _case_samples(caseid: int, cfg: dict) -> pd.DataFrame:
    df = load_clean(caseid, cfg)
    s = label_case(caseid, df, cfg)
    if s.empty:
        return s
    F = classical_features(df, s.t_idx.to_numpy(), cfg)
    assert np.allclose(F.MAP_now.to_numpy(), s.MAP_now.to_numpy(), equal_nan=True)
    return pd.concat([s, F.drop(columns="MAP_now")], axis=1)


def build_samples(cfg: dict, caseids: list[int], n_jobs: int = -2) -> pd.DataFrame:
    parts = Parallel(n_jobs=n_jobs)(delayed(_case_samples)(c, cfg) for c in caseids)
    return pd.concat([p for p in parts if not p.empty], ignore_index=True)


# ---------------------------------------------------------------- TDA
def _tda_dir(cfg: dict, thr: float):
    d = cfg["paths"]["processed"] / f"tda_{CACHE_VERSION}_thr{thr:.4f}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def tda_threshold(B: pd.DataFrame, cfg: dict, n: int = 1000) -> float:
    """75th percentile of H1 lifetimes over a random sample of TRAINING windows (MAP and HR)."""
    t = cfg["tda"]
    tr = B[B.split == "train"].sample(min(n, (B.split == "train").sum()), random_state=cfg["seed"])
    W = int(cfg["windows"]["obs_window_min"] * 60 // cfg["data"]["interval_s"])
    lifes = []
    for caseid, g in tr.groupby("caseid"):
        df = load_clean(caseid, cfg)
        for sig in t["signals"]:
            x = df[sig].to_numpy()
            for ti in g.t_idx:
                d = tda.diagrams(x[ti - W:ti], t["embedding_dim"], t["delay"], t["max_points"], t["maxdim"], cfg["seed"])
                if d is not None:
                    lifes.append(tda.h1_lifetimes(d))
    return float(np.quantile(np.concatenate(lifes), t["long_bar_quantile"]))


def _tda_case(caseid: int, t_idx: np.ndarray, cfg: dict, thr: float) -> pd.DataFrame:
    path = _tda_dir(cfg, thr) / f"case_{caseid}.parquet"
    cached = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=["t_idx"])
    todo = np.setdiff1d(t_idx, cached.t_idx.to_numpy())
    if len(todo):
        t = cfg["tda"]
        W = int(cfg["windows"]["obs_window_min"] * 60 // cfg["data"]["interval_s"])
        df = load_clean(caseid, cfg)
        rows = {"t_idx": todo}
        for sig in t["signals"]:
            x = df[sig].to_numpy()
            vals = [tda.summarize(tda.diagrams(x[ti - W:ti], t["embedding_dim"], t["delay"], t["max_points"],
                                               t["maxdim"], cfg["seed"]), thr) for ti in todo]
            vals = np.array(vals)
            for j, nm in enumerate(tda.TDA_NAMES):
                rows[f"TDA_{sig}_{nm}"] = vals[:, j]
        new = pd.DataFrame(rows)
        cached = pd.concat([cached, new], ignore_index=True) if len(cached) else new
        cached.to_parquet(path, index=False)
    return cached[cached.t_idx.isin(t_idx)].assign(caseid=caseid)


def add_tda(B: pd.DataFrame, cfg: dict, n_jobs: int = -2) -> pd.DataFrame:
    thr_path = cfg["paths"]["processed"] / f"tda_threshold_{CACHE_VERSION}.json"
    key = ",".join(map(str, sorted(B.caseid.unique())))
    if thr_path.exists() and json.loads(thr_path.read_text()).get("cases") == key:
        thr = json.loads(thr_path.read_text())["threshold"]
    else:
        thr = tda_threshold(B, cfg)
        thr_path.write_text(json.dumps({"threshold": thr, "cases": key}))
    log.info("TDA long-bar threshold = %.4f", thr)
    groups = list(B.groupby("caseid").t_idx)
    t0 = time.time()
    parts = Parallel(n_jobs=n_jobs, verbose=5)(delayed(_tda_case)(c, g.to_numpy(), cfg, thr) for c, g in groups)
    log.info("TDA for %d windows in %.1f min", len(B), (time.time() - t0) / 60)
    T = pd.concat(parts, ignore_index=True)
    return B.merge(T, on=["caseid", "t_idx"], how="left", validate="one_to_one")


def build_natural(cfg: dict, n_jobs: int = -2) -> dict:
    """Scenario N (extension): all non-excluded samples at natural prevalence, same patient split.

    Rebuilds the candidate samples, checks that scenarios A and B rebuilt from them are identical to
    the saved tables (so the extension cannot silently change the main results), and saves
    ``samples_N.parquet``. No TDA (the TDA ablation only concerns scenario B).
    """
    from src.windows import build_scenarios as _bs
    proc = cfg["paths"]["processed"]
    splits = json.loads(Path(cfg["paths"]["splits"]).read_text())
    caseids = sorted(c for ids in splits.values() for c in ids)
    t0 = time.time()
    samples = build_samples(cfg, caseids, n_jobs)
    log.info("N candidate samples: %d (%.1fs)", len(samples), time.time() - t0)
    split_of = {c: s for s, ids in splits.items() for c in ids}
    A2, B2, _ = _bs(samples, splits, cfg)
    for name, new in [("A", A2), ("B", B2)]:
        old = pd.read_parquet(proc / f"samples_{name}.parquet")
        cols = [c for c in new.columns]
        pd.testing.assert_frame_equal(old[cols].reset_index(drop=True), new[cols].reset_index(drop=True))
        log.info("scenario %s reproduced identically (%d rows)", name, len(new))
    N = samples.assign(split=samples.caseid.map(split_of), scenario="N",
                       in_A=samples.in_A, in_B=samples.in_B).drop(columns=["in_N"])
    N.to_parquet(proc / "samples_N.parquet", index=False)
    stats = {}
    for split in ["train", "val", "test"]:
        s = N[N.split == split]
        stats[f"N_{split}"] = {"n": int(len(s)), "n_pos": int(s.label.sum()), "prevalence": float(s.label.mean()),
                               "n_cases": int(s.caseid.nunique()),
                               "n_gray": int(((s.MAP_now >= 65) & (s.MAP_now <= 75)).sum())}
    out = cfg["paths"]["metrics"] / "ext"
    out.mkdir(exist_ok=True)
    (out / "dataset_stats_N.json").write_text(json.dumps(stats, indent=1))
    return stats


def build_all(cfg: dict, n_jobs: int = -2, max_cases: int | None = None) -> dict:
    have = set(downloaded_cases(cfg))
    caseids = [c for c in candidate_cases(cfg) if c in have]  # download order
    if max_cases:
        caseids = caseids[:max_cases]
    caseids = sorted(caseids)
    t0 = time.time()
    samples = build_samples(cfg, caseids, n_jobs)
    log.info("samples: %d from %d cases (%.1fs)", len(samples), samples.caseid.nunique(), time.time() - t0)
    splits = make_splits(caseids, cfg)
    A, B, stats = build_scenarios(samples, splits, cfg)
    B = add_tda(B, cfg, n_jobs)
    stats["n_cases"] = len(caseids)
    # monitored hours (valid MAP) per split: denominator for false alarms per hour
    hours = {c: float(load_clean(c, cfg).MAP.notna().sum() * cfg["data"]["interval_s"] / 3600) for c in caseids}
    for split, ids in splits.items():
        stats[f"hours_{split}"] = sum(hours[c] for c in ids)
    stats["n_events_samples_all"] = int(samples.label.sum())
    proc = cfg["paths"]["processed"]
    A.to_parquet(proc / "samples_A.parquet", index=False)
    B.to_parquet(proc / "samples_B.parquet", index=False)
    (cfg["paths"]["metrics"] / "dataset_stats.json").write_text(json.dumps(stats, indent=1))
    return stats
