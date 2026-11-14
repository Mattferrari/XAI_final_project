"""Incremental, cached download of VitalDB numeric monitor tracks.

Each case is stored as ``data/raw/case_<id>.parquet`` with one row every 2 s and columns
MAP, SBP, DBP, HR, SPO2. Cases that do not meet the inclusion criteria (enough invasive MAP)
are recorded in ``data/raw/_rejected.json`` so they are never downloaded twice.

Usage:
    python -m src.download --n 20          # development set
    python -m src.download --n 800         # full set (resumable)
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import vitaldb

from src.config import load_config

log = logging.getLogger(__name__)


def candidate_cases(cfg: dict) -> list[int]:
    """All case ids with the five tracks, in a fixed random order (cached on disk)."""
    cache = cfg["paths"]["raw"] / "_candidates.json"
    if cache.exists():
        return json.loads(cache.read_text())
    tracks = list(cfg["data"]["tracks"].values())
    ids = sorted(int(c) for c in vitaldb.find_cases(tracks))
    rng = np.random.default_rng(cfg["seed"])
    ids = [int(i) for i in rng.permutation(ids)]
    cache.write_text(json.dumps(ids))
    return ids


def case_path(raw_dir: Path, caseid: int) -> Path:
    return raw_dir / f"case_{caseid}.parquet"


def download_case(caseid: int, cfg: dict) -> pd.DataFrame:
    names = list(cfg["data"]["tracks"].keys())
    tracks = list(cfg["data"]["tracks"].values())
    for attempt in range(cfg["data"]["download_retries"]):
        try:
            arr = vitaldb.load_case(caseid, tracks, cfg["data"]["interval_s"])
            return pd.DataFrame(arr, columns=names).astype("float32")
        except Exception as e:  # network errors: retry with backoff
            log.warning("case %s attempt %d failed: %s", caseid, attempt + 1, e)
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"could not download case {caseid}")


def is_eligible(df: pd.DataFrame, cfg: dict) -> bool:
    """Inclusion: at least `min_map_minutes` of valid (in-range) invasive MAP."""
    lo, hi = cfg["cleaning"]["map_range"]
    m = df["MAP"].to_numpy()
    valid = np.isfinite(m) & (m >= lo) & (m <= hi)
    minutes = valid.sum() * cfg["data"]["interval_s"] / 60
    return minutes >= cfg["data"]["min_map_minutes"]


def downloaded_cases(cfg: dict) -> list[int]:
    return sorted(int(p.stem.split("_")[1]) for p in cfg["paths"]["raw"].glob("case_*.parquet"))


def run(n_target: int, cfg: dict) -> list[int]:
    raw = cfg["paths"]["raw"]
    rej_path = raw / "_rejected.json"
    rejected = set(json.loads(rej_path.read_text())) if rej_path.exists() else set()
    candidates = candidate_cases(cfg)
    have = set(downloaded_cases(cfg))
    t0 = time.time()
    n_new = 0
    for cid in candidates:
        if len(have) >= n_target:
            break
        if cid in have or cid in rejected:
            continue
        df = download_case(cid, cfg)
        n_new += 1
        if is_eligible(df, cfg):
            df.to_parquet(case_path(raw, cid), index=False)
            have.add(cid)
        else:
            rejected.add(cid)
            rej_path.write_text(json.dumps(sorted(rejected)))
        elapsed = time.time() - t0
        rate = elapsed / n_new
        remaining = (n_target - len(have)) * rate
        log.info("case %d/%d kept (last=%d, rejected=%d) | %.1fs/case | ETA %.1f min",
                 len(have), n_target, cid, len(rejected), rate, remaining / 60)
    return sorted(have)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(cfg["paths"]["logs"] / "download.log", encoding="utf-8")])
    run(args.n or cfg["data"]["n_cases_dev"], cfg)
