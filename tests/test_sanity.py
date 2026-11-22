"""Sanity tests for labeling (CLAUDE.md section 11.3). Run with: python -m pytest tests -q

Synthetic unit tests always run; data-dependent tests are skipped if the sample tables are missing.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import tda  # noqa: E402
from src.config import load_config  # noqa: E402
from src.dataset import load_clean  # noqa: E402
from src.features import classical_features  # noqa: E402
from src.preprocess import fill_short_gaps  # noqa: E402
from src.windows import detect_events, label_case  # noqa: E402

CFG = load_config()
PROC = CFG["paths"]["processed"]
HAS_DATA = (PROC / "samples_B.parquet").exists()
needs_data = pytest.mark.skipif(not HAS_DATA, reason="processed sample tables not built")


# ----------------------------------------------------------------- synthetic
def test_fill_short_gaps():
    x = np.array([1, np.nan, 3, 4, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 10, np.nan])
    y = fill_short_gaps(x, 5)
    assert y[1] == 2
    assert np.isnan(y[4:10]).all()  # gap of 6 > 5 stays NaN
    assert np.isnan(y[-1])           # trailing gap not extrapolated


def test_detect_events():
    m = np.full(200, 80.0)
    m[50:79] = 60   # 29 samples -> not an event
    m[100:130] = 60  # 30 samples -> event
    ev = detect_events(m, 65, 30)
    assert ev.tolist() == [[100, 129]]


def test_label_synthetic():
    """A single event at sample 1000: check positive window, exclusions and recovery."""
    n = 3000
    m = np.full(n, 80.0)
    m[1000:1100] = 55
    df = pd.DataFrame({"MAP": m, "SBP": m + 30, "DBP": m - 15, "HR": 70.0, "SPO2": 99.0})
    s = label_case(1, df, CFG).set_index("t_idx")
    pos = s[s.label == 1].index
    assert len(pos) and pos.min() > 1000 - 150 and pos.max() <= 1000
    # no sample whose window overlaps the event, nor within 15 min (450 samples) after its end
    assert not ((s.index > 1000) & (s.index <= 1099 + 450)).any()


# ----------------------------------------------------------------- real data
@needs_data
def test_no_case_in_two_splits():
    sp = json.loads(Path(CFG["paths"]["splits"]).read_text())
    a, b, c = map(set, (sp["train"], sp["val"], sp["test"]))
    assert not (a & b) and not (a & c) and not (b & c)
    for name in ["A", "B"]:
        d = pd.read_parquet(PROC / f"samples_{name}.parquet")
        assert (d.groupby("caseid").split.nunique() == 1).all()


@needs_data
def test_B_map_now_histograms_match():
    B = pd.read_parquet(PROC / "samples_B.parquet")
    assert B.MAP_now.between(65, 75).all()
    for split, g in B.groupby("split"):
        h = g.assign(bin=np.floor(g.MAP_now)).groupby(["bin", "label"]).size().unstack(fill_value=0)
        assert (h[0] == 4 * h[1]).all(), split


@needs_data
def test_exclusions_and_labels_hold():
    w = CFG["windows"]
    for name in ["A", "B"]:
        d = pd.read_parquet(PROC / f"samples_{name}.parquet")
        assert (d.MAP_now >= 65).all()
        for caseid, g in list(d.groupby("caseid"))[:10]:
            m = load_clean(caseid, CFG).MAP.to_numpy()
            ev = detect_events(m, 65, 30)
            for t, y in zip(g.t_idx, g.label):
                for s, e in ev:
                    assert not (s < t and e >= t - 300), "window contains an event"
                    assert not (t > e and t <= e + 450), "recovery phase"
                started = any(t <= s < t + 150 for s, _ in ev)
                assert started == bool(y)
                if name == "A" and y == 0:
                    assert np.nanmin(m[t:t + 150]) > w["easy_negative_map"]


@needs_data
def test_features_do_not_use_future():
    """Corrupt everything from t onwards: features at t must not change."""
    B = pd.read_parquet(PROC / "samples_B.parquet")
    row = B.iloc[len(B) // 2]
    df = load_clean(int(row.caseid), CFG)
    t = int(row.t_idx)
    ts = np.array([t])
    f1 = classical_features(df, ts, CFG)
    d1 = tda.summarize(tda.diagrams(df.MAP.to_numpy()[t - 300:t], 3, 5, 300, 1), 0.5)
    df2 = df.copy()
    df2.iloc[t:] = np.random.default_rng(0).uniform(30, 150, size=df2.iloc[t:].shape)
    f2 = classical_features(df2, ts, CFG)
    d2 = tda.summarize(tda.diagrams(df2.MAP.to_numpy()[t - 300:t], 3, 5, 300, 1), 0.5)
    pd.testing.assert_frame_equal(f1, f2)
    assert np.allclose(d1, d2, equal_nan=True)


# ----------------------------------------------------------------- extension: scenario N
HAS_N = (PROC / "samples_N.parquet").exists()


@pytest.mark.skipif(not HAS_N, reason="scenario N not built")
def test_N_contains_A_and_B_with_same_split():
    """A and B are subsets of N (same rows, same label, same split): N only adds the negatives that
    A and B leave out, it never relabels a sample or moves a patient."""
    N = pd.read_parquet(PROC / "samples_N.parquet")
    for name in ["A", "B"]:
        T = pd.read_parquet(PROC / f"samples_{name}.parquet")
        m = T.merge(N, on=["caseid", "t_idx"], how="left", suffixes=("", "_N"), validate="one_to_one")
        assert m.label_N.notna().all()
        assert (m.label == m.label_N).all()
        assert (m.split == m.split_N).all()
        assert np.allclose(m.MAP_now, m.MAP_now_N)
    assert N.MAP_now.min() >= 65
    assert N.groupby("caseid").split.nunique().max() == 1
