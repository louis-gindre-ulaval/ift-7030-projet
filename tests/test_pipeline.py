import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.interpolate import CubicSpline, PchipInterpolator

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lactate_tl.data import goldencheetah as gc  # noqa: E402
from lactate_tl.data import kaggle_lactate as kl  # noqa: E402
from lactate_tl.features import window_features  # noqa: E402
from lactate_tl.metrics import regression_metrics  # noqa: E402
from lactate_tl.splits import Fold, check_no_leakage, gc_athlete_folds, kaggle_session_folds  # noqa: E402


# ----------------------------- Kaggle -----------------------------
@pytest.mark.parametrize("kind", ["cubic", "pchip", "linear"])
@pytest.mark.parametrize("decimals", [3, 5])
@pytest.mark.parametrize("phase", [0, 17, 42])
def test_detect_sample_phase(kind, decimals, phase):
    rng = np.random.default_rng(phase)
    t = np.arange(phase, 3000, 60)
    y = 1 + np.abs(np.cumsum(rng.normal(0, 0.4, t.size)))
    g = np.arange(3000)
    la = {"cubic": CubicSpline(t, y)(g), "pchip": PchipInterpolator(t, y)(g), "linear": np.interp(g, t, y)}[kind]
    det = kl.detect_sample_times(np.round(la, decimals))
    assert det.reliable
    assert min(abs(det.phase - phase), 60 - abs(det.phase - phase)) <= 1


def test_detection_flags_unreliable_on_noise():
    det = kl.detect_sample_times(np.random.default_rng(0).normal(size=3000))
    assert not det.reliable and det.phase == 0


@pytest.mark.parametrize("cols", [
    ["time", "power", "VO2", "cadence", "lactate", "rf", "heart_rate", "saturation"],
    ["Time (s)", "Power (W)", "VO2 (mlO2/min)", "Cadence (rpm)", "[Lactate] (mM)",
     "Breathing Frequency (bpm)", "Heart Rate (bpm)", "Saturation (%)"],
    ["time (s)", "Power (W)", "VO2 (ml/O2/min)", "Cadence (rpm)", "[Lactate] mM",
     "Breathing frequency (bpm)", "Heart Rate (bpm)", "Saturation (%)"],
])
def test_canonical_columns(cols):
    m = kl.canonical_columns(cols)
    assert set(m.values()) == {"time", "power", "vo2", "cadence", "lactate", "rf", "hr", "sat"}


def test_lactate_windows_true_samples_only():
    n = 1000
    t = np.arange(10, n, 60)
    vals = 1 + np.abs(np.cumsum(np.random.default_rng(1).normal(0, 0.5, t.size)))
    la = CubicSpline(t, vals)(np.arange(n))
    df = pd.DataFrame({"time": np.arange(1, n + 1), "power": np.arange(n, dtype=float), "lactate": la,
                       "hr": 100.0, "session": "dayX"})
    ws, det = kl.build_lactate_windows({"dayX": df}, length=300, period=60)
    assert det["dayX"].phase == 10
    assert np.all(ws.t_end >= 299) and np.all((ws.t_end - 10) % 60 == 0)
    np.testing.assert_allclose(ws.X[:, -1], ws.t_end)          # la fenêtre finit bien à l'instant du prélèvement
    np.testing.assert_allclose(ws.y, la[ws.t_end])


# ----------------------------- Golden Cheetah -----------------------------
def test_fill_short_gaps_only():
    x = np.array([1, np.nan, 3, np.nan, np.nan, np.nan, 7, 8], float)
    out = gc._fill_short_gaps(x, max_gap=2)
    assert out[1] == 2 and np.isnan(out[3:6]).all()


def test_window_ends_valid_and_strided():
    valid = np.ones(1000, bool); valid[400] = False
    power = np.full(1000, 150.0)
    ends = gc.window_ends(valid, power, length=300, stride=60, max_zero_frac=0.5)
    for e in ends:
        assert valid[e - 299:e + 1].all()
    seg1 = ends[ends < 400]
    assert np.all(np.diff(seg1) == 60) and seg1[0] == 299


def test_window_ends_rejects_mostly_zero():
    power = np.zeros(600); power[-50:] = 200
    assert gc.window_ends(np.ones(600, bool), power, 300, 1, 0.5).size == 0


def test_clean_ride_regrids_and_flags():
    ride = pd.DataFrame({"secs": [0, 1, 2, 5, 6], "power": [100, 110, -5, 120, 130], "hr": [100, 101, 102, 30, 104]})
    c = gc.clean_ride(ride, max_gap_fill_s=1)
    assert list(c["sec"]) == list(range(7))
    assert not c["valid"].iloc[3:6].any()   # trou de 2 s (3,4) non comblé + FC 30 invalide en 5


def test_hr_normalizer_roundtrip():
    y = np.r_[np.linspace(60, 180, 50), np.linspace(70, 200, 50)]
    g = np.r_[np.full(50, "a"), np.full(50, "b")]
    for mode in ("none", "zscore", "hrmax"):
        n = gc.HRNormalizer(mode).fit(y, g)
        np.testing.assert_allclose(n.inverse(n.transform(y, g), g), y)


# ----------------------------- Découpages / métriques -----------------------------
def test_folds_have_no_group_overlap():
    groups = np.repeat(np.array(["a", "b", "c", "d"]), [500, 300, 50, 200])
    folds = gc_athlete_folds(groups, min_test_windows=100)
    assert {f.name for f in folds} == {"a", "b", "d"}            # "c" trop petit : toujours en train
    for f in folds:
        assert not set(groups[f.train_idx]) & set(groups[f.test_idx])
    assert len(kaggle_session_folds(np.array(["day1", "day2", "day3"] * 10))) == 3


def test_leakage_detector_fires():
    groups = np.array(["a", "a", "b", "b"])
    with pytest.raises(AssertionError):
        check_no_leakage([Fold("x", np.array([0, 2]), np.array([1, 3]))], groups)


def test_features_shape_and_ewma():
    X = np.tile(np.r_[np.zeros(150), np.full(150, 200.0)], (3, 1))
    F, names = window_features(X)
    assert F.shape == (3, len(names))
    assert F[0, names.index("p_ewma30")] > F[0, names.index("p_ewma300")]   # constante courte réagit plus vite


def test_metrics_constant_prediction_has_nan_pearson():
    m = regression_metrics([1, 2, 3, 4], [2.5, 2.5, 2.5, 2.5])
    assert np.isnan(m["Pearson_r"]) and m["MAE"] == 1.0
