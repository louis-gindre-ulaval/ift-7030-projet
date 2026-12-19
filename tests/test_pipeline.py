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
from lactate_tl.compat import nn_cosine  # noqa: E402
from lactate_tl.normalization import HRNormalizer, PowerNormalizer, calibration_mask  # noqa: E402
from lactate_tl.splits import (Fold, check_no_leakage, count_disjoint_windows, gc_athlete_folds,  # noqa: E402
                               kaggle_session_folds)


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
        n = HRNormalizer(mode).fit(y, g)
        np.testing.assert_allclose(n.inverse(n.transform(y, g), g), y)


# ----------------------------- Découpages / métriques -----------------------------
def test_folds_have_no_group_overlap():
    # stride 60 : 5 fenêtres chevauchantes = 1 fenêtre disjointe. "c" a 400 fenêtres chevauchantes
    # (= 80 disjointes) : il doit rester en entraînement malgré ses 400 fenêtres.
    sizes = {"a": 1000, "b": 600, "c": 400, "d": 700}
    groups = np.repeat(list(sizes), list(sizes.values()))
    rides = np.array([f"{g}_ride" for g in groups])
    t_end = np.concatenate([299 + 60 * np.arange(n) for n in sizes.values()])
    folds = gc_athlete_folds(groups, rides, t_end, length=300, min_test_windows=100)
    assert {f.name for f in folds} == {"a", "b", "d"}
    for f in folds:
        assert not set(groups[f.train_idx]) & set(groups[f.test_idx])
    assert len(kaggle_session_folds(np.array(["day1", "day2", "day3"] * 10))) == 3


def test_count_disjoint_windows():
    groups = np.array(["a"] * 11 + ["b"] * 2)
    rides = np.array(["r1"] * 6 + ["r2"] * 5 + ["r1"] * 2)
    t_end = np.r_[299 + 60 * np.arange(6), 299 + 60 * np.arange(5), 299, 300]
    # a/r1 : fins 299..599 -> 299 et 599 ; a/r2 : 299..539 -> 299 seulement ; b : 299 et 300 se chevauchent
    assert count_disjoint_windows(groups, rides, t_end, 300) == {"a": 3, "b": 1}


def test_calibration_rides_excluded_from_test():
    groups = np.repeat(["a", "b"], 10)
    rides = np.array([f"2020_01_{i // 2:02d}.csv" for i in range(10)] * 2)   # 5 sorties par athlète
    t_end = np.tile(np.array([299, 599]), 10)
    calib = calibration_mask(groups, rides, frac=0.2)
    assert calib.sum() == 4 and set(rides[calib]) == {"2020_01_00.csv"}     # 1re sortie chronologique
    folds = gc_athlete_folds(groups, rides, t_end, 300, min_test_windows=1, test_mask=~calib)
    for f in folds:
        assert not calib[f.test_idx].any()


def test_power_normalizer_per_athlete():
    X = np.r_[np.full((20, 300), 100.0), np.full((20, 300), 300.0)]
    g = np.repeat(["faible", "fort"], 20)
    Xn = PowerNormalizer("ref", q=90).fit(X, g).transform(X, g)
    np.testing.assert_allclose(Xn, 1.0)                 # même effort relatif pour les deux athlètes
    np.testing.assert_allclose(PowerNormalizer("none").fit(X, g).transform(X, g), X)


def test_nn_cosine_can_exclude_same_ride():
    A = np.array([[1.0, 0.0], [1.0, 0.01], [0.0, 1.0]])
    rides = np.array(["r1", "r1", "r2"])
    same, _ = nn_cosine(A, A, exclude_self=True)
    other, _ = nn_cosine(A, A, exclude_self=True, query_groups=rides, ref_groups=rides)
    assert other < same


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


# ----------------------------- Modèle CNN 1D -----------------------------
def test_cnn1d_phase1_and_phase2_roundtrip(tmp_path):
    import torch
    from lactate_tl.models import (
        CNN1DEncoder,
        HRZoneFeatureExtractor,
        LactateTransferModel,
        Phase1CNN1DHRModel,
        load_phase1_encoder,
    )

    torch.manual_seed(0)
    x = torch.randn(4, 300)
    model = Phase1CNN1DHRModel(d_model=32, num_layers=2, kernel_size=7, head_hidden=32)
    y = model(x)
    assert y.shape == (4,)

    # Vérifie la causalité : modifier le futur (t > 100) ne change pas la sortie à t <= 100
    enc = model.encoder.eval()
    x_mod = x.clone()
    x_mod[:, 101:] += 5.0
    with torch.no_grad():
        h1 = enc(x)
        h2 = enc(x_mod)
    assert h1.shape == (4, 300, 32)
    torch.testing.assert_close(h1[:, :101, :], h2[:, :101, :])

    # Sauvegarde / rechargement de l'encodeur + transfert Phase 2
    ckpt = tmp_path / "cnn1d_encoder_phase1.pt"
    model.save_encoder(ckpt)
    loaded_enc, d_model, arch = load_phase1_encoder(ckpt)
    assert arch == "cnn1d" and d_model == 32 and isinstance(loaded_enc, CNN1DEncoder)

    hr_pct, hr_zones = HRZoneFeatureExtractor()(torch.tensor([120.0, 145.0, 165.0, 180.0]), hr_max=190.0)
    p2 = LactateTransferModel(loaded_enc, latent_dim=d_model, freeze_encoder=True, use_hr_context=True)
    la_pred = p2(x, hr_pct, hr_zones)
    assert la_pred.shape == (4,)
