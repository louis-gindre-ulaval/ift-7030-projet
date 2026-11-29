import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lactate_tl.models import ENCODERS, LSTMEncoder, MLPHead, PatchTransformerEncoder, build_model  # noqa: E402
from lactate_tl.splits import leave_one_group_out  # noqa: E402
from lactate_tl.train import (TrainConfig, average_seeds, cross_validate_deep, fit, grouped_val_split,  # noqa: E402
                              predict)

MODELS_CFG = {"head": {"hidden": 16, "dropout": 0.0}, "lstm": {"hidden": 16, "num_layers": 1, "dropout": 0.0},
              "transformer": {"seq_len": 60, "patch_len": 10, "d_model": 16, "n_heads": 2, "num_layers": 1,
                              "ff_dim": 16, "dropout": 0.0}}


@pytest.mark.parametrize("bidirectional", [False, True])
@pytest.mark.parametrize("pooling", ["last", "mean"])
def test_lstm_encoder_shapes(bidirectional, pooling):
    enc = LSTMEncoder(hidden=8, num_layers=2, bidirectional=bidirectional, pooling=pooling)
    z = enc(torch.randn(5, 300))
    assert z.shape == (5, enc.out_dim) == (5, 16 if bidirectional else 8)
    assert enc(torch.randn(5, 300, 1)).shape == z.shape          # (B, L, C) accepté aussi
    assert MLPHead(enc.out_dim, hidden=4)(z).shape == (5,)


@pytest.mark.parametrize("pooling", ["last", "mean"])
def test_transformer_encoder_shapes(pooling):
    enc = PatchTransformerEncoder(seq_len=300, patch_len=20, d_model=16, n_heads=4, ff_dim=32, pooling=pooling)
    assert enc.n_patches == 15 and enc.offset == 0
    z = enc(torch.randn(5, 300))
    assert z.shape == (5, 16)
    assert enc(torch.randn(5, 300, 1)).shape == z.shape
    with pytest.raises(ValueError):
        enc(torch.randn(5, 200))


def test_transformer_patches_aligned_on_last_second():
    # (300 − 30) % 20 = 10 : on doit ignorer les 10 PREMIÈRES secondes, pas les dernières
    enc = PatchTransformerEncoder(seq_len=300, patch_len=30, patch_stride=20, d_model=8, n_heads=2, ff_dim=8)
    assert enc.offset == 10 and enc.n_patches == 14
    x = torch.arange(300, dtype=torch.float32).unsqueeze(0)
    p = enc.patchify(x)
    assert p[0, -1, -1] == 299 and p[0, 0, 0] == 10
    enc.eval()
    y = x.clone(); y[0, -1] += 5.0
    assert not torch.allclose(enc(x), enc(y))                           # la dernière seconde compte
    y = x.clone(); y[0, :10] += 5.0
    assert torch.allclose(enc(x), enc(y))                               # les secondes ignorées, non


def test_build_model_uses_registry():
    assert {"lstm", "transformer"} <= set(ENCODERS)
    assert build_model("lstm", MODELS_CFG)(torch.randn(3, 300)).shape == (3,)
    assert build_model("transformer", MODELS_CFG)(torch.randn(3, 60)).shape == (3,)
    with pytest.raises(KeyError):
        build_model("inconnu", MODELS_CFG)


def test_grouped_val_split_keeps_units_whole():
    units = np.repeat([f"a/r{i}" for i in range(10)] + [f"b/r{i}" for i in range(10)] + ["c/r0"], 5)
    strata = np.array([u.split("/")[0] for u in units])
    idx = np.arange(units.size)
    tr, va = grouped_val_split(idx, units, 0.2, np.random.default_rng(0), strata)
    assert not set(units[tr]) & set(units[va])                         # aucune sortie coupée en deux
    assert set(strata[va]) == {"a", "b"}                               # c (1 seule sortie) reste en train
    assert len(set(units[va])) == 4 and len(tr) + len(va) == len(idx)
    tr0, va0 = grouped_val_split(idx, units, 0.0, np.random.default_rng(0))
    assert va0.size == 0 and tr0.size == idx.size


def _toy(n=240, L=60, seed=0):
    """Cible = puissance moyenne des 20 dernières secondes : apprenable par un petit LSTM."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 2, (n, L)).astype(np.float32)
    return X, X[:, -20:].mean(1) - 1.0


@pytest.mark.parametrize("name", ["lstm", "transformer"])
def test_fit_learns_and_restores_best(name):
    X, y = _toy()
    tc = TrainConfig(epochs=25, batch_size=32, lr=5e-3, patience=25, val_frac=0.2, device="cpu")
    torch.manual_seed(0)
    model = build_model(name, MODELS_CFG)
    before = np.mean((predict(model, X[200:], torch.device("cpu")) - y[200:]) ** 2)
    res = fit(model, X[:160], y[:160], X[160:200], y[160:200], tc, torch.device("cpu"))
    after = np.mean((predict(model, X[200:], torch.device("cpu")) - y[200:]) ** 2)
    assert after < 0.5 * before
    assert res.best_val_loss == min(h["perte_val"] for h in res.history)


def test_cross_validate_deep_format_and_no_leak():
    X, y = _toy(n=90)
    groups = np.repeat(["a", "b", "c"], 30)
    units = np.char.add(groups, np.tile(np.repeat(["/r0", "/r1", "/r2"], 10), 3))
    folds = leave_one_group_out(groups)
    tc = TrainConfig(epochs=2, batch_size=16, val_frac=0.34, device="cpu", seeds=[0, 1])
    pf, pr, hist = cross_validate_deep("lstm", lambda: build_model("lstm", MODELS_CFG), X, y, folds, tc,
                                       val_units=units, val_strata=groups, log=None)
    assert list(pf.columns[:6]) == ["modele", "pli_test", "n", "MAE", "RMSE", "Pearson_r"]
    assert len(pf) == 3 * 2 and len(pr) == 90 * 2
    assert set(hist["graine"]) == {0, 1}
    assert len(average_seeds(pf)) == 3
