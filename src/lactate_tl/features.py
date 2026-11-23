"""Indicateurs simples calculés sur une fenêtre de puissance (pour les baselines non profondes)."""

from __future__ import annotations

import numpy as np

EWMA_TAUS = (30, 60, 120, 300)   # constantes de temps (s) : de la cinétique rapide à lente


def ewma_last(X: np.ndarray, tau: float) -> np.ndarray:
    """Moyenne mobile exponentielle évaluée à la dernière seconde (filtre du 1er ordre, comme une cinétique physiologique)."""
    L = X.shape[1]
    w = np.exp(-np.arange(L)[::-1] / tau)
    return X @ (w / w.sum())


def window_features(X: np.ndarray) -> tuple[np.ndarray, list[str]]:
    X = np.asarray(X, dtype=float)
    L = X.shape[1]
    t = np.arange(60) - 29.5
    last60 = X[:, -60:]
    feats = {
        "p_mean": X.mean(1),
        "p_std": X.std(1),
        "p_max": X.max(1),
        "p_last30": X[:, -30:].mean(1),
        "p_last60": last60.mean(1),
        "p_first60": X[:, :60].mean(1),
        "p_slope_last60": (last60 - last60.mean(1, keepdims=True)) @ t / (t @ t),
        "frac_zero": (X == 0).mean(1),
        "p_q90": np.quantile(X, 0.9, axis=1),
    }
    for tau in EWMA_TAUS:
        feats[f"p_ewma{tau}"] = ewma_last(X, tau)
    names = list(feats)
    return np.column_stack([feats[n] for n in names]), names
