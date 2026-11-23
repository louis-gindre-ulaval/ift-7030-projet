"""Baselines non profondes : prédire la moyenne d'entraînement, puis une régression ridge sur indicateurs.

Si les réseaux (LSTM / Transformer) ne battent pas ces deux lignes, il faut le savoir avant la semaine 3.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .metrics import regression_metrics
from .splits import Fold


class MeanRegressor(BaseEstimator, RegressorMixin):
    def fit(self, X, y):
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)


def make_models(alphas) -> dict[str, Callable[[], BaseEstimator]]:
    return {
        "moyenne": MeanRegressor,
        "ridge_indicateurs": lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=alphas)),
    }


def cross_validate(models: dict, F: np.ndarray, y: np.ndarray, folds: list[Fold],
                   to_unit: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None
                   ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Évalue chaque modèle sur chaque pli.

    to_unit(pred_or_true, test_idx) reconvertit dans l'unité de rapport (ex. FC normalisée -> bpm).
    Retourne (métriques par pli, prédictions concaténées).
    """
    rows, preds = [], []
    for name, factory in models.items():
        for fold in folds:
            m = factory().fit(F[fold.train_idx], y[fold.train_idx])
            p = m.predict(F[fold.test_idx])
            yt = y[fold.test_idx]
            if to_unit is not None:
                p, yt = to_unit(p, fold.test_idx), to_unit(yt, fold.test_idx)
            rows.append({"modele": name, "pli_test": fold.name, **regression_metrics(yt, p)})
            preds.append(pd.DataFrame({"modele": name, "pli_test": fold.name, "idx": fold.test_idx,
                                       "y_true": yt, "y_pred": p}))
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)


def summarize(per_fold: pd.DataFrame) -> pd.DataFrame:
    """Moyenne ± écart-type entre plis (chaque pli = un athlète ou une séance non vus)."""
    agg = per_fold.groupby("modele")[["MAE", "RMSE", "Pearson_r"]].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    return agg.round(3).reset_index()
