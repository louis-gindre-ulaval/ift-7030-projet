from __future__ import annotations

import numpy as np


def regression_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_pred - y_true
    def varies(v):
        return v.std() > 1e-9 * (abs(v.mean()) + 1.0)

    if y_true.size > 2 and varies(y_true) and varies(y_pred):
        r = float(np.corrcoef(y_true, y_pred)[0, 1])
    else:
        r = float("nan")   # Pearson indéfini si une des séries est constante (ex. prédicteur moyenne)
    return {"n": int(y_true.size), "MAE": float(np.abs(err).mean()),
            "RMSE": float(np.sqrt((err ** 2).mean())), "Pearson_r": r}
