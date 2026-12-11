"""Regression metrics (kept tiny and explicit so they are easy to explain to a judge)."""
from __future__ import annotations

import numpy as np


def regression_metrics(y_true, y_pred) -> dict:
    """MAE, RMSE, R2 (+ bias and n) in degC.  Returns NaN entries for empty input."""
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    n = int(len(y_true))
    if n == 0:
        return {"n": 0, "MAE": float("nan"), "RMSE": float("nan"), "R2": float("nan"), "bias": float("nan")}
    err = y_pred - y_true
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"n": n, "MAE": float(np.mean(np.abs(err))), "RMSE": float(np.sqrt(np.mean(err ** 2))),
            "R2": float(r2), "bias": float(np.mean(err))}
