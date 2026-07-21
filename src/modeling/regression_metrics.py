"""Regression metrics for the CAH quality modeling pipeline.

The closure-prediction pipeline is classification-focused (PR-AUC, AUROC,
Brier, isotonic calibration) via :mod:`src.modeling.metrics_ext`. The quality
target ``hybrid_hwr`` is a continuous risk-standardized rate, so none of
those apply. This module provides the regression analog.

Convention (mirroring ``metrics_ext.compute_classification_metrics``):
every metrics dict reports the *target context* (``target_mean``,
``target_std``, ``n``) alongside the metric values, so a reader can never
mistake an R² for an absolute error without knowing the outcome's scale.
This is the regression analog of "always quote the base rate".
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_regression_metrics(y_true, y_pred) -> dict:
    """Compute the core regression metrics for one (true, pred) pair.

    Parameters
    ----------
    y_true, y_pred:
        Array-likes of equal length. NaNs are dropped pairwise.

    Returns
    -------
    dict
        Keys: ``rmse``, ``mae``, ``r2``, ``pearson_r``, ``pearson_p``,
        ``mean_residual`` (bias in the large), ``n``, ``target_mean``,
        ``target_std``.
    """
    yt = pd.Series(np.asarray(y_true, dtype=float))
    yp = pd.Series(np.asarray(y_pred, dtype=float))
    mask = yt.notna() & yp.notna()
    yt = yt[mask].to_numpy()
    yp = yp[mask].to_numpy()
    n = int(len(yt))

    if n == 0:
        return {
            "rmse": float("nan"), "mae": float("nan"), "r2": float("nan"),
            "pearson_r": float("nan"), "pearson_p": float("nan"),
            "mean_residual": float("nan"), "n": 0,
            "target_mean": float("nan"), "target_std": float("nan"),
        }

    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    mae = float(mean_absolute_error(yt, yp))
    r2 = float(r2_score(yt, yp))

    # Pearson correlation — undefined if either side is constant.
    if np.std(yt) > 0 and np.std(yp) > 0:
        r, p = pearsonr(yt, yp)
        r, p = float(r), float(p)
    else:
        r, p = float("nan"), float("nan")

    return {
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "pearson_r": r,
        "pearson_p": p,
        "mean_residual": float(np.mean(yp - yt)),  # >0 means model over-predicts on average
        "n": n,
        "target_mean": float(np.mean(yt)),
        "target_std": float(np.std(yt)),
    }


def mean_residual(y_true, y_pred) -> float:
    """Mean of (predicted − observed); positive means over-prediction (bias)."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp)
    if not mask.any():
        return float("nan")
    return float(np.mean(yp[mask] - yt[mask]))
