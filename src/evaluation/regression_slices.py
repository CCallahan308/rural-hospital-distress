"""Per-subgroup regression metrics (the regression analog of fairness slices).

The closure pipeline's :mod:`src.evaluation.fairness` computes per-slice
PR-AUC / AUROC / Brier / FNR — all classification metrics. For the quality
regression target, this module computes the regression analogs:

  - ``n`` (slice size)
  - ``rmse``, ``mae`` (absolute error scale)
  - ``mean_residual`` (bias in the large; >0 = over-prediction)
  - ``mean_pred``, ``mean_obs`` (calibration-in-the-large context)
  - ``r2_within`` (R² computed within the slice, NaN if slice has <2 rows)

``surface_regression_disparity`` ranks slices by absolute mean residual so a
reader can see which subgroups the model systematically over- or
under-predicts. This is the regression analog of
``fairness.surface_disparity`` (which ranks by calibration_gap + FNR).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.modeling.regression_metrics import compute_regression_metrics


def compute_regression_slices(
    df: pd.DataFrame,
    *,
    y_true_col: str = "y_true",
    y_pred_col: str = "y_pred",
    group_cols: list[str] | tuple[str, ...],
) -> pd.DataFrame:
    """Compute per-subgroup regression metrics.

    Iterates ``group_cols`` one at a time (mirrors
    ``fairness.compute_slices`` which expands ``SLICE_COLUMNS`` the same way),
    so the returned frame has one row per (column, value) combination.

    Parameters
    ----------
    df:
        Frame already containing ``y_true_col``, ``y_pred_col``, and the
        grouping columns. Typically the test-set predictions frame joined
        with the structural covariates.
    y_true_col, y_pred_col:
        Names of the outcome and prediction columns.
    group_cols:
        Columns to slice on (e.g. ``["census_region", "bed_size_tier"]``).

    Returns
    -------
    pd.DataFrame
        Columns: ``slice_col``, ``slice_value``, ``n``, ``rmse``, ``mae``,
        ``mean_residual``, ``mean_pred``, ``mean_obs``, ``r2_within``.
    """
    rows: list[dict] = []
    for col in group_cols:
        if col not in df.columns:
            continue
        for value, grp in df.groupby(col, dropna=True):
            m = compute_regression_metrics(grp[y_true_col], grp[y_pred_col])
            rows.append(
                {
                    "slice_col": col,
                    "slice_value": str(value),
                    "n": m["n"],
                    "rmse": m["rmse"],
                    "mae": m["mae"],
                    "mean_residual": m["mean_residual"],
                    "mean_pred": float(np.nanmean(grp[y_pred_col])),
                    "mean_obs": m["target_mean"],
                    "r2_within": m["r2"],
                }
            )
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["slice_col", "slice_value"]).reset_index(drop=True)
    return out


def surface_regression_disparity(slices_df: pd.DataFrame, *, top_k: int = 10) -> pd.DataFrame:
    """Rank slices by absolute mean residual (worst biases first).

    Parameters
    ----------
    slices_df:
        Output of :func:`compute_regression_slices`.
    top_k:
        Maximum rows to return.

    Returns
    -------
    pd.DataFrame
        Slices sorted by ``abs(mean_residual)`` descending. A small slice
        (``n < 10``) carries little signal; it is still returned but the
        caller should interpret small-n rows cautiously.
    """
    if slices_df.empty:
        return slices_df
    out = slices_df.copy()
    out["abs_mean_residual"] = out["mean_residual"].abs()
    return out.sort_values("abs_mean_residual", ascending=False).head(top_k).reset_index(drop=True)
