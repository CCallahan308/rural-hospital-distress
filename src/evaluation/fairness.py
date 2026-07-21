"""Fairness / equity slicing for the rural hospital closure model.

Slices model performance and error rates across demographic/geographic
subgroups (Section 5.5). Surfaces disparate miscalibration.

Subgroups evaluated:
  * Census region (Northeast / Midwest / South / West)
  * Ownership category (Nonprofit / For-profit / Public)
  * Bed-size tier (Small / Medium / Large)
  * Payer-mix quartile (Medicare/Medicaid charge share)

Metrics per slice:
  * PR-AUC, AUROC (where computable)
  * Brier score (calibration)
  * False-negative rate (missed closures — the operationally costly error)
  * Mean predicted probability vs observed rate (calibration gap)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.modeling.metrics_ext import compute_classification_metrics
from src.utils import get_logger

log = get_logger(__name__)


SLICE_COLUMNS = [
    "census_region",
    "ownership_category",
    "bed_size_tier",
]


def compute_slices(
    df: pd.DataFrame,
    y_true_col: str = "y_true",
    y_prob_col: str = "y_prob_calibrated",
    base_rate: float | None = None,
    min_pos: int = 1,
) -> pd.DataFrame:
    """Compute performance slices across subgroup columns.

    Parameters
    ----------
    df:
        Evaluation table with subgroup columns + predictions.
    y_true_col, y_prob_col:
        Names of the truth and predicted-probability columns.
    base_rate:
        Overall base rate to report alongside each slice.
    min_pos:
        Minimum positives in a slice to compute PR-AUC/AUROC
        (below this, those metrics are NaN and flagged).

    Returns
    -------
    DataFrame: one row per (slice_col, slice_value) with metrics.
    """
    rows: list[dict] = []
    available = [c for c in SLICE_COLUMNS if c in df.columns]

    for col in available:
        for val, grp in df.groupby(col, sort=True):
            yt = grp[y_true_col].values.astype(int)
            yp = grp[y_prob_col].values.astype(float)
            n = len(yt)
            n_pos = int(yt.sum())
            br = float(yt.mean()) if n > 0 else np.nan

            row = {
                "slice_col": col,
                "slice_value": str(val),
                "n": n,
                "n_positive": n_pos,
                "base_rate_slice": br,
                "mean_predicted": float(yp.mean()) if n > 0 else np.nan,
                "calibration_gap": (
                    float(yp.mean() - yt.mean()) if n > 0 else np.nan
                ),
                "brier": float(np.mean((yp - yt) ** 2)) if n > 0 else np.nan,
            }
            # PR-AUC / AUROC need at least one positive AND one negative
            if n_pos >= min_pos and (n - n_pos) > 0:
                m = compute_classification_metrics(yt, yp, base_rate=base_rate)
                row["pr_auc"] = m["pr_auc"]
                row["auroc"] = m["auroc"]
            else:
                row["pr_auc"] = np.nan
                row["auroc"] = np.nan

            # False-negative rate at a 0.05 flag threshold
            y_pred = (yp >= 0.05).astype(int)
            tp = int(((y_pred == 1) & (yt == 1)).sum())
            fn = int(((y_pred == 0) & (yt == 1)).sum())
            row["fnr_at_0p05"] = fn / (tp + fn) if (tp + fn) > 0 else np.nan
            row["n_flagged_at_0p05"] = int(y_pred.sum())
            rows.append(row)

    result = pd.DataFrame(rows)
    log.info("Computed %d fairness slices across %d dimensions.",
             len(result), len(available))
    return result


def add_payer_mix_quartile(
    df: pd.DataFrame,
    *,
    col: str = "medicare_medicaid_charge_share_feat",
) -> pd.DataFrame:
    """Add a ``payer_mix_quartile`` column (1 = lowest gov-payer share)."""
    out = df.copy()
    out["payer_mix_quartile"] = pd.qcut(
        out[col].rank(method="first"),
        q=4,
        labels=["Q1 (low)", "Q2", "Q3", "Q4 (high)"],
    )
    return out


def surface_disparity(slices_df: pd.DataFrame) -> pd.DataFrame:
    """Rank slices by calibration gap and FNR to surface disparities.

    Returns a summary of the worst-calibrated and worst-FNR slices.
    """
    out = slices_df.copy()
    out["abs_calib_gap"] = out["calibration_gap"].abs()
    ranked = out.sort_values(
        ["abs_calib_gap", "fnr_at_0p05"],
        ascending=[False, False],
    )
    return ranked[
        ["slice_col", "slice_value", "n", "n_positive",
         "base_rate_slice", "mean_predicted", "calibration_gap",
         "brier", "fnr_at_0p05"]
    ].head(15)
