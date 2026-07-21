"""Imbalance-aware evaluation metrics.

Primary metrics: PR-AUC (average precision) and calibration (Brier score
+ reliability curve). Secondary: AUROC. Survival: time-dependent AUC,
concordance index.

The base rate is stated alongside every metric report.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)

from src.utils import get_logger

log = get_logger(__name__)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    base_rate: float | None = None,
) -> dict[str, Any]:
    """Compute imbalance-aware classification metrics.

    Parameters
    ----------
    y_true:
        Binary ground-truth labels.
    y_prob:
        Predicted probabilities.
    base_rate:
        Prevalence of the positive class, to state alongside metrics.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)

    if y_true.sum() == 0:
        log.warning("No positive labels in this set; AUROC/PR-AUC undefined.")
        auroc = np.nan
        prauc = np.nan
    else:
        auroc = float(roc_auc_score(y_true, y_prob))
        prauc = float(average_precision_score(y_true, y_prob))

    brier = float(brier_score_loss(y_true, y_prob))

    # Sensitivity / specificity at operationally relevant thresholds
    threshold_metrics: dict[str, dict] = {}
    for thr in [0.05, 0.10, 0.135, 0.25, 0.50]:
        y_pred = (y_prob >= thr).astype(int)
        tp = int(((y_pred == 1) & (y_true == 1)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        fn = int(((y_pred == 0) & (y_true == 1)).sum())
        tn = int(((y_pred == 0) & (y_true == 0)).sum())
        sens = tp / (tp + fn) if (tp + fn) > 0 else np.nan
        spec = tn / (tn + fp) if (tn + fp) > 0 else np.nan
        ppv = tp / (tp + fp) if (tp + fp) > 0 else np.nan
        npv = tn / (tn + fn) if (tn + fn) > 0 else np.nan
        threshold_metrics[f"thr_{thr}"] = {
            "sensitivity": sens,
            "specificity": spec,
            "ppv": ppv,
            "npv": npv,
            "n_flagged": tp + fp,
            "n_positive": int(y_true.sum()),
        }

    result: dict[str, Any] = {
        "pr_auc": prauc,
        "auroc": auroc,
        "brier_score": brier,
        "n": int(len(y_true)),
        "n_positive": int(y_true.sum()),
        "base_rate": (base_rate if base_rate is not None
                      else float(y_true.mean())),
        "threshold_metrics": threshold_metrics,
    }
    return result


def compute_reliability_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> dict[str, np.ndarray]:
    """Compute a reliability (calibration) curve.

    Returns
    -------
    dict with ``mean_predicted`` and ``fraction_positive`` arrays.
    """
    from sklearn.calibration import calibration_curve

    frac_pos, mean_pred = calibration_curve(
        y_true, y_prob, n_bins=n_bins, strategy="quantile",
    )
    return {"mean_predicted": mean_pred, "fraction_positive": frac_pos}


def compute_lift_at_top_k(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    k_frac: float = 0.10,
) -> float:
    """Lift = (precision in top-k%) / base_rate."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    n = len(y_true)
    k = max(1, int(np.ceil(n * k_frac)))
    order = np.argsort(-y_prob)
    top_idx = order[:k]
    top_pos = y_true[top_idx].sum()
    top_rate = top_pos / k
    base = y_true.mean()
    return float(top_rate / base) if base > 0 else np.nan


def compute_survival_metrics(
    model: Any,
    X_val: Any,
    event_time: np.ndarray,
    event_observed: np.ndarray,
    times: list[float] | None = None,
) -> dict[str, Any]:
    """Compute concordance index and time-dependent AUC for a survival model.

    Parameters
    ----------
    model:
        Fitted lifelines model (CoxPHFitter).
    X_val:
        Validation feature DataFrame (already preprocessed, with duration
        and event columns or separate arrays).
    event_time, event_observed:
        Survival target arrays.
    times:
        Time points for time-dependent AUC.
    """
    from lifelines.utils import concordance_index

    # Predict risk scores (partial hazard)
    risk_scores = model.predict_partial_hazard(X_val).values.ravel()
    c_index = float(concordance_index(event_time, -risk_scores, event_observed))

    result: dict[str, Any] = {
        "c_index": c_index,
        "n": len(event_time),
        "n_events": int(event_observed.sum()),
        "event_rate": float(event_observed.mean()),
    }

    # Time-dependent AUC via cumulative/dynamic approach if sksurv available
    try:
        from sksurv.metrics import cumulative_dynamic_auc
        from sksurv.util import Surv

        # Build structured array
        surv_arr = Surv.from_arrays(
            event=event_observed.astype(bool),
            time=event_time,
        )
        if times is None:
            # use quartiles of observed event times
            et = event_time[event_observed == 1]
            times = list(np.percentile(et, [25, 50, 75]))
        risk_func = np.repeat(risk_scores[:, None], len(times), axis=1)
        auc, mean_auc = cumulative_dynamic_auc(surv_arr, surv_arr, risk_func, times)
        result["time_dependent_auc"] = {float(t): float(a) for t, a in zip(times, auc)}
        result["mean_time_dependent_auc"] = float(mean_auc)
    except ImportError:
        log.info("scikit-survival not installed; skipping time-dependent AUC.")
        result["time_dependent_auc"] = None

    return result
