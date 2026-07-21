"""Interpretability: SHAP, partial dependence, driver narratives.

This module provides global and local explanations for the rural
hospital closure-risk models, and reconciles the top predictive drivers
with the published rural-hospital financial-distress literature.

References for the literature mapping:
  * Malone, Pink & Holmes (2024) — operating margin, net patient revenue,
    total margin, CAH status, payer mix.
  * Karim, Thompson & Holmes (2026) — fixed-to-total cost ratio.
  * Holmes, Kaufman & Pink (2017) — occupancy, market poverty, volume.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.utils import get_logger

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Literature-reconciliation dictionary
# ---------------------------------------------------------------------------
#: Maps each feature to a plausibility note grounded in the published
#: literature. Keys are the ``_feat`` column names used in the panel.
LITERATURE_NOTES: dict[str, str] = {
    "operating_margin_feat": (
        "Core distress driver per Malone 2024 (AME=-2.01pp for 1-SD change, "
        "p<0.001). Lower margins -> higher closure risk. Expected direction: "
        "negative coefficient / SHAP pushing risk up for low values."
    ),
    "total_margin_feat": (
        "Malone 2024 identifies total margin as a top predictor of distress "
        "(t, t-1, t-2 lags). Redundant with operating margin (r>0.9) for the "
        "linear models but retained for trees."
    ),
    "net_patient_revenue_feat": (
        "Protective per Malone 2024 (AME=-3.50pp, p<0.001). Larger revenue "
        "-> economies of scale -> lower closure risk. Expected: protective "
        "(negative relationship with closure)."
    ),
    "beds_feat": (
        "Volume proxy. Sheps closers have a median of 25 beds vs larger "
        "non-closers. Smaller hospitals have higher closure risk per "
        "Holmes 2017. Expected: protective (larger = safer)."
    ),
    "occupancy_rate_feat": (
        "Utilisation/volume driver per Holmes 2017. Low occupancy signals "
        "underused capacity and financial strain. Expected: protective "
        "(higher occupancy = lower risk)."
    ),
    "expense_ratio_feat": (
        "Cost-recovery proxy (total expenses / total revenue). High ratio "
        "-> costs exceeding revenue -> distress. Expected: risk-increasing."
    ),
    "cost_to_charge_ratio_feat": (
        "HCRIS cost-to-charge ratio; reflects pricing power and payer mix. "
        "Higher ratios may indicate reliance on cost-based reimbursement "
        "(CAH status). Relationship to closure is mixed in the literature."
    ),
    "liquidity_ratio_proxy_feat": (
        "Revenue/expenses proxy for days-cash-on-hand (not directly available "
        "in the processed panel). Low liquidity -> inability to meet short-term "
        "obligations. Expected: protective (higher = safer)."
    ),
    "medicare_medicaid_charge_share_feat": (
        "Payer-mix proxy. Higher government-payer share may indicate revenue "
        "pressure (Medicare/Medicaid reimburse below cost). Malone 2024 found "
        "Medicare outpatient mix protective (-0.89pp) but Medicaid fee index "
        "not significant."
    ),
    "discharges_per_bed_feat": (
        "Throughput per bed; a staffing-utilisation proxy. Low throughput "
        "signals weak demand and operational inefficiency. Expected: protective."
    ),
    "ownership_type_feat": (
        "Ownership category. For-profit hospitals in the Sheps list have "
        "different closure patterns. Malone 2024 found for-profit status not "
        "significant for closure specifically."
    ),
    "pass_through_charge_share_feat": (
        "Pass-through provider-based charge share; a structural feature of "
        "the cost-report. Limited direct literature precedent; included as "
        "a structural control."
    ),
    "total_revenue_feat": (
        "Size proxy; highly collinear with net_patient_revenue. Dropped from "
        "the linear model set but retained for trees."
    ),
    "total_expenses_feat": (
        "Cost scale proxy; highly collinear with revenue. Dropped from the "
        "linear set but retained for trees."
    ),
    "total_discharges_feat": (
        "Volume proxy; collinear with beds x discharges_per_bed. Retained "
        "for trees only."
    ),
    "total_charges_feat": (
        "Pricing scale proxy; collinear with net_patient_revenue. Retained "
        "for trees only."
    ),
}


def compute_shap(model: Any, X: Any) -> Any:
    """Compute SHAP values for a tree-based model.

    Parameters
    ----------
    model:
        Fitted model with a SHAP-compatible prediction interface.
    X:
        Feature matrix.

    Returns
    -------
    SHAP values array.
    """
    import shap

    log.info("Computing SHAP values.")
    explainer = shap.TreeExplainer(model)
    return explainer.shap_values(X)


def compute_coefficient_importance(
    model: Any,
    feature_names: list[str],
) -> dict[str, float]:
    """Extract normalised absolute coefficients for a linear model.

    Returns a dict mapping feature name -> normalised importance (0-1).
    """
    coefs = getattr(model, "coef_", None)
    if coefs is None:
        return {}
    coefs = np.abs(coefs).ravel()
    total = coefs.sum()
    if total == 0:
        return {f: 0.0 for f in feature_names[:len(coefs)]}
    return {feature_names[i]: float(coefs[i] / total)
            for i in range(min(len(coefs), len(feature_names)))}


def reconcile_with_literature(top_features: list[str]) -> dict[str, str]:
    """Map top features to known published distress drivers.

    Parameters
    ----------
    top_features:
        Feature names ranked by importance.

    Returns
    -------
    dict
        Feature -> plausibility note grounded in the literature.
    """
    result: dict[str, str] = {}
    for f in top_features:
        # Strip missingness-indicator suffix for lookup
        base = f.replace("__missing", "")
        result[f] = LITERATURE_NOTES.get(
            base, "[No direct literature precedent; structural/feature-engineering "
            "control variable.]")
    return result
