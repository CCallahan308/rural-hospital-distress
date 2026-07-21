"""Interpretability for the CAH quality regression models.

The CAH quality analog of ``scripts/run_phase6_interpretability.py``. Loads
the trained ``*_quality.joblib`` bundles and produces:

  - SHAP summary (TreeExplainer — works on ``XGBRegressor`` unchanged)
  - Coefficient importance (``ElasticNet.coef_``)
  - Partial dependence plots for the top features

Reuses the target-agnostic interpretability helpers in
:mod:`src.interpretability.explain` (``compute_shap``,
``compute_coefficient_importance``) verbatim — they make no classification
assumptions. The framing prose is new because the outcome (readmission
rate) is different from the closure-prediction literature.

Run::

    python scripts/run_quality_interpretability.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.inspection import partial_dependence

from src import config
from src.interpretability.explain import compute_coefficient_importance, compute_shap
from src.utils import get_logger

log = get_logger("quality_interpretability")

PROJECT_ROOT = config.PROJECT_ROOT
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports" / "quality"
FIGURES_DIR = REPORTS_DIR / "figures"
for d in (REPORTS_DIR, FIGURES_DIR):
    d.mkdir(parents=True, exist_ok=True)


# Map the (closure-flavored) feature names to short readable labels for
# figure axes. Mirrors the spirit of run_phase6_interpretability's labels.
FEATURE_LABELS = {
    "operating_margin_feat": "Operating margin",
    "total_margin_feat": "Total margin",
    "expense_ratio_feat": "Expense ratio",
    "total_revenue_feat": "Total revenue",
    "net_patient_revenue_feat": "Net patient revenue",
    "total_expenses_feat": "Total expenses",
    "beds_feat": "Beds",
    "occupancy_rate_feat": "Occupancy rate",
    "discharges_per_bed_feat": "Discharges per bed",
    "total_discharges_feat": "Total discharges",
    "total_charges_feat": "Total charges",
    "medicare_medicaid_charge_share_feat": "Medicare/Medicaid charge share",
    "pass_through_charge_share_feat": "Pass-through charge share",
    "cost_to_charge_ratio_feat": "Cost-to-charge ratio",
    "fixed_cost_ratio_proxy_feat": "Fixed-cost ratio (proxy)",
    "liquidity_ratio_proxy_feat": "Liquidity ratio (proxy)",
    "ownership_type_feat": "Ownership type",
}


def _load_panel_features():
    """Load the CAH panel for SHAP/PDP background data."""
    panel = pd.read_parquet(config.CAH_QUALITY_PANEL_PATH)
    return panel


def _plot_shap(shap_values, feature_names, out_path):
    """Bar chart of mean |SHAP| per feature (global importance)."""
    mean_abs = np.abs(shap_values).mean(axis=0)
    order = np.argsort(mean_abs)[::-1]
    labels = [FEATURE_LABELS.get(feature_names[i], feature_names[i]) for i in order]
    vals = mean_abs[order]

    fig, ax = plt.subplots(figsize=(7, max(4, 0.3 * len(labels))))
    ax.barh(range(len(labels))[::-1], vals, color="#4C72B0", edgecolor="white")
    ax.set_yticks(range(len(labels))[::-1])
    ax.set_yticklabels(labels)
    ax.set_xlabel("Mean |SHAP value| (impact on predicted Hybrid_HWR)")
    ax.set_title("SHAP feature importance — CAH readmission")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    log.info("Wrote %s", out_path)


def _plot_coefficients(coef_dict, out_path):
    """Bar chart of normalized |coefficient| for the linear model."""
    items = sorted(coef_dict.items(), key=lambda kv: kv[1], reverse=True)
    labels = [FEATURE_LABELS.get(k, k) for k, _ in items]
    vals = [v for _, v in items]

    fig, ax = plt.subplots(figsize=(7, max(4, 0.3 * len(labels))))
    ax.barh(range(len(labels))[::-1], vals, color="#55A868", edgecolor="white")
    ax.set_yticks(range(len(labels))[::-1])
    ax.set_yticklabels(labels)
    ax.set_xlabel("Normalized |coefficient| (sums to 1)")
    ax.set_title("ElasticNet coefficient importance — CAH readmission")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    log.info("Wrote %s", out_path)


def _plot_pdp(model, X, feature_idx, feature_name, out_path):
    """Partial dependence for one feature."""
    try:
        result = partial_dependence(
            model, X, features=[feature_idx], kind="average", percentiles=(0.05, 0.95),
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("PDP failed for %s: %s", feature_name, exc)
        return
    grid = result["grid_values"][0]
    avg = result["average"][0]
    label = FEATURE_LABELS.get(feature_name, feature_name)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(grid, avg, color="#C44E52", linewidth=2)
    ax.set_xlabel(label)
    ax.set_ylabel("Partial dependence (predicted Hybrid_HWR)")
    ax.set_title(f"PDP — {label}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    log.info("Wrote %s", out_path)


def main() -> int:
    panel = _load_panel_features()

    # --- SHAP on XGBoost ---
    xgb_path = MODELS_DIR / "xgboost_quality.joblib"
    if not xgb_path.exists():
        log.error("XGBoost bundle not found: %s — run run_quality_modeling.py first.", xgb_path)
        return 1
    bundle = joblib.load(xgb_path)
    model = bundle["model"]
    pre = bundle["preprocessor"]
    feats = bundle["feature_names"]

    # Use the modelable subset for SHAP background (rows with the outcome).
    modelable = panel[panel["hybrid_hwr"].notna()].copy()
    X = pre.transform(modelable)

    log.info("Computing SHAP values on %d rows...", X.shape[0])
    shap_values = compute_shap(model, X)
    _plot_shap(shap_values, feats, FIGURES_DIR / "shap_summary.png")

    # --- PDPs for top 4 features by SHAP ---
    mean_abs = np.abs(shap_values).mean(axis=0)
    top4 = np.argsort(mean_abs)[::-1][:4]
    for idx in top4:
        _plot_pdp(model, X, int(idx), feats[idx], FIGURES_DIR / f"pdp_{feats[idx]}.png")

    # --- Coefficients on ElasticNet ---
    enet_path = MODELS_DIR / "elasticnet_quality.joblib"
    if enet_path.exists():
        enet_bundle = joblib.load(enet_path)
        enet_model = enet_bundle["model"]
        enet_feats = enet_bundle["feature_names"]
        try:
            coefs = compute_coefficient_importance(enet_model, enet_feats)
            _plot_coefficients(coefs, FIGURES_DIR / "coef_importance_elasticnet.png")
        except Exception as exc:  # noqa: BLE001
            log.warning("Coefficient importance failed: %s", exc)

    # --- Report ---
    top_shap = sorted(
        zip([FEATURE_LABELS.get(f, f) for f in feats], mean_abs),
        key=lambda kv: kv[1], reverse=True,
    )[:5]
    lines = [
        "# CAH Quality Interpretability Report",
        "",
        "*Generated by `run_quality_interpretability.py`. Fully reproducible.*",
        "",
        "## Top SHAP drivers (XGBoost)",
        "",
        "Mean |SHAP value| across the modelable panel:",
        "",
    ]
    for name, val in top_shap:
        lines.append(f"- **{name}**: {val:.4f}")
    lines += [
        "",
        "## Caveats",
        "",
        "- The model's R² is low (~0.03 on the test set — see",
        "  `modeling_report.md`). The SHAP orderings above describe the",
        "  *direction of the small amount of signal the model found*, not a",
        "  strong causal story. Interpret the direction (positive vs negative",
        "  SHAP for high vs low feature values) cautiously and corroborate",
        "  against the PDPs before drawing substantive conclusions.",
        "- These are the same HCRIS financial features used in the closure",
        "  literature (Malone 2024; Holmes 2017). Their relevance to",
        "  **readmission** specifically is not established in the literature",
        "  the way their relevance to closure is. This is exploratory.",
        "- See `REPRESENTATIVENESS_REVIEW.md` for the reporting-vs-non-",
        "  reporting caveat — the modelled subset is a non-random ~80% of CAHs.",
        "",
    ]
    (REPORTS_DIR / "interpretability_report.md").write_text("\n".join(lines), encoding="utf-8")
    log.info("Wrote %s", REPORTS_DIR / "interpretability_report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
