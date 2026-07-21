"""Data preparation: feature selection, row filtering, tenure engineering.

This module isolates *all* data-shaping decisions so they can be
audited and unit-tested independently of model code.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils import get_logger

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Feature sets
# ---------------------------------------------------------------------------

#: Features excluded from ALL models due to >50% missingness.
HIGH_MISSINGNESS_DROP = [
    "days_cash_on_hand_feat",       # 100% missing
    "fixed_cost_ratio_proxy_feat",  # 88.8% missing
]

#: ``share_ayear_covered_feat`` is constant (==1.0 after lag), no variance.
CONSTANT_DROP = ["share_ayear_covered_feat"]

#: Raw feature columns (after removing high-missingness / constant).
RAW_FEATURES = [
    "operating_margin_feat",
    "expense_ratio_feat",
    "net_patient_revenue_feat",
    "total_revenue_feat",
    "total_expenses_feat",
    "total_margin_feat",
    "beds_feat",
    "occupancy_rate_feat",
    "discharges_per_bed_feat",
    "total_discharges_feat",
    "total_charges_feat",
    "medicare_medicaid_charge_share_feat",
    "pass_through_charge_share_feat",
    "cost_to_charge_ratio_feat",
    "liquidity_ratio_proxy_feat",
    "ownership_type_feat",
]

#: Features for tree-based models (full set, trees handle collinearity).
TREE_FEATURES = [c for c in RAW_FEATURES
                 if c not in HIGH_MISSINGNESS_DROP + CONSTANT_DROP]

#: Pruned feature set for penalized logistic regression (drop collinear
#: dollar-volume and redundant ratio features per Phase 3 EDA decision).
LOGISTIC_FEATURES = [
    "operating_margin_feat",
    "expense_ratio_feat",
    "net_patient_revenue_feat",
    "beds_feat",
    "occupancy_rate_feat",
    "discharges_per_bed_feat",
    "medicare_medicaid_charge_share_feat",
    "pass_through_charge_share_feat",
    "cost_to_charge_ratio_feat",
    "liquidity_ratio_proxy_feat",
    "ownership_type_feat",
]

#: Survival (Cox PH) features — same as logistic (Cox is sensitive to
#: collinearity too).
SURVIVAL_FEATURES = LOGISTIC_FEATURES.copy()

#: The categorical feature (ownership type code).
CATEGORICAL_FEATURES = ["ownership_type_feat"]

#: Ownership typ_control code -> category label.
OWNERSHIP_MAP = {
    1: "Voluntary Nonprofit-Church",
    2: "Voluntary Nonprofit-Other",
    3: "Voluntary Nonprofit-Church",
    4: "Proprietary-Individual",
    5: "Proprietary-Corporation",
    6: "Proprietary-Partnership",
    7: "Proprietary-Other",
    8: "Government-Federal",
    9: "Government-Local",
    10: "Government-State",
    11: "Government-Other",
    13: "Government-Local",
    14: "Government-State",
    15: "Government-Other",
}


def ownership_category(code: float | int | np.floating) -> str:
    """Map a ``typ_control`` code to a coarse ownership category."""
    if pd.isna(code):
        return "Unknown"
    code = int(code)
    if code in (1, 2, 3):
        return "Nonprofit"
    if code in (4, 5, 6, 7):
        return "For-profit"
    if code == 8:
        return "Federal"
    if code in (9, 10, 11, 13, 14, 15):
        return "Public"
    return "Other"


def load_panel(
    path: str | None = None,
    *,
    winsorized: bool = False,
) -> pd.DataFrame:
    """Load the hospital-year panel from parquet.

    Parameters
    ----------
    path:
        Explicit path.  If *None*, uses the configured processed dir.
    winsorized:
        If *True* load the winsorized panel.
    """
    from src import config

    if path is None:
        name = ("hospital_year_panel_winsorized.parquet"
                if winsorized else "hospital_year_panel.parquet")
        path = str(config.DATA_PROCESSED_DIR / name)
    df = pd.read_parquet(path)
    log.info("Loaded panel: %s  shape=%s", path, df.shape)
    return df


def compute_tenure(df: pd.DataFrame) -> pd.DataFrame:
    """Add a ``tenure`` feature: years the hospital has appeared in panel.

    Used by the discrete-time hazard model as a time-at-risk covariate.
    """
    df = df.sort_values(["pn", "ayear"]).copy()
    df["tenure"] = df.groupby("pn").cumcount()
    log.info("Computed tenure feature (min=%d, max=%d).",
             int(df["tenure"].min()), int(df["tenure"].max()))
    return df


def filter_modelable(
    df: pd.DataFrame,
    *,
    min_year: int = 1997,
    require_label: bool = True,
) -> pd.DataFrame:
    """Filter to rows usable for classification modeling.

    Drops:
      - Rows outside the analysis window.
      - Rows where the binary target is administratively censored
        (``target_labelable == 0``) when *require_label*.
      - Rows with no usable features (all-NaN feature rows for hospitals
        without settled history).
    """
    mask = df["ayear"].between(min_year, df["ayear"].max())
    if require_label:
        mask &= df["target_labelable"] == 1
    sub = df.loc[mask].copy()
    # Drop rows where ALL retained features are NaN.
    feat_check = [c for c in RAW_FEATURES if c in sub.columns]
    has_any_feat = sub[feat_check].notna().any(axis=1)
    sub = sub.loc[has_any_feat]
    log.info("Filtered to modelable rows: %d (from %d).  Positives: %d, "
             "base rate: %.4f%%",
             len(sub), len(df), int(sub["target_close_within_k"].sum()),
             100 * sub["target_close_within_k"].mean())
    return sub


def filter_survival_modelable(
    df: pd.DataFrame,
    *,
    min_year: int = 1997,
) -> pd.DataFrame:
    """Filter to rows usable for survival modeling.

    Keeps all rows with at least one feature value (survival handles
    right-censoring natively). Does **not** require the binary label.
    """
    mask = df["ayear"].between(min_year, df["ayear"].max())
    sub = df.loc[mask].copy()
    feat_check = [c for c in SURVIVAL_FEATURES if c in sub.columns]
    has_any_feat = sub[feat_check].notna().any(axis=1)
    sub = sub.loc[has_any_feat]
    log.info("Survival modelable rows: %d. Events: %d (%.3f%%).",
             len(sub), int(sub["event_observed"].sum()),
             100 * sub["event_observed"].mean())
    return sub
