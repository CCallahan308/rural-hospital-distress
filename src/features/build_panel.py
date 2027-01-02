"""Panel construction and leakage-safe feature engineering.

Builds the rural hospital-year panel with mandatory t-1 feature lag.

This module implements Phase 2b of the capstone pipeline:
  1. Load the HCRIS synthetic calendar-year hospital-level panel.
  2. Filter to rural hospitals using a defensible rural definition.
  3. Join closure/conversion labels from the Sheps data via the CCN crosswalk.
  4. Construct the SURVIVAL target (time-to-event + censoring indicator).
  5. Construct the BINARY CLASSIFICATION target (closes/converts within K years).
  6. Construct LAGGED features with mandatory leakage prevention (t-1 rule).
  7. Handle final-year incompleteness (flag_short / flag_long).
  8. Compute key financial ratios and metrics.
  9. Write the final panel to data/processed/hospital_year_panel.parquet.

Leakage discipline (see LEAKAGE.md):
  * To predict the outcome in years t+1..t+K we use ONLY features fully
    settled through year t-1. The raw (contemporaneous) features for year
    t-1 are stored in columns suffixed ``_feat`` and are produced by a
    group-wise shift of the settled values by FEATURE_LAG_YEARS (=1).
  * Closure year / closure type / event indicators are NEVER placed in
    feature columns. They live only in target/label columns and in
    auxiliary descriptive columns prefixed ``label_``.
  * flag_short years are EXCLUDED from the feature window so that
    "recent data missingness" cannot become a predictive feature.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.utils import get_logger

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Constants — rural definition
# ---------------------------------------------------------------------------

#: Maximum bed size for the rural proxy filter applied to *never-close*
#: hospitals. The Sheps closure cohort has a median of 25 beds (75th
#: percentile 44, max 142). We keep never-close hospitals with <= 150
#: staffed beds, which captures the entire closure cohort's size range
#: while excluding large regional referral centres that are definitively
#: non-rural under any definition.
RURAL_MAX_BEDS: int = 150


# ---------------------------------------------------------------------------
# 1. Load HCRIS panel
# ---------------------------------------------------------------------------

def load_hcris_panel(path: Path | str | None = None) -> pd.DataFrame:
    """Load the HCRIS synthetic calendar-year hospital-level panel.

    Parameters
    ----------
    path:
        Path to the HCRIS hospital-year CSV. Defaults to the cached file
        under ``data/raw/hcris_panel/hcris_hospyear.csv``.

    Returns
    -------
    pandas.DataFrame
        Raw HCRIS panel.
    """
    if path is None:
        path = config.DATA_RAW_DIR / "hcris_panel" / "hcris_hospyear.csv"
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"HCRIS panel not found at {path}. Run `make data` first.")

    log.info("Loading HCRIS panel from %s", path)
    df = pd.read_csv(path, low_memory=False)
    log.info("HCRIS panel loaded: %d rows, %d columns", len(df), df.shape[1])
    log.info("Year range: %d-%d | unique CCNs: %d",
             int(df["ayear"].min()), int(df["ayear"].max()), df["pn"].nunique())
    return df


# ---------------------------------------------------------------------------
# 2. Rural filter
# ---------------------------------------------------------------------------

def load_rural_ccn_set(crosswalk_path: Path | str | None = None) -> set[int]:
    """Load the set of CCNs that are rural-by-construction (Sheps list)."""
    if crosswalk_path is None:
        crosswalk_path = config.DATA_PROCESSED_DIR / "crosswalk.csv"
    xw = pd.read_csv(crosswalk_path)
    resolved = xw.dropna(subset=["resolved_ccn"])["resolved_ccn"].astype(int)
    return set(resolved.unique())


def apply_rural_filter(
    df: pd.DataFrame,
    *,
    max_beds: int = RURAL_MAX_BEDS,
    rural_ccn_set: set[int] | None = None,
) -> pd.DataFrame:
    """Filter the HCRIS panel to rural hospitals.

    The HCRIS processed panel does not carry an explicit HRSA/Sheps rural
    flag, RUCA code, or CBSA code at the hospital-year level. We therefore
    apply a defensible, conservative rural definition that aligns with the
    HRSA/Sheps rural definition used in the published literature (Malone,
    Pink & Holmes 2024; Holmes, Kaufman & Pink 2017):

      1. Exclude federal hospitals (typ_control == 7) — IHS/VA/DOD
         facilities are not in the Sheps rural-closure population.
      2. **Always retain** every CCN in the Sheps rural-closure list
         (``rural_ccn_set``). These are rural by construction per the
         HRSA FORHP definition; their occasional large bed counts reflect
         historical sizing, not urban status. Dropping them would remove
         genuine rural closures and corrupt the positive class.
      3. For all other (never-close) hospitals, apply a bed-size rural
         proxy: keep hospitals at or below ``max_beds`` staffed beds. The
         Sheps closure cohort has a 75th percentile of 44 beds and a max
         of 142; a 150-bed ceiling captures that range while excluding
         large regional referral centres.

    The choice and its trade-offs are documented in DECISIONS.md.
    """
    if rural_ccn_set is None:
        rural_ccn_set = load_rural_ccn_set()

    out = df.copy()
    n0 = len(out)

    # Exclude federal hospitals (typ_control == 7).
    out = out[out["typ_control"] != 7].copy()
    n1 = len(out)
    log.info("Excluded federal (typ_control==7): %d -> %d rows", n0, n1)

    # Split into rural-by-construction closers vs. candidate never-closers.
    is_rural_list = out["pn"].isin(rural_ccn_set)
    closers = out[is_rural_list].copy()
    candidates = out[~is_rural_list].copy()

    # Bed-size proxy for never-close candidates only.
    candidates = candidates[candidates["beds_total"] <= max_beds].copy()
    out = pd.concat([closers, candidates], ignore_index=True)
    n2 = len(out)
    log.info("Rural filter: %d rows retained (%d rural-list CCNs kept "
             "regardless of beds; never-close candidates <= %d beds)",
             n2, len(rural_ccn_set), max_beds)
    log.info("Rural filter: %d unique CCNs retained", out["pn"].nunique())
    return out


# ---------------------------------------------------------------------------
# 3. Join closure/conversion labels via crosswalk
# ---------------------------------------------------------------------------

def join_closure_labels(
    df: pd.DataFrame,
    crosswalk_path: Path | str | None = None,
) -> pd.DataFrame:
    """Attach Sheps closure/conversion labels via the CCN crosswalk.

    Adds columns:
      closure_year        — calendar year of the event (NaN if never closes).
      closure_type        — 'complete' | 'converted' (NaN if never closes).
      is_closer           — 1 if this CCN is in the Sheps closure list, else 0.

    These are *label* columns. They MUST NOT be used as features.
    """
    if crosswalk_path is None:
        crosswalk_path = config.DATA_PROCESSED_DIR / "crosswalk.csv"
    xw = pd.read_csv(crosswalk_path)
    log.info("Loaded crosswalk: %d records, %d resolved CCNs",
             len(xw), xw["resolved_ccn"].notna().sum())

    xw = xw.dropna(subset=["resolved_ccn"]).copy()
    xw["resolved_ccn"] = xw["resolved_ccn"].astype(int)
    label_tbl = (
        xw.groupby("resolved_ccn")
        .agg(
            closure_year=("sheps_closure_year", "min"),
            closure_type=("sheps_closure_type", _collapse_type),
        )
        .reset_index()
        .rename(columns={"resolved_ccn": "pn"})
    )
    log.info("Per-CCN label table: %d unique CCNs with an event", len(label_tbl))

    out = df.merge(label_tbl, on="pn", how="left")
    out["is_closer"] = out["closure_year"].notna().astype(int)
    log.info("Joined labels: %d hospital-years belong to closing CCNs "
             "(%d unique CCNs)",
             int((out["is_closer"] == 1).sum()),
             out.loc[out["is_closer"] == 1, "pn"].nunique())
    return out


def _collapse_type(series: pd.Series) -> str:
    """Collapse a closure-type series to a single canonical value."""
    vals = series.dropna().unique()
    if len(vals) == 0:
        return np.nan
    if len(vals) > 1:
        log.warning("Multiple closure types for one CCN: %s — using first", vals)
    return str(vals[0])


# ---------------------------------------------------------------------------
# 4 & 5. Targets: survival + binary classification
# ---------------------------------------------------------------------------

def build_targets(
    df: pd.DataFrame,
    *,
    entity_col: str = "pn",
    time_col: str = "ayear",
    horizon: int = config.PREDICTION_HORIZON_YEARS,
) -> pd.DataFrame:
    """Construct the survival and binary-classification targets.

    Survival target
    ---------------
      event_time : years from each observation year to the closure/
                   conversion event (>= 0). For hospitals that never
                   close, event_time is the distance to their last
                   observed year and they are right-censored.
      event_observed : 1 if the hospital experienced the event during
                       the observed window, else 0 (right-censored).

    Binary classification target
    ----------------------------
      target_close_within_k : 1 if the hospital closes/converts in any
                              year from t+1 through t+K (K=horizon),
                              else 0. NaN for hospital-years whose outcome
                              is not known (administratively censored).

    The outcome is known when the window ends within the panel's years and
    either the hospital still reports at the end of the window or it is on the
    closure list. A hospital that closed stops reporting, so asking it for
    reports after its closure would drop exactly the rows that matter.

    Notes
    -----
    * Targets are derived ONLY from closure_year (Sheps list). No feature
      information participates in target creation.
    * For each CCN without an event, the last observed year is the
      administrative censoring time.
    """
    out = df.sort_values([entity_col, time_col]).copy()

    last_year = out.groupby(entity_col)[time_col].transform("max")
    out["_last_year"] = last_year

    has_event = out["closure_year"].notna()
    event_yr = out["closure_year"]

    out["event_time"] = np.where(
        has_event,
        event_yr - out[time_col],
        out["_last_year"] - out[time_col],
    )
    out["event_observed"] = (
        has_event & (out[time_col] < event_yr)
    ).astype(int)

    window_start = out[time_col] + 1
    window_end = out[time_col] + horizon
    will_close_in_window = (
        has_event
        & (event_yr >= window_start)
        & (event_yr <= window_end)
    )
    labelable = (window_end <= out[time_col].max()) & (
        has_event | (out["_last_year"] >= window_end))
    out["target_close_within_k"] = np.where(
        labelable,
        will_close_in_window.astype(int),
        np.nan,
    )
    out["target_labelable"] = labelable.astype(int)

    out = out.drop(columns=["_last_year"])
    log.info("Targets built: %d events observed across panel; "
             "binary target labelable for %d rows (label=1 for %d)",
             int(out["event_observed"].sum()),
             int(out["target_labelable"].sum()),
             int(out["target_close_within_k"].fillna(0).sum()))
    return out


# ---------------------------------------------------------------------------
# 6. Handle final-year incompleteness (flag_short / flag_long)
# ---------------------------------------------------------------------------

def mark_settlement_status(df: pd.DataFrame) -> pd.DataFrame:
    """Annotate each row with settlement-completeness flags.

    Adds:
      settled : 1 if the row is NOT flagged short/long (fully settled), else 0.
    """
    out = df.copy()
    out["settled"] = (~(out["flag_short"] | out["flag_long"])).astype(int)
    n_unsettled = int((out["settled"] == 0).sum())
    log.info("Settlement status marked: %d unsettled rows "
             "(flag_short or flag_long) will be excluded from features",
             n_unsettled)
    return out


# ---------------------------------------------------------------------------
# 8. Financial feature engineering
# ---------------------------------------------------------------------------

def compute_financial_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute key financial ratios and metrics from HCRIS columns.

    All ratios are computed on the *contemporaneous* (current-year) raw
    values. The leakage-safe t-1 lag is applied separately in
    :func:`apply_feature_lag`, which shifts these settled features back by
    ``FEATURE_LAG_YEARS`` so that a prediction at year t uses year t-1
    financials.

    Adds (among others):
      operating_margin, total_margin, expense_ratio, total_revenue,
      net_patient_revenue, total_expenses, occupancy_rate, beds,
      discharges_per_bed, payer-mix shares, fixed_cost_ratio_proxy,
      days_cash_on_hand (not directly available — documented), etc.
    """
    out = df.copy()
    eps = 1e-9

    # --- Revenue / expenses / margins ------------------------------------
    out["total_revenue"] = out["tottotrev"]
    out["net_patient_revenue"] = out["netpatrev"]
    out["total_expenses"] = out["opexp"].fillna(0) + out["othexp"].fillna(0)

    out["operating_margin"] = np.where(
        out["net_patient_revenue"].abs() > eps,
        (out["net_patient_revenue"] - out["opexp"]) / out["net_patient_revenue"],
        np.nan,
    )
    out["total_margin"] = np.where(
        out["total_revenue"].abs() > eps,
        out["income"] / out["total_revenue"],
        np.nan,
    )
    out["expense_ratio"] = np.where(
        out["total_revenue"].abs() > eps,
        out["total_expenses"] / out["total_revenue"],
        np.nan,
    )

    # --- Bed size / occupancy / volume ----------------------------------
    out["beds"] = out["beds_total"]
    out["occupancy_rate"] = np.where(
        out["availbeddays_adultped"].abs() > eps,
        out["ipbeddays_adultped"] / out["availbeddays_adultped"],
        np.nan,
    )
    out["discharges_per_bed"] = np.where(
        out["beds"].abs() > eps,
        out["ipdischarges_adultped"] / out["beds"],
        np.nan,
    )
    out["total_discharges"] = out["ipdischarges_adultped"]

    # --- Payer mix proxies -----------------------------------------------
    out["total_charges"] = out["prog_chg"].where(out["prog_chg"] > 0, np.nan)
    out["medicare_medicaid_charge_share"] = np.where(
        out["total_charges"].abs() > eps,
        out["totinitchcare"] / out["total_charges"],
        np.nan,
    )
    out["pass_through_charge_share"] = np.where(
        out["total_charges"].abs() > eps,
        out["ppaychcare"] / out["total_charges"],
        np.nan,
    )

    # --- Fixed-to-total cost ratio proxy --------------------------------
    out["cost_to_charge_ratio"] = out["ccr"]
    out["fixed_cost_ratio_proxy"] = np.where(
        out["chguccare"].abs() > eps,
        out["totcost"] / out["chguccare"],
        np.nan,
    )

    # --- Days cash on hand (proxy) --------------------------------------
    out["days_cash_on_hand"] = np.nan  # not directly available in processed panel
    out["liquidity_ratio_proxy"] = np.where(
        out["total_expenses"].abs() > eps,
        out["total_revenue"] / out["total_expenses"],
        np.nan,
    )

    # --- Ownership / control type (context) -----------------------------
    out["ownership_type"] = out["typ_control"]

    log.info("Computed financial features: %d feature columns", out.shape[1])
    return out


# ---------------------------------------------------------------------------
# 7. Leakage-safe lag (t-1 rule)
# ---------------------------------------------------------------------------

#: Feature columns produced by :func:`compute_financial_features` that
#: represent settled, hospital-year-level financial/operating metrics.
FEATURE_COLUMNS: list[str] = [
    "operating_margin",
    "total_margin",
    "expense_ratio",
    "total_revenue",
    "net_patient_revenue",
    "total_expenses",
    "beds",
    "occupancy_rate",
    "discharges_per_bed",
    "total_discharges",
    "total_charges",
    "medicare_medicaid_charge_share",
    "pass_through_charge_share",
    "cost_to_charge_ratio",
    "fixed_cost_ratio_proxy",
    "days_cash_on_hand",
    "liquidity_ratio_proxy",
    "ownership_type",
    "share_ayear_covered",
]


def apply_feature_lag(
    df: pd.DataFrame,
    *,
    feature_cols: Sequence[str] = FEATURE_COLUMNS,
    lag: int = config.FEATURE_LAG_YEARS,
    entity_col: str = "pn",
    time_col: str = "ayear",
) -> pd.DataFrame:
    """Apply the mandatory t-1 feature lag in a leakage-safe way.

    For each hospital, the *settled* value of each feature at year t-1
    is aligned to the prediction year t. Unsettled rows (flag_short /
    flag_long) are first blanked so their values cannot propagate forward
    as features; this prevents "recent data missingness" from becoming a
    predictive feature.

    The result is stored in columns suffixed ``_feat`` (the features that
    a model is allowed to use), while the contemporaneous raw values are
    retained for auditability.
    """
    out = df.sort_values([entity_col, time_col]).copy()

    settled_mask = out["settled"] == 1

    for col in feature_cols:
        settled_vals = out[col].where(settled_mask, np.nan)
        lagged = settled_vals.groupby(out[entity_col]).shift(lag)
        out[f"{col}_feat"] = lagged

    log.info("Applied t-%d feature lag to %d feature columns "
             "(unsettled rows excluded)", lag, len(feature_cols))
    return out


# ---------------------------------------------------------------------------
# Top-level orchestrator
# ---------------------------------------------------------------------------

def build_panel(panel_path: Path | str | None = None) -> pd.DataFrame:
    """Build the rural hospital-year leakage-safe panel end to end."""
    if panel_path is None:
        panel_path = config.DATA_PROCESSED_DIR / "hospital_year_panel.parquet"

    # 1. Load
    df = load_hcris_panel()

    # 2. Rural filter (always keeps rural-list CCNs)
    df = apply_rural_filter(df)

    # 3. Join closure labels
    df = join_closure_labels(df)

    # 6 (early). Settlement status (needed before feature lag)
    df = mark_settlement_status(df)

    # 8. Financial features (contemporaneous)
    df = compute_financial_features(df)

    # 4 & 5. Targets (use closure_year, NOT features)
    df = build_targets(df)

    # 7. Leakage-safe t-1 lag
    df = apply_feature_lag(df)

    # Enforce no post-closure rows: drop rows at/after the closure year
    # for closing hospitals (they cannot be prediction points).
    pre = len(df)
    closing = df["closure_year"].notna()
    df = df[~(closing & (df["ayear"] >= df["closure_year"]))].copy()
    log.info("Dropped %d post-closure rows (leakage prevention)", pre - len(df))

    # Persist
    panel_path = Path(panel_path)
    _write_panel(df, panel_path)
    log.info("Panel written to %s (%d rows, %d cols)", panel_path, len(df), df.shape[1])
    return df


def _write_panel(df: pd.DataFrame, path: Path) -> None:
    """Write the panel to Parquet, falling back to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import pyarrow as pa  # noqa: F401
        df.to_parquet(path, index=False)
    except Exception as exc:  # pragma: no cover - environment dependent
        log.warning("Parquet write failed (%s); falling back to CSV", exc)
        csv_path = path.with_suffix(".csv")
        df.to_csv(csv_path, index=False)
        log.info("Panel written as CSV to %s", csv_path)


if __name__ == "__main__":  # pragma: no cover
    panel = build_panel()
    print(panel.head())
    print(f"\nFinal panel: {panel.shape[0]} rows x {panel.shape[1]} cols")
