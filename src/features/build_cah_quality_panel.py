"""Build the Critical Access Hospital (CAH) quality analysis panel.

One row per CAH (~1,378 hospitals) with:

  - The **outcome**: ``hybrid_hwr`` — hospital-wide 30-day readmission
    (risk-standardized rate) from the CMS Provider Data Catalog's Unplanned
    Hospital Visits dataset. The current refresh covers a claims window of
    Jul 2024 – Jun 2025 (release of November 2026).
  - The **features**: leakage-safe t-1-lagged HCRIS financials borrowed
    verbatim from the existing closure-prediction panel
    (:mod:`src.features.build_panel`), selected at the most recent settled
    HCRIS year at or before :data:`config.OUTCOME_FEATURE_YEAR_CUTOFF`
    (2022). This is the cross-sectional analog of the closure panel's
    settlement lag — the feature year's claims window must precede the
    outcome's claims window.
  - **Structural covariates** from the Hospital General Information dataset
    (state, county, ownership, emergency services) and HCRIS (beds).

Scope: **cross-sectional** (one snapshot). The schema is intentionally
forward-compatible with longitudinal NBER snapshots via the ``feature_year``,
``outcome_start_date`` and ``outcome_end_date`` provenance columns.

This module is **additive** — it does not modify the closure-prediction
panel or its builder. All leakage discipline (CCN join-key normalization,
outcome-never-in-features, feature-year cutoff) is enforced here and
audited by :mod:`scripts.verify_cah_quality_leakage`.

Naming conventions (consistent with the existing panel):
  - ``ccn``: 6-character zero-padded CMS Certification Number string. The
    primary key. Always normalized via :func:`normalize_ccn` — never a naive
    ``str(int)`` cast, which would strip leading zeros.
  - ``*_feat``: feature columns (borrowed unchanged from the closure panel).
  - ``hybrid_hwr`` and its provenance fields (``hybrid_hwr_denominator``,
    ``outcome_start_date``, ``outcome_end_date``): outcome + provenance only;
    they must never carry a ``_feat`` suffix.
"""

from __future__ import annotations

import json
from collections.abc import Hashable
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.data.acquire_cms_quality import get_cms_quality_path
from src.utils import get_logger

log = get_logger(__name__)

#: Sentinel values CMS uses to mark suppressed / not-applicable scores.
#: Any of these in a ``Score`` cell becomes NaN.
SUPPRESSION_TOKENS: frozenset[str] = frozenset(
    {"", "nan", "none", "not available", "not applicable", "too few cases"}
)

#: Tokens that must never appear in a feature column name. The outcome is
#: ``hybrid_hwr``; any feature column whose name contains one of these
#: tokens would indicate the outcome (or a derivative) leaked into the
#: feature set. Mirrors the closure-panel forbidden-token check, extended
#: for the quality pivot.
OUTCOME_FORBIDDEN_TOKENS: tuple[str, ...] = (
    "hybrid_hwr",
    "hwr",
    "readmission",
    "outcome",
)

#: Columns carried from the existing closure panel as leakage-safe features.
#: Computed at runtime from whatever ``*_feat`` columns the source panel
#: exposes, so this stays in sync if the closure panel's feature set changes.


# ---------------------------------------------------------------------------
# CCN normalization (the join-key contract)
# ---------------------------------------------------------------------------

def normalize_ccn(value: Hashable) -> str | float:
    """Normalize any CCN representation to a 6-char zero-padded string.

    Handles int (``11300``), numeric string (``"11300"``), already-padded
    string (``"011300"``), and NaN/empty. Returns ``np.nan`` for missing.

    This is the single source of truth for the CCN join key. Both the HCRIS
    panel (``pn`` as int64, leading zeros stripped) and the CMS quality
    datasets (``Facility ID`` as zero-padded string) flow through here.
    """
    # Catch NaN/None first — pd.isna covers float nan, None, pd.NA.
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    try:
        if pd.isna(value):
            return np.nan
    except (TypeError, ValueError):
        pass  # non-numeric / non-NA scalar; fall through to string handling
    s = str(value).strip()
    if s == "" or s.lower() in SUPPRESSION_TOKENS:
        return np.nan
    try:
        # int() handles leading zeros ("011300" -> 11300) and any stray
        # whitespace; then zfill(6) restores canonical form.
        return f"{int(s):06d}"
    except (ValueError, TypeError):
        # Non-numeric CCN (should not occur for CMS hospitals) — return as-is
        # upper-stripped rather than fabricating a key.
        return s.zfill(6) if len(s) <= 6 else s


# ---------------------------------------------------------------------------
# CAH universe
# ---------------------------------------------------------------------------

#: Columns retained from Hospital General Information as CAH structural data.
_HGI_KEEP: tuple[str, ...] = (
    "Facility ID",
    "Facility Name",
    "State",
    "County/Parish",
    "Hospital Ownership",
    "Emergency Services",
    "Hospital Type",
)


def load_cah_universe(cms_dir: Path | None = None) -> pd.DataFrame:
    """Load the CAH universe from Hospital General Information.

    Returns one row per CAH with a normalized ``ccn`` key. Columns:
    ``ccn``, ``facility_name``, ``state``, ``county``, ``ownership``,
    ``emergency_services``.
    """
    path = cms_dir / "Hospital_General_Information.csv" if cms_dir else get_cms_quality_path(
        "Hospital_General_Information.csv"
    )
    gen = pd.read_csv(path, dtype=str, usecols=list(_HGI_KEEP))
    cah = gen[gen["Hospital Type"] == "Critical Access Hospitals"].copy()

    universe = pd.DataFrame(
        {
            "ccn": cah["Facility ID"].map(normalize_ccn),
            "facility_name": cah["Facility Name"].str.strip(),
            "state": cah["State"].str.strip(),
            "county": cah["County/Parish"].str.strip(),
            "ownership": cah["Hospital Ownership"].str.strip(),
            "emergency_services": cah["Emergency Services"].str.strip(),
        }
    )
    universe = universe.drop_duplicates(subset=["ccn"]).reset_index(drop=True)
    log.info(
        "CAH universe loaded: %d hospitals (Hospital Type = Critical Access Hospitals)",
        len(universe),
    )
    return universe


# ---------------------------------------------------------------------------
# Outcome — Hybrid_HWR
# ---------------------------------------------------------------------------

def _parse_score(value: Hashable) -> float:
    """Parse a CMS score cell to float, returning NaN for suppression tokens."""
    if value is None:
        return np.nan
    s = str(value).strip()
    if s == "" or s.lower() in SUPPRESSION_TOKENS:
        return np.nan
    try:
        return float(s)
    except (ValueError, TypeError):
        return np.nan


def _parse_iso_date(value: Hashable) -> str:
    """Coerce a date cell to an ISO ``YYYY-MM-DD`` string when possible.

    The CMS quality CSVs use inconsistent date formats (``Start Date`` is
    ISO ``2023-07-01`` while ``End Date`` is US ``06/30/2024``). This helper
    normalizes both for provenance.
    """
    if value is None:
        return ""
    s = str(value).strip()
    if s == "" or s.lower() in SUPPRESSION_TOKENS:
        return ""
    for fmt in ("%Y-%m-%d", "%m/%d/%Y"):
        try:
            return pd.to_datetime(s, format=fmt).strftime("%Y-%m-%d")
        except (ValueError, TypeError):
            continue
    # Last resort: let pandas guess.
    try:
        return pd.to_datetime(s).strftime("%Y-%m-%d")
    except (ValueError, TypeError):
        return s


def load_outcome_hwr(cms_dir: Path | None = None) -> pd.DataFrame:
    """Load the Hybrid_HWR outcome for all hospitals (long -> one row per facility).

    Returns columns: ``ccn``, ``hybrid_hwr`` (float, NaN where suppressed),
    ``hybrid_hwr_denominator`` (float, NaN where not reported),
    ``hybrid_hwr_footnote`` (raw string for audit),
    ``outcome_start_date``, ``outcome_end_date`` (ISO provenance).
    """
    path = (
        cms_dir / "Unplanned_Hospital_Visits-Hospital.csv"
        if cms_dir
        else get_cms_quality_path("Unplanned_Hospital_Visits-Hospital.csv")
    )
    raw = pd.read_csv(path, dtype=str)
    hwr = raw[raw["Measure ID"] == config.CAH_QUALITY_OUTCOME_MEASURE].copy()
    if hwr.empty:
        raise RuntimeError(
            f"Measure '{config.CAH_QUALITY_OUTCOME_MEASURE}' not found in {path.name}"
        )

    out = pd.DataFrame(
        {
            "ccn": hwr["Facility ID"].map(normalize_ccn),
            "hybrid_hwr": hwr["Score"].map(_parse_score),
            "hybrid_hwr_denominator": hwr["Denominator"].map(_parse_score),
            "hybrid_hwr_footnote": hwr["Footnote"].fillna("").astype(str),
            "outcome_start_date": hwr["Start Date"].map(_parse_iso_date),
            "outcome_end_date": hwr["End Date"].map(_parse_iso_date),
        }
    )
    n_valid = out["hybrid_hwr"].notna().sum()
    log.info(
        "Hybrid_HWR loaded: %d facilities, %d with a valid (non-suppressed) score (%.1f%%)",
        len(out),
        n_valid,
        100 * n_valid / max(len(out), 1),
    )
    return out


# ---------------------------------------------------------------------------
# Features — HCRIS financials at the safe feature year
# ---------------------------------------------------------------------------

def _detect_feat_columns(panel: pd.DataFrame) -> list[str]:
    """Return the ``*_feat`` columns exposed by the closure panel.

    Computed at runtime so this module stays in sync if the closure panel's
    feature set changes. A defensive check excludes any column whose name
    contains an outcome token (should be impossible given the ``_feat``
    suffix convention, but cheap to enforce).
    """
    feats = [c for c in panel.columns if c.endswith("_feat")]
    leaked = [
        c for c in feats
        if any(tok in c.lower() for tok in OUTCOME_FORBIDDEN_TOKENS)
    ]
    if leaked:
        raise RuntimeError(
            f"Refusing to import outcome-contaminated feature columns from the "
            f"closure panel: {leaked}"
        )
    return feats


def load_hcris_features_for_cahs(
    cah_universe: pd.DataFrame,
    closure_panel_path: Path | None = None,
) -> pd.DataFrame:
    """Load leakage-safe HCRIS features for CAHs at the safe feature year.

    Selects, per CAH, the most recent settled HCRIS year at or before
    :data:`config.OUTCOME_FEATURE_YEAR_CUTOFF`. This enforces the
    cross-sectional leakage guard: the feature year's claims window must
    precede the Hybrid_HWR outcome window (Jul 2024 – Jun 2025).

    Returns one row per CAH ``ccn`` with ``feature_year`` and all ``*_feat``
    columns from the closure panel. CAHs absent from the closure panel are
    omitted (logged).
    """
    if closure_panel_path is None:
        closure_panel_path = config.DATA_PROCESSED_DIR / "hospital_year_panel.parquet"
    panel = pd.read_parquet(closure_panel_path)

    feat_cols = _detect_feat_columns(panel)
    panel = panel[["pn", "ayear", "settled", *feat_cols]].copy()
    panel["ccn"] = panel["pn"].map(normalize_ccn)
    panel = panel.dropna(subset=["ccn"])

    # Restrict to the CAH universe, then to settled years at or before cutoff.
    cah_ccns = set(cah_universe["ccn"])
    panel = panel[panel["ccn"].isin(cah_ccns)]
    eligible = panel[(panel["settled"] == 1) & (panel["ayear"] <= config.OUTCOME_FEATURE_YEAR_CUTOFF)]

    # Most recent eligible year per CAH. ``nlargest``/``last`` after a stable
    # sort gives a deterministic pick when (ccn, ayear) is unique.
    eligible = eligible.sort_values(["ccn", "ayear"])
    chosen = eligible.drop_duplicates(subset=["ccn"], keep="last")

    chosen = chosen.rename(columns={"ayear": "feature_year"})
    keep = ["ccn", "feature_year", *feat_cols]
    chosen = chosen[keep].reset_index(drop=True)

    log.info(
        "HCRIS features selected for %d CAHs (most recent settled year <= %d). "
        "Feature-year distribution:\n%s",
        len(chosen),
        config.OUTCOME_FEATURE_YEAR_CUTOFF,
        chosen["feature_year"].value_counts().sort_index().to_string(),
    )
    return chosen


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def build_quality_panel(
    out_path: Path | None = None,
    *,
    cms_dir: Path | None = None,
    closure_panel_path: Path | None = None,
) -> pd.DataFrame:
    """Build the CAH quality analysis panel end to end.

    Steps:
      1. Load the CAH universe (1,378 CAHs from Hospital General Information).
      2. Load Hybrid_HWR outcome (one row per facility).
      3. Load leakage-safe HCRIS features at the safe feature year.
      4. Left-join outcome and features onto the universe (one row per CAH).
      5. Enforce invariants (unique ccn; no outcome tokens in features;
         feature_year <= cutoff).
      6. Write to ``out_path`` (Parquet) plus a provenance JSON.
    """
    if out_path is None:
        out_path = config.CAH_QUALITY_PANEL_PATH

    universe = load_cah_universe(cms_dir)
    outcome = load_outcome_hwr(cms_dir)
    features = load_hcris_features_for_cahs(universe, closure_panel_path)

    # Left-join onto the universe so EVERY CAH appears once, even if the
    # outcome is suppressed or HCRIS features are missing. This preserves
    # the denominator for the coverage / representativeness analysis.
    df = universe.merge(outcome, on="ccn", how="left")
    n_with_outcome = df["hybrid_hwr"].notna().sum()
    log.info(
        "Outcome joined: %d / %d CAHs have a valid Hybrid_HWR (%.1f%%)",
        n_with_outcome, len(df), 100 * n_with_outcome / max(len(df), 1),
    )

    df = df.merge(features, on="ccn", how="left")
    n_with_features = df["feature_year"].notna().sum()
    log.info(
        "Features joined: %d / %d CAHs have HCRIS features (%.1f%%)",
        n_with_features, len(df), 100 * n_with_features / max(len(df), 1),
    )

    # Outcome-reported flag — useful for the representativeness analysis and
    # a clean way to model missingness without the raw outcome value.
    df["outcome_reported"] = df["hybrid_hwr"].notna().astype(int)

    # ---- Invariant enforcement ------------------------------------------------
    _enforce_invariants(df)

    # Stable, readable column order.
    front = [
        "ccn", "facility_name", "state", "county", "ownership",
        "emergency_services", "feature_year",
        "hybrid_hwr", "hybrid_hwr_denominator", "hybrid_hwr_footnote",
        "outcome_reported", "outcome_start_date", "outcome_end_date",
    ]
    feat_cols = [c for c in df.columns if c.endswith("_feat")]
    others = [c for c in df.columns if c not in front and c not in feat_cols]
    df = df[front + feat_cols + others]

    # ---- Write ----------------------------------------------------------------
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    log.info("CAH quality panel written → %s (%d rows, %d cols)", out_path, len(df), df.shape[1])

    _write_provenance(df, out_path, n_with_outcome, n_with_features)
    return df


def _enforce_invariants(df: pd.DataFrame) -> None:
    """Assert the panel's leakage / structure invariants. Raises on violation."""
    # L7 analog: one row per ccn.
    dups = df["ccn"].duplicated().sum()
    if dups:
        raise RuntimeError(f"Duplicate ccn rows in CAH quality panel: {dups}")

    # L3/L5 analog: no outcome-derived feature columns.
    feat_cols = [c for c in df.columns if c.endswith("_feat")]
    leaked = [
        c for c in feat_cols
        if any(tok in c.lower() for tok in OUTCOME_FORBIDDEN_TOKENS)
    ]
    if leaked:
        raise RuntimeError(f"Outcome-derived feature columns detected: {leaked}")

    # L1 analog: feature_year must not exceed the cutoff (no future data
    # relative to the outcome's claims window).
    bad_years = df[df["feature_year"].notna() & (df["feature_year"] > config.OUTCOME_FEATURE_YEAR_CUTOFF)]
    if not bad_years.empty:
        raise RuntimeError(
            f"{len(bad_years)} rows have feature_year > cutoff "
            f"({config.OUTCOME_FEATURE_YEAR_CUTOFF}) — leakage guard violated"
        )

    # CCN canonical form: either 6-digit numeric (standard CMS Certification
    # Number) or 5-digit numeric + "F" suffix (CMS sub-unit / swing-bed ID,
    # e.g. "01014F"). Both forms are legitimate; what matters is that the
    # value is canonical (zero-padded to 6) and not a stripped/leading-zero-
    # corrupted key. The CAH universe contains only the 6-digit numeric form,
    # but we accept both so the invariant generalizes if this panel is ever
    # extended beyond CAHs.
    ccn_re = r"^\d{6}$|^\d{5}F$"
    malformed = df[~df["ccn"].astype(str).str.match(ccn_re, na=False)]
    if not malformed.empty:
        raise RuntimeError(
            f"{len(malformed)} rows have non-canonical ccn values; "
            f"examples: {malformed['ccn'].head(5).tolist()}"
        )


def _write_provenance(
    df: pd.DataFrame,
    panel_path: Path,
    n_with_outcome: int,
    n_with_features: int,
) -> None:
    """Write a JSON provenance file next to the panel."""
    feat_cols = [c for c in df.columns if c.endswith("_feat")]
    prov = {
        "panel_path": str(panel_path),
        "n_rows": int(len(df)),
        "n_cah_universe": int(len(df)),
        "n_with_outcome": int(n_with_outcome),
        "pct_with_outcome": round(100 * n_with_outcome / max(len(df), 1), 2),
        "n_with_features": int(n_with_features),
        "pct_with_features": round(100 * n_with_features / max(len(df), 1), 2),
        "outcome_measure": config.CAH_QUALITY_OUTCOME_MEASURE,
        "outcome_window": {
            "start": str(df["outcome_start_date"].dropna().iloc[0]) if df["outcome_start_date"].notna().any() else None,
            "end": str(df["outcome_end_date"].dropna().iloc[0]) if df["outcome_end_date"].notna().any() else None,
        },
        "feature_year_cutoff": config.OUTCOME_FEATURE_YEAR_CUTOFF,
        "feature_year_distribution": {
            int(y): int(c)
            for y, c in df["feature_year"].value_counts().sort_index().items()
        },
        "feature_columns": feat_cols,
        "scope": "cross-sectional (single CMS PDC refresh); scaffolded for longitudinal NBER snapshots",
    }
    prov_path = panel_path.with_suffix(".provenance.json")
    with open(prov_path, "w", encoding="utf-8") as fh:
        json.dump(prov, fh, indent=2)
    log.info("Provenance written → %s", prov_path)


if __name__ == "__main__":  # pragma: no cover
    panel = build_quality_panel()
    print(panel.head())
    print(f"\nFinal panel: {panel.shape[0]} rows x {panel.shape[1]} cols")
