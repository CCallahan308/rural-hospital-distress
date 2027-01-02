"""Geographic and subgroup-feature derivation from CCN prefix.

The processed HCRIS panel does not carry explicit state, Census region,
or RUCA columns. These are required for fairness/equity analysis
(Section 5.5). This module derives:

* ``state_code``  - 2-digit CMS state code from the CCN prefix.
* ``state_name``  - human-readable state name.
* ``census_region`` - Northeast / Midwest / South / West (Census Bureau).
* ``bed_size_tier`` - Small / Medium / Large from staffed beds.

Only used for *analysis/slicing*, never as model features (would be
near-perfect proxies for the label-derived rurality filter).
"""

from __future__ import annotations

import pandas as pd

from src.data.entity_resolution import CMS_STATE_CODES
from src.utils import get_logger

log = get_logger(__name__)


STATE_TO_REGION: dict[str, str] = {
    # Northeast
    **{s: "Northeast" for s in [
        "CT", "ME", "MA", "NH", "RI", "VT", "NJ", "NY", "PA"]},
    # Midwest
    **{s: "Midwest" for s in [
        "IL", "IN", "MI", "OH", "WI", "IA", "KS", "MN", "MO", "NE",
        "ND", "SD"]},
    # South
    **{s: "South" for s in [
        "DE", "FL", "GA", "MD", "NC", "SC", "VA", "DC", "WV", "AL",
        "KY", "MS", "TN", "AR", "LA", "OK", "TX"]},
    # West
    **{s: "West" for s in [
        "AZ", "CO", "ID", "MT", "NV", "NM", "UT", "WY", "AK", "CA",
        "HI", "OR", "WA"]},
}


def ccn_to_state(ccn) -> str:
    """Map a CCN (int or numeric str) to its 2-letter state code.

    The panel stores CCNs as integers, so the leading zero of 01-09 is restored.

    Returns ``"Unknown"`` if the prefix is not a recognised CMS code.
    """
    try:
        prefix = f"{int(ccn):06d}"[:2]
    except (ValueError, TypeError):
        return "Unknown"
    return CMS_STATE_CODES.get(prefix, "Unknown")


def add_geography(df: pd.DataFrame, *, ccn_col: str = "pn") -> pd.DataFrame:
    """Add ``state_code`` and ``census_region`` columns (in place copy).

    Parameters
    ----------
    df:
        Panel or evaluation DataFrame with a CCN column.
    ccn_col:
        Name of the CCN column (default ``pn``).

    Returns
    -------
    A shallow copy of *df* with the added columns.
    """
    out = df.copy()
    out["state_code"] = out[ccn_col].map(ccn_to_state)
    out["census_region"] = out["state_code"].map(STATE_TO_REGION).fillna("Territory")
    log.info("Added geography: %d regions, top region=%s",
             out["census_region"].nunique(),
             out["census_region"].value_counts().index[0])
    return out


def add_bed_size_tier(
    df: pd.DataFrame,
    *,
    beds_col: str = "beds_feat",
    bins: tuple[float, float, float] = (0, 25, 75),
) -> pd.DataFrame:
    """Categorise hospitals by staffed-bed size.

    Tiers (Sheps cohort medians inform these cuts):
      * Small  : <= 25 beds  (matches Sheps median ~25)
      * Medium : 26-75 beds  (75th-pct ~44; upper bound generous)
      * Large  : > 75 beds   (up to the 150-bed rural ceiling)
    """
    out = df.copy()

    def _tier(b):
        if pd.isna(b):
            return "Unknown"
        if b <= bins[1]:
            return "Small (<=25)"
        if b <= bins[2]:
            return "Medium (26-75)"
        return "Large (>75)"
    out["bed_size_tier"] = out[beds_col].apply(_tier)
    return out


def add_ownership_category(df: pd.DataFrame) -> pd.DataFrame:
    """Add a coarse ``ownership_category`` column from ``ownership_type_feat``."""
    from src.modeling.data_prep import ownership_category
    out = df.copy()
    out["ownership_category"] = out["ownership_type_feat"].apply(ownership_category)
    return out
