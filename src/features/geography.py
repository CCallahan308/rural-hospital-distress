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

from src.utils import get_logger

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# CMS CCN prefix -> state (provider-of-services convention, 2-digit codes)
# ---------------------------------------------------------------------------
_CCN_STATE: dict[int, str] = {
    1: "AL", 2: "AK", 3: "AZ", 4: "AR", 5: "CA", 6: "CO", 7: "CT", 8: "DE",
    9: "DC", 10: "FL", 11: "GA", 12: "HI", 13: "ID", 14: "IL", 15: "IN",
    16: "IA", 17: "KS", 18: "KY", 19: "LA", 20: "ME", 21: "MD", 22: "MA",
    23: "MI", 24: "MN", 25: "MS", 26: "MO", 27: "MT", 28: "NE", 29: "NV",
    30: "NH", 31: "NJ", 32: "NM", 33: "NY", 34: "NC", 35: "ND", 36: "OH",
    37: "OK", 38: "OR", 39: "PA", 40: "RI", 41: "SC", 42: "SD", 43: "TN",
    44: "TX", 45: "UT", 46: "VT", 47: "VA", 48: "WA", 49: "WV", 50: "WI",
    51: "WY", 52: "PR", 53: "VI", 54: "GU", 55: "AS",
}


_STATE_REGION: dict[str, str] = {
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

    Returns ``"Unknown"`` if the prefix is not a recognised CMS code.
    """
    try:
        prefix = int(str(int(ccn))[:2])
    except (ValueError, TypeError):
        return "Unknown"
    return _CCN_STATE.get(prefix, "Unknown")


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
    prefix = out[ccn_col].apply(lambda x: int(str(int(x))[:2])
                                if pd.notna(x) else -1)
    out["state_code"] = prefix.map(_CCN_STATE).fillna("Unknown")
    out["census_region"] = out["state_code"].map(_STATE_REGION).fillna("Territory")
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
