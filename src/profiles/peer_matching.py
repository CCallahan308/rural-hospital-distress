"""Peer matching for the CAH Quality Profile product.

The methodological core of the board-ready profile PDF. For any target CAH,
find its K most-similar peers nationally on a standardized-distance metric,
then compute percentile ranks and top-performer profiles.

**Why these features** (documented for the methodology page of the PDF):
Most CAHs sit at or near the 25-bed CAH cap, so bed count is near-useless
for peer matching within the CAH universe. We instead match on the
structural / financial features that drive readmission-vulnerable patient
populations and operating models:

  - ``occupancy_rate_feat`` — utilization / patient volume
  - ``operating_margin_feat`` — financial health
  - ``medicare_medicaid_charge_share_feat`` — payer mix (proxy for
    patient complexity and reimbursement pressure)
  - ``ownership`` — via one-hot (government vs non-profit vs district)
  - Census region — same-region bonus (catches labor markets, state
    Medicaid policy, rural demographics)

Distance is standardized Euclidean on the z-scored continuous features plus
a one-hot ownership component and a 0/1 region-mismatch penalty. Ownership
and region are categorical so they get discrete distance contributions
rather than being z-scored.

Deterministic, no random sampling. The target CAH is always excluded from
its own peer set.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.data.acquire_cms_quality import get_cms_quality_path
from src.features.build_cah_quality_panel import _parse_score, normalize_ccn
from src.utils import get_logger

log = get_logger(__name__)

#: Continuous features used for standardized-distance matching. All exist
#: in the cah_quality_panel.parquet (borrowed from the closure panel).
MATCH_CONTINUOUS_COLS: tuple[str, ...] = (
    "occupancy_rate_feat",
    "operating_margin_feat",
    "medicare_medicaid_charge_share_feat",
)

#: Categorical columns used in the distance via one-hot / mismatch penalty.
MATCH_CATEGORICAL_COLS: tuple[str, ...] = ("ownership",)

#: Bonus penalty added when a peer is in a different Census region than the
#: target. Calibrated to be roughly comparable to one std of the continuous
#: distance contribution. Tunable, but stable.
REGION_MISMATCH_PENALTY: float = 0.5

#: Features summarized for the "what top performers look like" panel.
TOP_PERFORMER_PROFILE_COLS: tuple[str, ...] = (
    "operating_margin_feat",
    "occupancy_rate_feat",
    "medicare_medicaid_charge_share_feat",
    "beds_feat",
)


# ---------------------------------------------------------------------------
# Universe loading (CAH panel + HCAHPS star + Hybrid_HWM mortality)
# ---------------------------------------------------------------------------

def load_universe_with_all_quality(
    panel_path: Path | None = None,
    cms_dir: Path | None = None,
) -> pd.DataFrame:
    """Load the CAH quality panel enriched with HCAHPS star and Hybrid_HWM mortality.

    Returns one row per CAH with:
      - all columns from ``cah_quality_panel.parquet`` (incl. ``hybrid_hwr``)
      - ``hcahps_star`` (1-5 or NaN where not reported / suppressed)
      - ``hybrid_hwm`` (risk-standardized mortality, or NaN)
      - ``census_region`` (derived from CCN prefix via add_geography)

    HCAHPS and Hybrid_HWM come from the raw CMS CSVs in
    ``data/raw/cms_quality/`` — they were downloaded by
    :func:`src.data.acquire_cms_quality.download_cms_quality` and are not in
    the panel because the panel was scoped to Hybrid_HWR only.
    """
    if panel_path is None:
        panel_path = config.CAH_QUALITY_PANEL_PATH
    panel = pd.read_parquet(panel_path)

    # --- HCAHPS summary star rating ----------------------------------------
    hcahps_path = (
        cms_dir / "HCAHPS-Hospital.csv" if cms_dir
        else get_cms_quality_path("HCAHPS-Hospital.csv")
    )
    hcahps = pd.read_csv(hcahps_path, dtype=str)
    star = hcahps[hcahps["HCAHPS Measure ID"] == "H_STAR_RATING"].copy()
    star = star[["Facility ID", "Patient Survey Star Rating"]].rename(
        columns={"Facility ID": "ccn", "Patient Survey Star Rating": "_star"}
    )
    star["ccn"] = star["ccn"].map(normalize_ccn)
    star["hcahps_star"] = star["_star"].map(_parse_score)
    star = star[["ccn", "hcahps_star"]]

    # --- Hybrid_HWM mortality ----------------------------------------------
    comp_path = (
        cms_dir / "Complications_and_Deaths-Hospital.csv" if cms_dir
        else get_cms_quality_path("Complications_and_Deaths-Hospital.csv")
    )
    comp = pd.read_csv(comp_path, dtype=str)
    hwm = comp[comp["Measure ID"] == "Hybrid_HWM"].copy()
    hwm = hwm[["Facility ID", "Score"]].rename(
        columns={"Facility ID": "ccn", "Score": "_hwm"}
    )
    hwm["ccn"] = hwm["ccn"].map(normalize_ccn)
    hwm["hybrid_hwm"] = hwm["_hwm"].map(_parse_score)
    hwm = hwm[["ccn", "hybrid_hwm"]]

    # --- Join + census region ----------------------------------------------
    df = panel.merge(star, on="ccn", how="left").merge(hwm, on="ccn", how="left")
    # Census region from CCN prefix (avoids importing geography's full add_geography
    # side-effects; the simple prefix→region map is enough for matching).
    df["census_region"] = df["ccn"].map(_ccn_to_census_region)

    log.info(
        "Universe loaded: %d CAHs | HWR reported %d | HCAHPS star %d | HWM %d",
        len(df), df["hybrid_hwr"].notna().sum(), df["hcahps_star"].notna().sum(),
        df["hybrid_hwm"].notna().sum(),
    )
    return df


# CMS state-code (CCN first 2 digits) → Census region. Mirrors the map in
# src/features/geography.py but kept local so this module is self-contained
# for the profile product.
_STATE_CODE_TO_REGION: dict[str, str] = {}
_REGION_MAP = {
    "Northeast": ["01", "02", "03", "04", "05", "06", "07", "08", "09", "10",
                  "11", "12", "13", "14", "15", "16", "17", "18", "19", "20",
                  "21", "22", "23", "24", "25", "33", "34", "36", "42", "44", "50"],
    "Midwest": ["26", "27", "28", "29", "30", "31", "32", "35", "37", "38",
                "39", "40", "41", "46", "47", "55"],
    "South": ["48", "49", "51", "52", "53", "54"],
    "West": ["43", "45", "56"],
    "Territory": ["60", "66", "72", "78"],
}
for region, codes in _REGION_MAP.items():
    for code in codes:
        _STATE_CODE_TO_REGION[code] = region


def _ccn_to_census_region(ccn: str) -> str:
    """Map a CCN's first 2 digits (state code) to a Census region label."""
    if not isinstance(ccn, str) or len(ccn) < 2:
        return "Unknown"
    return _STATE_CODE_TO_REGION.get(ccn[:2], "Unknown")


# ---------------------------------------------------------------------------
# Standardization + distance
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Standardizer:
    """Container for feature means/stds fit on a reference population."""

    means: dict[str, float]
    stds: dict[str, float]

    def transform(self, df: pd.DataFrame, cols: tuple[str, ...]) -> np.ndarray:
        """Return an (n, len(cols)) z-scored array; NaNs preserved."""
        out = np.full((len(df), len(cols)), np.nan, dtype=float)
        for j, c in enumerate(cols):
            mu = self.means[c]
            sd = self.stds[c]
            out[:, j] = (df[c].to_numpy(dtype=float) - mu) / sd if sd > 0 else 0.0
        return out


def fit_standardizer(df: pd.DataFrame, cols: tuple[str, ...]) -> Standardizer:
    """Fit means/stds on rows where ALL ``cols`` are non-NaN (complete cases).

    The standardizer is fit on the reporting subset (rows that will actually
    participate in peer matching), so the z-scores reflect the matched
    population, not the full universe.
    """
    complete = df.dropna(subset=list(cols))
    return Standardizer(
        means={c: float(complete[c].mean()) for c in cols},
        stds={c: float(complete[c].std(ddof=0)) for c in cols},
    )


def _impute_with_standardizer(
    z: np.ndarray, std: Standardizer, cols: tuple[str, ...]
) -> np.ndarray:
    """Replace NaN z-scores with 0 (the standardized mean).

    A peer missing ``occupancy`` is treated as average-occupancy for distance
    purposes. This is a deliberate choice over dropping the peer: dropping
    would systematically exclude the smallest CAHs (which have more missing
    HCRIS features), biasing the peer set. The methodology page notes this.
    """
    nan_mask = np.isnan(z)
    z[nan_mask] = 0.0
    return z


def find_peers(
    target_ccn: str,
    universe: pd.DataFrame,
    *,
    k: int = 50,
    continuous_cols: tuple[str, ...] = MATCH_CONTINUOUS_COLS,
    categorical_cols: tuple[str, ...] = MATCH_CATEGORICAL_COLS,
    region_penalty: float = REGION_MISMATCH_PENALTY,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Find the K most-similar CAHs to ``target_ccn`` in the universe.

    Returns
    -------
    (peer_df, target_row)
        ``peer_df``: the top-K peers sorted nearest-first, with a ``distance``
        column. The target itself is always excluded.
        ``target_row``: one-row DataFrame for the target (for convenience).

    Raises
    ------
    KeyError
        If the target CCN is not in the universe.
    """
    if target_ccn not in set(universe["ccn"]):
        raise KeyError(f"Target CCN {target_ccn} not found in universe")

    target_row = universe[universe["ccn"] == target_ccn].iloc[0]

    # Candidates = all CAHs except the target. (We do NOT restrict to outcome-
    # reporters here — a peer can be a valid structural match even if its own
    # HWR is suppressed. Percentile ranks below use only reporting peers.)
    candidates = universe[universe["ccn"] != target_ccn].copy()

    # Fit standardizer on complete cases across both populations combined,
    # so target and peers share a scale.
    std = fit_standardizer(universe, continuous_cols)

    # Z-score target + candidates, impute missing with the standardized mean.
    z_target = std.transform(pd.DataFrame([target_row]), continuous_cols)[0]
    z_target = _impute_with_standardizer(z_target, std, continuous_cols)
    z_cands = _impute_with_standardizer(
        std.transform(candidates, continuous_cols), std, continuous_cols
    )

    # Continuous distance: standardized Euclidean per row.
    cont_dist = np.sqrt(((z_cands - z_target) ** 2).sum(axis=1))

    # Categorical distance: +0.5 per mismatched category (ownership).
    cat_dist = np.zeros(len(candidates))
    for col in categorical_cols:
        target_val = target_row[col]
        cat_dist += (candidates[col].to_numpy() != target_val).astype(float) * 0.5

    # Region mismatch penalty.
    region_dist = (
        (candidates["census_region"].to_numpy() != target_row["census_region"])
        .astype(float) * region_penalty
    )

    total_dist = cont_dist + cat_dist + region_dist
    candidates = candidates.assign(distance=total_dist)
    candidates = candidates.sort_values("distance").head(k).reset_index(drop=True)

    return candidates, pd.DataFrame([target_row])


# ---------------------------------------------------------------------------
# Percentile ranks + top-performer profile
# ---------------------------------------------------------------------------

def percentile_rank(value: float, peer_values: np.ndarray | pd.Series) -> float:
    """Percentile rank of ``value`` within ``peer_values`` (0-100 scale).

    Returns the fraction of peer values strictly less than ``value``, times
    100. Higher percentile = the target ranks higher (worse on measures
    where higher is worse, e.g. readmission). NaN if value or all peers NaN.
    """
    v = float(value)
    peers = np.asarray(peer_values, dtype=float)
    peers = peers[~np.isnan(peers)]
    if np.isnan(v) or len(peers) == 0:
        return float("nan")
    return float((peers < v).sum() / len(peers) * 100.0)


def summarize_top_performers(
    peers: pd.DataFrame,
    *,
    outcome_col: str = "hybrid_hwr",
    top_q: float = 0.25,
    profile_cols: tuple[str, ...] = TOP_PERFORMER_PROFILE_COLS,
) -> dict:
    """Mean financial profile of the best-performing quartile of peers.

    "Best-performing" = lowest outcome (readmission / mortality are
    "lower is better"). Returns a dict of {feature: mean} for the profile
    columns, plus ``n`` and ``mean_outcome`` for the narrative.
    """
    reporting = peers[peers[outcome_col].notna()].copy()
    if len(reporting) == 0:
        return {"n": 0, "mean_outcome": float("nan")}
    cutoff = reporting[outcome_col].quantile(top_q)
    top = reporting[reporting[outcome_col] <= cutoff]
    out = {"n": int(len(top)), "mean_outcome": float(top[outcome_col].mean())}
    for c in profile_cols:
        if c in top.columns:
            out[c] = float(top[c].mean())
    return out
