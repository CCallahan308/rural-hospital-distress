"""Unit tests for the CAH Quality Profile peer-matching + narrative layer.

Synthetic-data tests for the methodology, plus a smoke test on the real
panel. Mirrors the style of ``test_cah_quality_panel.py``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config
from src.profiles.narrative import (
    hcahps_bottom_line,
    methodology_block,
    readmission_bottom_line,
    reporting_completeness_line,
)
from src.profiles.peer_matching import (
    find_peers,
    load_universe_with_all_quality,
    percentile_rank,
    summarize_top_performers,
)

# ---------------------------------------------------------------------------
# Synthetic universe for matching tests
# ---------------------------------------------------------------------------

def _make_synthetic_universe(n: int = 60, seed: int = 42) -> pd.DataFrame:
    """A small CAH universe with known structure for matching tests.

    CCN 000001 is the "target"; CCNs 000002-000010 are deliberately similar
    (same ownership, similar occupancy/margin); CCNs 000011+ are dissimilar.
    """
    rng = np.random.default_rng(seed)
    rows = []
    # Target + 9 near-peers (similar profile).
    for i in range(10):
        rows.append({
            "ccn": f"{i:06d}",
            "facility_name": f"Hospital {i}",
            "state": "NE", "county": "X", "ownership": "Non-profit",
            "beds_feat": 25.0,
            "occupancy_rate_feat": 0.20 + rng.normal(0, 0.01),
            "operating_margin_feat": -0.05 + rng.normal(0, 0.01),
            "medicare_medicaid_charge_share_feat": 0.45 + rng.normal(0, 0.01),
            "hybrid_hwr": 14.8 + rng.normal(0, 0.1),
            "hcahps_star": float(rng.integers(3, 5)),
            "hybrid_hwm": 4.0 + rng.normal(0, 0.05),
            "census_region": "Midwest",
        })
    # 50 dissimilar CAHs (different region, different profile).
    for i in range(10, n):
        rows.append({
            "ccn": f"{i:06d}",
            "facility_name": f"Hospital {i}",
            "state": "TX", "county": "Y", "ownership": "Government",
            "beds_feat": 10.0,
            "occupancy_rate_feat": 0.05 + rng.normal(0, 0.02),
            "operating_margin_feat": -0.30 + rng.normal(0, 0.05),
            "medicare_medicaid_charge_share_feat": 0.70 + rng.normal(0, 0.05),
            "hybrid_hwr": 15.5 + rng.normal(0, 0.1),
            "hcahps_star": float(rng.integers(2, 4)),
            "hybrid_hwm": 4.5 + rng.normal(0, 0.05),
            "census_region": "South",
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 1. Peer matching
# ---------------------------------------------------------------------------

class TestFindPeers:
    def test_excludes_self_from_peer_set(self):
        u = _make_synthetic_universe()
        peers, _ = find_peers("000000", u, k=10)
        assert "000000" not in set(peers["ccn"])

    def test_returns_requested_k(self):
        u = _make_synthetic_universe(n=60)
        peers, _ = find_peers("000000", u, k=15)
        assert len(peers) == 15

    def test_similar_hospitals_ranked_above_dissimilar(self):
        """The 9 deliberately-similar peers should dominate the top-10 list."""
        u = _make_synthetic_universe()
        peers, _ = find_peers("000000", u, k=20)
        top_ccns = set(peers.head(10)["ccn"])
        similar_ccns = {f"{i:06d}" for i in range(1, 10)}
        # At least 8 of the top 10 should be from the similar group.
        assert len(top_ccns & similar_ccns) >= 8

    def test_unknown_ccn_raises(self):
        u = _make_synthetic_universe()
        with pytest.raises(KeyError, match="not found"):
            find_peers("999999", u, k=5)

    def test_distance_column_present_and_sorted(self):
        u = _make_synthetic_universe()
        peers, _ = find_peers("000000", u, k=10)
        assert "distance" in peers.columns
        # Distances should be non-decreasing (sorted ascending).
        d = peers["distance"].to_numpy()
        assert np.all(np.diff(d) >= -1e-9)


# ---------------------------------------------------------------------------
# 2. Percentile rank
# ---------------------------------------------------------------------------

class TestPercentileRank:
    def test_minimum_value_is_zero_percentile(self):
        peers = np.array([10.0, 11.0, 12.0, 13.0])
        assert percentile_rank(10.0, peers) == 0.0

    def test_maximum_value_is_100_percentile(self):
        peers = np.array([10.0, 11.0, 12.0, 13.0])
        # value of 13: 3 of 4 peers are lower → 75% (strictly-less-than defn).
        assert percentile_rank(13.0, peers) == 75.0

    def test_value_above_all_peers(self):
        peers = np.array([10.0, 11.0, 12.0])
        assert percentile_rank(99.0, peers) == 100.0

    def test_nan_value_returns_nan(self):
        peers = np.array([10.0, 11.0, 12.0])
        assert np.isnan(percentile_rank(float("nan"), peers))

    def test_all_nan_peers_returns_nan(self):
        peers = np.array([np.nan, np.nan])
        assert np.isnan(percentile_rank(10.0, peers))


# ---------------------------------------------------------------------------
# 3. Top-performer summary
# ---------------------------------------------------------------------------

class TestSummarizeTopPerformers:
    def test_returns_top_quartile_mean(self):
        # 8 peers with readmission 14.0-14.7; top quartile (lowest 25%) = 2 lowest.
        peers = pd.DataFrame({
            "hybrid_hwr": [14.0, 14.1, 14.4, 14.5, 14.6, 14.7, 15.0, 15.2],
            "operating_margin_feat": [-0.01, -0.02, -0.05, -0.06, -0.07, -0.08, -0.10, -0.12],
        })
        s = summarize_top_performers(peers, outcome_col="hybrid_hwr", top_q=0.25)
        assert s["n"] == 2
        assert s["mean_outcome"] == pytest.approx(14.05, abs=0.01)
        # Top performers should have the best (least negative) margins.
        assert s["operating_margin_feat"] == pytest.approx(-0.015, abs=0.005)

    def test_empty_peer_set(self):
        peers = pd.DataFrame({"hybrid_hwr": [], "operating_margin_feat": []})
        s = summarize_top_performers(peers, outcome_col="hybrid_hwr")
        assert s["n"] == 0


# ---------------------------------------------------------------------------
# 4. Narrative rules
# ---------------------------------------------------------------------------

class TestNarratives:
    def test_readmission_low_percentile_is_strong(self):
        msg = readmission_bottom_line(14.5, 10.0, 50, 5, 15.0)
        assert "better-performing" in msg.lower()
        assert "14.5" in msg

    def test_readmission_high_percentile_is_board_focus(self):
        msg = readmission_bottom_line(15.7, 95.0, 50, 47, 15.0)
        assert "board focus" in msg.lower()

    def test_readmission_nan_value_handled(self):
        msg = readmission_bottom_line(float("nan"), float("nan"), 50, 0, 15.0)
        assert "does not report" in msg.lower()

    def test_hcahps_handles_missing_star(self):
        msg = hcahps_bottom_line(float("nan"), 3.0, 10)
        assert "does not" in msg.lower() or "not" in msg.lower()

    def test_methodology_includes_representativeness_pointer(self):
        msg = methodology_block(50, ["occupancy", "margin"], 1107, 1378, "July 2024 to June 2025")
        assert "REPRESENTATIVENESS_REVIEW" in msg
        assert "1107" in msg
        assert "July 2024 to June 2025" in msg

    def test_reporting_completeness_line(self):
        assert reporting_completeness_line(3) == "3 of 3 key quality measures reported to CMS this refresh"
        assert reporting_completeness_line(1) == "1 of 3 key quality measures reported to CMS this refresh"


# ---------------------------------------------------------------------------
# 5. Real-data smoke test
# ---------------------------------------------------------------------------

@pytest.fixture
def real_data_present():
    if not config.CAH_QUALITY_PANEL_PATH.exists():
        pytest.skip("CAH quality panel not present")


class TestRealData:
    def test_universe_loads_with_expected_coverage(self, real_data_present):
        u = load_universe_with_all_quality()
        # 1,378 CAHs ± a little for refresh drift.
        assert 1300 <= len(u) <= 1450
        # HCAHPS column should exist (may be mostly NaN — ~25% coverage).
        assert "hcahps_star" in u.columns
        assert "hybrid_hwm" in u.columns
        assert u["hybrid_hwr"].notna().sum() > 1000  # ~80% coverage

    def test_beatrice_peer_set_is_sensible(self, real_data_present):
        """Beatrice (CCN 281364) should find non-profit peers, not government ones."""
        u = load_universe_with_all_quality()
        peers, target = find_peers("281364", u, k=20)
        target_ownership = target.iloc[0]["ownership"]
        # Most peers should share Beatrice's ownership.
        same_ownership = (peers["ownership"] == target_ownership).mean()
        assert same_ownership > 0.7

    def test_regions_follow_the_census_bureau(self, real_data_present):
        """The table this module had before put Alabama in the Northeast."""
        u = load_universe_with_all_quality().groupby("state")["census_region"].unique()
        assert list(u["AL"]) == ["South"]
        assert list(u["NE"]) == ["Midwest"]
        assert list(u["CA"]) == ["West"]
        assert list(u["NY"]) == ["Northeast"]
