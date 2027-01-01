"""Test the fairness slicing module."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation.fairness import (
    add_payer_mix_quartile,
    compute_slices,
    surface_disparity,
)
from src.features.geography import add_bed_size_tier, add_geography, ccn_to_state
from src.modeling.data_prep import ownership_category


class TestFairnessSlicing:
    """Test that fairness slices compute correctly."""

    def _make_synthetic(self, n=500, seed=42):
        """Create a synthetic prediction DataFrame for testing."""
        rng = np.random.RandomState(seed)
        df = pd.DataFrame({
            "pn": rng.randint(10000, 60000, n).astype(str),
            "y_true": rng.binomial(1, 0.05, n),
            "y_prob_calibrated": rng.beta(1, 50, n),
            "beds_feat": rng.randint(5, 200, n).astype(float),
            "ownership_type_feat": rng.choice([1, 2, 4, 8, 10], n).astype(float),
            "medicare_medicaid_charge_share_feat": rng.uniform(0.3, 0.9, n),
        })
        df = add_geography(df, ccn_col="pn")
        df = add_bed_size_tier(df, beds_col="beds_feat")
        df = add_payer_mix_quartile(df)
        return df

    def test_compute_slices_returns_dataframe(self):
        """compute_slices should return a non-empty DataFrame."""
        df = self._make_synthetic()
        base_rate = df["y_true"].mean()
        slices = compute_slices(
            df, y_true_col="y_true", y_prob_col="y_prob_calibrated",
            base_rate=base_rate)
        assert isinstance(slices, pd.DataFrame)
        assert len(slices) > 0

    def test_slices_have_required_columns(self):
        """Each slice row should have the expected metric columns."""
        df = self._make_synthetic()
        slices = compute_slices(df, "y_true", "y_prob_calibrated")
        required = {"slice_col", "slice_value", "n", "n_positive",
                    "base_rate_slice", "mean_predicted", "calibration_gap"}
        assert required.issubset(set(slices.columns)), \
            f"Missing columns: {required - set(slices.columns)}"

    def test_payer_mix_quartile(self):
        """add_payer_mix_quartile should create a 4-level categorical."""
        df = self._make_synthetic()
        assert "payer_mix_quartile" in df.columns
        assert df["payer_mix_quartile"].nunique() <= 4
        # Labels are categorical strings (Q1, Q2, Q3, Q4)
        unique_labels = set(df["payer_mix_quartile"].dropna().astype(str).unique())
        assert len(unique_labels) <= 4

    def test_surface_disparity(self):
        """surface_disparity should return ranked slices."""
        df = self._make_synthetic()
        base_rate = df["y_true"].mean()
        slices = compute_slices(df, "y_true", "y_prob_calibrated",
                                base_rate=base_rate)
        disparities = surface_disparity(slices)
        assert isinstance(disparities, pd.DataFrame)
        if len(disparities) > 1:
            # Should be sorted by calibration gap (descending absolute)
            gaps = disparities["calibration_gap"].abs().values
            assert all(gaps[i] >= gaps[i+1] for i in range(len(gaps) - 1)), \
                "Disparities not sorted by absolute calibration gap"

    def test_geography_added(self):
        """add_geography should add census_region column."""
        df = self._make_synthetic(n=100)
        assert "census_region" in df.columns
        regions = df["census_region"].dropna().unique()
        assert len(regions) >= 1, "No census regions derived from CCN prefixes"


@pytest.mark.parametrize(("ccn", "state"), [
    (10007, "AL"),      # stored as an integer, so the leading zero is gone
    (50007, "CA"),
    ("100007", "FL"),
    (410001, "RI"),
    (440001, "TN"),
    (530002, "WY"),
    (670001, "TX"),     # second Texas range
    (999999, "Unknown"),
    (None, "Unknown"),
])
def test_ccn_to_state(ccn, state) -> None:
    """Prefixes 01-09 and 40 upwards used to map to the wrong state."""
    assert ccn_to_state(ccn) == state


@pytest.mark.parametrize(("code", "category"), [
    (2, "Nonprofit"), (3, "For-profit"), (6, "For-profit"), (7, "Federal"),
    (8, "Public"), (13, "Public"), (None, "Unknown"),
])
def test_ownership_category(code, category) -> None:
    """HCRIS type of control: 1-2 nonprofit, 3-6 proprietary, 7 federal, 8-13 public."""
    assert ownership_category(code) == category
