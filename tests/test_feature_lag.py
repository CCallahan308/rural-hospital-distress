"""Unit tests for the mandatory t-1 feature-lag logic and target construction.

These tests validate the three leakage-prevention requirements from Phase 2b:
  1. Feature lags are correctly applied (features for prediction year t
     come from year <= t-1).
  2. No future information appears in feature columns.
  3. The binary classification target window is correctly computed.

All tests use self-contained synthetic data so they run fast and are
deterministic (no dependency on the full HCRIS download). The full-panel
leakage verification also lives in ``verify_leakage.py`` at the repo root.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src import config
from src.features.build_panel import (
    FEATURE_COLUMNS,
    apply_feature_lag,
    build_targets,
    mark_settlement_status,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_synthetic_panel() -> pd.DataFrame:
    """Create a small synthetic hospital-year panel for testing.

    Two hospitals (A, B) across years 2017-2022, all settled. Hospital A
    closes in 2021; hospital B never closes (last observed 2022).
    """
    rows = []
    for ccn, close_yr in [("A", 2021), ("B", None)]:
        for yr in range(2017, 2023):
            rows.append({
                "pn": ccn,
                "ayear": yr,
                "operating_margin": float(yr - 2017) * 0.1,  # 0.0..0.5
                "beds": 50.0,
                "flag_short": False,
                "flag_long": False,
                "closure_year": close_yr,
            })
    return pd.DataFrame(rows)


def _make_synthetic_panel_with_unsettled() -> pd.DataFrame:
    """Panel where year 2019 is unsettled for hospital A (flag_short)."""
    df = _make_synthetic_panel()
    df.loc[(df["pn"] == "A") & (df["ayear"] == 2019), "flag_short"] = True
    return df


# ---------------------------------------------------------------------------
# 1. Feature lag correctness
# ---------------------------------------------------------------------------

class TestFeatureLagCorrect:
    """Features for prediction year t come from year <= t-1."""

    def test_feature_at_t_equals_raw_at_t_minus_1(self) -> None:
        """The _feat value at year t must equal the raw value at year t-1."""
        df = _make_synthetic_panel()
        df = mark_settlement_status(df)
        result = apply_feature_lag(df, feature_cols=["operating_margin"], lag=1)

        # Hospital A, year 2020 -> feature should be 2019's value (0.2).
        a_2020 = result[(result["pn"] == "A") & (result["ayear"] == 2020)]
        assert a_2020["operating_margin_feat"].iloc[0] == pytest.approx(0.2)

        # Hospital A, year 2018 -> feature should be 2017's value (0.0).
        a_2018 = result[(result["pn"] == "A") & (result["ayear"] == 2018)]
        assert a_2018["operating_margin_feat"].iloc[0] == pytest.approx(0.0)

    def test_first_year_has_nan_feature(self) -> None:
        """The first observed year per hospital has no prior data -> NaN."""
        df = _make_synthetic_panel()
        df = mark_settlement_status(df)
        result = apply_feature_lag(df, feature_cols=["operating_margin"], lag=1)

        # 2017 is the first year for both hospitals.
        first_year = result[result["ayear"] == 2017]
        assert first_year["operating_margin_feat"].isna().all()

    def test_no_cross_entity_bleeding(self) -> None:
        """Lag must not leak data between different hospitals."""
        df = _make_synthetic_panel()
        df = mark_settlement_status(df)
        result = apply_feature_lag(df, feature_cols=["operating_margin"], lag=1)

        # Hospital B, year 2018 feature must come from B's 2017, never A.
        b_2018 = result[(result["pn"] == "B") & (result["ayear"] == 2018)]
        assert b_2018["operating_margin_feat"].iloc[0] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 2. No future information in features
# ---------------------------------------------------------------------------

class TestNoFutureInformation:
    """No feature for year t may contain data from year t or later."""

    def test_feature_excludes_current_year(self) -> None:
        """The _feat value at year t must NOT equal the raw value at t."""
        df = _make_synthetic_panel()
        df = mark_settlement_status(df)
        result = apply_feature_lag(df, feature_cols=["operating_margin"], lag=1)

        for _, r in result.iterrows():
            if pd.isna(r["operating_margin_feat"]):
                continue
            # feature must differ from current-year raw value (except by
            # coincidence when consecutive years are equal; here they are
            # strictly increasing so this is a valid check).
            assert r["operating_margin_feat"] != r["operating_margin"]

    def test_unsettlement_does_not_leak_missingness(self) -> None:
        """An unsettled year at t-1 must produce NaN at the t feature.

        This is the core anti-leakage rule for flag_short: recent data
        missingness must NOT become a predictive feature.
        """
        df = _make_synthetic_panel_with_unsettled()
        df = mark_settlement_status(df)
        result = apply_feature_lag(df, feature_cols=["operating_margin"], lag=1)

        # Hospital A, year 2019 is unsettled (flag_short=True).
        # Therefore Hospital A, year 2020 feature (which reads t-1=2019)
        # must be NaN.
        a_2020 = result[(result["pn"] == "A") & (result["ayear"] == 2020)]
        assert pd.isna(a_2020["operating_margin_feat"].iloc[0])

    def test_no_target_columns_in_features(self) -> None:
        """No feature column may be derived from a target/label column."""
        forbidden_tokens = (
            "closure_year", "closure_type", "event_time",
            "event_observed", "target_close", "target_label", "is_closer",
        )
        for col in FEATURE_COLUMNS:
            assert not any(tok in col for tok in forbidden_tokens), (
                f"Feature column '{col}' appears target-derived."
            )


# ---------------------------------------------------------------------------
# 3. Binary target window correctness
# ---------------------------------------------------------------------------

class TestBinaryTargetWindow:
    """target_close_within_k is 1 iff the event falls in [t+1, t+K]."""

    def test_target_positive_within_window(self) -> None:
        """Hospital A closes in 2021; year 2019 (t) -> window 2020-2021 -> 1."""
        df = _make_synthetic_panel()
        df = mark_settlement_status(df)
        result = build_targets(df, horizon=2)

        a_2019 = result[(result["pn"] == "A") & (result["ayear"] == 2019)]
        # 2021 is within [2020, 2021] -> positive.
        assert a_2019["target_close_within_k"].iloc[0] == 1

    def test_target_negative_outside_window(self) -> None:
        """Hospital A closes in 2021; year 2017 (t) -> window 2018-2019 -> 0."""
        df = _make_synthetic_panel()
        df = mark_settlement_status(df)
        result = build_targets(df, horizon=2)

        a_2017 = result[(result["pn"] == "A") & (result["ayear"] == 2017)]
        # 2021 is outside [2018, 2019] -> negative.
        assert a_2017["target_close_within_k"].iloc[0] == 0

    def test_never_close_hospital_is_negative(self) -> None:
        """Hospital B never closes -> all labelable targets are 0."""
        df = _make_synthetic_panel()
        df = mark_settlement_status(df)
        result = build_targets(df, horizon=2)

        b_rows = result[result["pn"] == "B"]
        # B never closes; every labelable target must be 0.
        labelable = b_rows.dropna(subset=["target_close_within_k"])
        assert (labelable["target_close_within_k"] == 0).all()

    def test_administrative_censoring_is_nan(self) -> None:
        """Years whose t+1..t+K window exceeds the last observed year are NaN."""
        df = _make_synthetic_panel()
        df = mark_settlement_status(df)
        result = build_targets(df, horizon=2)

        # Hospital B's last year is 2022. Year 2021 -> window 2022-2023;
        # 2023 > last observed (2022), so target is NaN (admin. censored).
        b_2021 = result[(result["pn"] == "B") & (result["ayear"] == 2021)]
        assert pd.isna(b_2021["target_close_within_k"].iloc[0])

    def test_closure_without_later_reports_is_positive(self) -> None:
        """A closed hospital stops filing; that must not hide its closure."""
        df = mark_settlement_status(_make_synthetic_panel())
        df = df[~((df["pn"] == "A") & (df["ayear"] > 2020))]
        result = build_targets(df, horizon=2)

        a = result[result["pn"] == "A"].set_index("ayear")["target_close_within_k"]
        assert a[2019] == 1  # closes in 2021, window 2020-2021
        assert a[2020] == 1  # closes in 2021, window 2021-2022

    def test_survival_event_time_correct(self) -> None:
        """event_time is years from observation year to the event."""
        df = _make_synthetic_panel()
        df = mark_settlement_status(df)
        result = build_targets(df, horizon=2)

        a_2018 = result[(result["pn"] == "A") & (result["ayear"] == 2018)]
        # event in 2021, observed 2018 -> 3 years.
        assert a_2018["event_time"].iloc[0] == 3
        assert a_2018["event_observed"].iloc[0] == 1

    def test_horizon_k_equals_config(self) -> None:
        """Default prediction horizon equals the configured K=2."""
        assert config.PREDICTION_HORIZON_YEARS == 2
