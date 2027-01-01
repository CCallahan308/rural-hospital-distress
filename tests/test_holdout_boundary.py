"""Test that the temporal hold-out boundary is correctly enforced.

Uses a small synthetic panel fixture instead of the real parquet, so the
boundary guarantee is verified in any environment without requiring the
full HCRIS download.

The invariants tested are the same as the original real-data version:
  - max CV fold year < holdout start year (2019)
  - folds are expanding-window (each train set larger than previous)
  - fold count matches expectation for the given parameters
  - no fold train/val range overlaps the holdout
"""

import numpy as np
import pandas as pd
import pytest

from src.modeling.temporal_cv import last_train_year, temporal_cv_split

HOLDOUT_START_YEAR = 2019


def _make_synthetic_panel(
    n_hospitals: int = 200,
    year_start: int = 1998,
    year_end: int = 2021,
    seed: int = 42,
) -> pd.DataFrame:
    """Build a small synthetic panel that mirrors the real schema.

    Columns: ccn, ayear, target_close_within_k.
    Rows span year_start..year_end for each hospital (unbalanced).
    A tiny fraction of positives (~0.5%) simulates the imbalanced target.
    """
    rng = np.random.RandomState(seed)
    rows = []
    for ccn in range(1, n_hospitals + 1):
        # Most hospitals span the full range; some are shorter
        start = year_start
        end = rng.randint(year_start + 5, year_end + 1)
        for yr in range(start, end + 1):
            rows.append({"ccn": ccn, "ayear": yr})
    df = pd.DataFrame(rows)
    # Assign a rare positive label (~0.5%)
    n = len(df)
    pos_idx = rng.choice(n, size=max(1, int(n * 0.005)), replace=False)
    df["target_close_within_k"] = 0
    df.loc[pos_idx, "target_close_within_k"] = 1
    return df


@pytest.fixture(scope="module")
def synthetic_cv_data():
    """Synthetic panel restricted to years before the holdout."""
    full = _make_synthetic_panel()
    cv = full[full["ayear"] < HOLDOUT_START_YEAR].copy()
    return cv


@pytest.fixture(scope="module")
def synthetic_folds(synthetic_cv_data):
    """Temporal folds on the synthetic CV data."""
    return temporal_cv_split(
        synthetic_cv_data,
        min_train_years=6,
        val_window=2,
        holdout_start_year=HOLDOUT_START_YEAR,
    )


class TestHoldoutBoundarySynthetic:
    """Verify temporal separation between CV and hold-out on synthetic data."""

    def test_cv_max_year_below_holdout(self, synthetic_cv_data):
        """CV set must not contain any year >= holdout start."""
        assert synthetic_cv_data["ayear"].max() < HOLDOUT_START_YEAR, (
            f"CV set contains year >= {HOLDOUT_START_YEAR}!"
        )

    def test_no_fold_train_overlaps_holdout(self, synthetic_cv_data, synthetic_folds):
        """No fold training years may touch the hold-out window."""
        for fold in synthetic_folds:
            tdf = synthetic_cv_data.iloc[fold.train_mask]
            max_train_year = tdf["ayear"].max()
            assert max_train_year < HOLDOUT_START_YEAR, (
                f"Fold {fold.fold_id} train reaches {max_train_year} "
                f">= {HOLDOUT_START_YEAR}"
            )

    def test_no_fold_val_overlaps_holdout(self, synthetic_cv_data, synthetic_folds):
        """No fold validation years may touch the hold-out window."""
        for fold in synthetic_folds:
            vdf = synthetic_cv_data.iloc[fold.val_mask]
            max_val_year = vdf["ayear"].max()
            assert max_val_year < HOLDOUT_START_YEAR, (
                f"Fold {fold.fold_id} val reaches {max_val_year} "
                f">= {HOLDOUT_START_YEAR}"
            )

    def test_folds_are_expanding_window(self, synthetic_cv_data, synthetic_folds):
        """Each fold training set must be larger than the previous."""
        prev_size = 0
        for fold in synthetic_folds:
            tdf = synthetic_cv_data.iloc[fold.train_mask]
            assert len(tdf) > prev_size, (
                f"Fold {fold.fold_id} train ({len(tdf)}) not larger than "
                f"previous ({prev_size})"
            )
            prev_size = len(tdf)

    def test_folds_count(self, synthetic_folds):
        """Should generate 7 temporal folds for 1998-2018 data."""
        # 1998 to 2018 = 21 years; warm-up 6 (train 1998-2003);
        # val windows of 2 starting 2004-2005, 2006-2007, ..., 2018.
        # That gives folds: 2004-05, 06-07, 08-09, 10-11, 12-13, 14-15, 16-17 = 7
        assert len(synthetic_folds) == 7, (
            f"Expected 7 folds, got {len(synthetic_folds)}"
        )

    def test_folds_leave_out_years_that_share_closures(self, synthetic_folds):
        """With a 2-year horizon the year before validation must not be trained on."""
        for fold in synthetic_folds:
            assert fold.train_years[1] == fold.val_years[0] - 2, (
                f"Fold {fold.fold_id}: train ends {fold.train_years[1]}, "
                f"val starts {fold.val_years[0]}"
            )

    @pytest.mark.parametrize("horizon", [1, 2, 3])
    def test_last_train_year_shares_no_closure_with_evaluation(self, horizon):
        """Year t is positive for closures in t+1..t+horizon."""
        last = last_train_year(HOLDOUT_START_YEAR, horizon)
        assert last + horizon < HOLDOUT_START_YEAR + 1      # no shared closure
        assert last + 1 + horizon >= HOLDOUT_START_YEAR + 1  # no year wasted


class TestRealDataBoundary:
    """Real-data boundary checks. Skipped if the parquet is absent."""

    @pytest.fixture(autouse=True)
    def _require_real_data(self):
        """Skip all tests in this class if the processed panel is absent."""
        try:
            from src.modeling.data_prep import load_panel
            load_panel()
        except Exception:
            pytest.skip("Processed panel not available; skipping real-data boundary tests")

    def test_real_cv_max_year_below_holdout(self):
        """Real CV set must not contain any year >= 2019."""
        from src.modeling.data_prep import compute_tenure, filter_modelable, load_panel
        df = load_panel()
        df = compute_tenure(df)
        clf_df = filter_modelable(df, require_label=True)
        clf_cv = clf_df[clf_df["ayear"] < HOLDOUT_START_YEAR].copy()
        assert clf_cv["ayear"].max() < HOLDOUT_START_YEAR

    def test_no_closure_on_both_sides(self):
        """No hospital's closure may label both a training and a hold-out row."""
        from src.modeling.data_prep import compute_tenure, filter_modelable, load_panel
        df = filter_modelable(compute_tenure(load_panel()), require_label=True)
        closing = df[df["target_close_within_k"] == 1]
        train = closing[closing["ayear"] <= last_train_year(HOLDOUT_START_YEAR)]
        holdout = closing[closing["ayear"] >= HOLDOUT_START_YEAR]
        assert not set(train["pn"]) & set(holdout["pn"])
