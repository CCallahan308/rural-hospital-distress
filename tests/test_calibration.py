"""Regression tests for probability calibration.

These exist because of a real defect. The hold-out calibrators were originally
fit on each model's *in-sample* training predictions. XGBoost with
``scale_pos_weight`` separates its own training data almost perfectly, so
isotonic regression fit on those predictions collapsed to a 4-value step
function. Applied to the 2019-2021 hold-out it mapped 11,759 of 11,760 rows to
exactly 0.0, driving AUROC to precisely 0.50. That was reported as the model
failing out-of-sample. It was the calibrator destroying the ranking.

Measured on the identical model and hold-out rows:

    in-sample-fit calibrator : AUROC 0.500, 2 distinct values
    out-of-fold-fit calibrator: AUROC 0.867, 24 distinct values

The tests below lock in both the guard that detects the collapse and the
out-of-fold fitting path that avoids it.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from src.modeling.calibration import (
    MIN_DISTINCT_CALIBRATED_VALUES,
    Calibrator,
    assert_calibration_not_degenerate,
    fit_calibrator_out_of_fold,
    make_inner_temporal_folds,
)


class _PerfectSeparator:
    """A model that separates its own training set, as an over-fit booster does.

    Stands in for XGBoost-with-scale_pos_weight without needing xgboost, so
    these tests run in CI where the heavy stack is not installed.

    The important property is not that in-sample scores are binary — it is that
    every positive scores above every negative, while the negatives still span
    a wide continuous range. Isotonic regression on that shape pools the entire
    negative range into a single block fitted at 0.0, leaving one step at the
    top. Any unseen row scoring below the step maps to exactly 0.0, which is
    precisely what happened to 11,759 of 11,760 hold-out rows.
    """

    def fit(self, X, y):
        self._y = np.asarray(y).astype(float)
        rng = np.random.default_rng(0)
        n = len(self._y)
        p = np.empty(n)
        neg, pos = self._y == 0, self._y == 1
        p[neg] = rng.uniform(0.0, 0.90, size=int(neg.sum()))
        p[pos] = rng.uniform(0.95, 1.0, size=int(pos.sum()))
        self._in_sample = p
        return self

    def predict_proba(self, X):
        n = len(X)
        if hasattr(self, "_in_sample") and n == len(self._in_sample):
            p = self._in_sample
        else:
            rng = np.random.default_rng(1)
            p = rng.uniform(0.001, 0.5, size=n)
        return np.column_stack([1 - p, p])


@pytest.fixture
def rare_event_data():
    """5,000 rows, 25 positives (0.5%), with a genuinely predictive feature."""
    rng = np.random.default_rng(42)
    n = 5000
    x = rng.normal(size=(n, 3))
    logit = -6.0 + 1.5 * x[:, 0]
    p = 1 / (1 + np.exp(-logit))
    y = rng.binomial(1, p)
    years = np.repeat(np.arange(2000, 2010), n // 10)
    return x, y, years


class TestDegeneracyGuard:
    """assert_calibration_not_degenerate must catch a flattened ranking."""

    def test_raises_on_constant_output(self):
        raw = np.linspace(0.001, 0.9, 500)
        cal = np.zeros(500)
        with pytest.raises(ValueError, match="Degenerate calibration"):
            assert_calibration_not_degenerate(raw, cal)

    def test_raises_on_two_value_step_function(self):
        """The exact shape of the original defect: ~all rows at one value."""
        raw = np.linspace(0.001, 0.99, 11760)
        cal = np.zeros(11760)
        cal[-1] = 0.25
        with pytest.raises(ValueError, match="distinct calibrated values"):
            assert_calibration_not_degenerate(raw, cal)

    def test_error_names_the_cause(self):
        raw = np.linspace(0.001, 0.99, 100)
        cal = np.zeros(100)
        with pytest.raises(ValueError, match="out-of-fold"):
            assert_calibration_not_degenerate(raw, cal)

    def test_passes_on_healthy_monotone_map(self):
        raw = np.linspace(0.001, 0.99, 500)
        cal = raw**2  # monotone, rank-preserving, many distinct values
        diag = assert_calibration_not_degenerate(raw, cal)
        assert diag["rank_correlation"] > 0.99
        assert diag["n_distinct_calibrated"] >= MIN_DISTINCT_CALIBRATED_VALUES

    def test_does_not_raise_when_raise_on_fail_false(self):
        raw = np.linspace(0.001, 0.99, 100)
        cal = np.zeros(100)
        diag = assert_calibration_not_degenerate(raw, cal, raise_on_fail=False)
        assert diag["n_distinct_calibrated"] == 1.0
        assert diag["rank_correlation"] == 0.0

    def test_reports_fraction_at_mode(self):
        raw = np.linspace(0.001, 0.99, 1000)
        cal = np.zeros(1000)
        cal[:100] = np.linspace(0.1, 0.9, 100)
        diag = assert_calibration_not_degenerate(raw, cal, raise_on_fail=False)
        assert diag["frac_at_mode"] == pytest.approx(0.9)


class TestInSampleFitIsDetected:
    """The original bug must be reproducible and caught."""

    def test_in_sample_isotonic_on_separated_model_collapses(self, rare_event_data):
        x, y, _ = rare_event_data
        model = _PerfectSeparator().fit(x, y)

        # The defect: fit the calibrator on the model's own training predictions.
        in_sample = model.predict_proba(x)[:, 1]
        cal = Calibrator(method="isotonic").fit(y, in_sample)

        # Apply to unseen rows.
        unseen_raw = np.random.default_rng(1).uniform(0.001, 0.5, size=2000)
        unseen_cal = cal.transform(unseen_raw)

        assert np.unique(unseen_cal).size < MIN_DISTINCT_CALIBRATED_VALUES, (
            "expected the in-sample fit to collapse; if this now passes, the "
            "separator fixture is no longer separating")
        with pytest.raises(ValueError, match="Degenerate calibration"):
            assert_calibration_not_degenerate(unseen_raw, unseen_cal)


class TestOutOfFoldFit:
    """The fix: fitting on out-of-fold predictions preserves the ranking."""

    def test_out_of_fold_fit_preserves_rank(self, rare_event_data):
        x, y, years = rare_event_data
        folds = make_inner_temporal_folds(years, n_folds=3, min_train_years=5)
        assert folds, "fixture should yield usable inner folds"

        cal, diag = fit_calibrator_out_of_fold(
            x, y, folds, lambda: LogisticRegression(max_iter=1000),
            method="isotonic")

        raw = LogisticRegression(max_iter=1000).fit(x, y).predict_proba(x)[:, 1]
        calibrated = cal.transform(raw)

        assert diag["rank_correlation"] > 0.9
        assert_calibration_not_degenerate(raw, calibrated)

    def test_out_of_fold_beats_in_sample_on_unseen_rows(self, rare_event_data):
        """Direct comparison — this is the claim the README rests on."""
        x, y, years = rare_event_data
        folds = make_inner_temporal_folds(years, n_folds=3, min_train_years=5)

        model = _PerfectSeparator().fit(x, y)
        bad = Calibrator(method="isotonic").fit(y, model.predict_proba(x)[:, 1])
        good, _ = fit_calibrator_out_of_fold(
            x, y, folds, lambda: LogisticRegression(max_iter=1000),
            method="isotonic")

        unseen = np.random.default_rng(7).uniform(0.001, 0.6, size=3000)
        assert np.unique(good.transform(unseen)).size > \
            np.unique(bad.transform(unseen)).size

    def test_raises_when_no_usable_folds(self, rare_event_data):
        x, y, _ = rare_event_data
        with pytest.raises(ValueError, match="No usable folds"):
            fit_calibrator_out_of_fold(
                x, y, [], lambda: LogisticRegression(), method="isotonic")


class TestInnerTemporalFolds:
    def test_folds_are_strictly_forward_chaining(self):
        years = np.repeat(np.arange(2000, 2012), 10)
        folds = make_inner_temporal_folds(years, n_folds=3, min_train_years=5)
        for f in folds:
            assert years[f.train_mask].max() < years[f.val_mask].min(), (
                "an inner calibration fold trained on data at or after its "
                "validation year — this would leak the future")

    def test_no_row_is_in_both_sides_of_a_fold(self):
        years = np.repeat(np.arange(2000, 2012), 10)
        for f in make_inner_temporal_folds(years, n_folds=3, min_train_years=5):
            assert not (f.train_mask & f.val_mask).any()

    def test_returns_empty_when_window_too_short(self):
        years = np.repeat(np.arange(2000, 2003), 10)
        assert make_inner_temporal_folds(years, min_train_years=5) == []

    def test_respects_n_folds(self):
        years = np.repeat(np.arange(2000, 2020), 10)
        assert len(make_inner_temporal_folds(years, n_folds=3,
                                             min_train_years=5)) == 3
