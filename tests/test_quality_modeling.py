"""Unit tests for the CAH quality regression modeling pipeline.

Mirrors the synthetic-data-first style of ``test_cah_quality_panel.py``.
Covers the four pillars of the pipeline:

  1. **Cross-sectional splitter** — stratified test carve + GroupKFold.
  2. **Regression metrics** — RMSE/MAE/R² on known arrays.
  3. **Regression slices** — per-subgroup computation.
  4. **Preprocessor integration** — fit/transform on a real panel slice.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# The regression-model builders import xgboost at module level. CI installs only
# the lightweight test dependencies, so skip this module cleanly when the heavy
# modeling stack is absent (same pattern as the scoring tests).
pytest.importorskip("xgboost")

from src import config
from src.evaluation.regression_slices import (
    compute_regression_slices,
    surface_regression_disparity,
)
from src.modeling.cross_sectional_cv import (
    cross_sectional_kfold,
    train_test_split_stratified,
)
from src.modeling.regression_metrics import compute_regression_metrics, mean_residual
from src.modeling.regression_models import (
    QUALITY_REGRESSORS,
    REGRESSION_SEARCH_SPACES,
    get_regressor_builder,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_synthetic_panel(n: int = 100, n_groups: int = 100, seed: int = 42) -> pd.DataFrame:
    """A small CAH-quality-shaped panel: one row per ccn + outcome + features."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "ccn": [f"{i + 1:06d}" for i in range(n)],
            "outcome_reported": rng.integers(0, 2, n),
            "hybrid_hwr": 15.0 + rng.normal(0, 0.4, n),
            "operating_margin_feat": rng.normal(0.0, 0.1, n),
            "beds_feat": rng.integers(10, 80, n).astype(float),
            "ownership_type_feat": rng.choice([1.0, 2.0, 9.0, 13.0], n),
            "state": rng.choice(["AL", "TX", "MT", "WI"], n),
        }
    )


# ---------------------------------------------------------------------------
# 1. Cross-sectional splitter
# ---------------------------------------------------------------------------

class TestCrossSectionalSplit:
    def test_train_test_split_preserves_count(self):
        df = _make_synthetic_panel(n=100)
        sp = train_test_split_stratified(df, test_size=0.2, stratify_col="outcome_reported")
        assert len(sp.train_df) == 80
        assert len(sp.test_df) == 20

    def test_train_test_no_ccn_overlap(self):
        df = _make_synthetic_panel(n=100)
        sp = train_test_split_stratified(df, test_size=0.2)
        train_ccns = set(sp.train_df["ccn"])
        test_ccns = set(sp.test_df["ccn"])
        assert len(train_ccns & test_ccns) == 0

    def test_stratification_preserves_reporting_rate(self):
        # With outcome_reported ~50/50 in the synthetic panel, the train/test
        # split should preserve that ratio closely.
        df = _make_synthetic_panel(n=1000, seed=7)
        df["outcome_reported"] = (df["outcome_reported"] > 0).astype(int)
        sp = train_test_split_stratified(df, test_size=0.2, stratify_col="outcome_reported")
        train_rate = sp.train_df["outcome_reported"].mean()
        test_rate = sp.test_df["outcome_reported"].mean()
        assert abs(train_rate - test_rate) < 0.05  # within 5pp

    def test_kfold_groups_by_ccn_no_overlap(self):
        df = _make_synthetic_panel(n=100)
        sp = train_test_split_stratified(df, test_size=0.2)
        folds = cross_sectional_kfold(sp.train_df, n_folds=5, group_col="ccn")
        assert len(folds) == 5
        for f in folds:
            tr = set(sp.train_df.iloc[f.train_idx]["ccn"])
            va = set(sp.train_df.iloc[f.val_idx]["ccn"])
            assert len(tr & va) == 0  # L9 analog: no entity bleed

    def test_kfold_val_sets_are_disjoint(self):
        # Each entity should appear in exactly one validation fold.
        df = _make_synthetic_panel(n=100)
        sp = train_test_split_stratified(df, test_size=0.2)
        folds = cross_sectional_kfold(sp.train_df, n_folds=5, group_col="ccn")
        all_val_ccns: list[set[str]] = [
            set(sp.train_df.iloc[f.val_idx]["ccn"]) for f in folds
        ]
        for i in range(len(all_val_ccns)):
            for j in range(i + 1, len(all_val_ccns)):
                assert len(all_val_ccns[i] & all_val_ccns[j]) == 0

    def test_test_set_isolated_from_cv_folds(self):
        df = _make_synthetic_panel(n=100)
        sp = train_test_split_stratified(df, test_size=0.2)
        test_ccns = set(sp.test_df["ccn"])
        folds = cross_sectional_kfold(sp.train_df, n_folds=5, group_col="ccn")
        for f in folds:
            train_ccns = set(sp.train_df.iloc[f.train_idx]["ccn"])
            val_ccns = set(sp.train_df.iloc[f.val_idx]["ccn"])
            assert len(train_ccns & test_ccns) == 0
            assert len(val_ccns & test_ccns) == 0

    def test_missing_stratify_col_falls_back_to_shuffle(self):
        df = _make_synthetic_panel(n=50).drop(columns=["outcome_reported"])
        # Should not raise despite no stratify column.
        sp = train_test_split_stratified(df, test_size=0.2, stratify_col="outcome_reported")
        assert len(sp.train_df) == 40


# ---------------------------------------------------------------------------
# 2. Regression metrics
# ---------------------------------------------------------------------------

class TestRegressionMetrics:
    def test_perfect_predictions(self):
        y = [15.0, 15.5, 16.0, 14.5]
        m = compute_regression_metrics(y, y)
        assert m["rmse"] == pytest.approx(0.0, abs=1e-9)
        assert m["mae"] == pytest.approx(0.0, abs=1e-9)
        assert m["r2"] == pytest.approx(1.0, abs=1e-9)
        assert m["mean_residual"] == pytest.approx(0.0, abs=1e-9)

    def test_known_values(self):
        m = compute_regression_metrics([15.0, 15.5, 16.0, 14.5], [15.1, 15.4, 16.2, 14.3])
        assert m["rmse"] == pytest.approx(0.1581, abs=1e-3)
        assert m["mae"] == pytest.approx(0.15, abs=1e-3)
        assert m["r2"] == pytest.approx(0.92, abs=1e-2)
        assert m["pearson_r"] == pytest.approx(0.986, abs=1e-2)
        assert m["n"] == 4
        assert m["target_mean"] == pytest.approx(15.25)

    def test_constant_model_r2_zero(self):
        # A model that predicts the mean of y_true gets R² = 0 (by definition
        # of R²: residual SS == total SS when prediction == mean).
        y = [14.5, 15.0, 15.5, 16.0]
        y_mean = sum(y) / len(y)
        pred = [y_mean] * len(y)
        m = compute_regression_metrics(y, pred)
        assert m["r2"] == pytest.approx(0.0, abs=1e-9)

    def test_worse_than_mean_r2_negative(self):
        y = [14.0, 15.0, 16.0]
        pred = [17.0, 17.0, 17.0]  # all badly wrong in the same direction
        m = compute_regression_metrics(y, pred)
        assert m["r2"] < 0

    def test_nan_handling(self):
        # NaNs should be dropped pairwise without crashing.
        m = compute_regression_metrics([15.0, np.nan, 16.0], [15.1, 99.0, 16.0])
        assert m["n"] == 2

    def test_mean_residual_sign(self):
        # Positive residual = over-prediction.
        assert mean_residual([15.0, 15.0], [15.5, 15.5]) == pytest.approx(0.5)
        assert mean_residual([15.5, 15.5], [15.0, 15.0]) == pytest.approx(-0.5)


# ---------------------------------------------------------------------------
# 3. Regression slices
# ---------------------------------------------------------------------------

class TestRegressionSlices:
    def test_compute_regression_slices_per_group(self):
        df = pd.DataFrame(
            {
                "state": ["A"] * 4 + ["B"] * 4,
                "y_true": [15.0, 15.5, 16.0, 14.5] * 2,
                "y_pred": [15.1, 15.4, 16.2, 14.3] * 2,
            }
        )
        slices = compute_regression_slices(df, y_true_col="y_true", y_pred_col="y_pred",
                                           group_cols=["state"])
        assert len(slices) == 2
        assert set(slices["slice_value"]) == {"A", "B"}
        assert all(slices["n"] == 4)
        # Both slices should have the same metrics (identical y pairs).
        a = slices[slices["slice_value"] == "A"].iloc[0]
        assert a["rmse"] == pytest.approx(0.1581, abs=1e-3)

    def test_compute_regression_slices_skips_missing_cols(self):
        df = pd.DataFrame({"y_true": [15.0, 16.0], "y_pred": [15.1, 15.9]})
        # group_cols includes a non-existent column; should be skipped, not crash.
        slices = compute_regression_slices(
            df, y_true_col="y_true", y_pred_col="y_pred", group_cols=["nope"],
        )
        assert slices.empty

    def test_surface_disparity_ranks_by_abs_residual(self):
        df = pd.DataFrame(
            {
                "g": ["A", "B", "C"],
                "y_true": [15.0, 15.0, 15.0],
                "y_pred": [15.3, 14.8, 15.1],  # residuals: 0.3, -0.2, 0.1
            }
        )
        slices = compute_regression_slices(df, y_true_col="y_true", y_pred_col="y_pred",
                                           group_cols=["g"])
        ranked = surface_regression_disparity(slices)
        # Largest abs residual first.
        assert ranked.iloc[0]["slice_value"] == "A"
        assert ranked.iloc[0]["mean_residual"] == pytest.approx(0.3)


# ---------------------------------------------------------------------------
# 4. Regression models
# ---------------------------------------------------------------------------

class TestRegressionModels:
    def test_registry_contains_expected_models(self):
        for name in ("xgboost", "ridge", "elasticnet"):
            assert name in QUALITY_REGRESSORS
            assert name in REGRESSION_SEARCH_SPACES

    def test_get_regressor_builder_returns_callable(self):
        for name in QUALITY_REGRESSORS:
            builder = get_regressor_builder(name)
            assert callable(builder)

    def test_unknown_regressor_raises(self):
        with pytest.raises(KeyError, match="Unknown regressor"):
            get_regressor_builder("definitely_not_a_model")

    def test_xgb_regressor_fits_and_predicts(self):
        from src.modeling.regression_models import build_xgb_regressor
        rng = np.random.default_rng(0)
        X = rng.normal(0, 1, (50, 3))
        y = X[:, 0] * 2 + rng.normal(0, 0.1, 50)
        params = {
            "n_estimators": 20, "max_depth": 2, "learning_rate": 0.1,
            "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 1,
            "reg_alpha": 0.0, "reg_lambda": 1.0,
        }
        model = build_xgb_regressor(params, seed=42)
        model.fit(X, y)
        preds = model.predict(X)
        assert preds.shape == (50,)
        # Should fit the training data reasonably.
        from src.modeling.regression_metrics import compute_regression_metrics
        m = compute_regression_metrics(y, preds)
        assert m["r2"] > 0.8


# ---------------------------------------------------------------------------
# 5. Preprocessor integration (real panel)
# ---------------------------------------------------------------------------

@pytest.fixture
def real_panel_present():
    p = config.CAH_QUALITY_PANEL_PATH
    if not p.exists():
        pytest.skip(f"CAH quality panel not present: {p}")


class TestPreprocessorOnQualityPanel:
    def test_preprocessor_fit_transform_on_quality_features(self, real_panel_present):
        from src.modeling.data_prep import TREE_FEATURES
        from src.modeling.preprocessing import LeakageSafePreprocessor

        panel = pd.read_parquet(config.CAH_QUALITY_PANEL_PATH)
        # Confirm every tree feature is in the panel (the contract for reuse).
        missing = [f for f in TREE_FEATURES if f not in panel.columns]
        assert missing == [], f"Tree features missing from panel: {missing}"

        # Fit/transform on a 100-row slice; smoke test for dtype/shape issues.
        sample = panel.head(100)
        pre = LeakageSafePreprocessor(feature_names=TREE_FEATURES, scale=True)
        pre.fit(sample)
        Xt = pre.transform(sample)
        assert Xt.shape[0] == 100
        # Output cols = features + missingness indicators for high-missingness cols.
        assert len(pre.get_feature_names_out()) >= len(TREE_FEATURES)
