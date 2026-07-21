"""Smoke test for the scoring CLI.

These tests exercise the trained-model scoring path. They require the
held-out model bundles (produced by ``make train && make evaluate``) and the
processed panel, which are git-ignored. When those artifacts are absent
(e.g. on a fresh clone or in CI) the tests skip cleanly rather than fail, so
the suite stays green everywhere while still being exercised locally.
"""

import pytest

from src import config

MODELS_DIR = config.PROJECT_ROOT / "models"
DASHBOARD = config.PROJECT_ROOT / "reports" / "scoring_dashboard.html"

requires_models = pytest.mark.skipif(
    not (MODELS_DIR / "xgboost_holdout.joblib").exists(),
    reason="trained model bundles absent; run `make train && make evaluate`",
)


class TestScoring:
    """Test the scoring module (skipped when trained artifacts are absent)."""

    @requires_models
    def test_model_bundles_exist(self):
        """Verify that all three holdout model bundles exist."""
        for name in ["xgboost", "discrete_hazard", "penalized_logistic"]:
            path = MODELS_DIR / f"{name}_holdout.joblib"
            assert path.exists(), f"Missing model bundle: {path}"

    @requires_models
    def test_score_returns_dict(self):
        """Score a known hospital-year and check the output structure."""
        pytest.importorskip("xgboost")
        from src.scoring.score import score_hospital

        result = score_hospital("10007", 2021, "xgboost")
        assert isinstance(result, dict)
        assert "risk_calibrated" in result
        assert "risk_raw" in result
        assert "base_rate" in result
        assert "top_drivers" in result
        assert 0.0 <= result["risk_calibrated"] <= 1.0
        assert result["ccn"] == "010007"
        assert result["year"] == 2021

    @requires_models
    def test_score_invalid_ccn_raises(self):
        """Scoring a non-existent CCN should raise ValueError."""
        pytest.importorskip("xgboost")
        from src.scoring.score import score_hospital

        with pytest.raises(ValueError, match="not found"):
            score_hospital("999999", 2021, "xgboost")

    @pytest.mark.skipif(
        not DASHBOARD.exists(),
        reason="dashboard not generated; run `python -m src.scoring.dashboard`",
    )
    def test_dashboard_exists(self):
        """Verify the dashboard HTML was generated."""
        assert DASHBOARD.exists(), "Dashboard not found. Run: python -m src.scoring.dashboard"
