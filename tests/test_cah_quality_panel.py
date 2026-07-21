"""Unit tests for the CAH quality analysis panel builder.

These tests validate the four leakage / structure invariants of the CAH
quality panel, mirroring the style of ``test_feature_lag.py``:

  1. **CCN normalization** — the join-key contract. Int 11300, string
     "11300", and string "011300" all normalize to "011300". Leading
     zeros are never stripped (the bug this guards against).
  2. **Outcome never in features** — no ``*_feat`` column name contains
     an outcome token (``hybrid_hwr``, ``hwr``, ``readmission``, ``outcome``).
  3. **Sentinel suppression** — ``Not Available`` / ``Too Few Cases`` /
     ``Not Applicable`` parse to NaN, never to a float.
  4. **Feature-year cutoff** — the leakage guard: feature_year <=
     ``OUTCOME_FEATURE_YEAR_CUTOFF`` so the feature claims window precedes
     the Hybrid_HWR outcome window.

All tests use self-contained synthetic data so they run fast and are
deterministic. The full-panel audit also lives in
``scripts/verify_cah_quality_leakage.py``.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src import config
from src.features.build_cah_quality_panel import (
    OUTCOME_FORBIDDEN_TOKENS,
    SUPPRESSION_TOKENS,
    _enforce_invariants,
    _parse_iso_date,
    _parse_score,
    load_hcris_features_for_cahs,
    load_outcome_hwr,
    normalize_ccn,
)

# ---------------------------------------------------------------------------
# 1. CCN normalization (the join-key contract)
# ---------------------------------------------------------------------------

class TestCcnNormalization:
    """The #1 hazard: int pn vs zero-padded string Facility ID."""

    @pytest.mark.parametrize(
        "raw,expected",
        [
            (11300, "011300"),         # int (HCRIS parquet form)
            ("11300", "011300"),       # numeric string
            ("011300", "011300"),      # already padded (CMS Facility ID form)
            (" 011300 ", "011300"),    # whitespace
            (11001, "011001"),         # another leading-zero case
            ("10007", "010007"),       # small CCN, would lose leading zero naively
        ],
    )
    def test_normalizes_to_six_char_zero_padded(self, raw, expected):
        assert normalize_ccn(raw) == expected
        assert len(normalize_ccn(raw)) == 6

    @pytest.mark.parametrize("missing", [None, np.nan, float("nan"), "", "   "])
    def test_missing_values_become_nan(self, missing):
        result = normalize_ccn(missing)
        assert isinstance(result, float) or (isinstance(result, str) and result == "")
        # The critical property: not a fabricated 6-digit string
        if isinstance(result, str):
            assert not result.isdigit()

    def test_leading_zeros_preserved_not_stripped(self):
        """The exact bug we're preventing: str(int('011300')) == '11300'."""
        bad_naive = str(int("011300"))
        assert bad_naive == "11300"           # naive cast strips the zero
        assert normalize_ccn("011300") == "011300"   # our helper does not


# ---------------------------------------------------------------------------
# 2. Outcome never in features
# ---------------------------------------------------------------------------

class TestOutcomePurity:
    """The forbidden-token check, extended for the quality pivot."""

    def test_forbidden_tokens_include_outcome_vocabulary(self):
        # The list must cover the outcome name and its derivatives so the
        # check is actually meaningful.
        joined = " ".join(OUTCOME_FORBIDDEN_TOKENS).lower()
        for required in ("hybrid_hwr", "hwr", "readmission"):
            assert required in joined

    def test_panel_with_clean_feature_columns_passes(self):
        df = pd.DataFrame(
            {
                "ccn": ["011300", "011302"],
                "feature_year": [2022, 2022],
                "hybrid_hwr": [15.0, 15.5],
                "operating_margin_feat": [0.1, 0.2],
                "beds_feat": [25.0, 30.0],
            }
        )
        # Should not raise.
        _enforce_invariants(df)

    def test_panel_with_outcome_in_feature_name_is_rejected(self):
        df = pd.DataFrame(
            {
                "ccn": ["011300"],
                "feature_year": [2022],
                "hybrid_hwr": [15.0],
                "hybrid_hwr_feat": [15.0],  # contaminated: outcome-derived feature
            }
        )
        with pytest.raises(RuntimeError, match="outcome-contaminated|Outcome-derived"):
            _enforce_invariants(df)

    def test_panel_with_readmission_in_feature_name_is_rejected(self):
        df = pd.DataFrame(
            {
                "ccn": ["011300"],
                "feature_year": [2022],
                "readmission_rate_feat": [0.15],  # contaminated
            }
        )
        with pytest.raises(RuntimeError, match="outcome-contaminated|Outcome-derived"):
            _enforce_invariants(df)


# ---------------------------------------------------------------------------
# 3. Sentinel suppression
# ---------------------------------------------------------------------------

class TestSentinelSuppression:
    """Suppressed scores must become NaN, never parsed floats."""

    @pytest.mark.parametrize(
        "raw",
        ["Not Available", "Not Applicable", "Too Few Cases", "", "  ", None],
    )
    def test_sentinel_becomes_nan(self, raw):
        result = _parse_score(raw)
        assert result is np.nan or (isinstance(result, float) and math.isnan(result))

    @pytest.mark.parametrize("raw,expected", [("15.0", 15.0), ("14.7", 14.7), ("13.45", 13.45)])
    def test_numeric_string_parses(self, raw, expected):
        assert _parse_score(raw) == expected

    def test_suppression_token_set_covers_cms_sentinels(self):
        for token in ("not available", "not applicable", "too few cases"):
            assert token in SUPPRESSION_TOKENS

    def test_iso_date_handles_both_cms_formats(self):
        # Start Date uses ISO; End Date uses US slash format in the source CSV.
        assert _parse_iso_date("2023-07-01") == "2023-07-01"
        assert _parse_iso_date("06/30/2024") == "2024-06-30"


# ---------------------------------------------------------------------------
# 4. Feature-year cutoff (the cross-sectional leakage guard)
# ---------------------------------------------------------------------------

class TestFeatureYearCutoff:
    """feature_year must be <= OUTCOME_FEATURE_YEAR_CUTOFF."""

    def test_cutoff_is_2022(self):
        # Documenting the design decision: the Hybrid_HWR window runs
        # ~Jul 2023 - Jun 2024, so FY 2022 is the latest safe feature year.
        assert config.OUTCOME_FEATURE_YEAR_CUTOFF == 2022

    def test_panel_at_cutoff_passes(self):
        df = pd.DataFrame(
            {"ccn": ["011300"], "feature_year": [2022], "beds_feat": [25.0]}
        )
        _enforce_invariants(df)  # should not raise

    def test_panel_above_cutoff_is_rejected(self):
        df = pd.DataFrame(
            {"ccn": ["011300"], "feature_year": [2023], "beds_feat": [25.0]}
        )
        with pytest.raises(RuntimeError, match="feature_year > cutoff|leakage guard"):
            _enforce_invariants(df)

    def test_panel_missing_feature_year_passes(self):
        # CAHs without HCRIS features are retained with NaN feature_year
        # (the denominator stays honest); this is not a leakage violation.
        df = pd.DataFrame(
            {"ccn": ["011300"], "feature_year": [np.nan], "beds_feat": [np.nan]}
        )
        _enforce_invariants(df)


# ---------------------------------------------------------------------------
# 5. Structural invariants
# ---------------------------------------------------------------------------

class TestStructuralInvariants:
    def test_duplicate_ccn_rejected(self):
        df = pd.DataFrame(
            {
                "ccn": ["011300", "011300"],
                "feature_year": [2022, 2022],
                "beds_feat": [25.0, 30.0],
            }
        )
        with pytest.raises(RuntimeError, match="Duplicate ccn"):
            _enforce_invariants(df)

    def test_non_canonical_ccn_rejected(self):
        df = pd.DataFrame(
            {"ccn": ["11300", "011302"], "feature_year": [2022, 2022]}  # 5-char, not 6
        )
        with pytest.raises(RuntimeError, match="non-canonical ccn"):
            _enforce_invariants(df)

    def test_f_suffix_ccn_accepted(self):
        # CMS sub-unit / swing-bed CCNs use a 5-digit + "F" suffix form
        # (e.g. "01014F"). These are legitimate identifiers even though they
        # don't appear in the CAH universe; the invariant must not reject them.
        df = pd.DataFrame(
            {"ccn": ["01014F"], "feature_year": [2022], "beds_feat": [10.0]}
        )
        _enforce_invariants(df)  # should not raise


# ---------------------------------------------------------------------------
# 6. Feature-selection logic (synthetic closure-panel fixture)
# ---------------------------------------------------------------------------

def _make_synthetic_closure_panel() -> pd.DataFrame:
    """Mimic the columns load_hcris_features_for_cahs reads from the closure panel."""
    rows = []
    # CAH "010001" — settled 2022 (should be picked)
    rows.append({"pn": 10001, "ayear": 2022, "settled": 1, "beds_feat": 25.0})
    rows.append({"pn": 10001, "ayear": 2023, "settled": 1, "beds_feat": 26.0})  # too recent
    # CAH "010002" — 2022 unsettled, falls back to 2021
    rows.append({"pn": 10002, "ayear": 2022, "settled": 0, "beds_feat": 30.0})
    rows.append({"pn": 10002, "ayear": 2021, "settled": 1, "beds_feat": 29.0})
    # CAH "010003" — only 2023 available, nothing <= cutoff settled → omitted
    rows.append({"pn": 10003, "ayear": 2023, "settled": 1, "beds_feat": 40.0})
    return pd.DataFrame(rows)


class TestFeatureSelection:
    def test_picks_most_recent_settled_year_at_or_below_cutoff(self, tmp_path):
        panel = _make_synthetic_closure_panel()
        panel_path = tmp_path / "closure.parquet"
        panel.to_parquet(panel_path, index=False)

        universe = pd.DataFrame({"ccn": ["010001", "010002", "010003"]})
        feats = load_hcris_features_for_cahs(universe, closure_panel_path=panel_path)

        # 010001 → 2022 value (26.0 is 2023, excluded by cutoff)
        row1 = feats.loc[feats["ccn"] == "010001"].iloc[0]
        assert row1["feature_year"] == 2022
        assert row1["beds_feat"] == 25.0

        # 010002 → 2021 (2022 was unsettled)
        row2 = feats.loc[feats["ccn"] == "010002"].iloc[0]
        assert row2["feature_year"] == 2021
        assert row2["beds_feat"] == 29.0

    def test_omits_cahs_with_no_eligible_settled_year(self, tmp_path):
        panel = _make_synthetic_closure_panel()
        panel_path = tmp_path / "closure.parquet"
        panel.to_parquet(panel_path, index=False)

        universe = pd.DataFrame({"ccn": ["010001", "010002", "010003"]})
        feats = load_hcris_features_for_cahs(universe, closure_panel_path=panel_path)

        # 010003 only has 2023 (above cutoff) — should be dropped
        assert "010003" not in set(feats["ccn"])
        assert set(feats["ccn"]) == {"010001", "010002"}

    def test_one_row_per_cah(self, tmp_path):
        panel = _make_synthetic_closure_panel()
        panel_path = tmp_path / "closure.parquet"
        panel.to_parquet(panel_path, index=False)
        universe = pd.DataFrame({"ccn": ["010001", "010002", "010003"]})
        feats = load_hcris_features_for_cahs(universe, closure_panel_path=panel_path)
        assert feats["ccn"].duplicated().sum() == 0


# ---------------------------------------------------------------------------
# 7. Real-data integration (skipped if source files absent)
# ---------------------------------------------------------------------------

@pytest.fixture
def real_cms_quality_present():
    """Skip tests that need the downloaded CMS CSVs if they aren't present."""
    p = config.DATA_RAW_DIR / config.CMS_QUALITY_DIRNAME / "Unplanned_Hospital_Visits-Hospital.csv"
    if not p.exists():
        pytest.skip(f"CMS quality source file not present: {p}")


class TestRealDataIntegration:
    """Smoke tests against the actual downloaded CMS data. Skipped in CI / fresh clone."""

    def test_outcome_loads_with_expected_coverage(self, real_cms_quality_present):
        out = load_outcome_hwr()
        # All hospitals (not just CAHs) appear in the outcome file
        assert len(out) >= 4000
        # At least 50% of all reporting hospitals have a valid score
        coverage = out["hybrid_hwr"].notna().mean()
        assert coverage > 0.5, f"Outcome coverage unexpectedly low: {coverage:.1%}"
        # CCNs are canonical: 6-digit numeric OR 5-digit+F. No NaN, no
        # leading-zero corruption. (CMS sub-unit IDs use the F suffix.)
        assert out["ccn"].notna().all()
        canonical_re = r"^\d{6}$|^\d{5}F$"
        assert out["ccn"].astype(str).str.match(canonical_re).all()

    def test_universe_size_matches_audit(self, real_cms_quality_present):
        from src.features.build_cah_quality_panel import load_cah_universe

        u = load_cah_universe()
        # Audit found 1,378 CAHs; allow small drift across refreshes.
        assert 1300 <= len(u) <= 1450
