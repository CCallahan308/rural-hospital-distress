"""Tests for entity-resolution logic (Sheps name+state → HCRIS CCN).

Validates that the crosswalk:
1. Has a row for every Sheps closure record (no silent drops)
2. Has no duplicate CCNs without explanation in match_notes
3. Has confidence levels populated for all rows
4. Has valid match_method values
5. Resolved CCNs are 6-digit strings

Run: pytest tests/test_entity_resolution.py -v
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
CROSSWALK_PATH = REPO_ROOT / "data" / "processed" / "crosswalk.csv"
SHEPS_PATH = REPO_ROOT / "data" / "raw" / "sheps_closures" / "Closures-Database-for-Web.xlsx"

EXPECTED_COLUMNS = {
    "sheps_name",
    "sheps_state",
    "sheps_city",
    "sheps_closure_year",
    "sheps_closure_type",
    "resolved_ccn",
    "match_method",
    "match_confidence",
    "match_notes",
}

VALID_MATCH_METHODS = {
    "exact_name_city",
    "fuzzy_name_state",
    "fuzzy_name_state_low",
    "fuzzy_name_beds",
    "manual_lookup",
    "unmatched",
}

VALID_CONFIDENCE_LEVELS = {"high", "medium", "low", "unmatched"}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def crosswalk() -> pd.DataFrame:
    """Load the crosswalk CSV.

    Skips rather than fails when the file is absent. ``data/processed/`` is
    gitignored and regenerable, so a fresh clone (CI included) will never have
    it. Using ``pytest.fail`` here made CI permanently red on a condition that
    is expected and harmless. Every other data-dependent module in this suite
    skips; this one is now consistent with them.
    """
    if not CROSSWALK_PATH.exists():
        pytest.skip(f"Crosswalk not present at {CROSSWALK_PATH}; "
                    "run the entity-resolution pipeline (`make data`) to enable "
                    "these coverage checks.")
    return pd.read_csv(CROSSWALK_PATH, dtype=str)


@pytest.fixture(scope="module")
def sheps() -> pd.DataFrame:
    """Load the Sheps source workbook, skipping when it is not present."""
    if not SHEPS_PATH.exists():
        pytest.skip(f"Sheps source not present at {SHEPS_PATH}; run `make data`.")
    df = pd.read_excel(SHEPS_PATH)
    # Keep only actual hospital rows (drop blank/footnote rows)
    df = df.dropna(subset=["Hospital", "State", "Closure Year"]).copy()
    return df


# ---------------------------------------------------------------------------
# Test 1: Every Sheps record has a crosswalk row (no silent drops)
# ---------------------------------------------------------------------------
class TestCoverage:
    """Crosswalk must contain a row for every Sheps closure record."""

    def test_crosswalk_has_expected_columns(self, crosswalk: pd.DataFrame) -> None:
        """All required columns must be present."""
        missing = EXPECTED_COLUMNS - set(crosswalk.columns)
        assert not missing, f"Missing columns: {missing}"

    def test_row_count_matches_sheps(self, crosswalk: pd.DataFrame, sheps: pd.DataFrame) -> None:
        """Crosswalk row count must equal Sheps closure count."""
        assert len(crosswalk) == len(sheps), (
            f"Row count mismatch: crosswalk={len(crosswalk)}, sheps={len(sheps)}"
        )

    def test_every_sheps_hospital_in_crosswalk(
        self, crosswalk: pd.DataFrame, sheps: pd.DataFrame
    ) -> None:
        """Every Sheps hospital name must appear in the crosswalk."""
        sheps_names = set(sheps["Hospital"].str.strip())
        cw_names = set(crosswalk["sheps_name"].str.strip())
        missing = sheps_names - cw_names
        assert not missing, f"{len(missing)} Sheps records missing from crosswalk: {sorted(missing)}"

    def test_no_extra_rows_in_crosswalk(
        self, crosswalk: pd.DataFrame, sheps: pd.DataFrame
    ) -> None:
        """No phantom rows in crosswalk that don't correspond to a Sheps record."""
        sheps_names = set(sheps["Hospital"].str.strip())
        cw_names = set(crosswalk["sheps_name"].str.strip())
        extra = cw_names - sheps_names
        assert not extra, f"{len(extra)} phantom rows in crosswalk: {sorted(extra)}"


# ---------------------------------------------------------------------------
# Test 2: No duplicate CCNs without explanation
# ---------------------------------------------------------------------------
class TestNoDuplicateCCNs:
    """No CCN should be assigned to multiple Sheps records without explanation."""

    def test_no_unexplained_duplicate_ccns(self, crosswalk: pd.DataFrame) -> None:
        """Any duplicate CCN must have an explanation in match_notes."""
        resolved = crosswalk[
            crosswalk["resolved_ccn"].notna() & (crosswalk["resolved_ccn"].str.strip() != "")
        ].copy()
        dup_mask = resolved["resolved_ccn"].duplicated(keep=False)
        duplicates = resolved[dup_mask]

        for ccn, group in duplicates.groupby("resolved_ccn"):
            # Every duplicate group must have explanation keywords in at least one row
            all_notes = " ".join(group["match_notes"].fillna("").tolist()).lower()
            explained = any(
                kw in all_notes
                for kw in [
                    "duplicate",
                    "same ccn",
                    "two locations",
                    "multiple locations",
                    "merged",
                    "re-opened",
                    "reopened",
                    "successor",
                    "verify",
                    "overlaps",
                ]
            )
            assert explained, (
                f"Duplicate CCN {ccn} has no explanation in match_notes. "
                f"Records: {group['sheps_name'].tolist()}"
            )


# ---------------------------------------------------------------------------
# Test 3: Confidence levels populated for all rows
# ---------------------------------------------------------------------------
class TestConfidencePopulated:
    """Every row must have a valid match_method and match_confidence."""

    def test_match_confidence_populated(self, crosswalk: pd.DataFrame) -> None:
        """No null or blank match_confidence values."""
        bad = crosswalk[
            crosswalk["match_confidence"].isna()
            | (crosswalk["match_confidence"].str.strip() == "")
        ]
        assert len(bad) == 0, f"{len(bad)} rows missing match_confidence"

    def test_match_method_populated(self, crosswalk: pd.DataFrame) -> None:
        """No null or blank match_method values."""
        bad = crosswalk[
            crosswalk["match_method"].isna()
            | (crosswalk["match_method"].str.strip() == "")
        ]
        assert len(bad) == 0, f"{len(bad)} rows missing match_method"

    def test_confidence_values_are_valid(self, crosswalk: pd.DataFrame) -> None:
        """All confidence values must be from the allowed set."""
        invalid = set(crosswalk["match_confidence"]) - VALID_CONFIDENCE_LEVELS
        assert not invalid, f"Invalid confidence values: {invalid}"

    def test_match_method_values_are_valid(self, crosswalk: pd.DataFrame) -> None:
        """All match_method values must be from the allowed set."""
        invalid = set(crosswalk["match_method"]) - VALID_MATCH_METHODS
        assert not invalid, f"Invalid match_method values: {invalid}"

    def test_unmatched_records_have_unmatched_confidence(
        self, crosswalk: pd.DataFrame
    ) -> None:
        """Rows with empty resolved_ccn must have confidence 'unmatched'."""
        unmatched = crosswalk[
            crosswalk["resolved_ccn"].isna()
            | (crosswalk["resolved_ccn"].str.strip() == "")
        ]
        wrong_conf = unmatched[unmatched["match_confidence"] != "unmatched"]
        assert len(wrong_conf) == 0, (
            f"{len(wrong_conf)} unmatched rows with wrong confidence: "
            f"{wrong_conf[['sheps_name', 'match_confidence']].to_dict('records')}"
        )

    def test_matched_records_have_non_unmatched_confidence(
        self, crosswalk: pd.DataFrame
    ) -> None:
        """Rows with a resolved_ccn must NOT have 'unmatched' confidence."""
        matched = crosswalk[
            crosswalk["resolved_ccn"].notna()
            & (crosswalk["resolved_ccn"].str.strip() != "")
        ]
        wrong_conf = matched[matched["match_confidence"] == "unmatched"]
        assert len(wrong_conf) == 0, (
            f"{len(wrong_conf)} matched rows with 'unmatched' confidence: "
            f"{wrong_conf[['sheps_name', 'resolved_ccn']].to_dict('records')}"
        )


# ---------------------------------------------------------------------------
# Test 4: CCN format validation
# ---------------------------------------------------------------------------
class TestCCNFormat:
    """Resolved CCNs must be valid 6-digit strings."""

    def test_ccns_are_six_digits(self, crosswalk: pd.DataFrame) -> None:
        """All non-empty resolved_ccn values must be 6-digit numeric strings."""
        resolved = crosswalk[
            crosswalk["resolved_ccn"].notna()
            & (crosswalk["resolved_ccn"].str.strip() != "")
        ]
        for _, row in resolved.iterrows():
            ccn = row["resolved_ccn"].strip()
            assert ccn.isdigit() and len(ccn) == 6, (
                f"Invalid CCN format '{ccn}' for {row['sheps_name']}"
            )
