"""Tests for entity-resolution logic (Sheps name+state → HCRIS CCN).

Validates that the crosswalk:
1. Has a row for every Sheps closure record (no silent drops)
2. Has no duplicate CCNs without explanation in match_notes
3. Has confidence levels populated for all rows
4. Has valid match_method values
5. Resolved CCNs are 6-digit strings
6. Only ever points at a hospital in the closure's own city that stopped
   filing cost reports around the closure

Run: pytest tests/test_entity_resolution.py -v
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data.entity_resolution import (
    MAX_YEARS_APART,
    REVIEWED_MATCHES,
    check_matches,
    city_key,
    match_closure,
    match_closures,
    normalize_name,
)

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
    "matched_name",
    "hcris_last_year",
    "pos_city",
}

VALID_MATCH_METHODS = {
    "name_city",
    "reviewed",
    "unmatched",
}

VALID_CONFIDENCE_LEVELS = {"high", "medium", "unmatched"}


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
# Test 2: Matches agree with the other sources
# ---------------------------------------------------------------------------
class TestMatchesAgreeWithSources:
    """The checks that the first crosswalk of this project failed."""

    @pytest.fixture()
    def matched(self, crosswalk: pd.DataFrame) -> pd.DataFrame:
        return crosswalk[crosswalk["resolved_ccn"].notna()]

    def test_no_duplicate_ccns(self, matched: pd.DataFrame) -> None:
        """A hospital closes once, so no CCN may serve two closures."""
        duplicates = matched[matched["resolved_ccn"].duplicated(keep=False)]
        assert duplicates.empty, duplicates[["sheps_name", "resolved_ccn"]].to_string()

    def test_hospital_is_in_the_closure_city(self, matched: pd.DataFrame) -> None:
        """Medicare's facility file must place the CCN in the closure's city."""
        same = [city_key(r["sheps_city"], r["sheps_state"]) == city_key(r["pos_city"], r["sheps_state"])
                for _, r in matched.iterrows()]
        elsewhere = matched[~pd.Series(same, index=matched.index)]
        assert elsewhere.empty, elsewhere[["sheps_name", "sheps_city", "pos_city"]].to_string()

    def test_hospital_stopped_reporting(self, matched: pd.DataFrame) -> None:
        """A hospital matched by the rule files no reports long after its closure."""
        by_rule = matched[matched["match_method"] == "name_city"]
        years_after = (by_rule["hcris_last_year"].astype(float)
                       - by_rule["sheps_closure_year"].astype(float))
        still_open = by_rule[years_after > MAX_YEARS_APART]
        assert still_open.empty, still_open[["sheps_name", "hcris_last_year"]].to_string()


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


# ---------------------------------------------------------------------------
# Test 5: The matching rule, on made-up hospitals (no downloads needed)
# ---------------------------------------------------------------------------
LAST_PANEL_YEAR = 2023


def _providers(*rows: tuple[str, str, int]) -> pd.DataFrame:
    """Hospitals named Valley General as (ccn, city, last report year)."""
    return pd.DataFrame([
        {"ccn": ccn, "names": [normalize_name("Valley General Hospital")],
         "last_name": "VALLEY GENERAL HOSPITAL", "city": city, "state": "TX",
         "last_year": last_year, "beds": 25.0} for ccn, city, last_year in rows
    ]).set_index("ccn")


def _closure(city: str = "Springfield") -> pd.Series:
    return pd.Series({
        "sheps_name": "Valley General Hospital", "sheps_city": city, "sheps_state": "TX",
        "sheps_closure_year": 2014, "sheps_closure_type": "Complete Closure", "sheps_beds": 25.0})


class TestMatchingRule:
    """Each case is a kind of wrong match that the first crosswalk contained."""

    def test_same_city_and_name_matches(self) -> None:
        providers = _providers(("450001", "SPRINGFIELD", 2014))
        assert match_closure(_closure(), providers, LAST_PANEL_YEAR)["resolved_ccn"] == "450001"

    def test_same_name_in_another_city_is_rejected(self) -> None:
        providers = _providers(("450001", "SHELBYVILLE", 2014))
        assert match_closure(_closure(), providers, LAST_PANEL_YEAR) is None

    def test_hospital_that_kept_reporting_is_rejected(self) -> None:
        providers = _providers(("450001", "SPRINGFIELD", 2023))
        assert match_closure(_closure(), providers, LAST_PANEL_YEAR) is None

    def test_two_equally_good_candidates_are_rejected(self) -> None:
        providers = _providers(("450001", "SPRINGFIELD", 2014), ("450002", "SPRINGFIELD", 2014))
        assert match_closure(_closure(), providers, LAST_PANEL_YEAR) is None

    def test_every_closure_keeps_a_row(self) -> None:
        providers = _providers(("450001", "SPRINGFIELD", 2014))
        closures = pd.DataFrame([_closure(), _closure("Nowhere")])
        assert list(match_closures(closures, providers)["match_method"]) == ["name_city", "unmatched"]


class TestCheckMatches:
    """check_matches stops the pipeline instead of writing a wrong crosswalk."""

    PROVIDERS = _providers(("450001", "SPRINGFIELD", 2014))

    @staticmethod
    def _crosswalk(*rows: tuple[str, str]) -> pd.DataFrame:
        return pd.DataFrame([
            {"sheps_name": "Valley", "sheps_city": city, "sheps_state": "TX",
             "sheps_closure_year": 2014, "resolved_ccn": ccn} for ccn, city in rows])

    def test_correct_match_passes(self) -> None:
        check_matches(self._crosswalk(("450001", "Springfield")), self.PROVIDERS)

    @pytest.mark.parametrize("rows", [
        (("450001", "Springfield"), ("450001", "Springfield")),  # one CCN, two closures
        (("450001", "Shelbyville"),),                            # hospital elsewhere
        (("450999", "Springfield"),),                            # CCN without reports
    ])
    def test_wrong_match_raises(self, rows: tuple) -> None:
        with pytest.raises(ValueError):
            check_matches(self._crosswalk(*rows), self.PROVIDERS)


def test_reviewed_matches_give_a_reason() -> None:
    """Every hand decision must say why, whether or not it names a hospital."""
    for closure, (ccn, reason) in REVIEWED_MATCHES.items():
        assert reason.strip(), closure
        assert ccn == "" or (ccn.isdigit() and len(ccn) == 6), closure
