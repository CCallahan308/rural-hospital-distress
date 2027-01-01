"""
PHASE 2a — Entity Resolution + CCN Crosswalk
=============================================
Find the CMS Certification Number (CCN) of every closure/conversion record in the
UNC Sheps Center Rural Hospital Closures database.

Three public sources are compared:

* The Sheps list has a name, a city and a state, but no CCN.
* The HCRIS cost reports have a CCN and a name for every year, but no city.
* CMS's Provider of Services (POS) file has the city and state of every CCN,
  closed hospitals included.

A candidate must be in the closure's state *and city*, and its last cost report
must fall within ``MAX_YEARS_APART`` years of the closure. A hospital that still
files reports years later is a different hospital. Candidates are then ranked by
name, years between closure and last report, and beds. See DECISIONS.md.

``REVIEWED_MATCHES`` holds the few records decided by hand, with reasons. It is
checked by the same rule on the city as every other match.

Output: ``data/processed/crosswalk.csv`` — one row per Sheps record. Records
without a CCN are kept with an empty ``resolved_ccn`` and ``match_method =
unmatched``; they are never silently dropped.

Run: ``python -m src.data.entity_resolution``
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
SHEPS_XLSX = RAW_DIR / "sheps_closures" / "Closures-Database-for-Web.xlsx"
HCRIS_HOSPYEAR_CSV = RAW_DIR / "hcris_panel" / "hcris_hospyear.csv"
POS_CSV = RAW_DIR / "provider_of_services" / "provider_of_services.csv"
CROSSWALK_CSV = PROCESSED_DIR / "crosswalk.csv"

# ----------------------------------------------------------------------------
# CMS CCN state-code map (first 2 digits of the CCN)
#
# Verified empirically against the HCRIS provider table: 01-39 follow alphabetical
# order (AL..PA); then 40=PR (Puerto Rico), 41=RI, 42=SC, 43=SD, 44=TN, 45=TX,
# 46=UT, 47=VT, 48=VI (US Virgin Islands), 49=VA, 50=WA, 51=WV, 52=WI, 53=WY.
# (Territories PR and VI are inserted at their alphabetical positions among the
# states that follow them, matching the CMS published code list.)
# ----------------------------------------------------------------------------
CMS_STATE_CODES: dict[str, str] = {
    '01': 'AL', '02': 'AK', '03': 'AZ', '04': 'AR', '05': 'CA', '06': 'CO',
    '07': 'CT', '08': 'DE', '09': 'DC', '10': 'FL', '11': 'GA', '12': 'HI',
    '13': 'ID', '14': 'IL', '15': 'IN', '16': 'IA', '17': 'KS', '18': 'KY',
    '19': 'LA', '20': 'ME', '21': 'MD', '22': 'MA', '23': 'MI', '24': 'MN',
    '25': 'MS', '26': 'MO', '27': 'MT', '28': 'NE', '29': 'NV', '30': 'NH',
    '31': 'NJ', '32': 'NM', '33': 'NY', '34': 'NC', '35': 'ND', '36': 'OH',
    '37': 'OK', '38': 'OR', '39': 'PA', '40': 'PR', '41': 'RI', '42': 'SC',
    '43': 'SD', '44': 'TN', '45': 'TX', '46': 'UT', '47': 'VT', '48': 'VI',
    '49': 'VA', '50': 'WA', '51': 'WV', '52': 'WI', '53': 'WY',
    '67': 'TX', '71': 'LA',  # second ranges, used when the first ran out
}

# ----------------------------------------------------------------------------
# Name normalization
# ----------------------------------------------------------------------------
_SUFFIX_PATTERNS = [
    r'\bmedical center\b', r'\bmedical centre\b', r'\bmedical ctr\b',
    r'\bregional medical center\b', r'\bregional hospital\b',
    r'\bcommunity hospital\b', r'\bgeneral hospital\b',
    r'\bmemorial hospital\b', r'\bmemorial\b',
    r'\bhealth system\b', r'\bhealthcare\b', r'\bhealth care\b',
    r'\bhealth center\b', r'\bhealth ctr\b', r'\bhospital\b', r'\bhosp\b',
    r'\binc\b', r'\bincorporated\b', r'\bllc\b', r'\bltd\b', r'\bcorp\b',
    r'\bcorporation\b', r'\bco\b', r'\bthe\b', r'\band\b', r'\b&\b',
    r'\bof\b', r'\bsystem\b', r'\bcampus\b',
]


def normalize_name(name: object) -> str:
    """Normalize a hospital name for comparison.

    Lowercases, unifies abbreviations (saint→st), strips punctuation, removes
    common organizational/facility suffixes (Hospital, Medical Center, Inc, ...)
    and collapses whitespace. This lets e.g. "Sturgis Hospital" and
    "Sturgis Community Hospital" compare nearly equal.

    Parameters
    ----------
    name : str
        Raw hospital / provider name.

    Returns
    -------
    str
        Normalized comparison key.
    """
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return ""
    s = str(name).lower().strip()
    s = s.replace("saint", "st")
    s = s.replace("st.", "st")
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    for pat in _SUFFIX_PATTERNS:
        s = re.sub(pat, " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def fuzzy_name_score(a: str, b: str) -> float:
    """Mean of the token_sort and token_set ratios (0-100) of two normalized names.

    token_set alone gives 100 whenever one name's words are all in the other
    ("valley" and "valley memorial"), so it cannot decide a match by itself.
    """
    if not a or not b:
        return 0.0
    return (fuzz.token_sort_ratio(a, b) + fuzz.token_set_ratio(a, b)) / 2


# Cities that the Sheps list and the POS file write differently.
CITY_ALIASES: dict[tuple[str, str], str] = {
    ("BENNETSVILLE", "SC"): "BENNETTSVILLE",  # misspelled in the Sheps list
    ("ACOMA", "NM"): "SAN FIDEL",  # Acoma-Canoncito-Laguna hospital's postal city
}


def city_key(city: object, state: str) -> str:
    """Comparison key of a city: letters and digits, with Saint and Mount shortened."""
    if city is None or (isinstance(city, float) and np.isnan(city)):
        return ""
    name = re.sub(r"\s+", " ", str(city)).strip().upper()
    name = CITY_ALIASES.get((name, state), name)
    words = re.sub(r"[^a-z0-9]+", " ", name.lower()).split()
    return "".join({"saint": "st", "mount": "mt"}.get(w, w) for w in words)


# ----------------------------------------------------------------------------
# Records decided by hand
# ----------------------------------------------------------------------------
# Key = (Sheps name, state, closure year). Value = (ccn, reason).
# An empty CCN means that no cost report belongs to the closure. Names, cities
# and termination dates are from the POS file (3rd quarter of 2026), report years
# from HCRIS.
REVIEWED_MATCHES: dict[tuple[str, str, int], tuple[str, str]] = {
    ("St. Mark's Medical Center", "TX", 2023): (
        "670004", "Same name and city, reports 2005-2023. 670782 is its rural emergency hospital number, without history."),
    ("Pinnacle Regional Hospital", "MO", 2020): (
        "260004", "Cooper County hospital in Boonville under its earlier name, 46 beds in both; terminated 2020-07-15."),
    ("Southern Maine Health Care - Sanford Medical Center", "ME", 2015): (
        "200040", "Goodall Hospital in Sanford, merged into Southern Maine Health Care in 2014; reports end in 2013."),
    ("United Regional Medical Center", "TN", 2015): (
        "441308", "Medical Center of Manchester, terminated 2015-07-01. The other Manchester hospital, 440007, used the "
                  "name United Regional earlier and still reports."),
    ("Tuolumne General Hosp", "CA", 2007): (
        "050325", "Same name and city. Reports run to 2011, after inpatient care ended."),
    ("Bradford Regional Medical Center", "PA", 2026): (
        "", "390118 stopped reporting in 2018, eight years before the closure."),
    ("Mid Coast Medical Center - Trinity", "TX", 2025): (
        "", "670331 has no cost reports in HCRIS."),
    ("Community HealthCare System - St. Marys", "KS", 2021): (
        "", "Campus of 171354 in Onaga, which still reports."),
    ("Central Hospital of Bowie", "TX", 2020): (
        "", "450497 stopped reporting in 2015, five years before the closure."),
    ("Mountain View Regional Hospital", "VA", 2020): (
        "", "490027 was terminated in 2012, eight years before the closure."),
    ("Texas General - Van Zandt Regional Medical Center", "TX", 2019): (
        "", "670117 has no cost reports in HCRIS."),
    ("Albert Lea - Mayo Clinic Health System", "MN", 2019): (
        "", "Campus of 240043, which still reports for Albert Lea and Austin."),
    ("Takoma Regional Hospital", "TN", 2019): (
        "", "440050 lives on as Greeneville Community Hospital."),
    ("Davie Medical Center – Mocksville", "NC", 2017): (
        "", "341313 was terminated in 2013; 340187 lives on in Bermuda Run."),
    ("St. Andrews Hospital", "ME", 2013): (
        "", "200006 stopped reporting in 1999."),
    ("Owyhee Community Health Facility", "NV", 2007): (
        "", "291305 has no cost reports in HCRIS."),
    ("Ft Yuma PHS Indian Hosp", "AZ", 2007): (
        "", "031310 has no cost reports in HCRIS."),
}


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def load_sheps() -> pd.DataFrame:
    """Load and clean the Sheps closures table (198 records in December 2026).

    The raw Excel has the header on row 0, then one row per closure. Trailing
    blank and legend rows are dropped.

    Returns
    -------
    pd.DataFrame with columns: sheps_name, sheps_city, sheps_state, sheps_beds,
        sheps_closure_year, sheps_closure_type.
    """
    raw = pd.read_excel(SHEPS_XLSX, sheet_name='Sheet1', header=0)
    raw = raw[raw['Hospital'].notna() & raw['Closure Year'].notna()].copy()
    raw = raw[~raw['Closure Year'].astype(str).str.contains(
        'Closed|Converted|updated', case=False, na=False)]

    df = pd.DataFrame({
        'sheps_name': raw['Hospital'].astype(str).str.strip(),
        'sheps_city': (raw['City'].astype(str).str.strip().str.upper()
                       .str.replace(r'\s+', ' ', regex=True)),
        'sheps_state': raw['State'].astype(str).str.strip().str.upper(),
        'sheps_beds': pd.to_numeric(raw['# of Beds'], errors='coerce'),
        'sheps_closure_year': pd.to_numeric(raw['Closure Year'], errors='coerce').astype('Int64'),
        'sheps_closure_type': raw.iloc[:, 12].apply(
            lambda x: 'complete' if str(x).strip() == '0'
            else ('converted' if str(x).strip() == '1' else 'unknown')),
    })
    df = df[df['sheps_name'].notna() & (df['sheps_name'] != 'nan')].reset_index(drop=True)
    return df


def load_providers() -> pd.DataFrame:
    """Build one row per CCN with cost reports: every name, city, state, last year, beds.

    Returns
    -------
    pd.DataFrame indexed by 6-digit ``ccn``; columns: names (list of normalized
        names), last_name, city, state, last_year, beds.
    """
    pos = pd.read_csv(POS_CSV, dtype=str, encoding="latin-1",
                      usecols=["PRVDR_CTGRY_CD", "PRVDR_NUM", "FAC_NAME", "CITY_NAME", "STATE_CD"])
    pos = pos[pos["PRVDR_CTGRY_CD"].str.zfill(2) == "01"]  # 01 = hospital
    if pos.empty or pos["PRVDR_NUM"].duplicated().any():
        raise ValueError(f"{POS_CSV} must list each hospital once.")
    pos = pos.set_index("PRVDR_NUM")

    hcris = pd.read_csv(HCRIS_HOSPYEAR_CSV, usecols=["pn", "ayear", "hospital_name", "beds_total"],
                        dtype={"pn": str})
    hcris["ccn"] = hcris["pn"].str.zfill(6)

    rows = []
    for ccn, reports in hcris.sort_values("ayear").groupby("ccn"):
        listed = pos.loc[ccn] if ccn in pos.index else None
        names = list(reports["hospital_name"].dropna().unique())
        if listed is not None:
            names.append(listed["FAC_NAME"])
        beds = reports["beds_total"].dropna()
        rows.append({
            "ccn": ccn,
            "names": sorted({normalize_name(n) for n in names} - {""}),
            "last_name": names[-1] if names else "",
            "city": listed["CITY_NAME"] if listed is not None else "",
            "state": listed["STATE_CD"] if listed is not None else CMS_STATE_CODES.get(ccn[:2], ""),
            "last_year": int(reports["ayear"].max()),
            "beds": float(beds.iloc[-1]) if len(beds) else np.nan,
        })
    return pd.DataFrame(rows).set_index("ccn")


# ----------------------------------------------------------------------------
# Matching
# ----------------------------------------------------------------------------
#: Most years between a hospital's last cost report and its closure.
MAX_YEARS_APART: int = 3
#: Least mean name score (0-100) of a match made by the rule.
MIN_NAME_SCORE: float = 40.0
#: Least lead over the second-best candidate in the same city.
MIN_LEAD: float = 5.0


def beds_points(a: float, b: float) -> float:
    """15 for about the same number of beds, -20 when one has over twice as many."""
    if pd.isna(a) or pd.isna(b):
        return 0.0
    low, high = sorted((a, b))
    if high - low <= max(1.0, 0.1 * high):
        return 15.0
    return -20.0 if high > 2 * low + 10 else 0.0


def match_closure(closure: pd.Series, providers: pd.DataFrame, last_panel_year: int) -> dict | None:
    """Match one closure to a CCN by the rule in the module docstring.

    Returns None when no candidate qualifies or the best two are too close.
    """
    state = closure["sheps_state"]
    city = city_key(closure["sheps_city"], state)
    # A hospital that closed after the panel ends last reports in its final year.
    year = min(int(closure["sheps_closure_year"]), last_panel_year)
    near = providers[(providers["state"] == state)
                     & ((providers["last_year"] - year).abs() <= MAX_YEARS_APART)]
    name = normalize_name(closure["sheps_name"])

    scored = []
    for ccn, p in near.iterrows():
        if not city or city_key(p["city"], state) != city:
            continue
        name_score = max((fuzzy_name_score(name, n) for n in p["names"]), default=0.0)
        if name_score < MIN_NAME_SCORE:
            continue
        points = name_score - 5 * abs(p["last_year"] - year) + beds_points(closure["sheps_beds"], p["beds"])
        scored.append((points, name_score, ccn))
    if not scored:
        return None
    scored.sort(reverse=True)
    if len(scored) > 1 and scored[0][0] - scored[1][0] < MIN_LEAD:
        return None
    _, name_score, ccn = scored[0]
    return {"resolved_ccn": ccn, "match_method": "name_city",
            "match_confidence": "high" if name_score >= 80 else "medium",
            "match_notes": f"name score {name_score:.0f}"}


def check_matches(crosswalk: pd.DataFrame, providers: pd.DataFrame) -> None:
    """Raise if a CCN is used twice, has no cost reports, or is in another city."""
    matched = crosswalk[crosswalk["resolved_ccn"] != ""]
    errors = [f"{ccn} is used more than once" for ccn in
              matched.loc[matched["resolved_ccn"].duplicated(), "resolved_ccn"]]
    for _, row in matched.iterrows():
        ccn, state = row["resolved_ccn"], row["sheps_state"]
        if ccn not in providers.index:
            errors.append(f"{row['sheps_name']}: {ccn} has no cost reports")
            continue
        p = providers.loc[ccn]
        if p["state"] != state or city_key(p["city"], state) != city_key(row["sheps_city"], state):
            errors.append(f"{row['sheps_name']} ({row['sheps_city']}, {state}): {ccn} is in {p['city']}, {p['state']}")
    if errors:
        raise ValueError("Wrong matches in the crosswalk:\n  " + "\n  ".join(errors))


def match_closures(sheps: pd.DataFrame, providers: pd.DataFrame) -> pd.DataFrame:
    """Build the crosswalk, one row per Sheps record, and check every match."""
    last_panel_year = int(providers["last_year"].max())
    rows = []
    for _, closure in sheps.iterrows():
        key = (closure["sheps_name"], closure["sheps_state"], int(closure["sheps_closure_year"]))
        if key in REVIEWED_MATCHES:
            ccn, reason = REVIEWED_MATCHES[key]
            result = {"resolved_ccn": ccn, "match_method": "reviewed" if ccn else "unmatched",
                      "match_confidence": "medium" if ccn else "unmatched", "match_notes": reason}
        else:
            result = match_closure(closure, providers, last_panel_year) or {
                "resolved_ccn": "", "match_method": "unmatched", "match_confidence": "unmatched",
                "match_notes": "no single hospital in the city fits"}
        found = providers.loc[result["resolved_ccn"]] if result["resolved_ccn"] in providers.index else None
        rows.append({
            **closure[["sheps_name", "sheps_state", "sheps_city", "sheps_closure_year", "sheps_closure_type"]],
            **result,
            "matched_name": found["last_name"] if found is not None else "",
            "hcris_last_year": found["last_year"] if found is not None else pd.NA,
            "pos_city": found["city"] if found is not None else "",
        })
    crosswalk = pd.DataFrame(rows)
    check_matches(crosswalk, providers)
    return crosswalk


def main() -> None:
    """Match every closure and write the crosswalk."""
    crosswalk = match_closures(load_sheps(), load_providers())
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    crosswalk.to_csv(CROSSWALK_CSV, index=False)

    unmatched = crosswalk[crosswalk["resolved_ccn"] == ""]
    print(f"Closures: {len(crosswalk)}, with a CCN: {len(crosswalk) - len(unmatched)}, without: {len(unmatched)}")
    print(f"By method: {crosswalk['match_method'].value_counts().to_dict()}")
    print(f"Output: {CROSSWALK_CSV}\n\nWithout a CCN:")
    for _, r in unmatched.iterrows():
        print(f"  {r['sheps_name']} ({r['sheps_city']}, {r['sheps_state']}, {r['sheps_closure_year']}): {r['match_notes']}")


if __name__ == "__main__":
    main()
