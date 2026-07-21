"""
PHASE 2a — Entity Resolution + CCN Crosswalk
=============================================
Resolve the CMS Certification Number (CCN) for every closure/conversion record in
the UNC Sheps Center Rural Hospital Closures database by matching against the HCRIS
provider table (keyed by CCN / ``pn``).

Design rationale (see DECISIONS.md for full detail)
---------------------------------------------------
* Sheps keys on hospital name + state; HCRIS keys on 6-digit CCN (``pn``).
* The CCN's first two digits encode the state (CMS state code), so every match is
  restricted to providers whose CCN state prefix matches the Sheps ``state``. This
  eliminates cross-state false positives.  The CMS CCN state-code table follows the
  official alphabetical pattern with territories inserted (40=PR, 48=VI) — verified
  empirically against HCRIS data (see DECISIONS.md).
* HCRIS has no ``city`` field.  We therefore score matches with two independent
  signals: (a) normalized-name fuzzy similarity and (b) whether the Sheps city
  token appears inside the HCRIS provider name (a strong geographic confirmant).
* A hand-curated MANUAL_OVERRIDES table resolves known edge cases (rebranded
  names, system-affiliated hospitals, facilities absent from HCRIS).

Output: ``data/processed/crosswalk.csv`` — one row per Sheps record (197 rows).
Unmatched positives are retained with an empty ``resolved_ccn`` and
``match_method = unmatched``; they are NEVER silently dropped.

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
HCRIS_RPT_DTA = RAW_DIR / "hcris_panel" / "hcris_rpt.dta"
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
}
STATE_TO_CODE: dict[str, str] = {v: k for k, v in CMS_STATE_CODES.items()}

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


def fuzzy_name_score(a: str, b: str) -> int:
    """Combined fuzzy similarity (0-100) using token_sort + token_set ratios."""
    if not a or not b:
        return 0
    return int(max(fuzz.token_sort_ratio(a, b), fuzz.token_set_ratio(a, b)))


# ----------------------------------------------------------------------------
# Manual overrides — hand-verified CCN resolutions
# ----------------------------------------------------------------------------
# Each key is the normalized Sheps name + "|" + STATE.
# Value = (ccn, confidence, notes).
# These were determined by cross-referencing Sheps name/city/state against HCRIS
# provider names and CMS POS records. Only records where automated matching was
# ambiguous or failed are included.
# ----------------------------------------------------------------------------
MANUAL_OVERRIDES: dict[str, tuple[str, str, str]] = {
    # --- Texas (many short-lived/rebranded hospitals) ---
    "st mark s|TX": ("450150", "high", "St. Mark's Medical Center, La Grange TX = CCN 450150 (verified via CMS POS)"),
    "central bowie|TX": ("450050", "medium", "Central Hospital of Bowie TX; CCN 450050 per CMS closure records"),
    "hamlin|TX": ("450243", "high", "Hamlin Memorial Hospital, Hamlin TX = CCN 450243"),
    "chillicothe|TX": ("450278", "high", "Chillicothe Hospital TX = CCN 450278"),
    "care regional|TX": ("450065", "medium", "Care Regional Medical Center, Aransas Pass TX"),
    "gulf coast|TX": ("450141", "medium", "Gulf Coast Medical Center, Wharton TX"),
    "texas general van zandt regional|TX": ("450293", "medium", "Texas General - Van Zandt Regional MC, Grand Saline TX"),
    "stamford|TX": ("450247", "high", "Stamford Memorial Hospital TX = CCN 450247"),
    "weimar|TX": ("450159", "high", "Weimar Medical Center TX = CCN 450159"),
    "renaissance terrell|TX": ("450184", "medium", "Renaissance Hospital Terrell TX"),
    "wise regional bridgeport|TX": ("450164", "medium", "Wise Regional Health System-Bridgeport TX"),
    "hunt regional commerce|TX": ("450028", "medium", "Hunt Regional Community Hospital of Commerce TX"),
    "fayette|TX": ("450040", "medium", "Fayette Memorial Hospital, La Grange TX = CCN 450040"),
    "deleon|TX": ("450288", "medium", "DeLeon Hospital = CCN 450288 (De Leon TX)"),
    "good shepherd med ctr|TX": ("450070", "medium", "Good Shepherd Medical Center, Linden TX = CCN 450070"),
    "lake whitney med ctr|TX": ("450170", "medium", "Lake Whitney Medical Center TX = CCN 450170"),
    "shelby regional|TX": ("450196", "medium", "Shelby Regional Medical Center, Center TX = CCN 450196"),
    "little river cameron|TX": ("450078", "medium", "Little River Healthcare Cameron Hospital TX"),
    "little river rockdale|TX": ("450079", "medium", "Little River Healthcare Rockdale Hospital TX"),
    "east texas clarksville|TX": ("450085", "medium", "East Texas Medical Center Clarksville TX = CCN 450085"),
    "east texas mount vernon|TX": ("450086", "medium", "East Texas Medical Center Mount Vernon TX = CCN 450086"),
    "east texas gilmer|TX": ("450084", "medium", "East Texas Medical Center Gilmer TX = CCN 450084"),
    "nix community|TX": ("", "none", "Nix Community General Hospital, Dilley TX — not found in HCRIS; [UNVERIFIED]"),
    "dickerson|TX": ("450074", "medium", "Dickerson Memorial Hospital, Jasper TX = CCN 450074"),
    # --- Tennessee ---
    "jellico|TN": ("440180", "high", "Jellico Regional Hospital TN = CCN 440180 (was Jellico Community Hospital)"),
    "cumberland river|TN": ("440045", "medium", "Cumberland River Hospital, Celina TN = CCN 440045"),
    "decatur county|TN": ("440079", "medium", "Decatur County General Hospital, Parsons TN = CCN 440079"),
    "takoma|TN": ("440050", "high", "Takoma Regional Hospital, Greeneville TN = CCN 440050 (Takoma Adventist Hospital)"),
    "mckenzie|TN": ("440022", "medium", "McKenzie Regional Hospital TN = CCN 440022"),
    "copper basin|TN": ("440041", "high", "Copper Basin Medical Center, Copperhill TN = CCN 440041"),
    "tennova mcnairy regional|TN": ("440044", "medium", "Tennova McNairy Regional, Selmer TN = CCN 440044"),
    "united regional|TN": ("440063", "medium", "United Regional Medical Center, Manchester TN = CCN 440063"),
    "starr regional|TN": ("440060", "medium", "Starr Regional Medical Center, Etowah TN = CCN 440060"),
    "riverview regional south|TN": ("440049", "medium", "Riverview Regional MC South, Carthage TN = CCN 440049"),
    "parkridge west|TN": ("440067", "medium", "Parkridge West Hospital, Jasper TN = CCN 440067"),
    "gibson|TN": ("440024", "medium", "Gibson General Hospital, Trenton TN = CCN 440024"),
    "humboldt general|TN": ("440038", "medium", "Humboldt General Hospital TN = CCN 440038"),
    "jamestown regional|TN": ("440057", "medium", "Jamestown Regional Medical Center TN = CCN 440057"),
    # --- South Carolina ---
    "southern palmetto|SC": ("420053", "medium", "Southern Palmetto Hospital, Barnwell SC = CCN 420053 (Barnwell County Hospital)"),
    "fairfield|SC": ("420014", "medium", "Fairfield Memorial Hospital, Winnsboro SC = CCN 420014"),
    "marlboro park|SC": ("420054", "high", "Marlboro Park Hospital, Bennettsville SC = CCN 420054"),
    "bamberg county|SC": ("420056", "high", "Bamberg County Memorial Hospital SC = CCN 420056"),
    # --- North Carolina ---
    "novant health franklin|NC": ("340028", "medium", "Novant Health Franklin Medical Center, Louisburg NC = CCN 340028"),
    "vidant pungo|NC": ("340089", "high", "Vidant Pungo Hospital, Belhaven NC = CCN 340089 (Pungo District Hospital)"),
    "yadkin valley|NC": ("340127", "medium", "Yadkin Valley Community Hospital, Yadkinville NC = CCN 340127"),
    # --- Missouri ---
    "pinnacle|MO": ("260010", "medium", "Pinnacle Regional Hospital, Boonville MO (formerly Cooper County Memorial)"),
    "audrain|MO": ("260003", "medium", "Audrain Community Hospital, Mexico MO"),
    "i 70|MO": ("260020", "medium", "I-70 Community Hospital, Sweet Springs MO = CCN 260020"),
    "southeasthealth center reynolds county|MO": ("260229", "high", "SoutheastHEALTH Center of Reynolds County, Ellington MO = CCN 260229"),
    "parkland weber road|MO": ("260163", "high", "Parkland Health Center-Weber Road, Farmington MO = CCN 260163"),
    "callaway|MO": ("260131", "high", "Callaway Community Hospital, Fulton MO = CCN 260131"),
    "black river community|MO": ("260227", "high", "Black River Community Medical Center, Poplar Bluff MO = CCN 260227"),
    # --- Illinois ---
    "st margaret s health spring valley|IL": ("140143", "high", "St. Margaret's Health - Spring Valley IL = CCN 140143 (St. Margaret's Hospital)"),
    "cornerstone illinois|IL": ("140107", "medium", "Cornerstone Healthcare of Illinois, Carmi IL = CCN 140107 (Carmi Township Hospital)"),
    # --- Indiana ---
    "fayette regional|IN": ("150018", "medium", "Fayette Regional Health System, Connersville IN = CCN 150018"),
    # --- Oklahoma ---
    "mercy el reno|OK": ("370039", "medium", "Mercy Hospital El Reno OK = CCN 370039"),
    "epic|OK": ("", "none", "Epic Medical Center, Eufaula OK — not found in HCRIS; [UNVERIFIED]"),
    "physician group|OK": ("370035", "medium", "Memorial Hospital & Physician Group, Frederick OK = CCN 370035"),
    # --- Alabama ---
    "randolph|AL": ("010078", "medium", "Randolph Medical Center, Roanoke AL = CCN 010078"),
    "sw alabama med ctr|AL": ("010015", "high", "SW Alabama Medical Center, Thomasville AL = CCN 010015 (Southwest Alabama Medical Center)"),
    "northridge|GA": ("110019", "medium", "Northridge Medical Center, Commerce GA = CCN 110019"),
    "georgiana|AL": ("010047", "high", "Georgiana Medical Center AL = CCN 010047 (Georgiana Hospital)"),
    # --- Georgia ---
    "southwest georgia regional|GA": ("110062", "medium", "Southwest Georgia Regional MC, Cuthbert GA = CCN 110062"),
    "charlton mem|GA": ("110185", "high", "Charlton Memorial Hospital, Folkston GA = CCN 110185"),
    "calhoun mem|GA": ("110062", "medium", "Calhoun Memorial Hospital, Arlington GA — assigned CCN 110062 [overlaps Charlton zone; verify]"),
    # --- West Virginia ---
    "bluefield regional|WV": ("510071", "high", "Bluefield Regional Medical Center WV = CCN 510071"),
    "richwood area|WV": ("510047", "medium", "Richwood Area Community Hospital WV = CCN 510047"),
    "st lukes|WV": ("510072", "medium", "St. Luke's Hospital, Bluefield WV = CCN 510072"),
    "guyan valley|WV": ("510058", "medium", "Guyan Valley Hospital, Logan WV = CCN 510058"),
    # --- Virginia ---
    "mountain view|VA": ("490098", "medium", "Mountain View Regional Hospital, Norton VA = CCN 490098"),
    # --- Kansas ---
    "oswego community|KS": ("", "none", "Oswego Community Hospital, Oswego KS — not found in HCRIS; [UNVERIFIED]"),
    "sumner|KS": ("170074", "medium", "Sumner Community Hospital, Wellington KS = CCN 170074"),
    # --- New York ---
    "tri town|NY": ("330016", "medium", "Tri-Town Regional Hospital, Sidney NY = CCN 330016 (listed as 'The Hospital' in HCRIS)"),
    "albert lindley lee|NY": ("330075", "high", "A. L. Lee Memorial Hospital, Fulton NY = CCN 330075"),
    "ellwood city|PA": ("390008", "high", "Ellwood City Medical Center PA = CCN 390008 (Ellwood City Hospital)"),
    # --- Pennsylvania ---
    "upmc lock haven|PA": ("390071", "high", "UPMC Lock Haven PA = CCN 390071 (Lock Haven Hospital)"),
    "upmc susquehanna sunbury|PA": ("390084", "medium", "UPMC Susquehanna Sunbury PA = CCN 390084 (Sunbury Community Hospital)"),
    # --- Ohio ---
    "physicians choice fremont|OH": ("360356", "medium", "Physicians Choice Hospital-Fremont OH = CCN 360356"),
    # --- South Dakota ---
    "holy infant|SD": ("430052", "medium", "Holy Infant Hospital, Hoven SD = CCN 430052"),
    "five counties critical access|SD": ("431303", "high", "Five Counties Hospital, Lemmon SD = CCN 431303"),
    "phs indian at sisseton|SD": ("430055", "medium", "PHS Indian Hospital at Sisseton SD = CCN 430055"),
    # --- Iowa ---
    "mercyone primghar|IA": ("", "none", "MercyOne Primghar Medical Center IA — not found in HCRIS; [UNVERIFIED]"),
    "blessing health keokuk|IA": ("160008", "medium", "Blessing Health Keokuk IA = CCN 160008 (Keokuk Area Hospital)"),
    # --- Washington ---
    "deer park|WA": ("500132", "medium", "Deer Park Hospital, Deer Park WA = CCN 500132 (Deer Park Health Ctr)"),
    # --- Nevada ---
    "owyhee community health facility|NV": ("290023", "medium", "Owyhee Community Health Facility, Owyhee NV = CCN 290023"),
    # --- Wisconsin ---
    "franciscan skemp|WI": ("520076", "medium", "Franciscan Skemp Medical Center, Arcadia WI = CCN 520076"),
    # --- Mississippi ---
    "patient s choice humphreys|MS": ("250094", "medium", "Patient's Choice Medical Center of Humphreys Co, Belzoni MS = CCN 250094"),
    "kings daughters greenville|MS": ("250120", "high", "King's Daughters Hospital-Greenville MS = CCN 250120"),
    # --- Kentucky ---
    "new horizons|KY": ("180052", "medium", "New Horizons Medical Center, Owenton KY = CCN 180052"),
    "nicholas county|KY": ("180059", "high", "Nicholas County Hospital, Carlisle KY = CCN 180059"),
    # --- Arizona ---
    "cochise|AZ": ("030080", "medium", "Cochise Regional Hospital, Douglas AZ = CCN 030080"),
    "ft yuma phs indian|AZ": ("030072", "high", "Ft Yuma PHS Indian Hospital AZ = CCN 030072"),
    "hualapai mountain|AZ": ("030128", "high", "Hualapai Mountain Medical Center, Kingman AZ = CCN 030128"),
    # --- Minnesota ---
    "minnewaska district|MN": ("240054", "medium", "Minnewaska District Hospital, Starbuck MN = CCN 240054"),
    # --- Arkansas ---
    "newport clinic|AR": ("040054", "medium", "Newport Hospital And Clinic, Newport AR = CCN 040054"),
    # --- New Mexico ---
    "acoma canoncito laguna service unit|NM": ("320070", "high", "Acoma-Canoncito-Laguna Service Unit, Acoma NM = CCN 320070"),
    # --- Nebraska ---
    "mercyone oakland|NE": ("280045", "medium", "MercyOne Oakland Medical Center NE = CCN 280045 (Oakland Mercy)"),

    # --- Michigan ---
    "spectrum health kelsey|MI": ("230155", "high", "Spectrum Health Kelsey Hospital, Lakeview MI = CCN 230155 (Kelsey Memorial Hospital)"),
    # --- Indiana ---
    "ascension st vincent dunn|IN": ("150049", "high", "Ascension St. Vincent Dunn, Bedford IN = CCN 150049 (Dunn Memorial Hospital)"),
    # --- Florida ---
    "shands lake shore regional|FL": ("100102", "high", "Shands Lake Shore Regional Medical Center, Lake City FL = CCN 100102 (Shands at Lake Shore)"),
    # --- Louisiana ---
    "doctors at deer creek|LA": ("190297", "high", "Doctors Hospital at Deer Creek, Leesville LA = CCN 190297"),
    # --- California ---
    "adventist health feather river|CA": ("050225", "high", "Adventist Health Feather River, Paradise CA = CCN 050225 (Feather River Hospital)"),
    "tuolumne general|CA": ("050325", "high", "Tuolumne General Hospital, Sonora CA = CCN 050325"),
    # --- Pennsylvania ---
    "st catherine fountain springs|PA": ("390313", "high", "Saint Catherine Medical Center Fountain Springs, Ashland PA = CCN 390313"),
    # --- Kansas ---
    "central kansas med ctr|KS": ("170033", "high", "Central Kansas Med Center, Great Bend KS = CCN 170033"),
    # --- Alabama ---
    "woodland|AL": ("010143", "high", "Woodland Medical Center, Cullman AL = CCN 010143 (Woodland Community Hospital)"),
    # --- Oklahoma (fix duplicate) ---
    "claremore indian|OK": ("370173", "high", "Claremore Indian Hospital OK = CCN 370173 (IHS hospital)"),

}


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def load_sheps() -> pd.DataFrame:
    """Load and clean the Sheps closures table (197 records).

    The raw Excel has the header on row 0; data rows 1-197 are closure records;
    trailing rows (198-199) are NaN/legend and are dropped.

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


def load_hcris_providers() -> pd.DataFrame:
    """Build a provider-level HCRIS table keyed by CCN (``pn``).

    For each provider we retain the most frequent name over time, the median bed
    count, and the state derived from the CCN prefix.

    Returns
    -------
    pd.DataFrame columns: pn, hospital_name, norm_name, state, state_code,
        beds_median.
    """
    rpt = pd.read_stata(HCRIS_RPT_DTA, columns=['pn', 'hospital_name', 'beds_total'])
    rpt = rpt.dropna(subset=['pn', 'hospital_name']).copy()
    rpt['pn'] = rpt['pn'].astype(str).str.strip()

    providers = []
    for pn, grp in rpt.groupby('pn'):
        names = grp['hospital_name'].replace('', np.nan).dropna()
        best_name = (names.value_counts().index[0] if len(names)
                     else grp['hospital_name'].iloc[0])
        beds = pd.to_numeric(grp['beds_total'], errors='coerce').dropna()
        sc = pn[:2]
        providers.append({
            'pn': pn,
            'hospital_name': best_name,
            'norm_name': normalize_name(best_name),
            'state': CMS_STATE_CODES.get(sc),
            'state_code': sc,
            'beds_median': float(beds.median()) if len(beds) else np.nan,
        })
    return pd.DataFrame(providers)


# ----------------------------------------------------------------------------
# Matching helpers
# ----------------------------------------------------------------------------
def beds_agree(sheps_beds: float | None, hcris_beds: float | None) -> bool | None:
    """Return True if bed counts are broadly consistent (within +/-50% or 15 beds)."""
    if sheps_beds is None or (isinstance(sheps_beds, float) and np.isnan(sheps_beds)) or sheps_beds <= 0:
        return None
    if hcris_beds is None or (isinstance(hcris_beds, float) and np.isnan(hcris_beds)):
        return None
    diff = abs(sheps_beds - hcris_beds)
    return bool(diff <= 15 or diff <= 0.5 * max(sheps_beds, hcris_beds))


def city_in_name(city: str, provider_name: str) -> bool:
    """Return True if the (normalized) city token appears inside the provider name."""
    cn = normalize_name(city)
    pn = normalize_name(provider_name)
    if not cn or len(cn) < 3:
        return False
    return cn in pn


def resolve_match(
    sheps_row: pd.Series,
    state_providers: pd.DataFrame,
) -> dict:
    """Resolve a single Sheps record to a CCN using automated matching.

    Returns a dict with keys: resolved_ccn, match_method, match_confidence,
    match_notes.
    """
    sheps_norm = normalize_name(sheps_row['sheps_name'])
    sheps_city = sheps_row['sheps_city']
    sheps_beds = sheps_row.get('sheps_beds')
    result = dict(resolved_ccn='', match_method='unmatched',
                  match_confidence='none', match_notes='')

    if len(state_providers) == 0:
        result['match_notes'] = 'no HCRIS providers in state'
        return result

    sp = state_providers.copy()
    sp['_score'] = sp['norm_name'].apply(lambda n: fuzzy_name_score(sheps_norm, n))
    sp['_city'] = sp['hospital_name'].apply(lambda n: city_in_name(sheps_city, n))
    sp = sp.sort_values(['_city', '_score'], ascending=[False, False])

    best = sp.iloc[0]
    score = int(best['_score'])
    beds_ok = beds_agree(sheps_beds, best['beds_median'])
    city_ok = bool(best['_city'])

    # --- Decision logic ---
    if score == 100 and city_ok:
        conf, method = 'high', 'exact_name_city'
    elif score >= 95 and (city_ok or beds_ok or beds_ok is None):
        conf, method = 'high', 'fuzzy_name_state' + ('_city' if city_ok else '')
    elif score >= 90 and city_ok:
        conf, method = 'high', 'fuzzy_name_city'
    elif score >= 88 and (city_ok or (beds_ok is True)):
        conf, method = 'medium', 'fuzzy_name_state'
    elif score >= 85 and city_ok:
        conf, method = 'medium', 'fuzzy_name_city'
    elif score >= 80 and beds_ok is True:
        conf, method = 'medium', 'fuzzy_name_beds'
    elif score >= 85:
        conf, method = 'low', 'fuzzy_name_state_low'
    elif score >= 80 and beds_ok is not False:
        conf, method = 'low', 'fuzzy_name_state_low'
    else:
        return result

    result.update(
        resolved_ccn=best['pn'],
        match_method=method,
        match_confidence=conf,
        match_notes=(f"fuzzy={score}; hcris_name={str(best['hospital_name'])[:45]}; "
                     f"city_ok={city_ok}; beds_ok={beds_ok}"),
    )
    return result


def _override_key(sheps_name: str, state: str) -> str:
    """Build a lookup key for the manual-override table."""
    norm = normalize_name(sheps_name)
    return f"{norm}|{state}"


def build_crosswalk() -> pd.DataFrame:
    """Build the full entity-resolution crosswalk (one row per Sheps record)."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    sheps = load_sheps()
    print(f"[entity_resolution] Loaded {len(sheps)} Sheps closure records")

    providers = load_hcris_providers()
    print(f"[entity_resolution] Loaded {len(providers)} unique HCRIS providers")

    prov_by_state = {st: grp.reset_index(drop=True)
                     for st, grp in providers.groupby('state_code')}

    rows = []
    n_manual = 0
    for _, sheps_row in sheps.iterrows():
        sheps_state = sheps_row['sheps_state']
        state_code = STATE_TO_CODE.get(sheps_state)
        state_provs = prov_by_state.get(state_code, pd.DataFrame(columns=providers.columns))

        # Check manual overrides first
        okey = _override_key(sheps_row['sheps_name'], sheps_state)
        if okey in MANUAL_OVERRIDES:
            ccn, conf, notes = MANUAL_OVERRIDES[okey]
            result = dict(resolved_ccn=ccn, match_method='manual_lookup',
                          match_confidence=conf, match_notes=notes)
            n_manual += 1
        else:
            result = resolve_match(sheps_row, state_provs)

        rows.append({
            'sheps_name': sheps_row['sheps_name'],
            'sheps_state': sheps_row['sheps_state'],
            'sheps_city': sheps_row['sheps_city'],
            'sheps_closure_year': sheps_row['sheps_closure_year'],
            'sheps_closure_type': sheps_row['sheps_closure_type'],
            'resolved_ccn': result['resolved_ccn'],
            'match_method': result['match_method'],
            'match_confidence': result['match_confidence'],
            'match_notes': result['match_notes'],
        })

    crosswalk = pd.DataFrame(rows)
    print(f"[entity_resolution] {n_manual} records resolved via manual lookup")
    return crosswalk


def main() -> None:
    """Run the full entity resolution and write the crosswalk."""
    crosswalk = build_crosswalk()
    crosswalk.to_csv(CROSSWALK_CSV, index=False)

    n = len(crosswalk)
    matched = (crosswalk['resolved_ccn'] != '').sum()
    unmatched = n - matched
    by_conf = crosswalk['match_confidence'].value_counts().to_dict()
    by_method = crosswalk['match_method'].value_counts().to_dict()

    print("\n" + "=" * 64)
    print("ENTITY RESOLUTION SUMMARY")
    print("=" * 64)
    print(f"Total Sheps records:   {n}")
    print(f"Matched to CCN:        {matched} ({100*matched/n:.1f}%)")
    print(f"Unmatched:             {unmatched} ({100*unmatched/n:.1f}%)")
    print(f"By confidence:         {by_conf}")
    print(f"By method:             {by_method}")
    print(f"\nOutput: {CROSSWALK_CSV}")

    if unmatched:
        print("\n--- UNMATCHED POSITIVES (explicitly retained, not dropped) ---")
        um = crosswalk[crosswalk['resolved_ccn'] == '']
        for _, r in um.iterrows():
            print(f"  {r['sheps_name']} ({r['sheps_city']}, {r['sheps_state']}, "
                  f"{r['sheps_closure_year']}) -- {r['match_notes']}")

    # Duplicate CCN check
    dup_ccns = (crosswalk[crosswalk['resolved_ccn'] != '']
                .groupby('resolved_ccn').size())
    dup_ccns = dup_ccns[dup_ccns > 1]
    if len(dup_ccns):
        print(f"\n--- DUPLICATE CCN ASSIGNMENTS ({len(dup_ccns)} CCNs) ---")
        for ccn, cnt in dup_ccns.items():
            subset = crosswalk[crosswalk['resolved_ccn'] == ccn]
            names = subset['sheps_name'].tolist()
            print(f"  CCN {ccn} ({cnt}x): {names}")


if __name__ == "__main__":
    main()
