"""Audit CAH reporting coverage across the three candidate quality outcomes.

Reads the four raw CMS Provider Data Catalog CSVs in data/raw/cms_quality/,
identifies the Critical Access Hospital universe from Hospital General
Information, then for every measure in HCAHPS, Complications & Deaths (PSI-90
incl. mortality), and Unplanned Hospital Visits (readmissions) counts:

  * total CAH rows for that measure
  * how many have a valid (non-suppressed, numeric) score
  * the effective coverage % (valid / total CAHs in universe)

Outputs:
  * data/interim/cah_coverage_audit.csv  (per-measure detail)
  * data/interim/cah_coverage_summary.csv (per-dataset rollup)
  * prints a summary table to stdout
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "cms_quality"
INTERIM = ROOT / "data" / "interim"
INTERIM.mkdir(parents=True, exist_ok=True)

# Sentinel values CMS uses to indicate suppression / not-applicable.
MISSING_TOKENS = {
    "Not Available",
    "Not Applicable",
    "Too Few Cases",
    "",
    "nan",
    "None",
}


def is_valid_score(val) -> bool:
    """True if a cell holds a usable numeric score (not suppressed)."""
    if pd.isna(val):
        return False
    s = str(val).strip()
    if s in MISSING_TOKENS:
        return False
    try:
        float(s)
        return True
    except (ValueError, TypeError):
        return False


# ---------------------------------------------------------------------------
# 1. Build the CAH universe
# ---------------------------------------------------------------------------
gen = pd.read_csv(RAW / "Hospital_General_Information.csv", dtype=str)
cah_ids = set(gen.loc[gen["Hospital Type"] == "Critical Access Hospitals", "Facility ID"])
n_cah_universe = len(cah_ids)
print(f"CAH universe (Hospital General Information): {n_cah_universe}")
print()

# ---------------------------------------------------------------------------
# 2. Complications and Deaths  (PSI-90 + mortality + PSI components)
# ---------------------------------------------------------------------------
comp = pd.read_csv(RAW / "Complications_and_Deaths-Hospital.csv", dtype=str)
comp_cah = comp[comp["Facility ID"].isin(cah_ids)].copy()
print(f"Complications & Deaths: {comp_cah['Facility ID'].nunique()} CAHs appear "
      f"(of {n_cah_universe} universe)")

comp_rows = []
for mid, grp in comp_cah.groupby("Measure ID"):
    valid_mask = grp["Score"].apply(is_valid_score)
    n_valid = int(valid_mask.sum())
    n_total = len(grp)
    comp_rows.append(
        {
            "dataset": "Complications_and_Deaths",
            "measure_id": mid,
            "measure_name": grp["Measure Name"].iloc[0],
            "n_cah_rows": n_total,
            "n_valid_score": n_valid,
            "pct_valid_of_rows": round(100 * n_valid / n_total, 1) if n_total else 0.0,
            "pct_valid_of_universe": round(100 * n_valid / n_cah_universe, 1),
        }
    )

# ---------------------------------------------------------------------------
# 3. HCAHPS  (patient experience)
# ---------------------------------------------------------------------------
# HCAHPS is long by measure AND by answer category. The "linear mean" and
# "star rating" rows are the usable scalar outcomes per facility.
hca = pd.read_csv(RAW / "HCAHPS-Hospital.csv", dtype=str)
hca_cah = hca[hca["Facility ID"].isin(cah_ids)].copy()
print(f"HCAHPS: {hca_cah['Facility ID'].nunique()} CAHs appear")

hca_rows = []
# HCAHPS uses different score columns depending on measure family:
#   * *_STAR_RATING rows        -> Patient Survey Star Rating
#   * *_LINEAR_SCORE rows       -> HCAHPS Linear Mean Value
#   * everything else (A/SN/U_P)-> HCAHPS Answer Percent
for mid, grp in hca_cah.groupby("HCAHPS Measure ID"):
    if mid.endswith("STAR_RATING"):
        score_col, label = "Patient Survey Star Rating", "star_rating"
    elif mid.endswith("LINEAR_SCORE"):
        score_col, label = "HCAHPS Linear Mean Value", "linear_mean"
    else:
        score_col, label = "HCAHPS Answer Percent", "answer_pct"
    valid_mask = grp[score_col].apply(is_valid_score)
    n_valid = int(valid_mask.sum())
    n_total = len(grp)
    hca_rows.append(
        {
            "dataset": "HCAHPS",
            "measure_id": mid,
            "measure_name": (grp["HCAHPS Question"].iloc[0][:50]
                             if pd.notna(grp["HCAHPS Question"].iloc[0]) else mid),
            "score_field": label,
            "n_cah_rows": n_total,
            "n_valid_score": n_valid,
            "pct_valid_of_rows": round(100 * n_valid / n_total, 1) if n_total else 0.0,
            "pct_valid_of_universe": round(100 * n_valid / n_cah_universe, 1),
        }
    )

# ---------------------------------------------------------------------------
# 4. Unplanned Hospital Visits  (readmissions)
# ---------------------------------------------------------------------------
unp = pd.read_csv(RAW / "Unplanned_Hospital_Visits-Hospital.csv", dtype=str)
unp_cah = unp[unp["Facility ID"].isin(cah_ids)].copy()
print(f"Unplanned Visits: {unp_cah['Facility ID'].nunique()} CAHs appear")
print()

unp_rows = []
for mid, grp in unp_cah.groupby("Measure ID"):
    valid_mask = grp["Score"].apply(is_valid_score)
    n_valid = int(valid_mask.sum())
    n_total = len(grp)
    unp_rows.append(
        {
            "dataset": "Unplanned_Hospital_Visits",
            "measure_id": mid,
            "measure_name": grp["Measure Name"].iloc[0],
            "n_cah_rows": n_total,
            "n_valid_score": n_valid,
            "pct_valid_of_rows": round(100 * n_valid / n_total, 1) if n_total else 0.0,
            "pct_valid_of_universe": round(100 * n_valid / n_cah_universe, 1),
        }
    )

# ---------------------------------------------------------------------------
# 5. Combine + summarize
# ---------------------------------------------------------------------------
detail = pd.DataFrame(comp_rows + hca_rows + unp_rows)
detail.to_csv(INTERIM / "cah_coverage_audit.csv", index=False)

print("=" * 78)
print("PER-DATASET ROLLUP (CAH coverage)")
print("=" * 78)
summary_rows = []
for ds, grp in detail.groupby("dataset"):
    n_measures = grp["measure_id"].nunique()
    # Coverage of the most-reportable measure per dataset
    best = grp.sort_values("pct_valid_of_universe", ascending=False).iloc[0]
    # For a single composite target, also show the "headline" measure
    summary_rows.append(
        {
            "dataset": ds,
            "n_measures": n_measures,
            "best_measure": best["measure_id"],
            "best_pct_universe": best["pct_valid_of_universe"],
            "best_n_valid": best["n_valid_score"],
        }
    )

summary = pd.DataFrame(summary_rows)
print(summary.to_string(index=False))
print()
summary.to_csv(INTERIM / "cah_coverage_summary.csv", index=False)

# Print headline measures per dataset for the three candidates
print("=" * 78)
print("HEADLINE CANDIDATE MEASURES (coverage of CAH universe, N=%d)" % n_cah_universe)
print("=" * 78)

# HCAHPS overall star rating
h_star = detail[(detail["dataset"] == "HCAHPS") & (detail["measure_id"] == "H_STAR_RATING")]
if len(h_star):
    r = h_star.iloc[0]
    print(f"HCAHPS  | H_STAR_RATING (overall star)        | valid {r['n_valid_score']:>4} / {n_cah_universe} "
          f"({r['pct_valid_of_universe']}%)")

# PSI-90
psi90 = detail[(detail["dataset"] == "Complications_and_Deaths") & (detail["measure_id"] == "PSI_90")]
if len(psi90):
    r = psi90.iloc[0]
    print(f"PSI-90  | PSI_90 (composite safety)           | valid {r['n_valid_score']:>4} / {n_cah_universe} "
          f"({r['pct_valid_of_universe']}%)")

# READM-30 HF (commonly the most-reported readmission)
for cand in ["READM_30_HF", "READM_30_PN", "READM_30_AMI", "READM_30_COPD", "Hybrid_HWR"]:
    rd = detail[(detail["dataset"] == "Unplanned_Hospital_Visits") & (detail["measure_id"] == cand)]
    if len(rd):
        r = rd.iloc[0]
        print(f"READM   | {cand:<32} | valid {r['n_valid_score']:>4} / {n_cah_universe} "
              f"({r['pct_valid_of_universe']}%)")

print()
print(f"Detail written to:  {INTERIM / 'cah_coverage_audit.csv'}")
print(f"Summary written to: {INTERIM / 'cah_coverage_summary.csv'}")
