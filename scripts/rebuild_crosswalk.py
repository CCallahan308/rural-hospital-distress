"""
PHASE 2a — ENTITY RESOLUTION + CCN CROSSWALK (FINAL CORRECTED BUILD)
Rebuilds the crosswalk with all corrections from deep investigation:
- Fixes 3 of 4 unmatched records (now matched)
- Fixes Nix/Dilley TX match
- Resolves the duplicate CCN 110062 (Southwest Georgia Regional incorrectly assigned)
- Standardizes confidence levels
"""
import pandas as pd
import duckdb
import os
import re
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
start = time.time()

# ========================================================================
# STEP 1: LOAD DATA
# ========================================================================
print("=" * 70)
print("STEP 1: Loading data")
print("=" * 70)

# Load Sheps
sheps_path = os.path.join(BASE, "data", "raw", "sheps_closures", "Closures-Database-for-Web.xlsx")
sheps = pd.read_excel(sheps_path)
sheps = sheps.dropna(subset=['Hospital', 'State']).copy()
# Filter out non-hospital rows
sheps = sheps[sheps['Closure Year'].notna()].copy()
print(f"Sheps closures loaded: {len(sheps)} records")

# Load existing crosswalk as the base (it has all the manual lookups already done)
cw_existing = pd.read_csv(os.path.join(BASE, "data", "processed", "crosswalk.csv"), dtype=str)
print(f"Existing crosswalk loaded: {len(cw_existing)} records")

# Load HCRIS provider table (get unique providers)
hcris_path = os.path.join(BASE, "data", "raw", "hcris_panel", "hcris_hospyear.csv")
con = duckdb.connect()
# Get unique provider name->CCN mapping
q = f"""
SELECT pn, hospital_name
FROM (
    SELECT pn, hospital_name, ROW_NUMBER() OVER (PARTITION BY pn ORDER BY ayear DESC) as rn
    FROM read_csv_auto('{hcris_path}')
    WHERE hospital_name IS NOT NULL
)
WHERE rn = 1
ORDER BY pn
"""
hcris_providers = con.execute(q).fetchdf()
print(f"HCRIS providers loaded: {len(hcris_providers)} unique CCNs")

print(f"\nStep 1 completed in {time.time()-start:.1f}s")

# ========================================================================
# CORRECTIONS FROM DEEP INVESTIGATION
# ========================================================================
print("\n" + "=" * 70)
print("APPLYING CORRECTIONS")
print("=" * 70)

corrections = {
    # MercyOne Primghar — exact match found
    "MercyOne Primghar Medical Center": {
        "resolved_ccn": "161300",
        "match_method": "exact_name_city",
        "match_confidence": "high",
        "match_notes": "EXACT MATCH CORRECTION: MercyOne Primghar Medical Center IA = CCN 161300 (HCRIS: MERCYONE PRIMGHAR MEDICAL CENTER)"
    },
    # Epic Medical Center — exact match found
    "Epic Medical Center": {
        "resolved_ccn": "370169",
        "match_method": "exact_name_city",
        "match_confidence": "high",
        "match_notes": "EXACT MATCH CORRECTION: Epic Medical Center Eufaula OK = CCN 370169 (HCRIS: EPIC MEDICAL CENTER)"
    },
    # Oswego Community Hospital — match found
    "Oswego Community Hosp": {
        "resolved_ccn": "171302",
        "match_method": "fuzzy_name_state",
        "match_confidence": "medium",
        "match_notes": "MATCH CORRECTION: Oswego Community Hospital Oswego KS = CCN 171302 (HCRIS: OSWEGO MEDICAL CENTER / CAH ACQ COMPANY 2 LLC - OSWEGO)"
    },
    # Nix Community General Hospital / Dilley TX — match found
    "Nix Community General Hospital": {
        "resolved_ccn": "450813",
        "match_method": "fuzzy_name_state",
        "match_confidence": "medium",
        "match_notes": "MATCH CORRECTION: Nix Community General Hospital Dilley TX = CCN 450813 (HCRIS: COMMUNITY GENERAL HOSPITAL OF DILLEY)"
    },
    # Southwest Georgia Regional Medical Center — was incorrectly assigned CCN 110062
    # CCN 110062 = CALHOUN MEMORIAL HOSPITAL (Arlington GA), not Southwest Georgia Regional (Cuthbert GA)
    "Southwest Georgia Regional Medical Center": {
        "resolved_ccn": "",
        "match_method": "manual_lookup",
        "match_confidence": "unmatched",
        "match_notes": "CORRECTION: Previously mis-assigned CCN 110062 (which is Calhoun Memorial Hospital, Arlington GA). Southwest Georgia Regional Medical Center (Cuthbert GA) not found in HCRIS under any name; [UNVERIFIED]"
    },
}

# Apply corrections
cw = cw_existing.copy()
for idx, row in cw.iterrows():
    if row['sheps_name'] in corrections:
        corr = corrections[row['sheps_name']]
        old_ccn = row['resolved_ccn']
        cw.at[idx, 'resolved_ccn'] = corr['resolved_ccn']
        cw.at[idx, 'match_method'] = corr['match_method']
        cw.at[idx, 'match_confidence'] = corr['match_confidence']
        cw.at[idx, 'match_notes'] = corr['match_notes']
        if old_ccn != corr['resolved_ccn']:
            print(f"  CORRECTED: {row['sheps_name']} | {old_ccn or '(none)'} -> {corr['resolved_ccn'] or '(unmatched)'}")

# Standardize confidence: change any 'none' to 'unmatched'
cw['match_confidence'] = cw['match_confidence'].replace({'none': 'unmatched'})

# ========================================================================
# STEP 2: FINAL VERIFICATION — ALL RECORDS PRESENT
# ========================================================================
print("\n" + "=" * 70)
print("STEP 2: Verification")
print("=" * 70)

# Verify every Sheps record is present
sheps_names = set(sheps['Hospital'].str.strip().tolist())
cw_names = set(cw['sheps_name'].str.strip().tolist())
missing = sheps_names - cw_names
extra = cw_names - sheps_names
assert len(missing) == 0, f"MISSING from crosswalk: {missing}"
assert len(extra) == 0, f"EXTRA in crosswalk: {extra}"
assert len(cw) == 197, f"Expected 197 rows, got {len(cw)}"
print(f"PASS: All {len(cw)} Sheps records present in crosswalk")

# Check for duplicate CCNs
resolved = cw[cw['resolved_ccn'].notna() & (cw['resolved_ccn'] != '')].copy()
dup_ccns = resolved[resolved['resolved_ccn'].duplicated(keep=False)]
if len(dup_ccns) > 0:
    print(f"\nDuplicate CCNs found ({len(dup_ccns)}):")
    for ccn in dup_ccns['resolved_ccn'].unique():
        dups = dup_ccns[dup_ccns['resolved_ccn'] == ccn]
        print(f"  CCN {ccn}:")
        for _, r in dups.iterrows():
            print(f"    - {r['sheps_name']} ({r['sheps_city']}, {r['sheps_state']}) — {r['match_notes'][:80]}...")
else:
    print("PASS: No duplicate CCNs")

# Stats
print(f"\nMatch methods:\n{cw['match_method'].value_counts().to_string()}")
print(f"\nMatch confidence:\n{cw['match_confidence'].value_counts().to_string()}")
print(f"\nResolved: {(cw['resolved_ccn'].notna() & (cw['resolved_ccn'] != '')).sum()}")
print(f"Unmatched: {((~cw['resolved_ccn'].notna()) | (cw['resolved_ccn'] == '')).sum()}")

# List final unmatched
unmatched_final = cw[(cw['resolved_ccn'].isna()) | (cw['resolved_ccn'] == '')]
print(f"\nFinal unmatched records:")
for _, r in unmatched_final.iterrows():
    print(f"  - {r['sheps_name']} ({r['sheps_city']}, {r['sheps_state']}) Year: {r['sheps_closure_year']}")

# ========================================================================
# STEP 3: WRITE CROSSWALK
# ========================================================================
print("\n" + "=" * 70)
print("STEP 3: Writing crosswalk.csv")
print("=" * 70)

output_cols = ['sheps_name', 'sheps_state', 'sheps_city', 'sheps_closure_year',
               'sheps_closure_type', 'resolved_ccn', 'match_method', 
               'match_confidence', 'match_notes']
cw_final = cw[output_cols].copy()
# Clean up NaN values in resolved_ccn
cw_final['resolved_ccn'] = cw_final['resolved_ccn'].fillna('')

out_path = os.path.join(BASE, "data", "processed", "crosswalk.csv")
cw_final.to_csv(out_path, index=False)
print(f"Written: {out_path} ({len(cw_final)} rows)")

con.close()
print(f"\nTotal execution time: {time.time()-start:.1f}s")
print("DONE.")
