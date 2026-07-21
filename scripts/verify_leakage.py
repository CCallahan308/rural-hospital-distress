"""Leakage verification for the built panel.

Run after build_panel to programmatically confirm every leakage rule.
Writes a verification summary that LEAKAGE.md references.

Run from the project root::

    python scripts/verify_leakage.py
"""
import os
import pandas as pd
import numpy as np
import sys

# Ensure we run from the project root regardless of invocation directory.
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PANEL = "data/processed/hospital_year_panel.parquet"

def main():
    df = pd.read_parquet(PANEL)
    checks = []

    feat_cols = [c for c in df.columns if c.endswith("_feat")]
    target_cols = {"event_time","event_observed","target_close_within_k","target_labelable",
                   "closure_year","closure_type","is_closer"}

    # Check 1: one row per hospital-year
    dup = df.duplicated(subset=["pn","ayear"]).sum()
    checks.append(("Unique hospital-year rows (no duplicates)", dup == 0, int(dup)))

    # Check 2: no target columns appear in feature columns
    leak_target = [c for c in feat_cols if any(t in c for t in
        ("closure_year","closure_type","event_time","event_observed",
         "target_close","target_label","is_closer"))]
    checks.append(("No target-derived feature columns", len(leak_target)==0, leak_target))

    # Check 3: feature values for year t come from year <= t-1 (shifted).
    # We verify by reconstructing: for each CCN, feat value at t should equal
    # the raw settled value at t-1.
    # Test on operating_margin.
    sample = df[["pn","ayear","settled","operating_margin","operating_margin_feat"]].dropna(subset=["operating_margin_feat"])
    mismatches = 0
    for pn, g in sample.head(5000).groupby("pn"):
        g = g.sort_values("ayear")
        raw = g.set_index("ayear")["operating_margin"]
        for _, r in g.iterrows():
            prev_year = r["ayear"] - 1
            if prev_year in raw.index:
                expected = raw.loc[prev_year]
                if not np.isclose(r["operating_margin_feat"], expected, equal_nan=True):
                    mismatches += 1
    checks.append(("Feature at t == settled raw at t-1 (lag=1)", mismatches==0, mismatches))

    # Check 4: unsettled years never feed features (feat should be NaN when t-1 unsettled)
    # i.e. for year t, if year t-1 had settled==0, then *_feat is NaN.
    df2 = df.sort_values(["pn","ayear"])
    df2["prev_settled"] = df2.groupby("pn")["settled"].shift(1)
    unsettled_prev = df2[df2["prev_settled"]==0]
    feat_nan_when_unsettled = unsettled_prev["operating_margin_feat"].isna().mean()
    checks.append(("Unsettled t-1 -> feature NaN (no missingness leak)",
                   feat_nan_when_unsettled > 0.999, round(float(feat_nan_when_unsettled),4)))

    # Check 5: no post-closure rows
    closing = df["closure_year"].notna()
    post_closure = (closing & (df["ayear"] >= df["closure_year"])).sum()
    checks.append(("No post-closure rows in panel", post_closure==0, int(post_closure)))

    # Check 6: binary target window correctness on a known case
    # Pick a closer, check target_close_within_k logic for horizon=2
    closes = df[df["is_closer"]==1]
    ok_window = True
    for _, r in closes.head(2000).iterrows():
        if pd.isna(r["target_close_within_k"]):
            continue
        cy = r["closure_year"]; t = r["ayear"]
        expected = 1 if (t+1 <= cy <= t+2) else 0
        if r["target_close_within_k"] != expected:
            ok_window = False
            break
    checks.append(("Binary target window correct (K=2)", ok_window, ok_window))

    # Report
    print("="*70)
    print("LEAKAGE VERIFICATION REPORT")
    print("="*70)
    all_pass = True
    for name, passed, detail in checks:
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_pass = False
        print(f"[{status}] {name}  (detail: {detail})")
    print("="*70)
    print("ALL CHECKS PASS" if all_pass else "SOME CHECKS FAILED")
    print(f"Panel: {df.shape[0]} rows x {df.shape[1]} cols | "
          f"{df['pn'].nunique()} hospitals | {int(df['event_observed'].sum())} events")
    sys.exit(0 if all_pass else 1)

if __name__ == "__main__":
    main()
