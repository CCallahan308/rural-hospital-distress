"""Leakage verification for the CAH quality analysis panel.

Run after ``make quality`` (or ``build_quality_panel``) to programmatically
confirm the panel's leakage / structure invariants. Mirrors
``scripts/verify_leakage.py`` for the closure panel. Writes a verification
summary that ``LEAKAGE.md`` (CAH Quality Panel subsection) references.

Checks (the cross-sectional quality-panel analogs of L1-L10):
  Q1. One row per ccn (no duplicates)                                   [L7]
  Q2. No outcome-derived feature columns                                [L3/L5]
  Q3. feature_year <= OUTCOME_FEATURE_YEAR_CUTOFF for all rows          [L1]
  Q4. Outcome column ``hybrid_hwr`` is not in any ``*_feat`` column     [L3]
  Q5. Coverage reported (n valid Hybrid_HWR / n universe)               [audit]
  Q6. CCNs canonical (6-digit numeric or 5-digit+F; no leading-zero loss)

Run from the project root::

    python scripts/verify_cah_quality_leakage.py
"""
import os
import sys

import numpy as np
import pandas as pd

# Ensure we run from the project root regardless of invocation directory.
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config  # noqa: E402

PANEL = config.CAH_QUALITY_PANEL_PATH

# Tokens that must never appear in a feature column name (outcome vocabulary).
OUTCOME_TOKENS = ("hybrid_hwr", "hwr", "readmission", "outcome")

# Canonical CMS CCN form: 6-digit numeric OR 5-digit numeric + "F" suffix.
CCN_RE = r"^\d{6}$|^\d{5}F$"


def main():
    if not PANEL.exists():
        print(f"ERROR: panel not found at {PANEL}. Run `make quality` first.")
        sys.exit(2)

    df = pd.read_parquet(PANEL)
    checks = []

    feat_cols = [c for c in df.columns if c.endswith("_feat")]

    # Q1: one row per ccn -----------------------------------------------------
    dup = int(df["ccn"].duplicated().sum())
    checks.append(("Q1 Unique ccn rows (no duplicates)", dup == 0, dup))

    # Q2: no outcome-derived feature columns ---------------------------------
    leak_target = [c for c in feat_cols if any(t in c.lower() for t in OUTCOME_TOKENS)]
    checks.append(("Q2 No outcome-derived feature columns", len(leak_target) == 0, leak_target))

    # Q3: feature_year <= cutoff (the leakage guard) -------------------------
    cutoff = config.OUTCOME_FEATURE_YEAR_CUTOFF
    bad = df[df["feature_year"].notna() & (df["feature_year"] > cutoff)]
    n_bad = int(len(bad))
    checks.append(
        (f"Q3 feature_year <= cutoff ({cutoff})", n_bad == 0, n_bad)
    )

    # Q4: the hybrid_hwr column itself is never a feature --------------------
    outcome_leaked = [c for c in feat_cols if "hybrid_hwr" in c.lower()]
    checks.append(
        ("Q4 Outcome column not present as a *_feat column", len(outcome_leaked) == 0, outcome_leaked)
    )

    # Q5: coverage reported --------------------------------------------------
    n_universe = int(len(df))
    n_valid_outcome = int(df["hybrid_hwr"].notna().sum())
    n_valid_features = int(df["feature_year"].notna().sum())
    coverage = round(100 * n_valid_outcome / max(n_universe, 1), 1)
    # Sanity: the audit established ~80% outcome coverage. We don't hard-assert
    # the value (refreshes drift), but flag if it falls outside a wide band.
    coverage_ok = 60 <= coverage <= 95
    checks.append(
        (f"Q5 Outcome coverage in expected band (~80%): {coverage}%", coverage_ok,
         f"{n_valid_outcome}/{n_universe} outcome | {n_valid_features}/{n_universe} features")
    )

    # Q6: CCN canonical form -------------------------------------------------
    non_canonical = df[~df["ccn"].astype(str).str.match(CCN_RE, na=False)]
    n_noncanon = int(len(non_canonical))
    checks.append(
        ("Q6 CCNs canonical (6-digit or 5-digit+F)", n_noncanon == 0,
         non_canonical["ccn"].head(3).tolist() if n_noncanon else 0)
    )

    # Report -----------------------------------------------------------------
    print("=" * 70)
    print("CAH QUALITY PANEL — LEAKAGE VERIFICATION REPORT")
    print("=" * 70)
    all_pass = True
    for name, passed, detail in checks:
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_pass = False
        print(f"[{status}] {name}  (detail: {detail})")
    print("=" * 70)
    print("ALL CHECKS PASS" if all_pass else "SOME CHECKS FAILED")
    print(
        f"Panel: {df.shape[0]} rows x {df.shape[1]} cols | "
        f"outcome {config.CAH_QUALITY_OUTCOME_MEASURE} | "
        f"feature_year cutoff {cutoff}"
    )
    print(
        f"Outcome coverage: {n_valid_outcome}/{n_universe} ({coverage}%) | "
        f"Feature coverage: {n_valid_features}/{n_universe} "
        f"({round(100*n_valid_features/max(n_universe,1),1)}%)"
    )
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
