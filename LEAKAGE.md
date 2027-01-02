# LEAKAGE.md: Leakage Prevention Audit Artifact

**Phase**: 2b (Leakage-Safe Panel Construction + Targets)
**Date**: 2026-06-23
**Owner**: Data Engineer (panel construction) / Evaluator (audit)
**Panel**: `/data/processed/hospital_year_panel.parquet`
**Verification script**: `scripts/verify_leakage.py` (run `python scripts/verify_leakage.py`)

---

## 1. The t-1 lag rule and how it is enforced

**Rule.** To predict the outcome in years t+1..t+K, use ONLY features fully
settled through year t-1. A prediction point at year t uses financial
features from the cost report for fiscal year t-1 or earlier.

**Rationale.** HCRIS final fiscal years are incomplete due to an ~18-month
settlement lag (flagged via `flag_short` / `flag_long`). Using a current
or recent-unsettled report would leak forward-looking information and let
"recent data missingness" become a predictive feature.

**Enforcement mechanism** (`src/features/build_panel.py::apply_feature_lag`):
1. Each hospital's panel is sorted by CCN then year.
2. Before shifting, the value of every financial feature is blanked (set
   to NaN) for any row where `settled == 0` (flag_short OR flag_long is
   True).
3. Each feature is then shifted back by `FEATURE_LAG_YEARS` (=1) within
   the CCN group, producing the `_feat` columns.
4. Result: the `_feat` value at year t is exactly the settled raw value
   at year t-1; unsettled t-1 values never propagate.

**Verified by**: `verify_leakage.py` Check 3 (feature at t == settled raw
at t-1; 0 mismatches) and Check 4 (unsettled t-1 → feature NaN; rate
1.0000).

---

## 2. Treatment of flag_short / flag_long years

**Decision.** flag_short and flag_long years are **excluded from the
feature window entirely**. Their financial values are blanked before the
t-1 shift, so they can neither serve as a feature at their own year nor
propagate to the next year's `_feat`. This guarantees that "recent data
missingness" cannot become a predictive feature.

**Choice recorded in**: DECISIONS.md (D-2b-03).

**Verified by**: `verify_leakage.py` Check 4, for every row where the
prior year was unsettled, the feature column is NaN (100% of such rows).

---

## 3. No target-derived features

**Rule.** No feature column may be derived from a target/label column.

**Targets** (never used as features): `closure_year`, `closure_type`,
`is_closer`, `event_time`, `event_observed`, `target_close_within_k`,
`target_labelable`.

**Enforcement**:
- Targets are constructed in a separate function (`build_targets`) that
  reads only `closure_year` (from the Sheps list) and the observation
  window, never any financial feature.
- Feature columns are constructed in `compute_financial_features` from
  raw HCRIS fields only, then lagged. None of them reference closure or
  event information.
- `tests/test_feature_lag.py::TestNoFutureInformation::test_no_target_columns_in_features`
  asserts that no entry in `FEATURE_COLUMNS` contains a target token.

**Verified by**: `verify_leakage.py` Check 2 (no target-derived feature
columns; 0 found).

---

## 4. No post-closure data leaks into feature windows

**Rule.** Observations at or after a hospital's closure year cannot be
prediction points, because post-closure reports do not represent a live
hospital and their inclusion would leak the event.

**Enforcement**: after target construction, rows where
`ayear >= closure_year` (for closing hospitals) are dropped.

**Verified by**: `verify_leakage.py` Check 5 (0 post-closure rows remain).

---

## 5. No future information in imputation or scaling

**Rule.** Imputation and scaling parameters must be fitted on training
data only (to be enforced in modeling, Phase 4).

**Status (Phase 2b)**: No imputation or scaling is applied in panel
construction, only zero-denominator guards that produce NaN. The
`_feat` columns may contain NaN (e.g., first year per hospital, or when
t-1 was unsettled). Imputation/scaling will be fitted inside the temporal
cross-validation folds in Phase 4 using the forward-chaining scheme, and
this section will be updated then.

**Commitment**: Any imputation (median/iterative) and any scaler
(StandardScaler) will be fit on the training fold only and applied
(transform) to validation/test folds. This will be re-audited at the
Phase 4 gate.

---

## 6. Join does not introduce leakage

**Rule.** The closure-year join must never inject closure information
into feature columns.

**Enforcement**:
- The join (`join_closure_labels`) attaches `closure_year`,
  `closure_type`, and `is_closer` as label columns only. These columns
  are consumed by `build_targets` to create targets, and are never read
  by `compute_financial_features` or `apply_feature_lag`.
- The crosswalk itself (Phase 2a) resolves CCNs from name+state; it does
  not carry financial data, so it cannot leak features either.

**Verified by**: Check 2 above (no target-derived features) and Check 3
(features depend only on settled raw financials, not on closure_year).

---

## 7. Leakage-prevention checklist

| # | Rule | Status | Evidence |
|---|---|---|---|
| L1 | t-1 feature lag enforced (features for year t from year ≤ t-1) | PASS | Check 3: 0 mismatches; tests TestFeatureLagCorrect.* |
| L2 | Unsettled years (flag_short/flag_long) excluded from feature window | PASS | Check 4: 100% NaN when t-1 unsettled; test test_unsettlement_does_not_leak_missingness |
| L3 | No target-derived features | PASS | Check 2: 0 found; test test_no_target_columns_in_features |
| L4 | No post-closure rows in panel | PASS | Check 5: 0 post-closure rows |
| L5 | Join does not leak closure info into features | PASS | Check 2 + Check 3 |
| L6 | No future information in imputation/scaling (train-only fit) | **PASS** (Phase 5) | LeakageSafePreprocessor.fit() on train fold only; asserted in run_phase5_evaluation.py; holdout scored with train-fitted preprocessor |
| L7 | One row per hospital-year (no duplicate leakage) | PASS | Check 1: 0 duplicates |
| L8 | Binary target window correct (t+1..t+K, K=2) | PASS | Check 6; tests TestBinaryTargetWindow.* |
| L9 | Lag never crosses hospital entities | PASS | test test_no_cross_entity_bleeding |
| L10 | First observed year has NaN feature (no fabricated prior data) | PASS | test test_first_year_has_nan_feature |
| L11 | No closure is an outcome in both training and evaluation (last training year = first evaluation year - K) | PASS | tests/test_holdout_boundary.py |

**GATE STATUS**: Items L1-L11 ALL PASS. L11 was added on 2027-01-01. Before then, training
through 2018 shared closures with the 2019-2021 hold-out.

---

## 8. Phase 5 Evaluator Sign-Off

**Date**: 2026-06-28, updated 2027-01-01
**Evaluator**: Automated assertions in `run_phase5_evaluation.py`

| Check | Status | Evidence |
|-------|--------|----------|
| Holdout never influenced hyperparameters | PASS | Hparams selected on <=2017 folds only. The holdout was scored again after the labels were corrected |
| No random k-fold | PASS | All validation is temporal (forward-chaining expanding window) |
| Base rate stated everywhere | PASS | Holdout base rate = 0.002788; training base rate = 0.003357 |
| PR-AUC is primary metric | PASS | Used as Optuna objective and reported first in all tables |
| Preprocessor fit on train fold only | PASS | LeakageSafePreprocessor.fit() called on train fold; .transform() on val/holdout |
| Calibration fit on out-of-fold training predictions | PASS | Calibrator.fit() on out-of-fold predictions; .transform() on holdout. Fitting on in-sample predictions was a defect, fixed in July 2026 |
| Year-intercept alignment | PASS | Holdout year dummies aligned to training year columns (missing filled with 0.0) |
| No holdout data in any CV fold | PASS | Assert: max CV year (2017) < holdout start (2019) |

---

## CAH Quality Panel (cross-sectional pivot)

The project was pivoted to also analyze **CAH quality** with
`Hybrid_HWR` (hospital-wide 30-day readmission) as the outcome. This panel
(`data/processed/cah_quality_panel.parquet`, built by
`src/features/build_cah_quality_panel.py`) is **additive** — the closure
panel and all L1–L10 checks above continue to apply to it unchanged. This
section documents how the L1–L10 discipline maps to the cross-sectional
quality panel and records the new checks specific to it.

### Outcome window vs. feature year (cross-sectional L1 analog)

The CMS Provider Data Catalog publishes only the latest refresh of
`Hybrid_HWR`. The current refresh's claims window is **2024-07-01 to
2025-06-30** (recorded in the panel's `outcome_start_date` /
`outcome_end_date` columns). To prevent the outcome's own claims window from
leaking into features, every CAH's features are taken from the most recent
**settled** HCRIS year at or before
`config.OUTCOME_FEATURE_YEAR_CUTOFF = 2022`. HCRIS FY 2022 is fully settled
by mid-2024 and its claims window precedes the outcome window, so 2022 is
the cutoff. This is the cross-sectional analog of the closure panel's t-1
settlement lag — the mechanism (group-wise shift of settled values) is the
same, the magnitude is expressed as a calendar-year ceiling rather than a
relative lag because there is only one outcome snapshot.

### L1–L10 mapping

| # | Closure-panel rule | Applies to CAH quality panel? |
|---|---|---|
| **L1** | t-1 feature lag | **In spirit, yes** — via `feature_year <= OUTCOME_FEATURE_YEAR_CUTOFF`. The relative-lag form is not used because there is one outcome snapshot; a calendar-year ceiling enforces the same property. |
| **L2** | Unsettled years excluded from feature window | **Yes** — features are taken only from HCRIS rows with `settled == 1`. |
| **L3** | No target-derived features | **Yes** — extended. The forbidden-token list now also includes `hybrid_hwr`, `hwr`, `readmission`, `outcome` (enforced in `_enforce_invariants` and in `tests/test_cah_quality_panel.py::TestOutcomePurity`). |
| **L4** | No post-closure rows | **N/A** — the quality panel is cross-sectional and has no closure event. |
| **L5** | Join does not leak outcome into features | **Yes** — the outcome is joined as a label-only column and never read by feature construction. |
| **L6** | No future information in imputation/scaling | **Yes** — `LeakageSafePreprocessor` (fold-fit) carries over unchanged; it is target-agnostic. |
| **L7** | One row per entity | **Yes** — one row per `ccn`; enforced and unit-tested. |
| **L8** | Binary target window correctness | **N/A** — the quality target is continuous (a risk-standardized rate), so there is no t+1..t+K window to verify. |
| **L9** | Lag never crosses entities | **In spirit, yes** — features are selected per-ccn from that ccn's own HCRIS history. |
| **L10** | First observed year has NaN feature | **Inherited** — features come from the closure panel which already enforces this. |

### CCN join-key contract

The single most important hazard in the pivot: the closure panel stores `pn`
as `int64` (leading zero stripped), while CMS quality data and the crosswalk
use 6-char zero-padded strings. All joins normalize to a canonical `ccn`
column via `normalize_ccn()` in `src/features/build_cah_quality_panel.py`,
which handles int, numeric string, and zero-padded string inputs. CMS also
uses a 5-digit-numeric + "F" suffix CCN form for sub-units (e.g. `01014F`);
the canonical-form check accepts both `^\d{6}$` and `^\d{5}F$`. The CAH
universe contains only the 6-digit numeric form.

### New automated verification

```
python scripts/verify_cah_quality_leakage.py     # 6 checks (Q1-Q6)
python -m pytest tests/test_cah_quality_panel.py -v   # 39 tests
```

Q1 (unique ccn), Q2 (no outcome-derived features), Q3 (feature_year ≤ cutoff),
Q4 (outcome not a `*_feat` column), Q5 (coverage in expected band), Q6 (CCNs
canonical). All must report all-pass for the CAH quality panel to be
considered leakage-safe.

---

## Automated verification

Run from the repo root:

```
# Closure-prediction panel (L1-L10):
python scripts/verify_leakage.py
python -m pytest tests/test_feature_lag.py -v

# CAH quality panel (Q1-Q6):
python scripts/verify_cah_quality_leakage.py
python -m pytest tests/test_cah_quality_panel.py -v
```

All must report all-pass for this artifact to be considered satisfied.
