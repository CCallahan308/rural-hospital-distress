# CAH Quality Outcome — Coverage Audit Findings

> This is the record of how the outcome was chosen, on the April 2026 release. The study was
> rerun on the November 2026 release: 1,202 of 1,386 CAHs (86.7%) now have a Hybrid_HWR.

**Date**: 2026-07-13
**Question**: Which of HCAHPS, PSI-90, or readmissions is the best *outcome*
for the CAH quality pivot, given CAH reporting coverage in public data?
**Source files**:
- `scripts/audit_cah_coverage.py` (reproducible audit)
- `data/interim/cah_coverage_audit.csv` (per-measure detail, 102 rows)
- `data/interim/cah_coverage_summary.csv` (per-dataset rollup)
- Raw inputs: `data/raw/cms_quality/*.csv` (CMS Provider Data Catalog, refresh
  dated 2026-04-28)

---

## CAH universe

**1,378 Critical Access Hospitals** appear in the CMS Hospital General
Information dataset as `Hospital Type = Critical Access Hospitals`.

All 1,378 appear (at least as rows) in all three quality datasets — the issue
is how many have **non-suppressed scores**.

---

## Headline result

| Outcome candidate | Headline measure | CAHs with valid score | Coverage |
|---|---|---|---|
| **HCAHPS** (patient experience) | `H_STAR_RATING` (overall) | **339** | **24.6%** |
| **PSI-90** (patient safety composite) | `PSI_90` | **0** | **0.0%** ⛔ |
| **Readmissions** (outcome) | `Hybrid_HWR` (hospital-wide) | **1,107** | **80.3%** ✅ |

**PSI-90 is structurally unavailable for CAHs** — CMS does not publicly report
PSI-90 (or any individual PSI) for Critical Access Hospitals. All 1,378 CAH
rows are `Not Available`. This is not a missingness problem we can solve; it
is a public-reporting exclusion.

---

## Detailed coverage by outcome

### 1. HCAHPS — patient experience (339 CAHs, 24.6%)

HCAHPS reporting for CAHs is **uniform across measures** — the same 339 CAHs
report every HCAHPS measure (the survey is all-or-nothing per facility). All
9 star ratings and all 8 linear scores have identical coverage.

| Measure family | Example | Coverage |
|---|---|---|
| Overall star rating | `H_STAR_RATING` | 339 / 1,378 (24.6%) |
| Nurse communication | `H_COMP_1_*` | 339 / 1,378 (24.6%) |
| Doctor communication | `H_COMP_2_*` | 339 / 1,378 (24.6%) |
| Communication about meds | `H_COMP_5_*` | 339 / 1,378 (24.6%) |
| Discharge information | `H_COMP_6_*` | 339 / 1,378 (24.6%) |
| Cleanliness | `H_CLEAN_*` | 339 / 1,378 (24.6%) |
| Quietness | `H_QUIET_*` | 339 / 1,378 (24.6%) |
| Overall hospital rating | `H_HSP_RATING_*` | 339 / 1,378 (24.6%) |
| Recommend hospital | `H_RECMND_*` | 339 / 1,378 (24.6%) |

**Why so low?** HCAHPS is voluntary for CAHs under MBQIP and requires a
minimum completed-survey volume. ~75% of CAHs are below the public-reporting
threshold. The 339 that report are a **selected, larger, non-random
subsample** — this is a coverage/selection problem, not pure missingness.

### 2. PSI-90 — patient safety (0 CAHs, 0.0%) ⛔

**Every PSI measure is suppressed for every CAH.** This is CMS policy, not a
data problem. The entire "Complications and Deaths" PSI family is unavailable
for CAHs:

| Measure | Coverage |
|---|---|
| `PSI_90` composite | 0 / 1,378 (0.0%) |
| `PSI_03` pressure ulcer | 0 / 1,378 (0.0%) |
| `PSI_04` surgical death | 0 / 1,378 (0.0%) |
| `PSI_06` iatrogenic pneumothorax | 0 / 1,378 (0.0%) |
| `PSI_08` fall w/ fracture | 0 / 1,378 (0.0%) |
| `PSI_09` postop hemorrhage | 0 / 1,378 (0.0%) |
| `PSI_10`–`PSI_15` (other PSIs) | 0 / 1,378 (0.0%) |

The Complications and Deaths dataset *does* carry **mortality** measures for
CAHs though — see the bonus finding below.

### 3. Readmissions / Unplanned Visits (best coverage, varies by measure)

Readmissions are claims-based, so coverage tracks disease volume. There's a
clear hierarchy:

| Measure | Coverage | Notes |
|---|---|---|
| `Hybrid_HWR` hospital-wide readmission | **1,107 / 80.3%** ✅ | Best CAH coverage in the entire audit |
| `READM_30_PN` pneumonia readmission | 797 / 57.8% | Strong |
| `EDAC_30_PN` PN excess days | 797 / 57.8% | Mirrors READM_30_PN |
| `OP_32` post-colonoscopy visits | 574 / 41.7% | Outpatient |
| `READM_30_HF` heart failure | 412 / 29.9% | Moderate |
| `EDAC_30_HF` HF excess days | 412 / 29.9% | Moderate |
| `READM_30_COPD` COPD | 260 / 18.9% | Low |
| `OP_36` post-outpatient-surgery | 195 / 14.2% | Low |
| `OP_35_*` post-chemo ED/admit | 148 / 10.7% | Low |
| `READM_30_HIP_KNEE` | 92 / 6.7% | Very low (few CAHs do elective ortho) |
| `READM_30_AMI` heart attack | 3 / 0.2% | Effectively zero |
| `READM_30_CABG` | 0 / 0.0% | CAHs don't do CABG |

---

## Bonus finding: mortality measures ARE available for CAHs

Although PSI-90 is excluded for CAHs, the **Hybrid Mortality** measures in the
same dataset are NOT — these are the strongest outcome coverage of anything
audited:

| Measure | Coverage | Notes |
|---|---|---|
| `Hybrid_HWM` hospital-wide mortality | **1,010 / 73.3%** ✅ | Excellent |
| `MORT_30_PN` pneumonia mortality | 799 / 58.0% | Strong |
| `MORT_30_HF` heart failure mortality | 385 / 27.9% | Moderate |
| `MORT_30_COPD` COPD mortality | 251 / 18.2% | Low |
| `MORT_30_STK` stroke mortality | 74 / 5.4% | Very low |
| `MORT_30_AMI` heart attack mortality | 12 / 0.9% | Effectively zero |

---

## Recommendation

### 🏆 Recommended outcome: **Hybrid_HWR (hospital-wide 30-day readmission)**

| Criterion | Hybrid_HWR | HCAHPS star | PSI-90 |
|---|---|---|---|
| CAH coverage | **80.3% (1,107)** | 24.6% (339) | 0% (0) |
| Outcome type (vs experience) | ✅ outcome | experience | outcome |
| Sample size for modeling | ✅ 1,107 | ⚠️ 339 | ⛔ 0 |
| Selection-bias risk | low (claims-based) | high (volunteers) | n/a |
| Continuous target | ✅ (risk-std rate) | ✅ (linear mean) | n/a |
| Longitudinal history | ✅ (NBER archive) | ✅ | ⛔ |

**Why Hybrid_HWR over HCAHPS:**
- 3.3× the sample size (1,107 vs 339).
- It is a true *outcome* (return-to-hospital), not a reported *experience*.
- Claims-based → less voluntary-selection bias. The CAHs missing from HCAHPS
  are systematically smaller and more rural; the CAHs missing from HWR are
  just those below the FFS volume floor.
- Mortality (`Hybrid_HWM`, 73.3%) is a strong natural **secondary outcome**
  from the same dataset for a multi-task or sensitivity framing.

**Why not PSI-90:** it is *structurally unavailable* for CAHs. Do not use.

### Suggested framing for the capstone

- **Primary outcome**: `Hybrid_HWR` (continuous risk-standardized
  hospital-wide readmission rate), N≈1,107 CAHs.
- **Secondary / robustness**: `Hybrid_HWM` (hospital-wide mortality),
  N≈1,010.
- **Covariates**: existing HCRIS financials (operating margin, occupancy,
  payer mix, beds) + CAH structural features (ownership, state, rurality).
- **Modeling**: regression (regularized linear + gradient boosting) +
  SHAP — your existing temporal-CV and leakage discipline apply.

### Things to verify next (before locking the outcome)

1. **Are the 1,107 Hybrid_HWR CAHs representative?** Quick check: compare
   beds / revenue / region distribution of reporting vs non-reporting CAHs.
2. **Historical coverage** — pull a couple of NBER archive snapshots to
   confirm Hybrid_HWR had similar CAH coverage in 2021–2024 (needed for any
   longitudinal or pre/post-COVID framing).
3. **Measure definition stability** — Hybrid_HWR was introduced ~2021;
   pre-2021 hospital-wide readmission used `READM_30_HWR` (now retired).
   Reconcile before building a multi-year panel.

---

## Panel built ✅ (2026-07-13)

Hybrid_HWR locked in. The CAH quality panel is implemented and audited.

### Output

- **File**: `data/processed/cah_quality_panel.parquet`
- **Provenance**: `data/processed/cah_quality_panel.provenance.json`
- **Shape**: 1,378 rows × 32 cols (one row per CAH)
- **Outcome coverage**: 1,107 / 1,378 CAHs have a valid Hybrid_HWR (80.3%) —
  matches the audit exactly.
- **Feature coverage**: 1,322 / 1,378 CAHs have HCRIS features (95.9%).
- **56 CAHs** have no HCRIS features and **271 CAHs** have a suppressed
  outcome — both retained as NaN so the denominator stays honest for the
  representativeness analysis.

### Schema

| Column group | Columns |
|---|---|
| Key / identity | `ccn` (6-char zero-padded string), `facility_name`, `state`, `county` |
| Structural | `ownership`, `emergency_services`, `feature_year` |
| Outcome + provenance | `hybrid_hwr` (float, the target), `hybrid_hwr_denominator`, `hybrid_hwr_footnote`, `outcome_reported` (bool), `outcome_start_date`, `outcome_end_date` (ISO: 2023-07-01 / 2024-06-30) |
| Features (19) | All `*_feat` columns from the closure panel — `operating_margin_feat`, `total_margin_feat`, `beds_feat`, `occupancy_rate_feat`, `ownership_type_feat`, … |

### The leakage guard (cross-sectional)

The outcome's claims window runs **2023-07-01 to 2024-06-30** (verified in the
data). To prevent that window from leaking into the features, each CAH's
features are taken from the most recent settled HCRIS year at or before
**`OUTCOME_FEATURE_YEAR_CUTOFF = 2022`**. Distribution: 1,319 CAHs at FY2022,
3 at earlier years (FY2021/2018/2001 — edge cases where FY2022 was
unsettled), and the rest NaN.

### Scope limitation (cross-sectional, scaffolded)

The CMS Provider Data Catalog only publishes the **current refresh** of
Hybrid_HWR. This panel is therefore a single snapshot. The schema is
intentionally forward-compatible with longitudinal NBER snapshots via:
- `feature_year` (so each row knows its feature vintage)
- `outcome_start_date` / `outcome_end_date` (so each row knows its outcome
  claims window)

When NBER historical snapshots are added, the panel can be re-keyed as
`(ccn, outcome_window)` without restructuring.

### Verification

- **Tests**: `tests/test_cah_quality_panel.py` — 39 tests, all pass. Full
  suite: **79 / 79 pass** (40 existing closure-panel tests + 39 new; the
  closure pipeline is untouched and verified).
- **Leakage audit**: `scripts/verify_cah_quality_leakage.py` — **6 / 6
  checks pass** (unique ccn, no outcome-derived features, feature_year ≤
  cutoff, outcome not in features, coverage in expected band, CCNs canonical).

### How to reproduce

```bash
make quality        # builds the panel (depends on: features)
# or directly:
python -m src.pipelines.quality_pipeline
python scripts/verify_cah_quality_leakage.py
```

### Next steps

1. **Representativeness check** — compare the 1,107 reporting vs 271
   non-reporting CAHs on beds / revenue / region (still on the to-do list).
2. **Modeling** — regression on `hybrid_hwr` with the 19 financial features
   + structural covariates. Reuses the existing `LeakageSafePreprocessor`
   and SHAP infrastructure (target-agnostic).
3. **Longitudinal extension** — pull NBER snapshots if a temporal framing
   becomes important.
