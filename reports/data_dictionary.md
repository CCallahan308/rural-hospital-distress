# Data Dictionary: Rural Hospital-Year Panel

**File**: `/data/processed/hospital_year_panel.parquet`
**Unit of analysis**: hospital-year (one row per CCN × calendar year)
**Construction date**: 2026-06-23
**Source code**: `src/features/build_panel.py`

## Overview

This panel combines the HCRIS synthetic calendar-year hospital-level panel
(1997-2023) with Sheps Center rural hospital closure/conversion labels,
filtered to rural hospitals and engineered with leakage-safe t-1 lagged
financial features. It is the master analysis table for all downstream
modeling (survival + binary classification).

- **Rows**: ~115,980 hospital-year observations
- **Hospitals**: ~8,301 unique CCNs
- **Events**: ~2,310 closure/conversion events observed across the panel
- **Time span**: 1997-2023

## Conventions

- Columns suffixed **`_feat`** are the leakage-safe features a model may
  use. For a prediction point at year *t*, a `_feat` column holds the
  value settled at year *t-1* (the mandatory 1-year lag; see LEAKAGE.md).
- Columns **without** the `_feat` suffix that represent financial
  metrics are the *contemporaneous* raw values, retained for auditability
  only. **Models must not use them directly.**
- Target/label columns are clearly prefixed or named (`closure_*`,
  `event_*`, `target_*`, `is_closer`). They must never enter a feature set.

---

## Identifiers & time

| Column | Source | Units | Lag relationship | Description |
|---|---|---|---|---|
| `pn` | HCRIS | integer (CCN) | n/a | CMS Certification Number; the hospital entity key. |
| `ayear` | HCRIS | calendar year | prediction point *t* | The analytic year of the observation. |
| `hospital_name` | HCRIS | string | n/a | Hospital name (descriptive). |
| `chain_name` | HCRIS | string | n/a | Health-system chain name if reported (often missing). |
| `covg_begin_dt` / `covg_end_dt` | HCRIS | ISO date | n/a | Coverage period of the underlying cost reports. |

---

## Target / label columns (NEVER use as features)

| Column | Source | Units | Description |
|---|---|---|---|
| `closure_year` | Sheps (via crosswalk) | calendar year | Year of closure/conversion event; NaN if hospital never closes. Derived from the Sheps list only. |
| `closure_type` | Sheps (via crosswalk) | category | `complete` or `converted`; NaN if never closes. |
| `is_closer` | Derived | 0/1 | 1 if this CCN appears in the Sheps rural-closure list. |
| `event_time` | Derived | years | Survival time-to-event: years from `ayear` to the event (for never-close hospitals, distance to last observed year). |
| `event_observed` | Derived | 0/1 | Survival censoring indicator: 1 if the event occurs within the observed window, 0 if right-censored. |
| `target_close_within_k` | Derived | 0/1/NaN | Binary target (K=2): 1 if hospital closes/converts in any year from t+1 to t+2, else 0. NaN where the outcome is not known (administratively censored). |
| `target_labelable` | Derived | 0/1 | 1 if the window t+1..t+K ends within the panel and the hospital either still reports at its end or is on the closure list, else 0. |

---

## Settlement-completeness flags

| Column | Source | Units | Description |
|---|---|---|---|
| `flag_short` | HCRIS | bool | True if the fiscal year is flagged as short/incomplete (~18-month settlement lag). Excluded from feature window. |
| `flag_long` | HCRIS | bool | True if the fiscal year is flagged as abnormally long. Excluded from feature window. |
| `share_ayear_covered` | HCRIS | proportion | Fraction of the calendar year covered by cost reports (1.0 = full year). |
| `settled` | Derived | 0/1 | 1 if neither flag_short nor flag_long (fully settled); feature eligibility flag. |

---

## Financial & operating features

Each feature below exists both as a contemporaneous (audit) column and as
a `*_feat` column carrying the t-1 lagged, settled value.

| Feature column (`_feat`) | Underlying HCRIS fields | Units | Description |
|---|---|---|---|
| `operating_margin_feat` | netpatrev, opexp | proportion | (net patient revenue − operating expense) / net patient revenue. Core distress driver per Malone 2024. |
| `total_margin_feat` | income, tottotrev | proportion | net income / total revenue. |
| `expense_ratio_feat` | opexp, othexp, tottotrev | proportion | total expenses / total revenue (cost recovery). |
| `total_revenue_feat` | tottotrev | USD ($) | Total revenue. |
| `net_patient_revenue_feat` | netpatrev | USD ($) | Net patient revenue (largest revenue component). Protective per Malone 2024. |
| `total_expenses_feat` | opexp + othexp | USD ($) | Total operating + other expenses. |
| `beds_feat` | beds_total | count | Staffed bed count (size proxy). |
| `occupancy_rate_feat` | ipbeddays_adultped, availbeddays_adultped | proportion | Inpatient bed-days / available bed-days (volume/utilisation). |
| `discharges_per_bed_feat` | ipdischarges_adultped, beds_total | discharges/bed | Throughput per bed (staffing utilisation proxy). |
| `total_discharges_feat` | ipdischarges_adultped | count | Total inpatient discharges. |
| `total_charges_feat` | prog_chg | USD ($) | Total program charges. |
| `medicare_medicaid_charge_share_feat` | totinitchcare, prog_chg | proportion | Share of charges that are Medicare/Medicaid initial (payer-mix proxy). |
| `pass_through_charge_share_feat` | ppaychcare, prog_chg | proportion | Pass-through provider-based charge share. |
| `cost_to_charge_ratio_feat` | ccr | ratio | HCRIS cost-to-charge ratio. |
| `fixed_cost_ratio_proxy_feat` | totcost, chguccare | ratio | Proxy for fixed-to-total cost ratio (totcost / unassigned-care charges). Motivated by Karim, Thompson & Holmes 2026; documented as a proxy because the processed panel lacks a direct fixed/variable cost split. |
| `days_cash_on_hand_feat` | - | days | **Not directly available** in the processed HCRIS panel (requires balance-sheet cash + short-term investments). Set to NaN; flagged for supplementation from raw HCRIS numeric files if needed. |
| `liquidity_ratio_proxy_feat` | tottotrev, total_expenses | ratio | Revenue/expenses ratio as a liquidity proxy (not a substitute for true days cash on hand). |
| `ownership_type_feat` | typ_control | code | Ownership/control type code (1-13; see HCRIS documentation). Context feature. |
| `share_ayear_covered_feat` | share_ayear_covered | proportion | Lagged coverage share. |

### Raw HCRIS columns retained (full provenance)

All original HCRIS columns are preserved in the panel for traceability,
including: `ccr_prog`, `icu_beds`, `ccu_beds`, `bicu_beds`, `sicu_beds`,
`othspec_beds`, `beds_grandtotal`, `availbeddays_adultped`,
`ipbeddays_adultped`, `ipdischarges_adultped`, `othinc`, `opexp`,
`othexp`, `donations`, `invinc`, `iphosprev`, `ipgenrev`, `ipicrev`,
`iprcrev`, `ipancrev`, `ipoprev`, `iptotrev`, `opancrev`, `opoprev`,
`optotrev`, `tottotrev`, `totinitchcare`, `ppaychcare`, `nonmcbaddebt`,
`costuccare_v2010`, `costchcare`, `chguccare`, `prog_op_cost`,
`prog_rt_chg`, `prog_net_chg`, `income`, `totcost`, `prog_chg`,
`uccare_chg_harmonized`, `uccare_cost_harmonized`, `nreports`, `nfmt96`,
`nfmt10`, and the `*.was.na` imputation-indicator columns.

---

## Transformations applied

1. **Rural filter**: federal hospitals (typ_control=7) excluded; Sheps
   rural-list CCNs always retained; never-close candidates restricted to
   ≤150 beds.
2. **Target construction**: purely from `closure_year`; no feature
   information used.
3. **t-1 lag**: each `_feat` column = settled raw value shifted back one
   year within each CCN; unsettled (flag_short/flag_long) years blanked
   before shifting.
4. **Post-closure rows dropped**: observations at/after a hospital's
   closure year are removed (cannot be prediction points).
5. **Ratios** computed with zero-denominator guards (NaN where denom ≈ 0).

## Known limitations

- **Days cash on hand** is not directly computable from the processed
  panel; a documented proxy (`liquidity_ratio_proxy`) is provided.
- **Fixed-to-total cost ratio** uses a proxy (`fixed_cost_ratio_proxy`);
  the raw HCRIS numeric files would be needed for the exact figure.
- **Payer mix** uses charge-share proxies rather than a clean
  Medicare/Medicaid/private split (not available in the processed panel).
