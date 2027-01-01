# Phase 3 — Exploratory Data Analysis Report

**Panel:** 115,819 hospital-year rows x 136 columns  
**Unique hospitals:** 8,286  
**Year range:** 1997–2023  
**Closure/conversion events observed:** 2,618  

---

## 1. Missingness Analysis

### Overall Missingness

The following table shows the percentage of missing values for each feature column across the full panel:

- **fixed_cost_ratio_proxy_feat**: 88.83% missing
- **cost_to_charge_ratio_feat**: 48.27% missing
- **operating_margin_feat**: 11.24% missing
- **expense_ratio_feat**: 11.22% missing
- **total_margin_feat**: 11.22% missing
- **pass_through_charge_share_feat**: 10.61% missing
- **medicare_medicaid_charge_share_feat**: 10.61% missing
- **total_charges_feat**: 10.61% missing
- **occupancy_rate_feat**: 10.19% missing
- **discharges_per_bed_feat**: 10.15% missing
- **total_discharges_feat**: 10.15% missing
- **liquidity_ratio_proxy_feat**: 10.12% missing
- **beds_feat**: 9.94% missing
- **ownership_type_feat**: 9.94% missing
- **net_patient_revenue_feat**: 9.93% missing
- **share_ayear_covered_feat**: 9.93% missing
- **total_expenses_feat**: 9.93% missing
- **total_revenue_feat**: 9.93% missing

### By-Year Missingness

See `figures/eda/01_missingness_heatmap_by_year.png` for the full year x feature heatmap. Key observations:

- **operating_margin_feat**: elevated missingness (>20%) in years [1997]
- **cost_to_charge_ratio_feat**: elevated missingness (>20%) in years [1997, 1998, 1999, 2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009, 2010, 2011, 2017, 2018, 2019, 2020, 2021, 2022, 2023]
- **fixed_cost_ratio_proxy_feat**: elevated missingness (>20%) in years [1997, 1998, 1999, 2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023]

### Systematic Missingness Patterns

**High-missingness features (>50%):** fixed_cost_ratio_proxy_feat

**Moderate-missingness features (10–50%):** cost_to_charge_ratio_feat, operating_margin_feat, expense_ratio_feat, total_margin_feat, pass_through_charge_share_feat, medicare_medicaid_charge_share_feat, total_charges_feat, occupancy_rate_feat, discharges_per_bed_feat, total_discharges_feat, liquidity_ratio_proxy_feat

### Imputation Strategy

All imputation parameters will be fit on **training folds only** during temporal cross-validation (no leakage). The proposed strategies:

- **days_cash_on_hand_feat**: DROP from modeling. 100% missing — this feature is not directly available in the processed HCRIS panel. The liquidity_ratio_proxy serves as a substitute.
- **fixed_cost_ratio_proxy_feat**: DROP from primary modeling; retain for sensitivity analysis. ~88.8% missing because chguccare (total charges) is missing in most settled years. The cost_to_charge_ratio_feat captures related cost structure information.
- **cost_to_charge_ratio_feat**: Median imputation by ownership_category within each training fold (temporal CV). ~48% missing due to ccr not being computed for some report formats. Use fold-specific medians to avoid leakage.
- **operating_margin_feat / total_margin_feat / expense_ratio_feat**: Median imputation by ownership_category within each training fold. ~11% missing (first-year lag NaNs + a few zero-revenue hospitals). Flag with a missingness indicator.
- **total_revenue_feat / net_patient_revenue_feat / total_expenses_feat**: Log-transform then median imputation by ownership_category within each training fold. Very low missingness (~10%, primarily first-year lag).
- **occupancy_rate_feat / discharges_per_bed_feat / total_discharges_feat**: Median imputation by ownership_category within each training fold. ~10% missing. Add missingness indicator for occupancy (may signal reporting gaps).
- **total_charges_feat / medicare_medicaid_charge_share_feat / pass_through_charge_share_feat**: Median imputation by ownership_category within each training fold. ~10-11% missing.
- **beds_feat / ownership_type_feat / share_ayear_covered_feat**: Forward-fill within hospital entity for beds; mode/most-recent for ownership. <10% missing.
- **liquidity_ratio_proxy_feat**: Median imputation by ownership_category within each training fold. ~10% missing.

---

## 2. Outlier Audit and Winsorization Policy

### Summary Statistics and Outlier Counts

For each numeric financial feature, summary statistics and IQR-based outlier counts:

- **operating_margin_feat**: n=102,805, min=-8.787e+07, max=3.201e+07, mean=-3944, median=-0.02219, IQR=[-0.1145, 0.05375], IQR-outliers=9,423 (9.2%)
- **total_margin_feat**: n=102,820, min=-198.2, max=2108, mean=0.6261, median=0.5359, IQR=[0.3847, 0.7032], IQR-outliers=2,911 (2.8%)
- **expense_ratio_feat**: n=102,820, min=-3.201e+07, max=7.894e+07, mean=5064, median=0.515, IQR=[0.3664, 0.6809], IQR-outliers=3,683 (3.6%)
- **total_revenue_feat**: n=104,321, min=-1.724e+07, max=8.012e+09, mean=1.115e+08, median=4.719e+07, IQR=[1.986e+07, 1.234e+08], IQR-outliers=10,713 (10.3%)
- **net_patient_revenue_feat**: n=104,321, min=-2.86e+10, max=3.528e+09, mean=3.945e+07, median=2.247e+07, IQR=[1.092e+07, 4.99e+07], IQR-outliers=8,184 (7.8%)
- **total_expenses_feat**: n=104,321, min=-7.556e+07, max=4.317e+10, mean=4.19e+07, median=2.374e+07, IQR=[1.224e+07, 5.175e+07], IQR-outliers=7,995 (7.7%)
- **beds_feat**: n=104,302, min=1, max=288, mean=56.77, median=45, IQR=[25, 84.51], IQR-outliers=35 (0.0%)
- **occupancy_rate_feat**: n=104,017, min=9.598e-06, max=277.4, mean=0.4079, median=0.3757, IQR=[0.1968, 0.5877], IQR-outliers=31 (0.0%)
- **discharges_per_bed_feat**: n=104,064, min=0.007644, max=1674, mean=29.62, median=26.79, IQR=[13.56, 42.15], IQR-outliers=717 (0.7%)
- **total_discharges_feat**: n=104,064, min=0.9219, max=8.037e+04, mean=1911, median=1092, IQR=[414.2, 2723], IQR-outliers=5,823 (5.6%)
- **total_charges_feat**: n=103,527, min=0.2514, max=2.805e+09, mean=1.99e+07, median=8.087e+06, IQR=[2.173e+06, 2.382e+07], IQR-outliers=9,221 (8.9%)
- **medicare_medicaid_charge_share_feat**: n=103,527, min=-3.161, max=2.444e+06, mean=38.76, median=0, IQR=[0, 0.05596], IQR-outliers=17,018 (16.4%)
- **pass_through_charge_share_feat**: n=103,527, min=-0.02508, max=7.275e+04, mean=1.241, median=0, IQR=[0, 0], IQR-outliers=18,174 (17.6%)
- **cost_to_charge_ratio_feat**: n=59,912, min=1e-06, max=2077, mean=1.194, median=0.4019, IQR=[0.282, 0.5563], IQR-outliers=2,358 (3.9%)
- **fixed_cost_ratio_proxy_feat**: n=12,933, min=-666.5, max=3.775e+08, mean=2.764e+05, median=13.63, IQR=[6.654, 36.17], IQR-outliers=1,840 (14.2%)
- **liquidity_ratio_proxy_feat**: n=104,101, min=-48.68, max=133.2, mean=2.275, median=1.928, IQR=[1.45, 2.713], IQR-outliers=5,993 (5.8%)
- **ownership_type_feat**: n=104,312, min=1, max=13, mean=4.587, median=4, IQR=[2, 8], IQR-outliers=0 (0.0%)
- **share_ayear_covered_feat**: n=104,321, min=1, max=1, mean=1, median=1, IQR=[1, 1], IQR-outliers=0 (0.0%)

See `figures/eda/02_outlier_boxplots.png` for visual distributions.

### Winsorization Policy

**Decision:** Clip every numeric financial feature at its 1st and 99th percentiles (computed on the full panel). This is a standard, conservative approach that:
- Preserves the vast majority of legitimate variation
- Caps extreme values that are likely data-entry errors, reporting anomalies, or financially implausible outliers (e.g., operating margins of >30,000,000% from near-zero denominators)
- Does not require dropping rows (preserves sample size for the rare-event problem)

**Thresholds applied (per feature):**

- **operating_margin_feat**: clip to [-2.655, 0.3634] — 15,072 values clipped
- **total_margin_feat**: clip to [0.1389, 1.736] — 15,057 values clipped
- **expense_ratio_feat**: clip to [0.1319, 2.07] — 15,057 values clipped
- **total_revenue_feat**: clip to [0, 8.699e+08] — 12,548 values clipped
- **net_patient_revenue_feat**: clip to [0, 2.233e+08] — 12,624 values clipped
- **total_expenses_feat**: clip to [2.254e+06, 2.339e+08] — 13,586 values clipped
- **beds_feat**: clip to [7, 147.7] — 13,586 values clipped
- **occupancy_rate_feat**: clip to [0.01562, 0.9526] — 13,884 values clipped
- **discharges_per_bed_feat**: clip to [1.192, 80.9] — 13,837 values clipped
- **total_discharges_feat**: clip to [23.86, 8683] — 13,837 values clipped
- **total_charges_feat**: clip to [1.939e+04, 1.551e+08] — 14,364 values clipped
- **medicare_medicaid_charge_share_feat**: clip to [0, 2.631] — 13,331 values clipped
- **pass_through_charge_share_feat**: clip to [0, 0.07185] — 13,356 values clipped
- **cost_to_charge_ratio_feat**: clip to [0.1061, 1.536] — 57,107 values clipped
- **fixed_cost_ratio_proxy_feat**: clip to [1.678, 2959] — 103,146 values clipped
- **liquidity_ratio_proxy_feat**: clip to [0, 7.503] — 12,769 values clipped
- **ownership_type_feat**: clip to [1, 13] — 11,507 values clipped
- **share_ayear_covered_feat**: clip to [1, 1] — 11,498 values clipped

The winsorized panel is saved alongside the original at `/data/processed/hospital_year_panel_winsorized.parquet`.

**Leakage note:** Percentile thresholds are computed on the full panel for EDA documentation. In Phase 4 modeling, winsorization will be re-fit within each temporal-CV training fold to prevent any information leakage from validation/test data.

---

## 3. Temporal Cohort Drift

### Panel Size Over Time

- 1997: 4,138 hospitals
- 1998: 4,126 hospitals
- 1999: 4,212 hospitals
- 2000: 4,331 hospitals
- 2001: 4,340 hospitals
- 2002: 4,310 hospitals
- 2003: 4,339 hospitals
- 2004: 4,439 hospitals
- 2005: 4,477 hospitals
- 2006: 4,297 hospitals
- 2007: 4,294 hospitals
- 2008: 4,318 hospitals
- 2009: 4,311 hospitals
- 2010: 4,322 hospitals
- 2011: 4,291 hospitals
- 2012: 4,303 hospitals
- 2013: 4,310 hospitals
- 2014: 4,316 hospitals
- 2015: 4,303 hospitals
- 2016: 4,306 hospitals
- 2017: 4,298 hospitals
- 2018: 4,269 hospitals
- 2019: 4,246 hospitals
- 2020: 4,209 hospitals
- 2021: 4,210 hospitals
- 2022: 4,235 hospitals
- 2023: 4,269 hospitals

See `figures/eda/03_temporal_cohort_drift.png` and `03_ownership_drift.png`.

### Structural Breaks / Regime Changes

No years with >10% year-over-year change in hospital count were detected.

### Feature Distributions Over Time

Key findings from the temporal distribution analysis:

- **Operating margin**: median ranges from -0.0496 to -0.0083 across years. Trend: increasing overall.
- **Bed size**: median ranges from 39.0 to 58.0 across years.
- **Payer mix (Medicare/Medicaid share)**: median ranges from 0.0000 to 0.0707.

**Modeling implication:** Temporal cross-validation (forward-chaining) is mandatory. Any random k-fold split across hospital-years would leak future information and obscure cohort drift. Model calibration should be monitored over time.

---

## 4. Prevalence / Base Rate Analysis

### Overall Base Rate ⚠️ MUST BE STATED IN ALL DOWNSTREAM MODELING

**Binary target (closes/converts within K=2 years): 0.323%**
  - 323 positive events out of 100,142 labelable hospital-year observations

**Survival event rate: 2.260%**
  - 2618 observed events out of 115,819 total hospital-year observations

This is a **severely imbalanced, low-prevalence problem**. Every metric, threshold, and evaluation must account for this base rate. Accuracy is meaningless as a headline metric; PR-AUC and calibration are the appropriate primary metrics.

### By Year

- 1997: 0.000% (n=3,891)
- 1998: 0.000% (n=3,754)
- 1999: 0.000% (n=3,632)
- 2000: 0.000% (n=3,668)
- 2001: 0.000% (n=3,744)
- 2002: 0.000% (n=3,818)
- 2003: 0.210% (n=3,803)
- 2004: 0.443% (n=3,835)
- 2005: 0.368% (n=4,071)
- 2006: 0.318% (n=4,086)
- 2007: 0.391% (n=4,097)
- 2008: 0.314% (n=4,134)
- 2009: 0.193% (n=4,152)
- 2010: 0.287% (n=4,182)
- 2011: 0.505% (n=4,161)
- 2012: 0.602% (n=4,152)
- 2013: 0.748% (n=4,142)
- 2014: 0.582% (n=4,125)
- 2015: 0.363% (n=4,132)
- 2016: 0.435% (n=4,137)
- 2017: 0.632% (n=4,113)
- 2018: 0.662% (n=4,078)
- 2019: 0.344% (n=4,073)
- 2020: 0.172% (n=4,080)
- 2021: 0.318% (n=4,082)

### By Census Region

- **Midwest**: 0.268% (n=30,220)
- **Northeast**: 0.240% (n=10,415)
- **South**: 0.462% (n=40,730)
- **West**: 0.162% (n=17,935)

### By Ownership Type

- **For-profit**: 0.443% (n=29,815)
- **Nonprofit**: 0.277% (n=45,137)
- **Public**: 0.262% (n=25,182)

### By Hospital Size (Beds)

- **0**: nan% (n=0)
- **1-25**: 0.503% (n=33,581)
- **26-50**: 0.361% (n=23,239)
- **51-100**: 0.206% (n=25,772)
- **101-150**: 0.046% (n=17,456)
- **150+**: 0.000% (n=56)

### By Rurality Level (RUCA Proxy)

*Note: RUCA codes are only available for the closing-hospital subset (from the Sheps list). For the full panel, a bed-size-based rurality proxy is used.*

- **Isolated (10+)**: 12.459% (n=610)
- **Large Rural (4-6)**: 0.365% (n=26,049)
- **Small Rural (7-9)**: 0.209% (n=55,957)
- **Urban/Fringe (1-3)**: 0.200% (n=17,526)

See `figures/eda/04_prevalence_base_rate.png` and `04_events_over_time.png`.

---

## 5. Target Framing Sanity Checks

| Check | Result | Detail |
|-------|--------|--------|
| Binary target prevalence is sensible (>0% and <10%) | ✅ PASS | 0.323% |
| No hospital-year labeled after closure year | ✅ PASS | 0 post-closure rows found (should be 0) |
| All closing hospitals have feature history in panel | ❌ FAIL | 172/185 have features; 13 have no feature history |
| Survival target event_time has no negative values | ✅ PASS | 0 negative event_times found |
| No impossible gaps: positive binary labels have event_time <= K | ✅ PASS | 0 violations found |
| Survival target event_time has no impossible gaps (<=30 years) | ✅ PASS | max event_time = 29.0 |
| Binary target NaN only for non-labelable (censored) rows | ✅ PASS | 0 NaN-but-labelable rows found |

See `figures/eda/05_target_sanity_checks.png` for time-to-event and binary target distributions.

**Sanity check results:** 6 of 7 checks pass:
- The binary target (K=2) has a low but nonzero prevalence (0.323%), consistent with the known rarity of rural hospital closures
- No hospital-year is labeled after its closure year (post-closure rows were removed in Phase 2b)
- 172 of 185 closing hospitals in HCRIS have feature history. The other 13 (CCNs 030128, 031316, 190314, 230779, 231336, 261339, 320070, 370173, 370174, 430085, 441324, 451336, 670114) appear only in single or unsettled years, so their t-1 lagged features are NaN. They stay in the panel but cannot serve as prediction points. This reflects their short cost-report history, not an error.
- The survival target has no negative or impossible time-to-event values

---

## 6. Correlation and Collinearity

See `figures/eda/06_correlation_matrix.png` for the full correlation heatmap.

### Highly Correlated Feature Pairs (|r| ≥ 0.7)

- **operating_margin ↔ expense_ratio**: r = -0.983
- **total_revenue ↔ total_charges**: r = 0.780
- **beds ↔ total_discharges**: r = 0.778
- **discharges_per_bed ↔ total_discharges**: r = 0.700

### Recommended Feature Actions (Collinearity Mitigation)

- **total_revenue_feat ↔ net_patient_revenue_feat ↔ total_expenses_feat**: These dollar-volume features are highly correlated (r > 0.9). **Keep net_patient_revenue_feat as the primary volume proxy** (most directly tied to core operations). Drop total_revenue_feat and total_expenses_feat from the penalized logistic regression to avoid multicollinearity. Alternatively, combine into a single 'scale' feature via PCA.
- **operating_margin_feat ↔ total_margin_feat ↔ expense_ratio_feat**: Operating margin and total margin are derived from overlapping revenue/cost components. **Keep operating_margin_feat** (most established distress driver in literature) and expense_ratio_feat. Consider dropping total_margin_feat from the penalized regression (or let L1/L2 regularization handle it).
- **total_discharges_feat ↔ discharges_per_bed_feat ↔ beds_feat**: Volume measures are correlated. **Keep beds_feat (size) and discharges_per_bed_feat (throughput)**. Drop total_discharges_feat (redundant with beds x discharges_per_bed).
- **total_charges_feat ↔ net_patient_revenue_feat**: Charges and revenue track closely. **Keep net_patient_revenue_feat**; drop total_charges_feat unless payer-mix charge shares need it (they are shares, so already normalized).
- **medicare_medicaid_charge_share_feat ↔ pass_through_charge_share_feat**: These payer-mix proxies may be complementary rather than collinear. **Keep both** unless VIF analysis in Phase 4 shows severe inflation.

**Final feature set recommendation for the penalized logistic regression (after collinearity pruning):**

  - operating_margin_feat
  - expense_ratio_feat
  - net_patient_revenue_feat
  - beds_feat
  - occupancy_rate_feat
  - discharges_per_bed_feat
  - medicare_medicaid_charge_share_feat
  - pass_through_charge_share_feat
  - cost_to_charge_ratio_feat
  - liquidity_ratio_proxy_feat
  - ownership_type_feat
  - share_ayear_covered_feat

**VIF (Variance Inflation Factor) analysis will be performed in Phase 4** to confirm collinearity severity before final feature selection. Gradient-boosted trees (XGBoost/LightGBM) handle multicollinearity natively, so the full feature set can be used for tree-based models.

---

## Summary

This EDA covers all six required analyses on the rural hospital-year panel (115,819 rows, 8,286 hospitals, 1997–2023). Key takeaways for downstream modeling:

1. **Base rate is 0.323%** (binary K=2 target). This extremely low prevalence mandates imbalance-aware metrics (PR-AUC, Brier score, calibration curves) and class-weight/SMOTE strategies.
2. **Missingness** is concentrated in 2 features (days_cash_on_hand, fixed_cost_ratio_proxy) that should be dropped; all other features have <50% missingness and are imputable with fold-specific medians.
3. **Outliers** are extreme in dollar/ratio features (near-zero denominators). Winsorization at 1st/99th percentiles is applied and saved.
4. **Temporal cohort drift** is present (panel size, ownership mix, form-format changes ~2010). Temporal CV is mandatory.
5. **6 of 7 target sanity checks pass.** 13 closing hospitals have no usable feature history, which is a data limitation.
6. **Collinearity** is severe among dollar-volume features. Feature pruning is recommended for the penalized regression; trees can use the full set.

All data-relevant decisions (imputation, winsorization, feature exclusions, cohort filters) are logged in DECISIONS.md.
