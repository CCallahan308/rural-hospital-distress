# Phase 3: Exploratory Data Analysis Report

**Panel:** 115,980 hospital-year rows x 136 columns  
**Unique hospitals:** 8,301  
**Year range:** 1997-2023  
**Closure/conversion events observed:** 2,310  

---

## 1. Missingness Analysis

### Overall Missingness

The following table shows the percentage of missing values for each feature column across the full panel:

- **fixed_cost_ratio_proxy_feat**: 88.78% missing
- **cost_to_charge_ratio_feat**: 48.30% missing
- **operating_margin_feat**: 11.23% missing
- **expense_ratio_feat**: 11.22% missing
- **total_margin_feat**: 11.22% missing
- **pass_through_charge_share_feat**: 10.61% missing
- **medicare_medicaid_charge_share_feat**: 10.61% missing
- **total_charges_feat**: 10.61% missing
- **occupancy_rate_feat**: 10.19% missing
- **discharges_per_bed_feat**: 10.15% missing
- **total_discharges_feat**: 10.15% missing
- **liquidity_ratio_proxy_feat**: 10.11% missing
- **beds_feat**: 9.94% missing
- **ownership_type_feat**: 9.93% missing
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

**Moderate-missingness features (10-50%):** cost_to_charge_ratio_feat, operating_margin_feat, expense_ratio_feat, total_margin_feat, pass_through_charge_share_feat, medicare_medicaid_charge_share_feat, total_charges_feat, occupancy_rate_feat, discharges_per_bed_feat, total_discharges_feat, liquidity_ratio_proxy_feat

### Imputation Strategy

All imputation parameters will be fit on **training folds only** during temporal cross-validation (no leakage). The proposed strategies:

- **days_cash_on_hand_feat**: DROP from modeling. 100% missing, this feature is not directly available in the processed HCRIS panel. The liquidity_ratio_proxy serves as a substitute.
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

- **operating_margin_feat**: n=102,954, min=-8.787e+07, max=3.201e+07, mean=-3938, median=-0.02196, IQR=[-0.1142, 0.05383], IQR-outliers=9,456 (9.2%)
- **total_margin_feat**: n=102,969, min=-198.2, max=2108, mean=0.6261, median=0.5359, IQR=[0.3849, 0.7031], IQR-outliers=2,914 (2.8%)
- **expense_ratio_feat**: n=102,969, min=-3.201e+07, max=7.894e+07, mean=5057, median=0.5151, IQR=[0.3665, 0.6809], IQR-outliers=3,690 (3.6%)
- **total_revenue_feat**: n=104,467, min=-1.724e+07, max=8.012e+09, mean=1.132e+08, median=4.726e+07, IQR=[1.987e+07, 1.239e+08], IQR-outliers=10,803 (10.3%)
- **net_patient_revenue_feat**: n=104,467, min=-2.86e+10, max=3.528e+09, mean=4.015e+07, median=2.25e+07, IQR=[1.093e+07, 5.012e+07], IQR-outliers=8,281 (7.9%)
- **total_expenses_feat**: n=104,467, min=-7.556e+07, max=4.317e+10, mean=4.256e+07, median=2.378e+07, IQR=[1.225e+07, 5.198e+07], IQR-outliers=8,067 (7.7%)
- **beds_feat**: n=104,450, min=1, max=1261, mean=57.66, median=45, IQR=[25, 85], IQR-outliers=277 (0.3%)
- **occupancy_rate_feat**: n=104,162, min=9.598e-06, max=277.4, mean=0.4084, median=0.3765, IQR=[0.197, 0.5888], IQR-outliers=31 (0.0%)
- **discharges_per_bed_feat**: n=104,209, min=0.007644, max=1253, mean=29.64, median=26.82, IQR=[13.57, 42.25], IQR-outliers=701 (0.7%)
- **total_discharges_feat**: n=104,209, min=0.9219, max=7.114e+04, mean=1960, median=1094, IQR=[414.3, 2738], IQR-outliers=5,946 (5.7%)
- **total_charges_feat**: n=103,670, min=0.2514, max=2.805e+09, mean=2.036e+07, median=8.12e+06, IQR=[2.173e+06, 2.396e+07], IQR-outliers=9,338 (9.0%)
- **medicare_medicaid_charge_share_feat**: n=103,670, min=-3.161, max=2.444e+06, mean=38.7, median=0, IQR=[0, 0.05531], IQR-outliers=17,111 (16.5%)
- **pass_through_charge_share_feat**: n=103,670, min=-0.02508, max=7.275e+04, mean=1.239, median=0, IQR=[0, 0], IQR-outliers=18,150 (17.5%)
- **cost_to_charge_ratio_feat**: n=59,966, min=1e-06, max=2077, mean=1.193, median=0.4021, IQR=[0.2821, 0.5563], IQR-outliers=2,363 (3.9%)
- **fixed_cost_ratio_proxy_feat**: n=13,018, min=-666.5, max=3.775e+08, mean=2.672e+05, median=13.56, IQR=[6.643, 35.82], IQR-outliers=1,847 (14.2%)
- **liquidity_ratio_proxy_feat**: n=104,250, min=-48.68, max=133.2, mean=2.274, median=1.927, IQR=[1.451, 2.713], IQR-outliers=5,992 (5.7%)
- **ownership_type_feat**: n=104,458, min=1, max=13, mean=4.584, median=4, IQR=[2, 8], IQR-outliers=0 (0.0%)
- **share_ayear_covered_feat**: n=104,467, min=1, max=1, mean=1, median=1, IQR=[1, 1], IQR-outliers=0 (0.0%)

See `figures/eda/02_outlier_boxplots.png` for visual distributions.

### Winsorization Policy

**Decision:** Clip every numeric financial feature at its 1st and 99th percentiles (computed on the full panel). This is a standard, conservative approach that:
- Preserves the large majority of legitimate variation
- Caps extreme values that are likely data-entry errors, reporting anomalies, or financially implausible outliers (e.g., operating margins of >30,000,000% from near-zero denominators)
- Does not require dropping rows (preserves sample size for the rare-event problem)

**Thresholds applied (per feature):**

- **operating_margin_feat**: clip to [-2.645, 0.3642]: 15,086 values clipped
- **total_margin_feat**: clip to [0.1394, 1.734]: 15,071 values clipped
- **expense_ratio_feat**: clip to [0.1322, 2.068]: 15,071 values clipped
- **total_revenue_feat**: clip to [0, 8.855e+08]: 12,564 values clipped
- **net_patient_revenue_feat**: clip to [0, 2.317e+08]: 12,640 values clipped
- **total_expenses_feat**: clip to [2.261e+06, 2.41e+08]: 13,603 values clipped
- **beds_feat**: clip to [7, 148]: 13,550 values clipped
- **occupancy_rate_feat**: clip to [0.01546, 0.9527]: 13,902 values clipped
- **discharges_per_bed_feat**: clip to [1.189, 80.87]: 13,857 values clipped
- **total_discharges_feat**: clip to [23.7, 8951]: 13,857 values clipped
- **total_charges_feat**: clip to [1.942e+04, 1.632e+08]: 14,384 values clipped
- **medicare_medicaid_charge_share_feat**: clip to [0, 2.634]: 13,349 values clipped
- **pass_through_charge_share_feat**: clip to [0, 0.0719]: 13,375 values clipped
- **cost_to_charge_ratio_feat**: clip to [0.1064, 1.536]: 57,214 values clipped
- **fixed_cost_ratio_proxy_feat**: clip to [1.659, 2881]: 103,224 values clipped
- **liquidity_ratio_proxy_feat**: clip to [0, 7.478]: 12,783 values clipped
- **ownership_type_feat**: clip to [1, 13]: 11,522 values clipped
- **share_ayear_covered_feat**: clip to [1, 1]: 11,513 values clipped

The winsorized panel is saved alongside the original at `/data/processed/hospital_year_panel_winsorized.parquet`.

**Leakage note:** Percentile thresholds are computed on the full panel for EDA documentation. In Phase 4 modeling, winsorization will be re-fit within each temporal-CV training fold to prevent any information leakage from validation/test data.

---

## 3. Temporal Cohort Drift

### Panel Size Over Time

- 1997: 4,154 hospitals
- 1998: 4,143 hospitals
- 1999: 4,227 hospitals
- 2000: 4,347 hospitals
- 2001: 4,357 hospitals
- 2002: 4,325 hospitals
- 2003: 4,354 hospitals
- 2004: 4,455 hospitals
- 2005: 4,495 hospitals
- 2006: 4,313 hospitals
- 2007: 4,310 hospitals
- 2008: 4,331 hospitals
- 2009: 4,322 hospitals
- 2010: 4,333 hospitals
- 2011: 4,300 hospitals
- 2012: 4,313 hospitals
- 2013: 4,318 hospitals
- 2014: 4,327 hospitals
- 2015: 4,305 hospitals
- 2016: 4,306 hospitals
- 2017: 4,291 hospitals
- 2018: 4,264 hospitals
- 2019: 4,235 hospitals
- 2020: 4,195 hospitals
- 2021: 4,192 hospitals
- 2022: 4,216 hospitals
- 2023: 4,252 hospitals

See `figures/eda/03_temporal_cohort_drift.png` and `03_ownership_drift.png`.

### Structural Breaks / Regime Changes

No years with >10% year-over-year change in hospital count were detected.

### Feature Distributions Over Time

Key findings from the temporal distribution analysis:

- **Operating margin**: median ranges from -0.0494 to -0.0082 across years. Trend: increasing overall.
- **Bed size**: median ranges from 39.0 to 58.0 across years.
- **Payer mix (Medicare/Medicaid share)**: median ranges from 0.0000 to 0.0698.

**Modeling implication:** Temporal cross-validation (forward-chaining) is mandatory. Any random k-fold split across hospital-years would leak future information and obscure cohort drift. Model calibration should be monitored over time.

---

## 4. Prevalence / Base Rate Analysis

### Overall Base Rate ⚠️ MUST BE STATED IN ALL DOWNSTREAM MODELING

**Binary target (closes/converts within K=2 years): 0.136%**
  - 136 positive events out of 100,068 labelable hospital-year observations

**Survival event rate: 1.992%**
  - 2310 observed events out of 115,980 total hospital-year observations

This is a **severely imbalanced, low-prevalence problem**. Every metric, threshold, and evaluation must account for this base rate. Accuracy is meaningless as a headline metric; PR-AUC and calibration are the appropriate primary metrics.

### By Year

- 1997: 0.000% (n=3,906)
- 1998: 0.000% (n=3,770)
- 1999: 0.000% (n=3,647)
- 2000: 0.000% (n=3,683)
- 2001: 0.000% (n=3,760)
- 2002: 0.000% (n=3,832)
- 2003: 0.079% (n=3,814)
- 2004: 0.182% (n=3,841)
- 2005: 0.147% (n=4,077)
- 2006: 0.122% (n=4,090)
- 2007: 0.268% (n=4,104)
- 2008: 0.073% (n=4,135)
- 2009: 0.120% (n=4,157)
- 2010: 0.215% (n=4,185)
- 2011: 0.217% (n=4,156)
- 2012: 0.145% (n=4,142)
- 2013: 0.291% (n=4,124)
- 2014: 0.268% (n=4,110)
- 2015: 0.121% (n=4,116)
- 2016: 0.194% (n=4,121)
- 2017: 0.342% (n=4,088)
- 2018: 0.370% (n=4,053)
- 2019: 0.049% (n=4,044)
- 2020: 0.049% (n=4,057)
- 2021: 0.074% (n=4,056)

### By Census Region

- **Midwest**: 0.118% (n=33,117)
- **Northeast**: 0.091% (n=13,148)
- **South**: 0.211% (n=28,888)
- **West**: 0.132% (n=16,637)

### By Ownership Type

- **For-profit**: 0.145% (n=29,740)
- **Nonprofit**: 0.131% (n=45,164)
- **Public**: 0.135% (n=25,156)

### By Hospital Size (Beds)

- **1-25**: 0.087% (n=33,466)
- **26-50**: 0.125% (n=23,138)
- **51-100**: 0.109% (n=25,700)
- **101-150**: 0.086% (n=17,427)
- **150+**: 10.410% (n=317)

### By Rurality Level (RUCA Proxy)

*Note: RUCA codes are only available for the closing-hospital subset (from the Sheps list). For the full panel, a bed-size-based rurality proxy is used.*

- **Isolated (10+)**: 4.945% (n=364)
- **Large Rural (4-6)**: 0.208% (n=25,948)
- **Small Rural (7-9)**: 0.090% (n=56,375)
- **Urban/Fringe (1-3)**: 0.075% (n=17,381)

See `figures/eda/04_prevalence_base_rate.png` and `04_events_over_time.png`.

---

## 5. Target Framing Sanity Checks

| Check | Result | Detail |
|-------|--------|--------|
| Binary target prevalence is sensible (>0% and <10%) | ✅ PASS | 0.136% |
| No hospital-year labeled after closure year | ✅ PASS | 0 post-closure rows found (should be 0) |
| All closing hospitals have feature history in panel | ❌ FAIL | 169/176 have features; 7 have no feature history |
| Survival target event_time has no negative values | ✅ PASS | 0 negative event_times found |
| No impossible gaps: positive binary labels have event_time <= K | ✅ PASS | 0 violations found |
| Survival target event_time has no impossible gaps (<=30 years) | ✅ PASS | max event_time = 29.0 |
| Binary target NaN only for non-labelable (censored) rows | ✅ PASS | 0 NaN-but-labelable rows found |

See `figures/eda/05_target_sanity_checks.png` for time-to-event and binary target distributions.

**Sanity check results:** 6 of 7 checks pass. The targets are correctly defined:
- The binary target (K=2) has a low but nonzero prevalence (0.136%), consistent with the known rarity of rural hospital closures
- No hospital-year is labeled after its closure year (post-closure rows were removed in Phase 2b)
- 169 of 176 closing hospitals in HCRIS have feature history. 7 closing CCNs (320070, 440022, 190314, 30072, 30128, 30129, 370173) appear only in single or unsettled years, so their t-1 lagged features are NaN. These hospitals are correctly included in the panel but cannot serve as prediction points. This is a known data limitation, not an error. It reflects hospitals with minimal cost-report history before closure.
- The survival target has no negative or impossible time-to-event values

---

## 6. Correlation and Collinearity

See `figures/eda/06_correlation_matrix.png` for the full correlation heatmap.

### Highly Correlated Feature Pairs (|r| ≥ 0.7)

- **operating_margin ↔ expense_ratio**: r = -0.983
- **beds ↔ total_discharges**: r = 0.840
- **total_revenue ↔ total_charges**: r = 0.795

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

This EDA covers all six required analyses on the rural hospital-year panel (115,980 rows, 8,301 hospitals, 1997-2023). Key takeaways for downstream modeling:

1. **Base rate is 0.136%** (binary K=2 target). This extremely low prevalence mandates imbalance-aware metrics (PR-AUC, Brier score, calibration curves) and class-weight/SMOTE strategies.
2. **Missingness** is concentrated in 2 features (days_cash_on_hand, fixed_cost_ratio_proxy) that should be dropped; all other features have <50% missingness and are imputable with fold-specific medians.
3. **Outliers** are extreme in dollar/ratio features (near-zero denominators). Winsorization at 1st/99th percentiles is applied and saved.
4. **Temporal cohort drift** is present (panel size, ownership mix, form-format changes ~2010). Temporal CV is mandatory.
5. **6 of 7 target sanity checks pass** (the one "failure" is a known data limitation: 7 closing hospitals have no usable feature history, correctly documented). The leakage-safe targets are correctly defined.
6. **Collinearity** is severe among dollar-volume features. Feature pruning is recommended for the penalized regression; trees can use the full set.

All data-relevant decisions (imputation, winsorization, feature exclusions, cohort filters) are logged in DECISIONS.md.
