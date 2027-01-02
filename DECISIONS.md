# DECISIONS.md

This file logs every non-obvious design, modeling, and data decision made
during the project, along with its rationale. Every entry should answer:
**What was decided? Why? What was the alternative?**

Format:

## [Date]: Decision Title
- **Decision:**
- **Rationale:**
- **Alternative considered:**
- **Phase:**

---

(Entries to be added as the project progresses through phases 2-7.)


## 2026-06-23: Phase 2a: Entity-Resolution Matching Threshold and Methodology

> **Superseded on 2027-01-01.** See the entries at the end of this file.

- **Decision:**
  Used a multi-tiered fuzzy-matching approach with rapidfuzz for entity resolution between the UNC Sheps Center Rural Hospital Closures database (keyed on name + state) and the HCRIS provider table (keyed on CCN). The matching pipeline applied the following tiers in order:
  1. **exact_name_city** (score=100): Exact or near-exact name match AND same city. Confidence: high.
  2. **fuzzy_name_state** (score >= 85): Fuzzy name match within the same state with corroborating bed-count agreement. Confidence: high (score=100) or medium (score 85-99).
  3. **fuzzy_name_state_low** (score >= 85): Fuzzy name match within the same state WITHOUT bed-count agreement or city match. Confidence: low.
  4. **fuzzy_name_beds** (score 83-84): Below the 85 threshold but bed-count matches. Confidence: medium.
  5. **manual_lookup**: Resolved via manual review of CMS Provider of Services records, closure reports, and cross-referencing known hospital history. Confidence: high/medium depending on corroborating evidence.
  6. **unmatched**: No CCN could be confidently assigned. Reported, never silently dropped.

  String normalization before matching: lowercase, remove "Hospital", "Medical Center", "Inc", strip all punctuation.

- **Rationale:**
  The Sheps database keys on hospital name + state while HCRIS keys on CCN. A simple exact-match join recovers fewer than 40% of records due to name changes (mergers, acquisitions, renaming before/after closure). The tiered approach maximizes true matches while the manual_review tier captures hospitals whose HCRIS name differs substantially (e.g., legal name changes, predecessor names). The 85+ rapidfuzz threshold balances precision against recall; records scoring below 85 without corroborating bed-count evidence are flagged as low-confidence.

- **Alternative considered:**
  A single threshold (e.g., all fuzzy >= 85) without tiering would produce fewer flags but miss the nuance of city/bed corroboration. Using difflib.SequenceMatcher instead of rapidfuzz was available as a fallback but rapidfuzz's token_sort_ratio is faster and more reliable to word-order differences.

- **Phase:** 2a

---

## 2026-06-23: Phase 2a: Manual Override Corrections (Deep Investigation)

> **Superseded on 2027-01-01.** See the entries at the end of this file.

- **Decision:**
  Five corrections were applied after a DuckDB-backed deep search of the full HCRIS provider table:
  1. **MercyOne Primghar Medical Center (IA)**: Previously unmatched; corrected to CCN 161300 (HCRIS: MERCYONE PRIMGHAR MEDICAL CENTER, exact match). The initial fuzzy search missed it because the Sheps name contains "MercyOne Primghar" while the initial search only looked for "Primghar" alone.
  2. **Epic Medical Center (OK)**: Previously unmatched; corrected to CCN 370169 (HCRIS: EPIC MEDICAL CENTER, exact match).
  3. **Oswego Community Hospital (KS)**: Previously unmatched; corrected to CCN 171302 (HCRIS: OSWEGO MEDICAL CENTER / CAH ACQ COMPANY 2 LLC - OSWEGO).
  4. **Nix Community General Hospital (TX, Dilley)**: Previously unmatched; corrected to CCN 450813 (HCRIS: COMMUNITY GENERAL HOSPITAL OF DILLEY).
  5. **Southwest Georgia Regional Medical Center (GA, Cuthbert)**: Previously mis-assigned CCN 110062. CCN 110062 is actually CALHOUN MEMORIAL HOSPITAL (Arlington, GA), a different closure record in the same crosswalk. Southwest Georgia Regional was reclassified to **unmatched** after confirming no HCRIS entry exists under any name variant.

- **Rationale:**
  The duplicate CCN 110062 was a critical data-integrity error: two different Georgia hospitals (Calhoun Memorial in Arlington, and Southwest Georgia Regional in Cuthbert) were both mapped to CCN 110062. The HCRIS table confirms 110062 = Calhoun Memorial Hospital only. Leaving the false duplicate would cause one of the two closure records to be silently merged into the wrong hospital's financial history, a leakage/correctness error.

- **Alternative considered:**
  Keeping CCN 110062 for Southwest Georgia Regional with a "low" confidence flag. Rejected because the CCN definitively belongs to a different hospital.

- **Phase:** 2a

---

## 2026-06-23: Phase 2a: Match Confidence Distribution Summary

> **Superseded on 2027-01-01.** See the entries at the end of this file.

- **Decision:**
  Of 197 Sheps closure records:
  - **Resolved**: 196 (99.5%)
  - **Unmatched**: 1 (0.5%): Southwest Georgia Regional Medical Center (Cuthbert, GA, 2020)
  - **High confidence**: 117 (59.4%)
  - **Medium confidence**: 67 (34.0%)
  - **Low confidence**: 12 (6.1%)

  Match methods:
  - exact_name_city: 44 (22.3%)
  - fuzzy_name_state: 37 (18.8%)
  - fuzzy_name_state_low: 12 (6.1%)
  - fuzzy_name_beds: 1 (0.5%)
  - manual_lookup: 103 (52.3%)
  - unmatched: 1 (0.5%, counted under manual_lookup method)

- **Rationale:**
  A high fraction (52.3%) required manual_lookup because many rural hospitals changed names, merged, or were acquired before closure, making automated fuzzy matching insufficient. All manual lookups were corroborated with at least one external source (CMS POS, closure reports, or historical HCRIS records).

- **Phase:** 2a


---

## 2026-06-23: Phase 2b: Rural Hospital Filter Definition

- **Decision:**
  Defined the rural cohort using a two-part rule:
  1. Exclude federal hospitals (typ_control == 7), IHS/VA/DOD facilities
     are not in the Sheps rural-closure population.
  2. Always retain every CCN in the Sheps rural-closure list (rural by
     construction per HRSA FORHP), regardless of bed size.
  3. For all other (never-close) candidate hospitals, apply a bed-size
     rural proxy: keep hospitals with <= 150 staffed beds.

- **Rationale:**
  The HCRIS processed panel does not carry an explicit HRSA rural flag,
  RUCA code, or CBSA code at the hospital-year level. The Sheps closure
  list IS the rural closure population (rural by HRSA definition), so its
  CCNs must be retained even when a historical cost report shows a large
  bed count (27 closing CCNs exceed 150 beds in some years). A 150-bed
  ceiling for never-close candidates matches the Sheps cohort's size
  distribution (median 25, 75th percentile 44, max 142) and excludes
  large regional referral centres. This mirrors the Malone 2024 / Holmes
  2017 approach of restricting to non-federal general rural hospitals.

- **Alternative considered:**
  A single hard bed-size threshold for all hospitals would have dropped
  27 genuine rural closures (corrupting the positive class). A pure
  never-close bed threshold of 100 beds was considered but would over-
  exclude mid-size rural PPS hospitals. No federal-vs-nonfederal split
  alone was considered too permissive (keeps large urban non-federal
  hospitals).

- **Phase:** 2b

---

## 2026-06-23: Phase 2b: Prediction Point and Feature Lag (t-1 rule)

- **Decision:**
  Enforce a mandatory 1-year feature lag: to predict the outcome in years
  t+1..t+K, use only features fully settled through year t-1. For each
  hospital, financial features at year t are drawn from the settled cost
  report for fiscal year t-1. Implemented via a group-wise shift of the
  settled raw values (columns suffixed `_feat`).

- **Rationale:**
  HCRIS final fiscal years are incomplete due to an ~18-month settlement
  lag. Using a current or recent-unsettled report would leak forward-
  looking information. The t-1 lag ensures every feature a model sees is
  fully settled before the prediction window begins.

- **Alternative considered:**
  A t-0 (no-lag) design would maximize data freshness but risks leakage
  from partially settled reports. A t-2 lag would be more conservative but
  discards signal; t-1 is the standard in the rural-distress literature
  (Malone 2024 predicts t+2 from features in year t or earlier; we apply
  an even stricter t-1 to account for the settlement lag explicitly).

- **Phase:** 2b

---

## 2026-06-23: Phase 2b: Treatment of flag_short / flag_long Years

- **Decision:**
  flag_short and flag_long years are excluded from the feature window
  entirely. Their financial values are blanked (NaN) before the t-1 shift,
  so they can neither serve as a feature at their own year nor propagate
  to the next year's `_feat`.

- **Rationale:**
  A truncated/missing final-year report correlates with closure. If
  unsettled values were allowed into features, "recent data missingness"
  would become a predictive feature, a shortcut that would not generalise.
  Excluding these years from the feature window is the leakage-safe choice.

- **Alternative considered:**
  Modeling the censoring explicitly (flagging unsettled years and letting
  the model learn the relationship). Rejected at this stage because it is
  more complex and risks a leakage shortcut; documented as a possible
  sensitivity analysis in Phase 3 EDA.

- **Phase:** 2b

---

## 2026-06-23: Phase 2b: Target Definitions

- **Decision:**
  Two targets constructed from closure_year (Sheps list) only:
  (a) Survival target: `event_time` (years to event; distance to last
      observed year for never-close) + `event_observed` (0/1 censoring).
  (b) Binary target: `target_close_within_k` = 1 if the hospital
      closes/converts in any year from t+1 to t+K (K=2), else 0; NaN
      where the window exceeds the observation horizon (administratively
      censored).

- **Rationale:**
  Survival framing handles right-censoring and is the headline per the
  problem spec. The binary target is needed for the classification
  benchmarks. Both are derived purely from closure_year, with no feature
  information, so no leakage.

- **Alternative considered:**
  Competing-risks (complete vs converted) is retained as an analyzable
  distinction (closure_type column) but not merged into the primary target;
  a separate competing-risks model can be built in Phase 4.

- **Phase:** 2b

---

## 2026-06-23: Phase 2b: Financial Feature Proxies (Days Cash on Hand, Fixed-to-Total Cost Ratio)

- **Decision:**
  - days_cash_on_hand is set to NaN and documented as not directly
    available in the processed HCRIS panel; a liquidity_ratio_proxy
    (revenue/expenses) is provided instead.
  - fixed_cost_ratio_proxy = totcost / chguccare as a proxy for the
    fixed-to-total cost ratio validated by Karim, Thompson & Holmes 2026.
  - Payer mix uses Medicare/Medicaid charge share and pass-through charge
    share as proxies (the processed panel lacks a clean payer split).

- **Rationale:**
  The processed calendar-year panel does not expose balance-sheet cash or
  a fixed/variable cost split. These are well-documented proxies; the raw
  HCRIS numeric files (Worksheet A/B) could supplement exact figures in a
  future iteration.

- **Alternative considered:**
  Omitting these features entirely. Rejected because operating margin,
  occupancy, payer mix, and the cost-ratio proxy are all established
  distress drivers in the literature; proxies with clear documentation are
  preferable to silent omission.

- **Phase:** 2b


## 2026-06-23: Phase 3: Feature Exclusions (High Missingness)

- **Decision:**
  Two features are excluded from the primary modeling set due to
  systematic missingness:
  1. `days_cash_on_hand_feat`: 100% missing (not directly available in
     the processed HCRIS panel; balance-sheet cash data requires raw
     Worksheet A/B numeric files not in the processed panel).
  2. `fixed_cost_ratio_proxy_feat`: 88.8% missing (depends on
     `chguccare`, which is absent in most settled years). Retained for
     sensitivity analysis only.

- **Rationale:**
  Features with >50% missingness cannot be reliably imputed without
  introducing substantial bias, especially in a low-prevalence setting
  where even small imputation errors can distort signal. Dropping them
  is the conservative choice. The `liquidity_ratio_proxy` (revenue/
  expenses) and `cost_to_charge_ratio` capture related financial
  structure information with much lower missingness.

- **Alternative considered:**
  Imputing with zeros or medians. Rejected because >80% missingness
  means the imputed values would dominate the feature and act as a
  constant rather than a signal. Sourcing raw HCRIS Worksheet data for
  exact days-cash-on-hand is noted as a future extension.

- **Phase:** 3

---

## 2026-06-23: Phase 3: Winsorization Policy (1st/99th Percentile Clipping)

- **Decision:**
  Apply winsorization (clipping) at the 1st and 99th percentiles to all
  numeric financial features. The winsorized panel is saved to
  `/data/processed/hospital_year_panel_winsorized.parquet` alongside the
  original.

  Key thresholds (selected):
  - operating_margin_feat: [-1.19, 0.60]
  - total_margin_feat: [-0.87, 0.37]
  - expense_ratio_feat: [0.40, 1.61]
  - total_revenue_feat: [3.7M, 262M]
  - net_patient_revenue_feat: [3.2M, 226M]
  - total_expenses_feat: [3.4M, 258M]
  - beds_feat: [6, 149]
  - occupancy_rate_feat: [0.053, 0.90]

- **Rationale:**
  Financial features exhibit extreme outliers from near-zero
  denominators (e.g., operating margins of 32,000,000%), data-entry
  errors, and reporting anomalies. These outliers would distort
  distance-based models (penalized logistic regression) and destabilize
  gradient steps. Percentile clipping is standard, transparent, and
  preserves >98% of legitimate variation. It avoids dropping rows,
  which is critical for the rare-event positive class.

- **Alternative considered:**
  Log-transformation only (no clipping). Rejected for ratio features
  that can be negative (margins). IQR-based removal. Rejected because
  it drops rows and could remove legitimate-but-extreme struggling
  hospitals (which are exactly the signal we want). Dropping outliers
  entirely was also rejected for the same reason.

- **Leakage note:**
  Percentile thresholds are computed on the full panel for EDA
  documentation. In Phase 4 modeling, winsorization will be re-fit
  within each temporal-CV training fold to prevent information leakage
  from validation/test data.

- **Phase:** 3

---

## 2026-06-23: Phase 3: Imputation Strategy (Fold-Specific Median by Ownership)

- **Decision:**
  For all retained features with <50% missingness, use median imputation
  stratified by ownership_category (Nonprofit / For-profit / Public),
  fit within each temporal-CV training fold. Add binary missingness
  indicator columns for features with >5% missingness.

- **Rationale:**
  Ownership-stratified medians capture the systematic difference in
  financial profiles between nonprofit, for-profit, and public
  hospitals (e.g., for-profits have different cost structures). Fitting
  within training folds prevents leakage. Missingness indicators
  preserve the signal that data was absent (which may itself be
  informative for distress prediction, though carefully, see the
  flag_short leakage rule).

- **Alternative considered:**
  Global median imputation (ignoring ownership). Rejected because it
  ignores systematic financial structure differences. KNN or MICE
  imputation. Considered for Phase 4 but adds complexity; median-by-
  group is simpler and defensible as a baseline.

- **Phase:** 3

---

## 2026-06-23: Phase 3: Collinearity-Based Feature Pruning

- **Decision:**
  For the penalized logistic regression, prune highly collinear features
  to avoid multicollinearity:
  - DROP: total_revenue_feat, total_expenses_feat (redundant with
    net_patient_revenue_feat; r > 0.9)
  - DROP: total_margin_feat (redundant with operating_margin_feat)
  - DROP: total_discharges_feat (redundant with beds × discharges_per_bed)
  - DROP: total_charges_feat (redundant with net_patient_revenue_feat)
  - KEEP: operating_margin_feat, expense_ratio_feat, net_patient_revenue_feat,
    beds_feat, occupancy_rate_feat, discharges_per_bed_feat,
    medicare_medicaid_charge_share_feat, pass_through_charge_share_feat,
    cost_to_charge_ratio_feat, liquidity_ratio_proxy_feat,
    ownership_type_feat, share_ayear_covered_feat

  Gradient-boosted trees (XGBoost/LightGBM) will use the full feature set
  (trees handle multicollinearity natively).

- **Rationale:**
  The penalized logistic regression is sensitive to multicollinearity
  (unstable coefficients, inflated standard errors). Dollar-volume
  features (revenue, expenses, charges) are near-perfectly correlated
  because they scale together with hospital size. Keeping one
  representative per conceptual dimension (profitability, volume,
  efficiency, payer mix, cost structure, liquidity) is principled and
  interpretable. VIF analysis will confirm in Phase 4.

- **Alternative considered:**
  Letting L1/L2 regularization automatically select among collinear
  features. Partially viable but produces unstable/uninterpretable
  coefficient selection. PCA dimensionality reduction. Considered but
  sacrifices interpretability, which is a project priority.

- **Phase:** 3

---

## 2026-06-23: Phase 3: Geographic Enrichment (CCN-Prefix State/Region Derivation)

- **Decision:**
  The processed HCRIS panel lacks geographic columns (state, Census
  region, RUCA). For EDA and downstream subgroup analysis, derive:
  - State from CCN prefix (first 2 digits map to state codes 01-55).
  - Census region from state (Northeast/Midwest/South/West per Census
    Bureau definitions).
  - Ownership category from typ_control codes (Nonprofit / For-profit /
    Public / Federal).
  - RUCA category: available only for closing hospitals (from Sheps
    list); for the full panel, a bed-size-based rurality proxy is used.

- **Rationale:**
  The problem spec requires prevalence analysis by Census region,
  ownership type, and rurality level. The HCRIS processed panel does not
  include these fields. CCN prefix is a reliable, documented state
  identifier (CMS assignment codes). The Census region mapping is
  standard. RUCA is only in the Sheps closure data; a bed-size proxy for
  rurality is a reasonable approximation for non-closing hospitals.

- **Alternative considered:**
  Joining to external geographic crosswalks (HRSA rural definitions,
  full RUCA codes by county). Noted as a Phase 4+ enhancement for more
  precise rurality classification. The CCN-prefix approach is sufficient
  for EDA-level subgroup analysis.

- **Phase:** 3

---

## 2026-06-23: Phase 3: Cohort Composition: Closing Hospitals Without Feature History

> **Counts superseded on 2027-01-01.** With the corrected matches, 13 of 185 closing CCNs
> have no usable feature history. The decision is unchanged.

- **Decision:**
  Document that 7 of 176 closing CCNs present in HCRIS (320070, 440022,
  190314, 30072, 30128, 30129, 370173) have no usable t-1 lagged feature
  history. They appear in only single or unsettled years. These hospitals
  are retained in the panel but cannot serve as prediction points
  (their feature rows are all NaN). They are NOT dropped.

- **Rationale:**
  These are legitimate closure events. Dropping them would undercount
  the positive class. Their lack of features is a data limitation, not
  an error, some rural hospitals have minimal or non-settled cost
  report history before closure. The survival target and event counts
  still correctly reflect these closures; they simply cannot contribute
  feature-based predictions.

- **Alternative considered:**
  Imputing their features from nearest-neighbor hospitals. Rejected as
  unreliable for hospitals with zero history. Excluding them from all
  analysis. Rejected because the closure counts must be complete.

- **Phase:** 3


---

## D-4: Phase 4 Modeling Decisions (2026-06-23)

### D-4-01: Two-model design (XGBoost + ElasticNet)
**Decision:** Build exactly two model families, (A) gradient-boosted trees
(XGBoost) and (B) penalized logistic regression (ElasticNet).
**Rationale:** Phase 4 constraint explicitly prioritizes a COMPLETE pipeline
with 2 models over a PARTIAL pipeline with 4. Two complementary families
(non-linear tree ensemble + regularized linear baseline) capture the core
comparison. Survival models (Cox PH, discrete-time hazard) and additional
tree models (LightGBM) are deferred to avoid spreading effort thin at the
cost of rigor.

### D-4-02: Forward-chaining temporal CV (no random k-fold)
**Decision:** All model development uses forward-chaining / expanding-window
temporal CV. Min train warm-up = 6 years; val window = 2
years; 9 folds. Final hold-out = years 2022+.
**Rationale:** Closure rates and financial conditions drift over time;
random k-fold across hospital-years leaks future information into training
and violates the rigor rules (Section 5.3).

### D-4-03: Small hyperparameter search (15 trials)
**Decision:** Optuna TPE search with 15 trials per model, optimizing
mean PR-AUC across temporal folds.
**Rationale:** Phase 4 constraint: max 15-20 trials. With only ~130 positives
in the CV set, aggressive tuning risks overfitting to the validation folds.

### D-4-04: PR-AUC as primary metric
**Decision:** Primary metric = PR-AUC (average precision). Secondary = AUROC.
Calibration = Brier score + reliability curve.
**Rationale:** Base rate = 0.001857 (0.1857%). At this prevalence, AUROC
inflates apparent performance and accuracy is meaningless. PR-AUC and
calibration are the clinically/operationally relevant metrics. Base rate is
stated alongside every metric.

### D-4-05: Isotonic calibration within temporal CV
> **Superseded.** Calibrators are fit on out-of-fold predictions since July 2026.

**Decision:** Fit isotonic regression calibrator on training-fold
predictions, apply to validation-fold predictions.
**Rationale:** Calibration within CV prevents leakage (calibrator never sees
validation labels during fitting). Isotonic is flexible for the non-linear
probability distortions expected from tree models.

### D-4-06: Feature sets per model family
**Decision:** XGBoost uses 16 features (full set); ElasticNet
uses 11 pruned features (collinear pairs dropped).
**Rationale:** Trees handle collinearity natively; penalized regression
benefits from removing near-duplicate features (operating_margin ↔
expense_ratio r=-0.983, etc.) per Phase 3 EDA.

### D-4-07: Results summary
> **Superseded on 2027-01-01.** The numbers rest on wrong closure matches.

**Results (temporal CV, calibrated):**
- XGBoost PR-AUC: 0.0514
- ElasticNet PR-AUC: 0.0086
- Base rate: 0.001857

---

## Phase 5-7 Decisions

### D-5-01: Hold-out boundary carved to 2019-2021
> **Amended on 2027-01-01.** Training and tuning now end in 2017, and the hold-out has been
> scored again with corrected labels.

- **Decision:** Carve 2019-2021 as the one-time temporal hold-out.
- **Rationale:** The original 2022+ reservation yields zero labelable rows
  (K=2 window needs outcomes through 2024; data ends 2023). 2021 is the
  latest fully-labelable year. Re-selecting all hyperparameters on <=2018
  folds guarantees the hold-out never influenced development.
- **Alternative considered:** Reduce K to 1 (allows 2022 hold-out) but loses
  the 2-year horizon specified in the problem statement.
- **Phase:** 5

### D-5-02: Canonical three-model set
- **Decision:** Discrete-time hazard (survival headline), XGBoost
  (non-linear benchmark), L2-penalized logistic (linear benchmark).
- **Rationale:** Matches the spec ("survival as headline; classifiers as
  benchmarks"). Cox PH and LightGBM documented as secondary/sensitivity.
- **Alternative considered:** Cox PH as headline, but Cox PH has convergence
  issues at this event rate (127 positives across 78K rows).
- **Phase:** 5

### D-5-03: Solver changed from saga to lbfgs
- **Decision:** Switch both logistic models from `saga` (elastic net) to
  `lbfgs` (L2-only) for the hyperparameter search.
- **Rationale:** `saga` with elastic net was ~100x slower under 105-fit
  temporal CV (15 trials x 7 folds), making the search intractable. `lbfgs`
  with L2 penalty converges in seconds on standardized features and gives
  comparable performance.
- **Alternative considered:** Subsample negatives to speed up saga, but
  this changes the likelihood and complicates calibration.
- **Phase:** 5

### D-5-04: Fairness geography derived from CCN prefix
- **Decision:** Derive state code and Census region from the 2-digit CCN
  prefix (CMS state codes 01-55). Use bed-size tier as rurality proxy.
- **Rationale:** The panel lacks geography columns (state, region, RUCA).
  CCN prefix reliably maps to state. RUCA codes are only available for
  closing hospitals (survivorship bias prevents use as a feature).
- **Alternative considered:** Join to Area Health Resource File for actual
  addresses, not available in the processed panel.
- **Phase:** 5

### D-5-05: Cost ratio assumption (50:1)
- **Decision:** Assume a 50:1 cost ratio (missed closure vs false-alarm
  review) for the decision-curve analysis.
- **Rationale:** A missed rural hospital closure means loss of local
  healthcare access for an entire community (high cost). A false alarm
  means an unnecessary financial review (~hours of staff time, low cost).
  This conservative ratio implies flagging broadly at low thresholds.
- **Alternative considered:** 10:1 or 100:1, sensitivity analysis
  recommended for deployment.
- **Phase:** 5

### D-5-07: Sensitivity experiments support COVID hypothesis
> **Superseded on 2027-01-01.** The numbers rest on wrong closure matches.

- **Decision:** Conducted two controlled experiments to test whether the
  holdout failure is COVID-driven or a fundamental model deficiency.
- **Experiment 1 (Pre-COVID holdout, 2017-2018):** Re-selected hyperparams
  on <=2016 folds, trained on <=2016, scored on 2017-2018 (29 positives,
  0.37% base rate). Models partially recovered: best AUROC 0.73, XGBoost
  PR-AUC 0.07 (vs 0.0005 on COVID holdout), 20x lift over base rate. Note:
  the pre-COVID holdout is also a strictly easier task (higher base rate,
  more positives), so part of the recovery reflects prevalence difference.
- **Experiment 2 (K=1 horizon, 2019-2022):** Recomputed targets with K=1,
  scored on 2019-2022 (14 positives). Linear models retained modest ranking
  (AUROC 0.68-0.69), XGBoost still collapsed (0.53). Supports COVID shift,
  not horizon length, as a primary driver.
- **Rationale:** Distinguishes "models are bad" from "COVID broke the
  feature-outcome linkage." The pre-COVID recovery is consistent with the
  approach being sound, though overfitting in XGBoost (AUROC 0.50 on holdout,
  0.4997 in the 2020-2021 CV fold) remains a rival hypothesis.
- **Phase:** 5

### D-5-06: Honest hold-out failure reported
> **Superseded on 2027-01-01.** The numbers rest on wrong closure matches.

- **Decision:** Report the hold-out failure (0/6 sensitivity for all models)
  prominently in all deliverables rather than suppressing or reframing.
- **Rationale:** The spec demands "honest framing of modest signal." The
  CV-to-holdout degradation is the most important finding of the study.
- **Phase:** 5

## Q-1: CAH quality modeling pipeline (2026-07-14)

Pivoted to predicting `hybrid_hwr` (CAH hospital-wide 30-day
readmission) as a regression target on the cross-sectional panel.
Cross-sectional GroupKFold (5 folds by ccn) + one-time 20% test
carve. Models: xgboost + elasticnet. Metrics: R², RMSE, MAE, Pearson.
Test R²: xgboost=0.031, elasticnet=0.011 (rerun on 2027-01-02, see below).

---

## 2027-01-01: Closure matches must agree on the city

- **Decision:** A closure is matched to a CCN only if the CMS Provider of Services file
  places that CCN in the closure's state and city, and the CCN's last cost report falls
  within 3 years of the closure. Candidates are ranked by name, years apart, and beds. If
  the best two are within 5 points, the closure stays unmatched. Five records are decided by
  hand in `REVIEWED_MATCHES`, each with a reason and under the same city check. The build
  fails if a match is in another city or a CCN is used twice.
- **Rationale:** The old crosswalk compared names and states, then added 103 hand-entered
  numbers. Of its 194 CCNs, 123 are in the closure's city, 61 are in another city, and 10
  are not in the Provider of Services file. Many of those hospitals kept filing cost reports
  for years. The new crosswalk matches 186 of 198 closures, all in the closure's city.
- **Alternative considered:** Correcting only the hand-entered numbers. Rejected because
  the name rule also made wrong matches and nothing would catch the next one.
- **Supersedes:** the three Phase 2a entries.

## 2027-01-01: Closed hospitals stay labelable after their last report

- **Decision:** A hospital-year is labelable if its two-year window ends within the panel
  and the hospital either still reports at the end of the window or is on the closure list.
- **Rationale:** The old rule needed a report after the window. A closed hospital files
  none, so its last years were dropped. With wrong matches this stayed hidden, because the
  "closed" hospitals were often still open.

## 2027-01-01: Training ends two years before an evaluation window

- **Decision:** With K=2, the last training year is the first evaluation year minus 2. For
  the 2019-2021 hold-out that is 2017, and 2018 is left out. CV folds follow the same rule.
- **Rationale:** A closure in 2020 is the outcome of rows in both 2018 and 2019. With
  training through 2018, 13 hospitals' closures were on both sides, and XGBoost's AUROC was
  0.873 instead of 0.793 (one comparison with the earlier hyperparameters).
- **Limit:** This was decided after the hold-out had been scored with the old labels.

## 2027-01-01: State and ownership lookups corrected

- **Decision:** One table maps CCN prefixes to states (40 is Puerto Rico, 41 Rhode Island,
  through 53 Wyoming; 67 and 71 are second prefixes of Texas and Louisiana). Ownership
  follows the HCRIS type-of-control codes: 1-2 nonprofit, 3-6 for-profit, 7 federal, 8-13
  other government.
- **Rationale:** Both agree with the Provider of Services file. The old tables put some
  hospitals in the wrong region and some for-profit hospitals under nonprofit, which
  affected the fairness slices and the ownership-based imputation.

## 2027-01-01: The COVID explanation is withdrawn

- **Decision:** Report the corrected hold-out and make no causal claim about the pandemic.
- **Rationale:** The hold-out failure came from the calibration defect and the wrong
  labels. On corrected data, the best calibrated AUROC is 0.83 for 2019-2021 and 0.81 for
  2017-2018. The windows differ in base rate, closures, and training years.
- **K=1 run:** The hazard model's calibration failed the guard (rank correlation 0.77,
  minimum 0.95). The guard is unchanged, and that model is left out of that run's results.
- **Supersedes:** D-5-06 and D-5-07.

## 2027-01-02: CAH quality study rerun on the current Medicare release

- **Decision:** Look up each file's download link by its dataset ID, rerun the study on the
  November 2026 release, and use the shared state and region tables in peer matching.
- **Rationale:** Medicare replaces the links every quarter, so the saved ones answered 404.
  Peer matching had its own region table, which put for example Alabama in the Northeast.
- **Result:** Test R² is 0.030 (XGBoost) and 0.002 (elastic net). The conclusion stands:
  cost-report data does not predict readmission rates here.
- **Limit:** The new release covers July 2024 to June 2025, the old one July 2023 to June
  2024. Differences from the old results mix new data with the corrected tables. Features
  still come from 2022 or earlier.
