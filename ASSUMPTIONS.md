# ASSUMPTIONS.md

This file documents every modeling and data assumption. Each assumption
should state what is assumed, why, and the risk if it is violated.

Format:

## A#: Assumption Title
- **Assumption:**
- **Basis:**
- **Risk if violated:**
- **How to test:**

---



## A1: Fuzzy Matching Threshold Assumption

- **Assumption:**
  A rapidfuzz token_sort_ratio score of 85+ between normalized hospital names (lowercase, suffixes stripped, punctuation removed) within the same state constitutes a valid candidate match. Scores below 85 require bed-count corroboration (fuzzy_name_beds) or are rejected.

- **Basis:**
  The 85 threshold is a widely-used industry standard for fuzzy string matching that balances false positives and false negatives. Manual spot-checks of matches at scores 85-90 confirmed they were genuine matches (e.g., "STEWART WEBSTER" vs "STEWART-WEBSTER HOSPITAL"). Token_sort_ratio was chosen over simple ratio to handle word-order differences.

- **Risk if violated:**
  If the threshold is too low, false CCN assignments could introduce label noise (wrong hospital's financials paired with a closure event). If too high, genuine matches are missed, reducing the positive-class coverage. The 12 low-confidence matches (fuzzy_name_state_low) are most at risk and should be manually re-verified before final model deployment.

- **How to test:**
  For low-confidence matches, manually verify the CCN against the CMS Provider of Services file. Cross-reference closure city/county against the CCN's registered address. Re-run the matching with a lower threshold and compare the delta.

---

## A2: Manual Lookup Provenance Assumption

- **Assumption:**
  CCN assignments made via manual_lookup (103 records, 52.3% of the crosswalk) are correct based on cross-referencing with CMS Provider of Services records, published closure reports, and historical HCRIS name records.

- **Basis:**
  Each manual lookup was corroborated by at least one independent source. For example, "Claremore Indian Hospital OK = CCN 370173" was confirmed via the IHS (Indian Health Service) provider listing. "Jellico Regional Hospital TN = CCN 440180" was confirmed because the HCRIS historical record shows this CCN was previously named "Jellico Community Hospital."

- **Risk if violated:**
  Manual lookups are inherently subject to human error. If a manual CCN assignment is wrong, the closure label would be paired with incorrect financial features, degrading model quality. This risk is highest for medium-confidence manual lookups.

- **How to test:**
  Independent re-verification of all medium-confidence manual lookups by a second reviewer. For each, confirm that the HCRIS provider's geographic location (city/county/state) matches the Sheps closure record.

---

## A3: Unmatched Positive Record (Southwest Georgia Regional Medical Center)

- **Assumption:**
  Southwest Georgia Regional Medical Center (Cuthbert, GA, closure year 2020, complete closure) has no corresponding CCN in the HCRIS provider table. This hospital will be excluded from the modeling panel unless a CCN can be resolved through additional sources (e.g., CMS closure records, state licensing databases).

- **Basis:**
  A full DuckDB search of the full HCRIS hospital-year panel (9,970 unique CCNs) returned no match for "Southwest Georgia Regional" under any name variant, city (Cuthbert), county (Randolph), or reasonable fuzzy match. The hospital was previously mis-assigned CCN 110062 (Calhoun Memorial Hospital, Arlington, GA) which is a different facility.

- **Risk if violated:**
  If a CCN exists but was not found, this closure record would be missing from the training data, reducing positive-class representation by 1 out of 197 (0.5%). Given the low base rate of closures, every positive matters, but the impact of missing one is small relative to the 196 correctly resolved records.

- **How to test:**
  Query the CMS Provider of Services file directly (not just HCRIS) for hospital name + Cuthbert, GA. Search Georgia Department of Community Health licensing records. Contact the Sheps Center for the CCN if available.

---

## A4: Low-Confidence Matches Require Re-Verification

- **Assumption:**
  The 12 low-confidence matches (fuzzy_name_state_low, where name fuzzy score = 100 but neither city nor bed-count corroborated the match) are acceptable for the current phase but flagged for mandatory manual re-verification before model deployment.

- **Basis:**
  These matches were retained because the name similarity was perfect (score=100 after normalization), suggesting the same hospital under a different location name or a data-entry discrepancy. However, without city or bed-count corroboration, the CCN could be a different hospital with a similar name.

  Ambiguous examples include:
  - Community Memorial Hospital (OH, Hicksville) → CCN 360041 (PARMA COMMUNITY GENERAL HOSPITAL): different city
  - Southern Maine Health Care - Sanford (ME) → CCN 200009 (MAINE MEDICAL CENTER): generic match
  - Indian Valley Hospital (CA, Greenville) → CCN 050283 (VALLEY MEMORIAL HOSPITAL): different name component

- **Risk if violated:**
  If any of these 12 matches is a false positive, the corresponding closure record would be paired with the wrong hospital's financial data. This could introduce systematic bias if the pattern of mismatches is non-random.

- **How to test:**
  Manually verify each of the 12 records against CMS POS address data, closure news reports, and state hospital association directories. Prioritize those in states with multiple similarly-named hospitals.

---

## A5: CCN Prefix Reliably Maps to State

- **Assumption:** The first 2 digits of the CMS Certification Number (CCN)
  reliably encode the state where the hospital is located, per the CMS state
  code assignment (codes 01-55).

- **Basis:** CMS assigns CCN state codes administratively; they are stable
  and well-documented. Used in the fairness analysis to derive Census region
  from CCN prefix.

- **Risk if violated:** If a hospital's CCN was issued in a different state
  from its actual location (rare but possible for system-owned hospitals),
  the Census region assignment would be wrong, misclassifying the fairness
  slice.

- **How to test:** Cross-reference CCN-derived state against the HCRIS
  provider address state for all hospitals; flag mismatches.

---

## A6: L2 Penalty Is Sufficient (No Elastic Net Needed)

- **Assumption:** L2-penalized logistic regression (lbfgs solver) performs
  comparably to elastic-net (saga solver) for this prediction task.

- **Basis:** The original saga/elastic-net design was computationally
  intractable (~100x slower). L2 is the standard default for logistic
  regression. With only 11-16 features, L1 sparsity is unlikely to matter.

- **Risk if violated:** If L1 regularization would have selected a sparse
  subset of features that generalizes better, our L2 models may be
  slightly worse. Given the hold-out failure affects all models equally,
  this is a minor concern.

- **How to test:** Re-run with saga/elastic-net on a subsampled dataset
  and compare CV PR-AUC.

---

## A7: COVID-19 Explains Hold-out Failure (well-supported, not proven)

- **Assumption (well-supported by sensitivity experiments):** The primary
  reason for the CV-to-holdout degradation is the COVID-19 pandemic's
  disruption of hospital financial dynamics (CARES Act funding, telehealth
  waivers, census declines).

- **Evidence:** Pre-COVID holdout (2017-2018) experiment shows models
  recover to AUROC 0.73, XGBoost PR-AUC 0.07 (vs 0.0005), and 20x lift
  over base rate. K=1 experiment on COVID-era data (2019-2022) still shows
  collapse, supporting the temporal period, not the horizon, as the
  issue.

- **Confound:** The pre-COVID holdout (2017-2018) is also a strictly
  easier task: base rate 0.37% versus 0.05%, and 29 positives versus 6.
  Part of the apparent recovery reflects higher prevalence and more
  positives, not regime difference alone.

- **Rival hypothesis:** An alternative we cannot exclude is that the
  non-linear model overfit temporal structure rather than being broken
  by COVID specifically: XGBoost sits at exactly AUROC 0.50 on the holdout
  and near chance (0.4997) in the 2020-2021 CV fold.

- **Original basis:** The hold-out period (2019-2021) directly overlaps
  the pandemic. XGBoost collapsed to AUROC=0.50 (random), while linear
  models retained modest ranking ability, consistent with non-linear
  patterns being more disrupted by distribution shift.

- **Risk if violated:** If the degradation is due to a fundamental weakness
  in the feature set (not COVID), then adding more data years won't help.
  The models may simply lack the features needed to predict closure.

- **How to test:** Re-evaluate when 2022-2023 outcome data becomes available.
  If performance recovers, COVID was the cause. If not, the feature set is
  the binding constraint.

---

## A8: Bed-Size Tier Is a Valid Rurality Proxy

- **Assumption:** Bed-size tier (small <25, medium 25-49, large 50+) is a
  reasonable proxy for rurality in the fairness analysis.

- **Basis:** Rural hospitals tend to be smaller (Sheps closers have a
  median of 25 beds). RUCA codes are only available for closers, creating
  survivorship bias if used as a feature.

- **Risk if violated:** Urban hospitals can also be small, and some rural
  hospitals are large. The bed-size proxy may conflate rurality with size.

- **How to test:** Join to Area Health Resource File for actual RUCA codes
  when available for all hospitals.
