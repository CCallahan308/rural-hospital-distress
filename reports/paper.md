# Predicting Rural Hospital Closure Risk: A Temporal-Validation Study Using Public CMS Cost-Report Data

**Master's ML Capstone: June 2026. Revised January 2027.**

*Revision note: earlier versions attached many closures to the wrong hospital and used a
defective calibrator. All results below are recomputed. The earlier conclusion, a hold-out
failure caused by COVID-19, is withdrawn.*

---

## Abstract

Rural hospital closures disrupt healthcare access for vulnerable
populations. We develop and evaluate machine-learning models that predict
1-to-2-year-ahead closure/conversion risk using only publicly available CMS
Healthcare Cost Report Information System (HCRIS) financial data. Three model
architectures, discrete-time hazard (survival), XGBoost (non-linear), and
L2-penalized logistic (linear benchmark), are trained under a strict
forward-chaining temporal cross-validation protocol with leakage-safe
preprocessing and evaluated on a temporal hold-out (2019-2021).
In cross-validation, XGBoost achieves PR-AUC 0.043 (13x the 0.34% training base
rate). On the hold-out (11,838 hospital-years, 33 positives, 0.28% base rate) the
three models reach raw AUROC 0.82 to 0.83 and PR-AUC 0.012 to 0.016, and place 10
to 13 of the 33 positives in the riskiest 10%. Occupancy rate and operating margin
are the top SHAP drivers. Calibrated probabilities are 1.8 to 3.3 times too high on
average. The models rank closures better than chance but are not precise enough to
identify individual hospitals. A pre-pandemic hold-out gives similar AUROC, so the
data does not support a COVID-specific failure.

---

## 1. Introduction

Since 2010, over 150 rural U.S. hospitals have closed or converted,
threatening healthcare access for over 60 million rural residents
[UNC Sheps Center, 2024]. Predicting which hospitals are at risk, early
enough for intervention, is a problem of significant policy importance.

Prior work by Holmes, Kaufman & Pink (2017) and Malone, Pink & Holmes
(2024) developed probit-based Financial Distress Index (FDI) models
achieving AUROC up to 0.87. However, these models (a) used random
train/test splits rather than temporal validation, (b) relied on
proprietary CMS VRDC claims data for market features, and (c) reported
AUROC but not PR-AUC or Brier scores at the very low closure base rate.

This capstone asks: **Can publicly available cost-report financials, under
strict temporal validation, predict rural hospital closure risk?** We
contribute:

1. A **leakage-safe temporal-validation pipeline** with t-1 feature lagging,
   forward-chaining CV, and train-only preprocessing.
2. A **three-model comparison** (survival, tree-based, linear) with isotonic
   calibration and PR-AUC as the primary metric.
3. A **held-out evaluation** with its precision, its limits, and the two defects
   that invalidated earlier versions.
4. **Fairness/equity slicing** and **decision-curve analysis** framing the
   operational implications.

---

## 2. Related Work

### 2.1 Holmes, Kaufman & Pink (2017)

The original FDI model used a latent-index probit predicting a four-level
cascade (unprofitability → equity decline → insolvency → closure) across
2,466 rural hospitals (2000-2013). The C-statistic was 0.74 in the validation
sample. Key features: total margin, CAH status, net patient revenue, market
poverty, and distance to nearest 100-bed hospital. Validation used a
development + validation split (method not fully specified).

### 2.2 Malone, Pink & Holmes (2024)

The updated FDI model used probit regression with hospital-clustered standard
errors across 14,116 observations of 2,311 rural hospitals (2013-2019).
Predicted distress in year t+2 from year-t features. Achieved AUROC 0.87 on
a random test split. Closure base rate: 0.7%. Key predictors: total margin
(AME = −2.01pp, p<0.001), net patient revenue (AME = −3.50pp, p<0.001),
CAH status (protective), and market poverty (AME = +1.09pp, p<0.01).
Market features required CMS VRDC claims data (not publicly available).

### 2.3 Positioning

Our work differs in three critical ways: (1) **temporal-only validation**
(forward-chaining, no random splits), (2) **public data only** (HCRIS cost
reports + Sheps closure list), and (3) **PR-AUC as primary metric** (not
AUROC, which inflates at very low base rates).

---

## 3. Data

### 3.1 Sources

- **HCRIS**: CMS Healthcare Cost Report Information System, synthetic
  calendar-year hospital-level panel (1996-2023), sourced from
  sacarny.com [HCRIS processed files].
- **UNC Sheps Center**: Rural Hospital Closures database (~200
  closures/conversions since 2005), providing closure year and type.
- **CMS Provider of Services file**: name, city, and state of each CCN, including
  closed hospitals.

### 3.2 Entity Resolution

The Sheps list has names, cities, and states but no CCN. A candidate CCN must be in
the closure's state and city according to the Provider of Services file, and its last
cost report must fall near the closure year. Candidates are ranked by name similarity
(rapidfuzz), by years between closure and last report, and by beds. Of 198 closures,
181 are matched by this rule, 5 by documented review, and 12 are left unmatched with a
reason. The build fails if a match is in another city or a CCN is used twice.

Earlier versions matched on name and state plus a hand-entered list. Of the 194 CCNs
assigned that way, 123 belong to a hospital in the closure's city. See `DECISIONS.md`.

### 3.3 Panel Construction

- **Prediction points**: Hospital-year rows where the hospital is open and
  has at least 2 prior years of settled cost-report data.
- **Target**: Binary: hospital closes or converts within t+1..t+2 (K=2). A closed
  hospital's rows are labelled even though it files no later reports.
- **Feature lag**: t-1: features for year t use only financial data settled
  through t-1, preventing settlement-lag leakage. Unsettled reports
  (flag_short/flag_long) are blanked before shifting.
- **Post-closure exclusion**: Rows at or after a hospital's closure year are
  dropped.

### 3.4 Final Panel

| Split | Years | Rows | Positives | Base rate |
|-------|-------|------|-----------|-----------|
| CV (train+val) | 1998-2017 | 74,172 | 249 | 0.3357% |
| Left out | 2018 | 3,979 | 27 | 0.6786% |
| Hold-out | 2019-2021 | 11,838 | 33 | 0.2788% |
| **Total modelable** | 1998-2021 | **89,989** | **309** | **0.3434%** |

2018 is left out because its two-year outcome includes closures in 2019 and 2020,
which are also outcomes of hold-out rows.

The original plan reserved 2022+ as a hold-out, but under K=2 the window
requires outcomes through 2024; data ends at 2023, yielding zero labelable
rows. We therefore carve 2019-2021 and re-select all hyperparameters on
≤2017 folds (see `DECISIONS.md`).

---

## 4. Methods

### 4.1 Features

Eleven core financial features derived from HCRIS: operating margin, total
margin, net patient revenue, expense ratio, cost-to-charge ratio, liquidity
ratio (proxy), Medicare/Medicaid charge share, beds, occupancy rate,
discharges per bed, and ownership type. Five additional scale features
(total revenue, total expenses, total discharges, total charges,
pass-through charge share) are included for tree-based models only.

### 4.2 Preprocessing (Leakage-Safe)

All transformations are fit on the training fold only:

1. **Imputation**: Ownership-stratified median (NP/FP/FED/PUB categories);
   global median fallback. Missingness indicators for features with >5% NaN.
2. **Winsorization**: 1st/99th percentile clip (bounds from training fold).
3. **Scaling**: StandardScaler (mean/std from training fold).

### 4.3 Temporal Cross-Validation

Forward-chaining expanding window with a 6-year warm-up and 2-year validation
windows. Each fold's training ends two years before its first validation year, so no
closure is an outcome on both sides. No fold's training data overlaps the hold-out
(asserted programmatically).

### 4.4 Models

| Model | Algorithm | Hyperparameter search |
|-------|-----------|----------------------|
| Discrete-time hazard | Logistic regression (L2, lbfgs) with year-specific intercepts | C ∈ [0.001, 100] (log-uniform) |
| XGBoost | Gradient-boosted trees (hist) | 9 parameters (depth, lr, subsample, etc.) |
| L2-penalized logistic | Logistic regression (L2, lbfgs) | C ∈ [0.001, 100] (log-uniform) |

XGBoost uses `scale_pos_weight` to address imbalance. All models are
calibrated with isotonic regression on out-of-fold predictions. A LightGBM
variant was tuned during development, on the old labels, and was not carried forward to hold-out evaluation; its
CV artifacts remain in `reports/modeling/` for completeness (see DECISIONS.md
on deferring secondary tree models).

**Note on solver choice**: The original design used `saga` (elastic net) for
both logistic models, but it was prohibitively slow (~100x slower than
`lbfgs`) under 105-fold temporal CV. We switched to `lbfgs` (L2-only) for
tractability. See `DECISIONS.md`.

**Note on estimator identity**: The discrete-time hazard and the L2-penalized
logistic share the same estimator family (both are L2 logistic regression);
the hazard model adds year-specific intercepts. The "survival" framing is therefore a
presentation of the linear model, not a distinct architecture.

### 4.5 Metrics

**Primary**: PR-AUC (precision-recall area under curve), appropriate for
severe class imbalance. **Secondary**: AUROC, Brier score, lift at top 5%.
Base rate is stated alongside every metric.

### 4.6 Hyperparameter Search

Optuna TPE sampler, 15 trials per model, optimizing mean PR-AUC across the
temporal folds. The hold-out never influenced hyperparameter selection.

---

## 5. Results

### 5.1 Temporal Cross-Validation (≤2017)

| Model | CV PR-AUC | Training base rate | Lift |
|-------|-----------|-----------|------|
| **XGBoost** | **0.0432** | 0.003357 | **12.9x** |
| Discrete-time hazard | 0.0266 | 0.003357 | 7.9x |
| L2-penalized logistic | 0.0263 | 0.003357 | 7.8x |

These are means over folds for the best of 15 trials, on raw scores. Best XGBoost
hyperparameters: 259 trees, depth 8, learning rate 0.0072, with regularization
(alpha=1.9, lambda=2.7, gamma=4.1).

### 5.2 Held-Out Evaluation (2019-2021)

| Model | Scores | PR-AUC | Lift | AUROC | Positives in top 10% |
|-------|--------|--------|------|-------|----------------------|
| XGBoost | raw | 0.0160 | 5.7x | 0.8216 | 10/33 |
| | calibrated | 0.0091 | 3.3x | 0.8037 | - |
| L2-penalized logistic | raw | 0.0119 | 4.3x | 0.8281 | 12/33 |
| | calibrated | 0.0090 | 3.2x | 0.8272 | - |
| Discrete-time hazard | raw | 0.0122 | 4.4x | 0.8223 | 13/33 |
| | calibrated | 0.0064 | 2.3x | 0.7728 | - |

Resampling hospitals gives 95% ranges for raw AUROC of 0.77 to 0.88 (XGBoost), 0.77
to 0.88 (logistic), and 0.75 to 0.88 (hazard). The models cannot be told apart.
Calibration ties scores into 12 to 23 values, which costs ranking precision, and the
average calibrated probability is 1.8 to 3.3 times the observed rate.

The hold-out was first scored with the old labels. The corrected labels were scored
after that, and the decision to leave 2018 out of training was made in between. It is
therefore not a strictly one-time evaluation.

### 5.3 From Cross-Validation to Hold-out

Lift is lower on the hold-out than in cross-validation for every model. Selecting the
best of 15 trials on the same folds, drift over time, and chance can each contribute.
This study does not separate them.

### 5.4 Literature Benchmark

| Study | Model | Validation | Base rate | Metric | Result | Comparable? |
|-------|-------|-----------|-----------|--------|--------|-------------|
| This study | XGBoost, raw | **Temporal** holdout | 0.28% | PR-AUC | 0.016 | - |
| This study | All models, raw | **Temporal** holdout | 0.28% | AUROC | 0.82-0.83 | - |
| This study | XGBoost | Temporal CV (≤2017) | 0.34% | PR-AUC | 0.043 | - |
| Malone 2024 | Probit | **Random** split | 0.7% | AUROC | 0.87 | No |
| Holmes 2017 | Probit (FDI) | Dev + val split | - | C-stat | 0.74 | Partially |

Key differences: temporal vs random validation, PR-AUC vs AUROC, closure-only
vs composite distress, and public-only vs VRDC-enriched features.

---

## 6. Fairness Analysis

Fairness slices were computed by Census region (derived from CCN prefix),
ownership category, bed-size tier, and payer-mix quartile. Full results:
`reports/modeling/fairness_slices.csv`.

**Limitation**: With only 33 positives in the hold-out, per-slice metrics
are uninterpretable. The slicing framework is presented for methodology
demonstration; no disparate-impact conclusions are drawn.

---

## 7. Interpretability

### 7.1 SHAP (XGBoost)

Top 5 features by mean |SHAP|:

1. **Occupancy rate**: utilisation signal (Holmes 2017)
2. **Operating margin**: core distress driver (Malone 2024: AME = −2.01pp)
3. **Net patient revenue**: size effect (Malone 2024: AME = −3.50pp)
4. **Total expenses**: scale proxy
5. **Total margin**: overall profitability

These drivers appear in the published rural-hospital distress literature. See
`reports/modeling/interpretability_report.md` for the full ranking.

### 7.2 Coefficient Importance (Linear Models)

Both the discrete-hazard and L2-penalized logistic models give the largest
coefficients to occupancy rate and net patient revenue, followed by expense ratio and
operating margin.

---

## 8. Limitations

1. **Data ceiling**: Financial cost-report features alone capture only part
   of the closure-risk signal. Market poverty, distance to referral centres,
   and system affiliation (used by Malone 2024) are absent.
2. **Few positives**: 309 positive hospital-years in total and 33 in the hold-out.
   The 12 unmatched closures may sit in the data as survivors.
3. **Pandemic window**: The hold-out (2019-2021) overlaps the pandemic. Section 8.1
   shows similar AUROC on a pre-pandemic window, but does not isolate its effect.
4. **Proxy features**: Liquidity, rurality, and payer-mix are proxied from
   HCRIS fields, not measured directly.
5. **Geographic proxy**: Census region is derived from CCN prefix, not from
   actual addresses. RUCA codes are only available for closers (survivorship
   bias).
6. **Solver change**: L2-only logistic (lbfgs) instead of elastic net (saga)
   for tractability. L1 sparsity might have improved interpretability.

---

### 8.1 Sensitivity Experiments

| Experiment | Holdout | Positives | Base rate | Best AUROC | Best PR-AUC | Lift |
|------------|---------|-----------|-----------|------------|-------------|------|
| Baseline (K=2) | 2019-2021 | 33 | 0.002788 | 0.8272 | 0.0091 | 3.3x |
| Pre-COVID (K=2) | 2017-2018 | 53 | 0.006649 | 0.8084 | 0.0339 | 5.1x |
| K=1 horizon | 2019-2022 | 27 | 0.001681 | 0.8487 | 0.0067 | 4.0x |

Values are the best of three models per column, on calibrated scores. In the K=1 run
the hazard model's calibration flattened its ranking, so that model is left out.

AUROC is similar in all three windows. Lift is higher before the pandemic, but the
windows also differ in base rate, number of closures, and training years. These
experiments do not show that the pandemic broke the models, and they do not rule out
a smaller effect.

---

## 9. Ethics

- **No automated decisions**: The score is a screening signal, not a basis
  for intervention, licensure, or reimbursement decisions.
- **Transparency**: Two defects that invalidated earlier versions are described
  where they affected the results.
- **Equity**: Fairness slicing is included even though the positive count is
  too small for conclusions. The framework is in place for future
  deployments with more data.
- **Reproducibility**: Model scores come from committed scripts. Seed = 42
  throughout. The hospital-resampling ranges are a one-off check.

---

## 10. Conclusion

Public CMS cost reports carry real information about which rural hospitals close
within two years. Under temporal validation the models rank closures well above chance
(raw AUROC about 0.82) and place about a third of them in the riskiest tenth. The
absolute precision is low (PR-AUC 0.016 at best), and the calibrated probabilities are
too high, so the scores can at most order a review list.

The study also shows how a plausible story can hide a defect. A collapsed calibrator
and wrong closure matches produced a hold-out "failure" that fitted a pandemic
explanation. Corrected data does not support that explanation. Future work should add
public market data and a real rural flag, and validate on outcomes from 2022 onward.

---

## Appendix A: Reproducibility

```bash
# From the repository root:
python run.py data         # Download the sources
python run.py crosswalk    # Match each closure to its CCN
python run.py features     # Build the hospital-year panel
python run.py train        # Phase 4: model development under temporal CV
python run.py evaluate     # Phase 5: hold-out evaluation + fairness + decision
python run.py explain      # Phase 6: SHAP + interpretability
python run.py sensitivity  # Pre-COVID + K=1 sensitivity experiments
python run.py findings dashboard  # Published numbers and static report
python run.py test         # Run all tests
```

**Software**: Python 3.11, scikit-learn, XGBoost 3.2.0, Optuna 4.8.0,
SHAP 0.51.0. See `requirements.txt`.

**Data provenance**: HCRIS via sacarny.com; Sheps Center via unc.edu.
CMS Provider of Services
file via data.cms.gov. Entity resolution: `src/data/entity_resolution.py`.

---

## References

1. Holmes GM, Kaufman BG, Pink GH. Predicting financial distress and closure
   in rural hospitals. *J Rural Health*. 2017;33(3):239-249.
   doi:10.1111/jrh.12187

2. Malone TL, Pink GH, Holmes GM. An updated model of rural hospital
   financial distress. *J Rural Health*. 2024;41(2):e12882.
   doi:10.1111/jrh.12882

3. Karim S, Thompson T, Holmes GM. Fixed-to-total cost ratio and rural
   hospital financial distress. [Forthcoming/Preprint, 2026.]

4. UNC Sheps Center for Health Services Research. Rural Hospital Closures.
   https://www.shepscenter.unc.edu/programs-projects/rural-health/rural-hospital-closures/

5. CMS. Healthcare Cost Report Information System (HCRIS).
   https://www.cms.gov/data-research/statistics-trends-reports/cost-reports
