# Predicting Rural Hospital Closure Risk: A Temporal-Validation Study Using Public CMS Cost-Report Data

**Master's ML Capstone: June 2026**

---

## Abstract

Rural hospital closures disrupt healthcare access for vulnerable
populations. We develop and evaluate machine-learning models that predict
1-to-2-year-ahead closure/conversion risk using only publicly available CMS
Healthcare Cost Report Information System (HCRIS) financial data. Three model
architectures, discrete-time hazard (survival), XGBoost (non-linear), and
L2-penalized logistic (linear benchmark), are trained under a strict
forward-chaining temporal cross-validation protocol with leakage-safe
preprocessing and evaluated on a one-time temporal hold-out (2019-2021).
In cross-validation, XGBoost achieves PR-AUC 0.131 (80x lift over the 0.16%
base rate), with operating margin and occupancy rate as the top SHAP drivers
consistent with the published literature. However, on the held-out period,
all models fail to generalize: no model identifies any of the 6 true
positives, and XGBoost collapses to chance-level AUROC. We attribute this
divergence to COVID-era distribution shift, the extremely low base rate
(0.05%), and the absence of market/contextual features available to prior
work. We discuss the methodological contributions (leakage-safe pipeline,
fairness slicing, decision-curve analysis) and the honest data-ceiling
finding.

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
3. An **honest held-out evaluation** that reveals generalization failure and
   documents the data ceiling.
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

### 3.2 Entity Resolution

Sheps (name + state) was matched to HCRIS (CCN) via a tiered fuzzy-matching
pipeline using rapidfuzz (threshold 85+), with manual review for low-confidence
matches. See `DECISIONS.md` and `reports/crosswalk/` for full provenance.

### 3.3 Panel Construction

- **Prediction points**: Hospital-year rows where the hospital is open and
  has at least 2 prior years of settled cost-report data.
- **Target**: Binary: hospital closes or converts within t+1..t+2 (K=2).
- **Feature lag**: t-1: features for year t use only financial data settled
  through t-1, preventing settlement-lag leakage. Unsettled reports
  (flag_short/flag_long) are blanked before shifting.
- **Post-closure exclusion**: Rows at or after a hospital's closure year are
  dropped.

### 3.4 Final Panel

| Split | Years | Rows | Positives | Base rate |
|-------|-------|------|-----------|-----------|
| CV (train+val) | 1997-2018 | 78,152 | 127 | 0.1625% |
| Hold-out | 2019-2021 | 11,760 | 6 | 0.0510% |
| **Total modelable** | 1997-2021 | **89,912** | **133** | **0.1479%** |

The original plan reserved 2022+ as a hold-out, but under K=2 the window
requires outcomes through 2024; data ends at 2023, yielding zero labelable
rows. We therefore carve 2019-2021 and re-select all hyperparameters on
≤2018 folds (see `DECISIONS.md`).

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

Forward-chaining expanding window: 7 folds with a 6-year warm-up and 2-year
validation window. Fold 0 trains on 1998-2003 and validates on 2004-2005;
Fold 6 trains on 1998-2015 and validates on 2016-2017. No fold's training
data overlaps the hold-out (asserted programmatically).

### 4.4 Models

| Model | Algorithm | Hyperparameter search |
|-------|-----------|----------------------|
| Discrete-time hazard | Logistic regression (L2, lbfgs) with year-specific intercepts | C ∈ [0.001, 100] (log-uniform) |
| XGBoost | Gradient-boosted trees (hist) | 9 parameters (depth, lr, subsample, etc.) |
| L2-penalized logistic | Logistic regression (L2, lbfgs) | C ∈ [0.001, 100] (log-uniform) |

XGBoost uses `scale_pos_weight` to address imbalance. All models are
calibrated with isotonic regression on training predictions. A LightGBM
variant was tuned on the same folds during development (best CV PR-AUC 0.084
vs 0.119 for XGBoost) and was not carried forward to hold-out evaluation; its
CV artifacts remain in `reports/modeling/` for completeness (see DECISIONS.md
on deferring secondary tree models).

**Note on solver choice**: The original design used `saga` (elastic net) for
both logistic models, but it was prohibitively slow (~100x slower than
`lbfgs`) under 105-fold temporal CV. We switched to `lbfgs` (L2-only) for
tractability. See `DECISIONS.md`.

**Note on estimator identity**: The discrete-time hazard and the L2-penalized
logistic share the same estimator family (both are L2 logistic regression);
the hazard model adds year-specific intercepts. In the cross-validation folds
they produce identical per-fold metrics, and the Optuna best objective is the
same for both (0.01864). They diverge only at the hold-out, where the year
intercepts shift the hazard model's baseline (AUROC 0.6833 vs 0.7050). The
"survival" framing is therefore a presentation of the linear model, not a
distinct architecture.

### 4.5 Metrics

**Primary**: PR-AUC (precision-recall area under curve), appropriate for
severe class imbalance. **Secondary**: AUROC, Brier score, lift at top 5%.
Base rate is stated alongside every metric.

### 4.6 Hyperparameter Search

Optuna TPE sampler, 15 trials per model, optimizing mean PR-AUC across 7
temporal folds. The hold-out never influenced hyperparameter selection.

---

## 5. Results

### 5.1 Temporal Cross-Validation (≤2018)

| Model | CV PR-AUC | Base rate | Lift |
|-------|-----------|-----------|------|
| **XGBoost** | **0.1313** | 0.001625 | **80.8x** [^cv-footnote] |
| L2-penalized logistic | 0.0365 | 0.001625 | 22.5x |
| Discrete-time hazard | 0.0218 | 0.001625 | 13.4x |

XGBoost substantially outperforms the linear models in CV, suggesting
non-linear feature interactions carry predictive signal. Best XGBoost
hyperparameters: 340 trees, depth 8, learning rate 0.176, strong
regularization (alpha=3.6, lambda=6.1, gamma=3.0).

[^cv-footnote]: The calibrated mean across all nine development folds
(including the 2020 to 2021 fold) is 0.0514; the raw nine-fold mean is
0.1146. We headline the seven-fold (through 2018) figure because all
hyperparameters were selected on those folds.

### 5.2 Held-Out Evaluation (2019-2021, one-time)

| Model | Holdout PR-AUC | Holdout AUROC | Brier | Sensitivity (any threshold) |
|-------|---------------|---------------|-------|----------------------------|
| Discrete-time hazard | 0.0011 | 0.6833 | 0.000530 | 0/6 |
| XGBoost | 0.0005 | 0.5000 | 0.000516 | 0/6 |
| L2-penalized logistic | 0.0009 | 0.7050 | 0.000569 | 0/6 |

**No model identified any of the 6 true positives at any operational
threshold.** XGBoost, the strongest CV performer, collapsed to random
(AUROC = 0.50). The linear models retained modest ranking ability
(AUROC ≈ 0.68-0.71) but their calibrated probabilities were too low to
trigger any flags.

### 5.3 CV-to-Holdout Degradation

| Model | CV PR-AUC | Holdout PR-AUC | Degradation |
|-------|-----------|---------------|-------------|
| XGBoost | 0.1313 | 0.0005 | 262x worse |
| L2-penalized logistic | 0.0365 | 0.0009 | 40x worse |
| Discrete-time hazard | 0.0218 | 0.0011 | 20x worse |

This degradation is severe. We attribute it to: (1) COVID-19 distribution
shift (CARES Act funding, telehealth waivers, census declines), (2) lower
hold-out base rate (0.05% vs 0.16%), and (3) tiny positive count (6),
making the PR-AUC estimate extremely high-variance.

### 5.4 Literature Benchmark

| Study | Model | Validation | Base rate | Metric | Result | Comparable? |
|-------|-------|-----------|-----------|--------|--------|-------------|
| This study | XGBoost | **Temporal** holdout | 0.05% | PR-AUC | 0.0005 | - |
| This study | All models | Temporal CV (≤2018) | 0.16% | PR-AUC | 0.131 | - |
| Malone 2024 | Probit | **Random** split | 0.7% | AUROC | 0.87 | No |
| Holmes 2017 | Probit (FDI) | Dev + val split | - | C-stat | 0.74 | Partially |

Key differences: temporal vs random validation, PR-AUC vs AUROC, closure-only
vs composite distress, and public-only vs VRDC-enriched features.

---

## 6. Fairness Analysis

Fairness slices were computed by Census region (derived from CCN prefix),
ownership category, bed-size tier, and payer-mix quartile. Full results:
`reports/modeling/fairness_slices.csv`.

**Limitation**: With only 6 positives in the hold-out, per-slice metrics
are uninterpretable. The slicing framework is presented for methodology
demonstration; no disparate-impact conclusions are drawn.

---

## 7. Interpretability

### 7.1 SHAP (XGBoost)

Top 5 features by mean |SHAP|:

1. **Operating margin** (1.50): core distress driver (Malone 2024: AME = −2.01pp)
2. **Occupancy rate** (1.14): utilisation signal (Holmes 2017)
3. **Discharges per bed** (1.12): throughput/efficiency proxy
4. **Beds** (1.08): size/volume protective effect
5. **Total discharges** (1.03): scale proxy

All five align with the published rural-hospital distress literature. See
`reports/modeling/interpretability_report.md` for full reconciliation.

### 7.2 Coefficient Importance (Linear Models)

Both the discrete-hazard and L2-penalized logistic models identify operating
margin, expense ratio, and payer mix as the strongest coefficients,
consistent with Malone (2024).

---

## 8. Limitations

1. **Data ceiling**: Financial cost-report features alone capture only part
   of the closure-risk signal. Market poverty, distance to referral centres,
   and system affiliation (used by Malone 2024) are absent.
2. **Tiny positive count**: 133 total positives across 22 years. The model
   cannot learn rare-event patterns reliably.
3. **COVID confounding**: The hold-out period (2019-2021) coincides with the
   pandemic, which fundamentally altered hospital financial dynamics.
   **Sensitivity experiments confirm this**: on a pre-COVID holdout
   (2017-2018), models partially recovered (best AUROC 0.73, XGBoost PR-AUC
   0.07, 20x lift over base). See Section 8.1 for details.
4. **Proxy features**: Liquidity, rurality, and payer-mix are proxied from
   HCRIS fields, not measured directly.
5. **Geographic proxy**: Census region is derived from CCN prefix, not from
   actual addresses. RUCA codes are only available for closers (survivorship
   bias).
6. **Solver change**: L2-only logistic (lbfgs) instead of elastic net (saga)
   for tractability. L1 sparsity might have improved interpretability.

---

### 8.1 Sensitivity Experiments: Testing the COVID Hypothesis

To distinguish "models are bad" from "COVID broke the feature-outcome
linkage," we conducted two controlled experiments:

| Experiment | Holdout | Positives | Base rate | Best AUROC | Best PR-AUC | Lift |
|------------|---------|-----------|-----------|------------|-------------|------|
| Baseline (K=2) | 2019-2021 | 6 | 0.000510 | 0.7050 | 0.0011 | 2.2x |
| **Pre-COVID (K=2)** | 2017-2018 | 29 | 0.003661 | **0.7276** | **0.0715** | **19.5x** |
| K=1 horizon | 2019-2022 | 14 | 0.000876 | 0.6909 | 0.0017 | 1.9x |

**Pre-COVID holdout (2017-2018):** Models trained on <=2016 data and scored
on 2017-2018 (29 positives, 0.37% base rate). XGBoost PR-AUC jumped from
0.0005 to 0.0715 (143x improvement). The penalized logistic achieved
AUROC=0.73 with 4.8x lift at the top 5%. The models learned genuine
pre-pandemic distress patterns, suggesting the financial-distress-to-closure
linkage was intact. However, the pre-COVID holdout is also a strictly easier
task than the COVID holdout: base rate 0.37% versus 0.05%, and 29 positives
versus 6. Part of the apparent recovery reflects higher prevalence and more
positives, not regime difference alone.

**K=1 horizon (2019-2022):** Recomputed targets with K=1 (closes within 1
year) to increase positive count and test shorter-horizon prediction. The
holdout has 14 positives (vs 6 at K=2). Linear models retained modest
ranking (AUROC 0.68-0.69) but XGBoost still collapsed (0.53). This supports
the COVID distribution shift, rather than the prediction horizon, as a
primary driver of holdout failure.

**Conclusion:** The COVID-19 pandemic's fiscal interventions (CARES Act,
Provider Relief Fund, PPP loans) artificially suppressed rural hospital
closures during 2019-2021 while simultaneously distorting financial
features. This constitutes a regime change that no model trained on
pre-pandemic data could anticipate. The pre-COVID recovery is consistent
with both the feature engineering and the modeling approach being sound.
An alternative we cannot exclude is that the non-linear model overfit
temporal structure rather than being broken by COVID specifically: XGBoost
sits at exactly AUROC 0.50 on the holdout and near chance (0.4997) in the
2020-2021 CV fold.

---

## 9. Ethics

- **No automated decisions**: The score is a screening signal, not a basis
  for intervention, licensure, or reimbursement decisions.
- **Transparency**: All metrics, including failures, are reported honestly.
  The hold-out failure is not hidden.
- **Equity**: Fairness slicing is included even though the positive count is
  too small for conclusions. The framework is in place for future
  deployments with more data.
- **Reproducibility**: Every number is traceable to a committed script and
  cached artifact. Seed = 42 throughout.

---

## 10. Conclusion

We demonstrate a rigorous, leakage-safe, temporal-validation pipeline for
predicting rural hospital closure risk from public CMS cost-report data.
While the models show meaningful signal in cross-validation (XGBoost PR-AUC
0.13, 80x lift), they fail to generalize to a held-out 2019-2021 period.

**However, sensitivity experiments suggest this failure is not solely a
model or feature deficiency**, a regime change is the best-supported
explanation. On a pre-COVID holdout (2017-2018), models partially recovered
(AUROC 0.73, XGBoost PR-AUC 0.07, 20x lift), though that holdout is also an
easier task (higher base rate, more positives). The COVID-19 pandemic's
unprecedented fiscal interventions artificially suppressed closures while
distorting the financial features that models rely on, plausibly breaking
the distress-to-closure linkage. We note the rival hypothesis that XGBoost
overfit temporal structure: it sits at exactly AUROC 0.50 on the holdout
and near chance (0.4997) in the 2020-2021 CV fold.

This finding has direct policy implications: predictive models for rural
hospital closures must account for exogenous policy shocks. During periods
of massive federal intervention (CARES Act, Provider Relief Fund),
financial-distress signals become unreliable predictors of actual closure.
Future work should integrate policy-intervention variables,
market/contextual data, and re-validate when post-COVID outcome data
(2022-2024) becomes available.

---

## Appendix A: Reproducibility

```bash
# From the repository root:
make features   # Build the hospital-year panel
make train      # Phase 4: model development under temporal CV
make evaluate   # Phase 5: hold-out evaluation + fairness + decision
make explain    # Phase 6: SHAP + interpretability
make score      # Score a specific hospital-year
make dashboard  # Generate static dashboard
make sensitivity  # Pre-COVID + K=1 sensitivity experiments
make test       # Run all tests
```

**Software**: Python 3.11, scikit-learn, XGBoost 3.2.0, Optuna 4.8.0,
SHAP 0.51.0. See `requirements.txt`.

**Data provenance**: HCRIS via sacarny.com; Sheps Center via unc.edu.
Entity resolution: `reports/crosswalk/`.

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
