# Model Card: Rural Hospital Closure-Risk Prediction

**Version**: 2.0 (closure labels corrected; all results recomputed)  
**Date**: 2027-01-01  
**Authors**: ML Capstone Team  
**Repository**: `rural-hospital-distress`

---

## 1. Model Details

### 1.1 Intended Use
This model predicts the **1-to-2-year-ahead risk of closure or conversion** for
U.S. rural hospitals, based on publicly available CMS Healthcare Cost Report
Information System (HCRIS) financial data.

**Primary audience**: Rural health researchers, state Offices of Rural Health,
hospital associations, and policy analysts.

**Intended use**: As a **screening and prioritisation tool**, not an automated
decision system. The score flags hospitals that may warrant a closer financial
review; it does not predict closure with sufficient certainty for
intervention decisions.

### 1.2 Out-of-Scope Uses
- **Individual clinical decisions**: This model does not predict patient outcomes.
- **Investment decisions**: The score is not a credit rating or investment signal.
- **Regulatory action**: The model should not be the sole basis for licensure or
  reimbursement decisions.
- **Large hospitals**: The model is trained on non-federal hospitals with 150 beds or
  fewer, a stand-in for "rural", plus every matched hospital on the Sheps closure list.

### 1.3 Published Outputs and Identifiers
The repository publishes an interactive dashboard keyed by CMS Certification Number
(CCN). The underlying per-hospital-year predicted probabilities are written to
`reports/modeling/predictions/*.csv` by `make evaluate` but are **not committed** —
they are regenerable and are excluded by `.gitignore`. Publishing CCN-keyed scores at
all is a deliberate reproducibility choice, made on the following grounds:

- CCNs and every input feature are already public (CMS HCRIS; UNC Sheps
  Center closure list). No non-public information is disclosed.
- The published scores are historical study outputs for 2019-2021 hospital-years, not
  assessments of any facility's current condition.
- The scores rank closures better than chance but miss most of them, and the calibrated
  chances are too high (Section 3.2). They should be read as a validation artifact,
  never as a statement that a named hospital is likely to close.

Anyone reusing these outputs to characterize a specific, currently operating
hospital is misusing them (see 1.2 Out-of-Scope Uses).

### 1.4 Canonical Model Set

| Model | Role | Algorithm | Feature Set |
|-------|------|-----------|-------------|
| **Discrete-time hazard** | Survival headline | Logistic regression with year-specific intercepts (L2 penalty, lbfgs) | 11 financial features + year dummies |
| **XGBoost** | Non-linear benchmark | Gradient-boosted trees (hist) | 16 financial features |
| **L2-penalized logistic** | Linear benchmark | Logistic regression (L2, lbfgs) | 11 financial features |

All models use isotonic calibration on out-of-fold predictions.

**Estimator identity note**: The discrete-time hazard and the L2-penalized
logistic are the same estimator family (both L2 logistic regression). The
hazard adds year-specific intercepts. The "survival" headline is a framing of
the linear model, not a distinct architecture.

---

## 2. Training Data

- **Source**: HCRIS synthetic calendar-year hospital-level panel (1996-2023),
  joined with UNC Sheps Center Rural Hospital Closures database.
- **Labels**: 186 of 198 Sheps closures matched to a CCN in the closure's own city,
  checked against the CMS Provider of Services file. 12 are unmatched.
- **Training window**: 1998-2017 (74,172 hospital-year rows, 249 positives).
- **Left out**: 2018 (3,979 rows, 27 positives). Its two-year outcome overlaps the
  hold-out's.
- **Hold-out window**: 2019-2021 (11,838 rows, 33 positives from 27 hospitals).
- **Prediction horizon**: K=2 years (target = closure/conversion within t+1..t+2).
- **Feature lag**: t-1 (features settled through year t-1 only).
- **Base rate (training)**: 0.003357 (0.34%).
- **Base rate (hold-out)**: 0.002788 (0.28%).

### 2.1 Feature List

**Logistic/hazard features (11)**: `operating_margin_feat`,
`total_margin_feat`, `net_patient_revenue_feat`, `expense_ratio_feat`,
`cost_to_charge_ratio_feat`, `liquidity_ratio_proxy_feat`,
`medicare_medicaid_charge_share_feat`, `beds_feat`, `occupancy_rate_feat`,
`discharges_per_bed_feat`, `ownership_type_feat`.

**Tree features (16)**: All 11 logistic features plus `total_revenue_feat`,
`total_expenses_feat`, `total_discharges_feat`, `total_charges_feat`,
`pass_through_charge_share_feat`.

---

## 3. Performance Metrics

### 3.1 Temporal Cross-Validation (<=2017, expanding-window folds)

| Model | CV PR-AUC | Training base rate | Lift over base |
|-------|-----------|-------------|----------------|
| XGBoost | **0.0432** | 0.003357 | **12.9x** |
| Discrete-time hazard | 0.0266 | 0.003357 | 7.9x |
| L2-penalized logistic | 0.0263 | 0.003357 | 7.8x |

*Mean over folds of the best of 15 hyperparameter trials, on raw scores.*

### 3.2 Held-Out Evaluation (2019-2021)

| Model | Scores | PR-AUC | AUROC | Lift | Brier |
|-------|--------|--------|-------|------|-------|
| XGBoost | raw | 0.0160 | 0.8216 | 5.7x | - |
| | calibrated | 0.0091 | 0.8037 | 3.3x | 0.002850 |
| L2-penalized logistic | raw | 0.0119 | 0.8281 | 4.3x | - |
| | calibrated | 0.0090 | 0.8272 | 3.2x | 0.002777 |
| Discrete-time hazard | raw | 0.0122 | 0.8223 | 4.4x | - |
| | calibrated | 0.0064 | 0.7728 | 2.3x | 0.002789 |

Base rate: 0.002788. On raw scores, the top 10% of hospital-years contains 10
(XGBoost), 12 (logistic), and 13 (hazard) of the 33 positives.

**Caveats**:

1. **Few positives.** Resampling hospitals gives a 95% range of 0.77 to 0.88 for
   XGBoost's raw AUROC and 0.006 to 0.063 for its PR-AUC. The models cannot be told
   apart.
2. **Scored more than once.** The hold-out was first scored with the old, partly wrong
   labels. Leaving 2018 out of training was decided after that.
3. **Calibrated chances are too high.** Their averages are 3.3 (XGBoost), 1.8
   (logistic), and 2.1 (hazard) times the rate that occurred.

### 3.3 Why CV and Hold-out Differ

CV lift is higher than hold-out lift for every model. Possible reasons are the
selection of the best of 15 trials on the same folds, drift over time, and chance.
This study does not separate them.

---

## 4. Fairness / Equity Analysis

Fairness slices were computed by Census region, ownership category, bed-size
tier, and payer-mix quartile on the hold-out predictions. Full results are
in `reports/modeling/fairness_slices.csv`.

**Important limitation**: With only 33 positives, per-slice metrics are
extremely noisy and should not be used to draw definitive conclusions about
disparate performance. The slices are presented for transparency and
completeness only.

---

## 5. Interpretability

SHAP analysis (XGBoost) puts **occupancy rate**, **operating margin**, and **net patient
revenue** first. The linear models put occupancy rate and net patient revenue first,
followed by expense ratio and operating margin. These drivers appear in the published
rural-hospital distress literature (Malone 2024; Holmes 2017).

Full interpretability report: `reports/modeling/interpretability_report.md`.

---

## 6. Limitations

1. **Modest absolute signal**: The best hold-out PR-AUC is 0.016. Most hospital-years
   that the model ranks as risky are not followed by a closure. Financial-cost-report
   features alone capture only part of the closure-risk signal.
2. **Pandemic window**: The hold-out overlaps COVID-19. On a 2017-2018 hold-out the best
   calibrated AUROC is 0.81 against 0.83, and the best lift 5.1x against 3.3x. The
   windows differ in more than the pandemic, so its effect is not isolated. See
   `reports/modeling/sensitivity/comparison_report.md`.
3. **Proxy features**: Liquidity, rurality, and payer-mix columns are proxied
   from available HCRIS fields, not measured directly (no RUCA, no days-cash-
   on-hand, no market-poverty data).
4. **Low positive count**: The modelable dataset contains 309 positive hospital-years
   (249 in training, 27 in 2018, 33 in the hold-out), limiting the model's ability to
   learn rare-event patterns. 12 closures could not be matched to a CCN, so their
   hospitals may sit in the data as survivors.
5. **Geographic proxy**: Census region is derived from the CCN prefix, not
   from the hospital's actual address. RUCA rurality codes are available only
   for closing hospitals (survivorship bias prevents their use as a feature).
6. **No market/contextual features**: Malone 2024 achieves AUROC 0.87 using
   CMS VRDC claims data (poverty rates, distance to referral centres, system
   affiliation) that are absent from our panel.

---

## 7. Failure Modes

- **Overstated risk**: Calibrated chances are 1.8 to 3.3 times too high on average.
- **Missed closures**: At a 2% threshold XGBoost flags 1,102 hospital-years and finds 10
  of 33 positives. The linear models find none at that threshold.
- **Lost resolution**: Isotonic calibration leaves 12 to 23 distinct values, so it ties
  thousands of hospital-years. Use raw scores for ranking.

---

## 8. Reproducibility

```bash
# Full pipeline from cached data
python run.py data crosswalk features train evaluate explain sensitivity findings

# Or run individual phases directly
python scripts/run_modeling.py          # Phase 4
python scripts/run_phase5_evaluation.py # Phase 5
python scripts/run_phase6_interpretability.py  # Phase 6
```

**Seed**: 42 (all stochastic components).  
**Software versions**: See `requirements.txt`.  
**Data provenance**: HCRIS + Sheps Center + CMS Provider of Services (see `DECISIONS.md`).
