# Model Card: Rural Hospital Closure-Risk Prediction

**Version**: 1.0  
**Date**: 2026-06-28  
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
- **Non-rural hospitals**: The model is trained exclusively on rural hospitals
  (HCRIS records with valid CCNs in the Sheps Center closure universe).

### 1.3 Published Outputs and Identifiers
The repository publishes an interactive dashboard keyed by CMS Certification Number
(CCN). The underlying per-hospital-year predicted probabilities are written to
`reports/modeling/predictions/*.csv` by `make evaluate` but are **not committed** —
they are regenerable and are excluded by `.gitignore`. Publishing CCN-keyed scores at
all is a deliberate reproducibility choice, made on the following grounds:

- CCNs and every input feature are already public (CMS HCRIS; UNC Sheps
  Center closure list). No non-public information is disclosed.
- The scores are historical study outputs for 1997-2021 hospital-years, not
  assessments of any facility's current condition.
- This project's own headline result is that these scores do **not** reliably
  identify closures out-of-sample across a policy shock (Section 3.2). They
  should be read as a validation artifact, never as a statement that a named
  hospital is likely to close.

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
hazard adds year-specific intercepts. In every CV fold they produce identical
per-fold metrics and share the same Optuna best objective (0.01864); they
diverge only at the hold-out, where the year intercepts shift the hazard
baseline (AUROC 0.6833 vs 0.7050). The "survival" headline is a framing of
the linear model, not a distinct architecture.

---

## 2. Training Data

- **Source**: HCRIS synthetic calendar-year hospital-level panel (1996-2023),
  joined with UNC Sheps Center Rural Hospital Closures database.
- **Training window**: 1997-2018 (78,152 hospital-year rows, 127 positives).
- **Hold-out window**: 2019-2021 (11,760 rows, 6 positives).
- **Prediction horizon**: K=2 years (target = closure/conversion within t+1..t+2).
- **Feature lag**: t-1 (features settled through year t-1 only).
- **Base rate (CV)**: 0.001625 (0.16%).
- **Base rate (hold-out)**: 0.000510 (0.05%).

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

### 3.1 Temporal Cross-Validation (<=2018, 7 expanding-window folds)

| Model | CV PR-AUC | CV base rate | Lift over base |
|-------|-----------|-------------|----------------|
| XGBoost | **0.1313** | 0.001625 | **80.8x** |

*Note: The calibrated mean across all nine development folds (including
the 2020 to 2021 fold) is 0.0514; the raw nine-fold mean is 0.1146. We
headline the seven-fold (through 2018) figure because all
hyperparameters were selected on those folds.*
| L2-penalized logistic | 0.0365 | 0.001625 | 22.5x |
| Discrete-time hazard | 0.0218 | 0.001625 | 13.4x |

### 3.2 Held-Out Evaluation (2019-2021, scored ONCE)

| Model | Holdout PR-AUC | Holdout AUROC | Holdout Brier | Base rate |
|-------|---------------|---------------|---------------|-----------|
| Discrete-time hazard | 0.0011 | 0.6833 | 0.000530 | 0.000510 |
| XGBoost | 0.0005 | 0.5000 | 0.000516 | 0.000510 |
| L2-penalized logistic | 0.0009 | 0.7050 | 0.000569 | 0.000510 |

**Critical caveat**: The hold-out contains only **6 positive cases** out of
11,760 rows. All point estimates carry extremely wide uncertainty. At no
operational threshold did any model identify any of the 6 true positives
(sensitivity = 0 at all tested thresholds). This indicates that the models
that showed discrimination in temporal CV (especially XGBoost, PR-AUC 0.13)
**failed to generalise** to the 2019-2021 hold-out period.

### 3.3 Why CV and Holdout Diverge

1. **Temporal distribution shift**: 2019-2021 includes the COVID-19 pandemic,
   which altered hospital financial dynamics and closure patterns in ways not
   present in the training data.
2. **Very low base rate**: At 0.05%, the hold-out base rate is ~3x lower than
   the CV base rate (0.16%), making discrimination harder.
3. **Tiny positive count**: With 6 positives, the PR-AUC estimate has very
   high variance: a single correctly-ranked positive can swing the metric.

---

## 4. Fairness / Equity Analysis

Fairness slices were computed by Census region, ownership category, bed-size
tier, and payer-mix quartile on the hold-out predictions. Full results are
in `reports/modeling/fairness_slices.csv`.

**Important limitation**: With only 6 positives, per-slice metrics are
extremely noisy and should not be used to draw definitive conclusions about
disparate performance. The slices are presented for transparency and
completeness only.

---

## 5. Interpretability

SHAP analysis (XGBoost) and coefficient analysis (linear models) both identify
**operating margin**, **occupancy rate**, and **volume/size** (beds,
discharges) as the top predictive drivers, consistent with the published
rural-hospital distress literature (Malone 2024; Holmes 2017).

Full interpretability report: `reports/modeling/interpretability_report.md`.

---

## 6. Limitations

1. **Modest absolute signal**: Even the best CV PR-AUC (0.13 for XGBoost)
   represents weak discrimination in absolute terms. Financial-cost-report
   features alone capture only part of the closure-risk signal.
2. **Hold-out failure**: No model achieved meaningful sensitivity on the
   2019-2021 hold-out. The XGBoost model collapsed entirely (AUROC = 0.50).
   **Sensitivity experiments support this being COVID-driven**: on a pre-COVID
   holdout (2017-2018), models partially recovered (AUROC 0.73, PR-AUC 0.07,
   20x lift). See `reports/modeling/sensitivity/comparison_report.md`.
3. **Proxy features**: Liquidity, rurality, and payer-mix columns are proxied
   from available HCRIS fields, not measured directly (no RUCA, no days-cash-
   on-hand, no market-poverty data).
4. **Low positive count**: The entire labelled dataset contains only 133
   positive hospital-years (127 in CV + 6 in hold-out), limiting the model's
   ability to learn rare-event patterns.
5. **Geographic proxy**: Census region is derived from the CCN prefix, not
   from the hospital's actual address. RUCA rurality codes are available only
   for closing hospitals (survivorship bias prevents their use as a feature).
6. **No market/contextual features**: Malone 2024 achieves AUROC 0.87 using
   CMS VRDC claims data (poverty rates, distance to referral centres, system
   affiliation) that are absent from our panel.

---

## 7. Failure Modes

- **Systematic over-confidence in CV**: XGBoost's CV PR-AUC (0.13) far
  exceeds its hold-out performance (0.0005), suggesting overfitting to
  temporal patterns that did not persist.
- **Calibration drift**: Isotonic calibration fitted on <=2018 predictions
  may not transfer to 2019-2021 (different base rate and feature distribution).
- **COVID confounding (well-supported, with caveats)**: The pandemic
  (2020-2021) introduced unprecedented financial dynamics (CARES Act funding,
  telehealth waivers, census declines) that broke the distress-to-closure
  linkage. Pre-COVID sensitivity experiments (2017-2018 holdout) show models
  recover to AUROC 0.73 with 20x lift, which is consistent with the feature
  engineering being sound and the failure being attributable to regime change,
  not model inadequacy. However, the pre-COVID holdout is also a strictly
  easier task: base rate 0.37% versus 0.05%, and 29 positives versus 6. Part
  of the apparent recovery reflects higher prevalence and more positives, not
  regime difference alone. An alternative we cannot exclude is that the
  non-linear model overfit temporal structure rather than being broken by
  COVID specifically: XGBoost sits at exactly AUROC 0.50 on the holdout and
  near chance (0.4997) in the 2020-2021 CV fold.

---

## 8. Reproducibility

```bash
# Full pipeline from cached data
make features && make train && make evaluate && make explain && make score

# Or run individual phases directly
python scripts/run_modeling.py          # Phase 4
python scripts/run_phase5_evaluation.py # Phase 5
python scripts/run_phase6_interpretability.py  # Phase 6
```

**Seed**: 42 (all stochastic components).  
**Software versions**: See `requirements.txt`.  
**Data provenance**: HCRIS + Sheps Center (see `DECISIONS.md`).
