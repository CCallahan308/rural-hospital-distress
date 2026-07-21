# Executive Brief: Predicting Rural Hospital Closure Risk

**Prepared for**: Rural health stakeholders, state Offices of Rural Health,
hospital associations  
**Date**: June 2026  
**One-line summary**: We built three machine-learning models to flag rural
hospitals at elevated risk of closure within 1-2 years, using only public CMS
cost-report data. The models showed meaningful discrimination in historical
cross-validation but **failed to generalise** to a recent held-out period
(2019-2021), a finding that shows the difficulty of this prediction
task and the limits of financial-data-only approaches.

---

## What the Score Means

Each model assigns a **calibrated probability** (0.05% to ~5%) to each
hospital-year, representing the estimated risk that the hospital will close
or convert within the next 1-2 years. The score is relative, a hospital
scoring 2% is roughly 40x more likely to close than the average (base rate
~0.05%), but in absolute terms, even a "high-risk" flag carries substantial
uncertainty.

**What the score is**: A screening signal. "High-risk" means "worth a closer
financial review," not "will close."

**What the score is not**: A prediction of patient outcomes, a credit rating,
or a basis for regulatory action.

---

## Key Findings

### In historical validation (1997-2018), the models learned real signal

| Model | PR-AUC (CV) | Base rate | Lift |
|-------|------------|-----------|------|
| XGBoost | 0.131 | 0.16% | ~80x |
| L2-penalized logistic | 0.037 | 0.16% | ~22x |
| Discrete-time hazard | 0.022 | 0.16% | ~13x |

XGBoost identified the top 5% highest-risk hospitals as containing
disproportionately many future closures. The top predictive drivers,
**operating margin, occupancy rate, bed count, and discharge volume**,
match the published rural-hospital distress literature.

### But on the held-out period (2019-2021), the models failed

| Model | Holdout PR-AUC | Holdout AUROC | Sensitivity |
|-------|---------------|---------------|-------------|
| XGBoost | 0.0005 | 0.50 (random) | 0/6 |
| Discrete-time hazard | 0.0011 | 0.68 | 0/6 |
| L2-penalized logistic | 0.0009 | 0.71 | 0/6 |

**No model identified any of the 6 hospitals that actually closed during
2019-2021.** The XGBoost model collapsed to random-chance performance.

### Why the hold-out failed, and what sensitivity experiments show

1. **COVID-19 disruption (best-supported explanation)**: The pandemic radically
   altered hospital finances (CARES Act funding, telehealth waivers, census
   declines). Patterns learned from 1997-2018 did not transfer.
   **On a pre-COVID holdout (2017-2018), the models showed partial recovery:**
   AUROC improved to 0.73 and XGBoost PR-AUC jumped 143x (from 0.0005 to 0.07).
   This is consistent with the feature engineering being sound and the failure
   being attributable to COVID's unprecedented fiscal interventions, not model
   inadequacy. However, that pre-COVID holdout is also a strictly easier task
   (base rate 0.37% vs 0.05%, 29 positives vs 6), so part of the apparent
   recovery reflects higher prevalence and more positives, not regime
   difference alone. An alternative we cannot exclude is that the non-linear
   model overfit temporal structure: XGBoost sits at exactly AUROC 0.50 on the
   holdout and near chance (0.4997) in the 2020-2021 CV fold.
2. **Very few closures**: Only 6 rural hospitals closed in the hold-out
   period (base rate 0.05%), making the prediction task extremely hard.
3. **Missing context**: Our data includes only financial cost-report fields.
   Published models that achieve better performance (Malone 2024: AUROC 0.87)
   also use market poverty rates, distance to referral centres, and system
   affiliation, data we do not have.

---

## What a Stakeholder Should Do With This

1. **Do not deploy as-is.** The hold-out failure means the models are not
   ready for operational use. The CV results are promising but unvalidated
   out-of-sample.

2. **Use the methodology as a framework.** The temporal-validation protocol,
   leakage-prevention rules, and feature engineering are sound and reusable.
   Adding market/contextual data (as in Malone 2024) would likely improve
   performance substantially.

3. **Prioritise financial review based on known risk factors.** Even without
   a deployed model, the SHAP analysis confirms that hospitals with
   **persistently negative operating margins**, **low occupancy**, and
   **small bed counts** are at elevated risk, consistent with decades of
   rural-health research.

4. **Monitor for model drift.** If deployed, the score must be re-validated
   annually. The COVID-era failure demonstrates that financial dynamics can
   shift faster than the model can adapt.

---

## Cost-Benefit Framing

At a conservative 50:1 cost ratio (a missed closure costs a community its
healthcare access; a false alarm costs only a staff review), the optimal
strategy is to **flag broadly and review cheaply**. Even at a 0.5% threshold,
the models flagged 1,000+ hospitals for review, an unsustainable burden
without further refinement. This reinforces that the model is a starting
point for prioritisation, not an end in itself.

---

## Honest Assessment

This capstone demonstrates a rigorous, leakage-safe, temporal-validation
pipeline for a critically important but extremely difficult prediction task.
The honest finding is that **financial cost-report data alone is insufficient
to reliably predict rural hospital closures during a global pandemic**.
However, sensitivity experiments show the models showed partial recovery
on a pre-COVID holdout (best PR-AUC 0.07, 20x lift), though that holdout
is also an easier task (higher base rate, more positives). The methodology
is sound; the COVID regime change is the best-supported explanation for
the binding constraint.

**Recommendation**: Re-validate when post-COVID outcome data (2022-2024)
becomes available. If performance recovers, the models are ready for pilot
deployment. Expand the feature set to include market/contextual variables
(Area Health Resource File, RUCA codes, ACS poverty data) for further
improvement. The temporal-CV pipeline is already built and tested.
