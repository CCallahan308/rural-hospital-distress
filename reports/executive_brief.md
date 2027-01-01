# Executive Brief: Predicting Rural Hospital Closure Risk

**Prepared for**: Rural health stakeholders, state Offices of Rural Health,
hospital associations  
**Date**: June 2026, revised January 2027  
**One-line summary**: We built three machine-learning models that rank rural
hospitals by risk of closure within 1-2 years, using only public CMS cost-report
data. On 2019-2021 they ranked closures well above chance, but most flagged
hospitals did not close. Use them, at most, to order a review list.

**This brief replaces an earlier version.** That version said the models failed on
2019-2021 because of the pandemic. It rested on closures attached to the wrong
hospitals and on a faulty calibration step. Both are fixed, and that conclusion is
withdrawn.

---

## What the Score Means

Each model gives every hospital-year a score. A higher score means a higher rank on
the risk list. Across 2019-2021, 0.28% of hospital-years were followed by a closure
or conversion within two years. The models also give a chance of closing, but those
chances are 1.8 to 3.3 times too high on average, so use the ranking only.

**What the score is**: A screening signal. "High-risk" means "worth a closer
financial review," not "will close."

**What the score is not**: A prediction of patient outcomes, a credit rating,
or a basis for regulatory action.

---

## Key Findings

### The models rank closures above chance

| Model | Closures found in the riskiest 10% | Raw AUROC | Raw PR-AUC | Lift |
|-------|-----------------------------------|-----------|------------|------|
| XGBoost | 10 of 33 | 0.82 | 0.016 | 5.7x |
| L2-penalized logistic | 12 of 33 | 0.83 | 0.012 | 4.3x |
| Discrete-time hazard | 13 of 33 | 0.82 | 0.012 | 4.4x |

Hold-out 2019-2021: 11,838 hospital-years, 33 followed by a closure. Picking 10% at
random would find about 3. The differences between the models are within chance.

### Most flagged hospitals do not close

The riskiest 10% is about 1,180 hospital-years. At most 13 of them were followed by a
closure.

### The drivers are familiar

**Occupancy rate, operating margin, and patient revenue** matter most, in line with
published rural-hospital distress research.

### The pandemic is not a proven explanation for anything here

On 2017-2018 the models score a similar AUROC (0.81 against 0.83). The two windows
differ in several ways, so the pandemic's effect is not isolated.

---

## What a Stakeholder Should Do With This

1. **Do not deploy as-is.** The ranking has signal, but the false-alarm rate is high
   and the chances are overstated.

2. **Use the methodology as a framework.** The temporal-validation protocol,
   leakage-prevention rules, and feature engineering are sound and reusable.
   Adding market/contextual data (as in Malone 2024) would likely improve
   performance substantially.

3. **Prioritise financial review based on known risk factors.** Even without
   a deployed model, the SHAP analysis suggests that hospitals with
   **low occupancy**, **weak operating margins**, and **low patient revenue**
   deserve attention first. The models show association, not cause.

4. **Monitor for model drift.** If deployed, the score must be re-validated
   annually, because financial conditions and closure rates change.

---

## Cost-Benefit Framing

We assumed that a missed closure costs 50 times as much as an unnecessary review.
That favours flagging broadly. At a 1% threshold, XGBoost flags 2,638 of 11,838
hospital-years (22%) and finds 22 of the 33 closures. At 2% it flags 1,102 (9%) and
finds 10. Whether that review load is acceptable is a decision for the user.

---

## Honest Assessment

Public cost-report data contains real but limited information about rural hospital
closures. The result rests on 33 positive hospital-years from 27 hospitals, so every figure is uncertain, and the
hold-out was scored again after the data was corrected.

**Recommendation**: Add public market data (Area Health Resource File, RUCA codes, ACS
poverty data), and validate again on outcomes from 2022 onward before any pilot.
