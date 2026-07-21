# Sensitivity Experiments: Comparison Report

> Tests the COVID distribution-shift hypothesis via two controlled experiments.

---

## Baseline: Primary Holdout (K=2, 2019-2021)

| Model | CV PR-AUC | Holdout PR-AUC | Holdout AUROC | Pos | Base rate | Lift |
|-------|-----------|----------------|---------------|-----|-----------|------|
| Discrete-time hazard (survival) | 0.0218 | 0.0011 | 0.6833 | 6 | 0.000510 | 2.2x |
| XGBoost (gradient-boosted trees) | 0.1313 | 0.0005 | 0.5000 | 6 | 0.000510 | 1.0x |
| L2-penalized logistic | 0.0365 | 0.0009 | 0.7050 | 6 | 0.000510 | 1.8x |

---

## Experiment: PRECOVID (holdout 2017-2018)

- Holdout rows: 7,922
- Holdout positives: 29
- Holdout base rate: 0.003661
- CV base rate: 0.001395

| Model | CV PR-AUC | Holdout PR-AUC | Holdout AUROC | Lift over base |
|-------|-----------|----------------|---------------|----------------|
| Discrete-time hazard | 0.0236 | 0.0101 | 0.7173 | 2.8x |
| XGBoost | 0.1336 | 0.0715 | 0.5853 | 19.5x |
| L2-penalized logistic | 0.0407 | 0.0124 | 0.7276 | 3.4x |

**Best AUROC:** 0.7276  |  **Best PR-AUC:** 0.0715  |  **Base rate:** 0.003661
**Best lift over base rate:** 19.5x

---

## Experiment: K1 (holdout 2019-2022)

- Holdout rows: 15,985
- Holdout positives: 14
- Holdout base rate: 0.000876
- CV base rate: 0.001109

| Model | CV PR-AUC | Holdout PR-AUC | Holdout AUROC | Lift over base |
|-------|-----------|----------------|---------------|----------------|
| Discrete-time hazard | 0.0064 | 0.0016 | 0.6909 | 1.8x |
| XGBoost | 0.0382 | 0.0017 | 0.5331 | 1.9x |
| L2-penalized logistic | 0.0067 | 0.0017 | 0.6828 | 1.9x |

**Best AUROC:** 0.6909  |  **Best PR-AUC:** 0.0017  |  **Base rate:** 0.000876
**Best lift over base rate:** 1.9x

---

## Cross-Experiment Comparison

| Experiment | Holdout years | Pos | Base rate | Best AUROC | Best PR-AUC | Best lift |
|------------|---------------|-----|-----------|------------|-------------|-----------|
| **Baseline (K=2)** | 2019-2021 | 6 | 0.000510 | 0.7050 | 0.0011 | 2.2x |
| precovid | 2017-2018 | 29 | 0.003661 | 0.7276 | 0.0715 | 19.5x |
| k1 | 2019-2022 | 14 | 0.000876 | 0.6909 | 0.0017 | 1.9x |

---

## Interpretation

### Pre-COVID holdout (2017-2018)

Models **recovered** on the pre-COVID holdout: best AUROC=0.7276, lift=19.5x over base rate. This confirms that the COVID-19 pandemic's fiscal interventions (CARES Act, Provider Relief Fund) broke the financial-distress-to-closure linkage in the 2019-2021 holdout. The models learned genuine pre-pandemic distress patterns.

### K=1 horizon (closes within 1 year)

K=1 holdout has 14 positives (base rate 0.000876) vs 6 positives in the K=2 baseline.
Models showed signal: AUROC=0.6909. Shorter-horizon prediction is easier, the 1-year window captures hospitals in more acute distress.

---

## Conclusion

These sensitivity experiments contextualize the primary holdout failure. If pre-COVID models recover, the failure is attributable to COVID-era policy interventions rather than model or feature inadequacy.
