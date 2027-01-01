# Sensitivity Experiments — Comparison Report

> Two variations of the primary holdout: an earlier window and a shorter horizon.

---

## Baseline: Primary Holdout (K=2, 2019-2021)

| Model | CV PR-AUC | Holdout PR-AUC | Holdout AUROC | Pos | Base rate | Lift |
|-------|-----------|----------------|---------------|-----|-----------|------|
| Discrete-time hazard (survival) | 0.0266 | 0.0064 | 0.7728 | 33 | 0.002788 | 2.3x |
| XGBoost (gradient-boosted trees) | 0.0432 | 0.0091 | 0.8037 | 33 | 0.002788 | 3.3x |
| L2-penalized logistic | 0.0263 | 0.0090 | 0.8272 | 33 | 0.002788 | 3.2x |

---

## Experiment: PRECOVID (holdout 2017-2018)

- Holdout rows: 7,971
- Holdout positives: 53
- Holdout base rate: 0.006649
- CV base rate: 0.003112

| Model | CV PR-AUC | Holdout PR-AUC | Holdout AUROC | Lift over base |
|-------|-----------|----------------|---------------|----------------|
| Discrete-time hazard | 0.0264 | 0.0321 | 0.7879 | 4.8x |
| XGBoost | 0.0469 | 0.0339 | 0.8029 | 5.1x |
| L2-penalized logistic | 0.0262 | 0.0215 | 0.8084 | 3.2x |

**Best AUROC:** 0.8084  |  **Best PR-AUC:** 0.0339  |  **Base rate:** 0.006649
**Best lift over base rate:** 5.1x

---

## Experiment: K1 (holdout 2019-2022)

- Holdout rows: 16,062
- Holdout positives: 27
- Holdout base rate: 0.001681
- CV base rate: 0.001582

| Model | CV PR-AUC | Holdout PR-AUC | Holdout AUROC | Lift over base |
|-------|-----------|----------------|---------------|----------------|
| XGBoost | 0.0380 | 0.0067 | 0.8487 | 4.0x |
| L2-penalized logistic | 0.0129 | 0.0054 | 0.8100 | 3.2x |

Left out: Discrete-time hazard. Its calibration flattened the ranking, so its calibrated scores are not usable.

**Best AUROC:** 0.8487  |  **Best PR-AUC:** 0.0067  |  **Base rate:** 0.001681
**Best lift over base rate:** 4.0x

---

## Cross-Experiment Comparison

| Experiment | Holdout years | Pos | Base rate | Best AUROC | Best PR-AUC | Best lift |
|------------|---------------|-----|-----------|------------|-------------|-----------|
| **Baseline (K=2)** | 2019-2021 | 33 | 0.002788 | 0.8272 | 0.0091 | 3.3x |
| precovid | 2017-2018 | 53 | 0.006649 | 0.8084 | 0.0339 | 5.1x |
| k1 | 2019-2022 | 27 | 0.001681 | 0.8487 | 0.0067 | 4.0x |

---

## Interpretation

These runs describe how the scores move with the window and the horizon. They do not identify why: the windows differ in base rate, closures and training years as well as in the pandemic. PR-AUC depends on the base rate, so compare lift or AUROC across rows, not PR-AUC.
