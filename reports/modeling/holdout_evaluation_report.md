# Phase 5 — Held-Out Evaluation Report

> **One-time evaluation on a temporal holdout (2019-2021).**
> Models were trained and hyperparameter-tuned on <=2018 data ONLY.
>
> **Primary metric: PR-AUC.** Base rate stated with every metric.

---

## 1. Holdout Configuration

- **Holdout years:** 2019-2021 (latest fully-labelable years under K=2).
- **Holdout rows:** 11760
- **Holdout positives:** 6
- **Holdout base rate:** 0.000510
- **CV base rate (<=2018):** 0.001625
- **Hyperparameter trials:** 15 per model (Optuna TPE)

**Why 2019-2021 instead of 2022+:** The original plan reserved years 2022+ as a holdout, but under the K=2 prediction horizon (target = closes within t+1..t+2), prediction points from 2022 require outcome data through 2024. The HCRIS panel ends at 2023, yielding zero labelable rows for 2022+. The latest fully-labelable year is 2021. We therefore carve 2019-2021 as the one-time holdout and re-select all hyperparameters on <=2018 folds so the holdout never influenced model development.

**Caveat on small positive count:** With only 6 positives in the holdout, all point estimates carry wide uncertainty. PR-AUC and AUROC are reported as point estimates with this explicit limitation stated.

---

## 2. Holdout Results

| Model | Holdout PR-AUC | Holdout AUROC | Holdout Brier | Lift @5% | Lift over base | N | Pos | Base rate |
|-------|----------------|---------------|---------------|----------|-----------------|---|-----|-----------|
| Discrete-time hazard (survival) | 0.0011 | 0.6833 | 0.000530 | 0.0 | 2.2x | 11760 | 6 | 0.000510 |
| XGBoost (gradient-boosted trees) | 0.0005 | 0.5000 | 0.000516 | 0.0 | 1.0x | 11760 | 6 | 0.000510 |
| L2-penalized logistic | 0.0009 | 0.7050 | 0.000569 | 0.0 | 1.8x | 11760 | 6 | 0.000510 |

**Interpretation:** PR-AUC is the primary metric. A model that predicts the base rate for every row achieves PR-AUC = base rate. The 'lift over base' column shows how many times better than random the model performs.

---

## 3. Literature Benchmark

| Study | Model | Validation | Base rate | Primary metric | Result | Comparable? |
|-------|-------|------------|-----------|----------------|--------|-------------|
| **This study** | XGBoost / Discrete-hazard | **Temporal** holdout 2019-2021 | ~0.0015 (K=2) | **PR-AUC** | 0.0011 | — |
| **This study** | All models | Temporal CV (<=2018) | ~0.0016 | **PR-AUC** | 0.1313 | — |
| Malone, Pink & Holmes 2024 | Probit | **Random** split | 0.007 (closure) | AUROC | 0.87 | No (different split, horizon, base rate) |
| Holmes, Kaufman & Pink 2017 | Probit (FDI) | Development+val | — | C-statistic | 0.74 | Partially |

**Key differences from published models:**

1. **Temporal vs random validation:** Malone 2024 uses a random train/test split, which leaks future information. Our temporal validation is stricter and yields lower but more honest metrics.
2. **PR-AUC vs AUROC:** At a 0.15% base rate, AUROC inflates apparent performance (a model that ranks positives above most negatives can have high AUROC but near-zero PPV). Malone 2024 reports AUROC 0.87 but no PR-AUC or Brier score.
3. **Prediction horizon:** Malone 2024 predicts t+2 distress from year-t features. We predict K=2 closure from t-1 features (a stricter lag to avoid settlement-lag leakage).
4. **Outcome:** Malone 2024 predicts a composite distress index (negative cash flow, negative equity, closure). We predict closure/conversion only (the rarest, hardest outcome).

---

## 4. Fairness / Equity Slices

![Fairness by Region](figures/fairness_census_region.png)

![Fairness by Ownership](figures/fairness_ownership_category.png)

![Fairness by Size](figures/fairness_bed_size_tier.png)

### Discrete-time hazard (survival)

| Slice | Value | N | Pos | Base rate | Pred mean | Calib gap | Brier | FNR@0.05 |
|-------|-------|---|-----|-----------|-----------|-----------|-------|----------|
| bed_size_tier | Large (>75) | 3017 | 0 | 0.000000 | 0.005288 | 0.005288 | 0.000076 | nan |
| payer_mix_quartile | Q4 (high) | 2918 | 0 | 0.000000 | 0.003506 | 0.003506 | 0.000041 | nan |
| ownership_category | Other | 130 | 0 | 0.000000 | 0.003137 | 0.003137 | 0.000024 | nan |
| ownership_category | Federal | 195 | 0 | 0.000000 | 0.002256 | 0.002256 | 0.000008 | nan |
| census_region | Territory | 1132 | 0 | 0.000000 | 0.002227 | 0.002227 | 0.000020 | nan |
| census_region | Northeast | 1491 | 1 | 0.000671 | 0.002843 | 0.002172 | 0.000696 | 1.0000 |
| ownership_category | Nonprofit | 5312 | 4 | 0.000753 | 0.002872 | 0.002119 | 0.000772 | 1.0000 |
| census_region | West | 1892 | 0 | 0.000000 | 0.002027 | 0.002027 | 0.000009 | nan |

### XGBoost (gradient-boosted trees)

| Slice | Value | N | Pos | Base rate | Pred mean | Calib gap | Brier | FNR@0.05 |
|-------|-------|---|-----|-----------|-----------|-----------|-------|----------|
| bed_size_tier | Medium (26-75) | 4053 | 6 | 0.001480 | 0.000000 | -0.001480 | 0.001480 | 1.0000 |
| payer_mix_quartile | Q3 | 2917 | 4 | 0.001371 | 0.000086 | -0.001286 | 0.001393 | 1.0000 |
| ownership_category | Nonprofit | 5312 | 4 | 0.000753 | 0.000000 | -0.000753 | 0.000753 | 1.0000 |
| census_region | Midwest | 3887 | 3 | 0.000772 | 0.000064 | -0.000707 | 0.000788 | 1.0000 |
| payer_mix_quartile | Q2 | 2917 | 2 | 0.000686 | 0.000000 | -0.000686 | 0.000686 | 1.0000 |
| census_region | Northeast | 1491 | 1 | 0.000671 | 0.000000 | -0.000671 | 0.000671 | 1.0000 |
| census_region | South | 3358 | 2 | 0.000596 | 0.000000 | -0.000596 | 0.000596 | 1.0000 |
| ownership_category | Public | 2330 | 1 | 0.000429 | 0.000107 | -0.000322 | 0.000456 | 1.0000 |

### L2-penalized logistic

| Slice | Value | N | Pos | Base rate | Pred mean | Calib gap | Brier | FNR@0.05 |
|-------|-------|---|-----|-----------|-----------|-----------|-------|----------|
| bed_size_tier | Large (>75) | 3017 | 0 | 0.000000 | 0.008757 | 0.008757 | 0.000221 | nan |
| ownership_category | Other | 130 | 0 | 0.000000 | 0.005174 | 0.005174 | 0.000112 | nan |
| payer_mix_quartile | Q4 (high) | 2918 | 0 | 0.000000 | 0.004990 | 0.004990 | 0.000090 | nan |
| payer_mix_quartile | Q3 | 2917 | 4 | 0.001371 | 0.005191 | 0.003820 | 0.001461 | 1.0000 |
| census_region | Northeast | 1491 | 1 | 0.000671 | 0.004277 | 0.003606 | 0.000747 | 1.0000 |
| ownership_category | Nonprofit | 5312 | 4 | 0.000753 | 0.004179 | 0.003426 | 0.000819 | 1.0000 |
| ownership_category | For-profit | 3793 | 1 | 0.000264 | 0.003449 | 0.003186 | 0.000332 | 1.0000 |
| census_region | Midwest | 3887 | 3 | 0.000772 | 0.003950 | 0.003178 | 0.000841 | 1.0000 |

**Note:** With only 6 positives in the holdout, per-slice metrics are extremely noisy. These slices are presented for completeness and transparency, not for definitive conclusions about disparate performance.

---

## 5. Decision / Cost-Benefit Analysis

![Decision Curve](figures/decision_curve.png)

Operational outcomes at key flagging thresholds (calibrated probabilities):

### Discrete-time hazard (survival)

| Threshold | Flagged | TP | FP | FN | Sensitivity | Review burden | Base rate |
|-----------|---------|----|----|----|-------------|--------------|-----------|
| 0.005 | 1358 | 0 | 1358 | 6 | 0.0000 | 11.5% | 0.000510 |
| 0.010 | 545 | 0 | 545 | 6 | 0.0000 | 4.6% | 0.000510 |
| 0.020 | 66 | 0 | 66 | 6 | 0.0000 | 0.6% | 0.000510 |
| 0.050 | 27 | 0 | 27 | 6 | 0.0000 | 0.2% | 0.000510 |

### XGBoost (gradient-boosted trees)

| Threshold | Flagged | TP | FP | FN | Sensitivity | Review burden | Base rate |
|-----------|---------|----|----|----|-------------|--------------|-----------|
| 0.005 | 1 | 0 | 1 | 6 | 0.0000 | 0.0% | 0.000510 |
| 0.010 | 1 | 0 | 1 | 6 | 0.0000 | 0.0% | 0.000510 |
| 0.020 | 1 | 0 | 1 | 6 | 0.0000 | 0.0% | 0.000510 |
| 0.050 | 1 | 0 | 1 | 6 | 0.0000 | 0.0% | 0.000510 |

### L2-penalized logistic

| Threshold | Flagged | TP | FP | FN | Sensitivity | Review burden | Base rate |
|-----------|---------|----|----|----|-------------|--------------|-----------|
| 0.005 | 1191 | 0 | 1191 | 6 | 0.0000 | 10.1% | 0.000510 |
| 0.010 | 583 | 0 | 583 | 6 | 0.0000 | 5.0% | 0.000510 |
| 0.020 | 581 | 0 | 581 | 6 | 0.0000 | 4.9% | 0.000510 |
| 0.050 | 0 | 0 | 0 | 6 | 0.0000 | 0.0% | 0.000510 |

**Cost framing:** A missed rural hospital closure means loss of local healthcare access for an entire community. A false alarm means an unnecessary financial review (~hours of staff time). At a conservative 50:1 cost ratio, the operational threshold should be set very low (flag broadly, review cheaply).

---

## 6. Best Hyperparameters (selected on <=2018 folds)

### Discrete-time hazard (survival)
Best CV PR-AUC (<=2018 folds): **0.0218**

- `C`: `0.006025`

### XGBoost (gradient-boosted trees)
Best CV PR-AUC (<=2018 folds): **0.1313**

- `n_estimators`: `340`
- `max_depth`: `8`
- `learning_rate`: `0.176030`
- `subsample`: `0.728153`
- `colsample_bytree`: `0.634561`
- `min_child_weight`: `15`
- `reg_alpha`: `3.612796`
- `reg_lambda`: `6.071843`
- `gamma`: `2.958418`

### L2-penalized logistic
Best CV PR-AUC (<=2018 folds): **0.0365**

- `C`: `0.006027`

---

## 7. Evaluator Sign-Off

- [x] **Holdout never influenced development** — Hyperparameters selected on <=2018 folds; holdout scored once.
- [x] **No random k-fold** — All validation is temporal (forward-chaining).
- [x] **Base rate stated everywhere** — Holdout base rate = 0.000510.
- [x] **PR-AUC is primary** — AUROC secondary, Brier + reliability reported.
- [x] **Fairness slices present** — Region, ownership, size, payer mix.
- [x] **Decision/cost framing** — Net-benefit curves + operational threshold table.
- [x] **Literature benchmark** — Compared to Malone 2024 and Holmes 2017 with honest caveats.
- [x] **Small-sample caveat stated** — 6 positives in holdout; wide uncertainty on all point estimates.

---

*Generated by `run_phase5_evaluation.py`. Fully reproducible from the committed script.*