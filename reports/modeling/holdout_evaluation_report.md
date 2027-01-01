# Phase 5 — Held-Out Evaluation Report

> **Evaluation on a temporal holdout (2019-2021).** Scored a second time after the closure labels were corrected (see DECISIONS.md).
> Models were trained and hyperparameter-tuned on <=2017 data ONLY.
>
> **Primary metric: PR-AUC.** Base rate stated with every metric.

---

## 1. Holdout Configuration

- **Holdout years:** 2019-2021 (latest fully-labelable years under K=2).
- **Holdout rows:** 11838
- **Holdout positives:** 33
- **Holdout base rate:** 0.002788
- **CV base rate (<=2017):** 0.003357
- **Hyperparameter trials:** 15 per model (Optuna TPE)

**Why 2019-2021 instead of 2022+:** The original plan reserved years 2022+ as a holdout, but under the K=2 prediction horizon (target = closes within t+1..t+2), prediction points from 2022 require outcome data through 2024. The HCRIS panel ends at 2023, yielding zero labelable rows for 2022+. The latest fully-labelable year is 2021. We therefore carve 2019-2021 as the one-time holdout and re-select all hyperparameters on <=2017 folds so the holdout never influenced model development.

**Caveat on small positive count:** With only 33 positives in the holdout, all point estimates carry wide uncertainty. PR-AUC and AUROC are reported as point estimates with this explicit limitation stated.

---

## 2. Holdout Results

| Model | Holdout PR-AUC | Holdout AUROC | Holdout Brier | Lift @5% | Lift over base | N | Pos | Base rate |
|-------|----------------|---------------|---------------|----------|-----------------|---|-----|-----------|
| Discrete-time hazard (survival) | 0.0064 | 0.7728 | 0.002789 | 1.8 | 2.3x | 11838 | 33 | 0.002788 |
| XGBoost (gradient-boosted trees) | 0.0091 | 0.8037 | 0.002850 | 2.4 | 3.3x | 11838 | 33 | 0.002788 |
| L2-penalized logistic | 0.0090 | 0.8272 | 0.002777 | 3.6 | 3.2x | 11838 | 33 | 0.002788 |

**Interpretation:** PR-AUC is the primary metric. A model that predicts the base rate for every row achieves PR-AUC = base rate. The 'lift over base' column shows how many times better than random the model performs.

---

## 3. Literature Benchmark

| Study | Model | Validation | Base rate | Primary metric | Result | Comparable? |
|-------|-------|------------|-----------|----------------|--------|-------------|
| **This study** | XGBoost / Discrete-hazard | **Temporal** holdout 2019-2021 | ~0.0028 (K=2) | **PR-AUC** | 0.0091 | — |
| **This study** | All models | Temporal CV (<=2017) | ~0.0034 | **PR-AUC** | 0.0432 | — |
| Malone, Pink & Holmes 2024 | Probit | **Random** split | 0.007 (closure) | AUROC | 0.87 | No (different split, horizon, base rate) |
| Holmes, Kaufman & Pink 2017 | Probit (FDI) | Development+val | — | C-statistic | 0.74 | Partially |

**Key differences from published models:**

1. **Temporal vs random validation:** Malone 2024 uses a random train/test split, which leaks future information. Our temporal validation is stricter and yields lower but more honest metrics.
2. **PR-AUC vs AUROC:** At a 0.28% base rate, AUROC inflates apparent performance (a model that ranks positives above most negatives can have high AUROC but near-zero PPV). Malone 2024 reports AUROC 0.87 but no PR-AUC or Brier score.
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
| ownership_category | Public | 2677 | 5 | 0.001868 | 0.008183 | 0.006315 | 0.001914 | 1.0000 |
| bed_size_tier | Small (<=25) | 4709 | 17 | 0.003610 | 0.009276 | 0.005666 | 0.003633 | 1.0000 |
| census_region | West | 2166 | 0 | 0.000000 | 0.005259 | 0.005259 | 0.000052 | nan |
| payer_mix_quartile | Q4 (high) | 2937 | 13 | 0.004426 | 0.008413 | 0.003987 | 0.004415 | 1.0000 |
| payer_mix_quartile | Q3 | 2937 | 8 | 0.002724 | 0.006437 | 0.003713 | 0.002747 | 1.0000 |
| census_region | South | 4732 | 12 | 0.002536 | 0.006188 | 0.003652 | 0.002551 | 1.0000 |
| census_region | Territory | 102 | 0 | 0.000000 | 0.003323 | 0.003323 | 0.000023 | nan |
| payer_mix_quartile | Q2 | 2937 | 9 | 0.003064 | 0.006304 | 0.003239 | 0.003059 | 1.0000 |

### XGBoost (gradient-boosted trees)

| Slice | Value | N | Pos | Base rate | Pred mean | Calib gap | Brier | FNR@0.05 |
|-------|-------|---|-----|-----------|-----------|-----------|-------|----------|
| bed_size_tier | Small (<=25) | 4709 | 17 | 0.003610 | 0.013325 | 0.009715 | 0.003741 | 0.9412 |
| ownership_category | Public | 2677 | 5 | 0.001868 | 0.011340 | 0.009473 | 0.001986 | 0.8000 |
| payer_mix_quartile | Q4 (high) | 2937 | 13 | 0.004426 | 0.012832 | 0.008405 | 0.004528 | 0.9231 |
| census_region | South | 4732 | 12 | 0.002536 | 0.010514 | 0.007978 | 0.002671 | 0.9167 |
| census_region | West | 2166 | 0 | 0.000000 | 0.007142 | 0.007142 | 0.000097 | nan |
| payer_mix_quartile | Q3 | 2937 | 8 | 0.002724 | 0.009364 | 0.006640 | 0.002820 | 1.0000 |
| payer_mix_quartile | Q2 | 2937 | 9 | 0.003064 | 0.009603 | 0.006539 | 0.003083 | 0.8889 |
| ownership_category | Nonprofit | 5311 | 18 | 0.003389 | 0.009848 | 0.006458 | 0.003461 | 1.0000 |

### L2-penalized logistic

| Slice | Value | N | Pos | Base rate | Pred mean | Calib gap | Brier | FNR@0.05 |
|-------|-------|---|-----|-----------|-----------|-----------|-------|----------|
| bed_size_tier | Small (<=25) | 4709 | 17 | 0.003610 | 0.008461 | 0.004850 | 0.003619 | 1.0000 |
| ownership_category | Public | 2677 | 5 | 0.001868 | 0.006438 | 0.004570 | 0.001885 | 1.0000 |
| census_region | West | 2166 | 0 | 0.000000 | 0.003919 | 0.003919 | 0.000040 | nan |
| payer_mix_quartile | Q4 (high) | 2937 | 13 | 0.004426 | 0.007722 | 0.003296 | 0.004415 | 1.0000 |
| census_region | South | 4732 | 12 | 0.002536 | 0.005608 | 0.003072 | 0.002554 | 1.0000 |
| census_region | Territory | 102 | 0 | 0.000000 | 0.002502 | 0.002502 | 0.000014 | nan |
| payer_mix_quartile | Q3 | 2937 | 8 | 0.002724 | 0.005205 | 0.002481 | 0.002734 | 1.0000 |
| ownership_category | Nonprofit | 5311 | 18 | 0.003389 | 0.005710 | 0.002321 | 0.003376 | 1.0000 |

**Note:** With only 33 positives in the holdout, per-slice metrics are extremely noisy. These slices are presented for completeness and transparency, not for definitive conclusions about disparate performance.

---

## 5. Decision / Cost-Benefit Analysis

![Decision Curve](figures/decision_curve.png)

Operational outcomes at key flagging thresholds (calibrated probabilities):

### Discrete-time hazard (survival)

| Threshold | Flagged | TP | FP | FN | Sensitivity | Review burden | Base rate |
|-----------|---------|----|----|----|-------------|--------------|-----------|
| 0.005 | 5632 | 30 | 5602 | 3 | 0.9091 | 47.6% | 0.002788 |
| 0.010 | 4753 | 30 | 4723 | 3 | 0.9091 | 40.2% | 0.002788 |
| 0.020 | 6 | 0 | 6 | 33 | 0.0000 | 0.1% | 0.002788 |
| 0.050 | 6 | 0 | 6 | 33 | 0.0000 | 0.1% | 0.002788 |

### XGBoost (gradient-boosted trees)

| Threshold | Flagged | TP | FP | FN | Sensitivity | Review burden | Base rate |
|-----------|---------|----|----|----|-------------|--------------|-----------|
| 0.005 | 7316 | 33 | 7283 | 0 | 1.0000 | 61.8% | 0.002788 |
| 0.010 | 2638 | 22 | 2616 | 11 | 0.6667 | 22.3% | 0.002788 |
| 0.020 | 1102 | 10 | 1092 | 23 | 0.3030 | 9.3% | 0.002788 |
| 0.050 | 142 | 2 | 140 | 31 | 0.0606 | 1.2% | 0.002788 |

### L2-penalized logistic

| Threshold | Flagged | TP | FP | FN | Sensitivity | Review burden | Base rate |
|-----------|---------|----|----|----|-------------|--------------|-----------|
| 0.005 | 4561 | 30 | 4531 | 3 | 0.9091 | 38.5% | 0.002788 |
| 0.010 | 2234 | 24 | 2210 | 9 | 0.7273 | 18.9% | 0.002788 |
| 0.020 | 0 | 0 | 0 | 33 | 0.0000 | 0.0% | 0.002788 |
| 0.050 | 0 | 0 | 0 | 33 | 0.0000 | 0.0% | 0.002788 |

**Cost framing:** A missed rural hospital closure means loss of local healthcare access for an entire community. A false alarm means an unnecessary financial review (~hours of staff time). At a conservative 50:1 cost ratio, the operational threshold should be set very low (flag broadly, review cheaply).

---

## 6. Best Hyperparameters (selected on <=2017 folds)

### Discrete-time hazard (survival)
Best CV PR-AUC (<=2017 folds): **0.0266**

- `C`: `0.100789`

### XGBoost (gradient-boosted trees)
Best CV PR-AUC (<=2017 folds): **0.0432**

- `n_estimators`: `259`
- `max_depth`: `8`
- `learning_rate`: `0.007183`
- `subsample`: `0.572752`
- `colsample_bytree`: `0.416925`
- `min_child_weight`: `7`
- `reg_alpha`: `1.943386`
- `reg_lambda`: `2.713490`
- `gamma`: `4.143688`

### L2-penalized logistic
Best CV PR-AUC (<=2017 folds): **0.0263**

- `C`: `70.418303`

---

## 7. Evaluator Sign-Off

- [x] **Holdout never influenced development** — Hyperparameters selected on <=2017 folds; holdout rows never used for training or tuning.
- [x] **No random k-fold** — All validation is temporal (forward-chaining).
- [x] **Base rate stated everywhere** — Holdout base rate = 0.002788.
- [x] **PR-AUC is primary** — AUROC secondary, Brier + reliability reported.
- [x] **Fairness slices present** — Region, ownership, size, payer mix.
- [x] **Decision/cost framing** — Net-benefit curves + operational threshold table.
- [x] **Literature benchmark** — Compared to Malone 2024 and Holmes 2017 with honest caveats.
- [x] **Small-sample caveat stated** — 33 positives in holdout; wide uncertainty on all point estimates.

---

*Generated by `run_phase5_evaluation.py`. Fully reproducible from the committed script.*