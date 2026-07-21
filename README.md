# Rural Hospital Closure-Risk Prediction

<!-- Replace USERNAME with your GitHub handle after pushing (see GITHUB_SETUP.md) -->
[![CI](https://github.com/USERNAME/rural-hospital-distress/actions/workflows/ci.yml/badge.svg)](https://github.com/USERNAME/rural-hospital-distress/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11-blue.svg)
![Tests](https://img.shields.io/badge/tests-120%20passing-brightgreen.svg)
![Code style](https://img.shields.io/badge/lint-ruff-000000.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

My master's capstone. It predicts 1-to-2-year-ahead closure or conversion risk for
U.S. rural hospitals using only public CMS cost-report financials.

The headline result is a negative one, and I report it on purpose. In temporal
cross-validation the models find real signal: XGBoost reaches PR-AUC 0.131 at a 0.16%
base rate, roughly 80 times the base rate. On a held-out 2019-2021 period they do not
hold up. None of the six hospitals that actually closed are flagged, and XGBoost falls
to chance (AUROC 0.50). I ran a follow-up experiment to understand why. On a pre-COVID
hold-out (2017-2018) the models partially recover, which points to pandemic relief
funding breaking the 2019-2021 distress-to-closure link rather than a flaw in the
features or the method. That pre-COVID window is also an easier test (higher base rate,
more positive cases), and I say so in the [writeup](WRITEUP.md).

<p align="center">
  <img src="reports/figures/eda/04_events_over_time.png" width="70%" alt="Rural hospital closures by year"><br>
  <em>Rural hospital closures and conversions by year: 176 Sheps-listed events matched into
  the panel (2005-2026). 133 fall inside the modelable window, a 0.15% base rate across
  roughly 90,000 hospital-years.</em>
</p>

---

## Live demo

Interactive risk dashboard: `https://USERNAME.github.io/rural-hospital-distress/`
(enable GitHub Pages from `/docs`, then paste the link here; see [GITHUB_SETUP.md](GITHUB_SETUP.md))

The dashboard ranks hospital-years by calibrated closure risk and shows the top SHAP
drivers for each hospital. It prints the base rate next to every score so a 2% risk is
not mistaken for a confident prediction.

<p align="center">
  <img src="docs/dashboard_demo.gif" width="82%" alt="Scrolling preview of the closure-risk dashboard">
</p>

---

## Results

Cross-validation, 1997-2018, forward-chaining temporal folds:

| Model | PR-AUC | Base rate | Lift |
|---|---|---|---|
| XGBoost | 0.131 | 0.16% | ~80x |
| L2-penalized logistic | 0.037 | 0.16% | ~22x |
| Discrete-time hazard | 0.022 | 0.16% | ~13x |

A LightGBM variant was also tuned on the same temporal folds during development
(best CV PR-AUC 0.084 vs 0.119 for XGBoost in that search) and was not carried
forward to the hold-out; its CV artifacts remain in `reports/modeling/`.

One-time hold-out, 2019-2021: every model misses. Zero of six closures flagged at any
threshold; XGBoost AUROC 0.50. Why this happened is the subject of the
[writeup](WRITEUP.md).

Pre-COVID hold-out, 2017-2018: partial recovery (AUROC 0.73, XGBoost PR-AUC 0.07, about
20x lift). This is also an easier test than the COVID window, with a higher base rate and
more positive cases, so part of the recovery reflects the easier task.

---

## How I validated it

The published models I compared against (Holmes 2017; Malone 2024) report AUROC up to
0.87, but on random train/test splits and with proprietary claims data. A random split
lets a model train on later years and test on earlier ones, and a hospital's final,
incomplete cost report can leak its own closure. I built the pipeline to rule both out:

- **Temporal validation.** Forward-chaining expanding-window cross-validation, with a
  single untouched 2019-2021 hold-out. Hyperparameters were chosen only on data through
  2018, asserted in code.
- **A t-1 settlement lag.** To predict years t+1 and t+2, the model only sees financial
  data fully settled through t-1, so missing recent paperwork cannot become a predictor.
- **A leakage audit.** Ten checks (L1-L10) in [LEAKAGE.md](LEAKAGE.md), with the lag logic
  unit-tested in [`tests/test_feature_lag.py`](tests/test_feature_lag.py).
- **Metrics for a rare event.** PR-AUC as the primary metric (not AUROC), the base rate
  quoted next to every number, and isotonic calibration with Brier scores.

When the model fails on the hold-out, that failure is informative rather than an artifact
of a leaky setup.

---

## Where to look in the repo

| Topic | File |
|---|---|
| Leakage-safe feature engineering | [`LEAKAGE.md`](LEAKAGE.md), [`src/features/build_panel.py`](src/features/build_panel.py) |
| Temporal cross-validation | [`src/modeling/temporal_cv.py`](src/modeling/temporal_cv.py) |
| Rare-event metrics | [`src/modeling/metrics_ext.py`](src/modeling/metrics_ext.py) |
| Probability calibration | [`src/modeling/calibration.py`](src/modeling/calibration.py) |
| Interpretability (SHAP, PDP) | [`src/interpretability/explain.py`](src/interpretability/explain.py) |
| Fairness slices | [`src/evaluation/fairness.py`](src/evaluation/fairness.py) |
| Entity resolution (CCN crosswalk) | [`src/data/entity_resolution.py`](src/data/entity_resolution.py) |
| Write-up of the result | [`WRITEUP.md`](WRITEUP.md) |
| Paper, model card, brief | [`reports/`](reports/) |

---

## Selected figures

<p align="center">
  <img src="reports/modeling/figures/shap_summary.png" width="48%" alt="SHAP summary">
  <img src="reports/modeling/figures/reliability_curves.png" width="48%" alt="Reliability curves"><br>
  <em>Left: SHAP drivers. Operating margin and occupancy rate lead, which matches the
  rural-distress literature. Right: calibration after isotonic regression.</em>
</p>

<p align="center">
  <img src="reports/modeling/figures/decision_curve.png" width="48%" alt="Decision curve">
  <img src="reports/modeling/figures/fairness_census_region.png" width="48%" alt="Fairness by region"><br>
  <em>Left: decision-curve analysis for the screening trade-off. Right: performance by
  Census region, read cautiously given the small number of positive cases.</em>
</p>

---

## Methods in brief

- **Unit of analysis:** hospital-year, rural hospitals only. 89,912 modelable rows,
  1997-2021, 133 closure or conversion events.
- **Features:** 11-16 financial and facility variables from HCRIS (operating margin,
  occupancy, payer mix, beds, discharges, a liquidity proxy, ownership), all lagged to t-1.
- **Target:** closes or converts within t+1 to t+2 (K=2), plus a time-to-event framing.
- **Models:** discrete-time hazard, XGBoost, L2-penalized logistic. Optuna tuning on mean
  PR-AUC across temporal folds, isotonic calibration.
- **Evaluation:** PR-AUC, AUROC, Brier, lift, decision curves, fairness slices, plus
  pre-COVID and K=1 sensitivity experiments.

Full detail: [paper](reports/paper.md), [model card](reports/model_card.md), and the
design rationale in [DECISIONS.md](DECISIONS.md).

---

## Reproduce it

```bash
# Python 3.11
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .

make all      # data -> features -> train -> evaluate -> explain -> dashboard -> sensitivity
make test     # 120 tests (the heavy-stack tests skip until models are trained)
```

Individual stages: `make data`, `make features`, `make train`, `make evaluate`,
`make explain`, `make dashboard`, `make sensitivity`. Fixed `SEED = 42`, pinned
`requirements-lock.txt`, cached idempotent downloads.

---

## Repository layout

```
src/        Library code: data, features, modeling, evaluation, interpretability, scoring
scripts/    Pipeline entry points (run via make targets)
tests/      120 tests, including the leakage and temporal-boundary checks
reports/    Paper, model card, executive brief, figures, CV and hold-out results
docs/       Static dashboard served by GitHub Pages
LEAKAGE.md  Leakage audit (L1-L10)    DECISIONS.md  Design rationale    WRITEUP.md  Write-up
```

---

## Data sources

Both public. No PII beyond public records.

- **HCRIS:** CMS Healthcare Cost Report Information System (financials, 1996-2024), via the
  sacarny.com processed panel.
- **UNC Sheps Center:** Rural Hospital Closures database (about 197 closures and
  conversions since 2005), the outcome label.

## A note on identifiers

Prediction files and the dashboard are keyed by CMS Certification Number (CCN),
a public identifier. All scores are historical study outputs (1997-2021) from a
model this project shows does not generalize across the COVID policy shock. They
are published for reproducibility and should not be read as statements about any
hospital's current condition. See the [model card](reports/model_card.md) for
intended and out-of-scope uses.

## License

[MIT](LICENSE). The data remains the property of its public sources (CMS, UNC Sheps Center,
sacarny.com).
