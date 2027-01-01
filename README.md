# Rural Hospital Closure-Risk Prediction

[![CI](https://github.com/CCallahan308/rural-hospital-distress/actions/workflows/ci.yml/badge.svg)](https://github.com/CCallahan308/rural-hospital-distress/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11-blue.svg)
![Tests](https://img.shields.io/badge/tests-184%20passing-brightgreen.svg)
![Code style](https://img.shields.io/badge/lint-ruff-000000.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

My master's capstone. It predicts 1-to-2-year-ahead closure or conversion risk for
U.S. rural hospitals using only public CMS cost-report financials.

> **Correction, 1 January 2027.** Every result published here before this date was wrong,
> because many closures were attached to the wrong hospital. Of the 194 hospital numbers
> assigned, only 123 belong to a hospital in the closure's own city, according to
> Medicare's facility file. The closures have been matched again, and the models have been
> trained and scored again. Earlier figures survive only where they are labelled as such.
> Details: [DECISIONS.md](DECISIONS.md), 2027-01-01.

### The models rank closures well above chance, and far from perfectly.

On the 2019-2021 hold-out, where 0.28% of hospital-years are followed by a closure, all
three models reach a raw AUROC of about 0.82. The tenth of hospital-years they rank as
riskiest contains 10 to 13 of the 33 positives. The best PR-AUC is 0.016, which is 5.7
times the base rate. That can help decide whom to look at first. It cannot say which
hospital will close.

### Two defects this project published first

**Calibration (found July 2026).** The first hold-out result was an AUROC of exactly 0.50,
and I explained it as COVID relief funding severing the distress-to-closure link. The real
cause was an isotonic calibrator fit on each model's in-sample training predictions. It
collapsed to a step function that sent 11,759 of 11,760 hold-out rows to exactly 0.0. I
fixed the main pipeline, called it closed, and then found the same defect still live in
`scripts/run_sensitivity.py`. The lesson: *a metric sitting at exactly 0.500 is a bug
report, not a finding.*

**Labels (found January 2027).** Names were matched to hospital numbers by similarity and
by a hand-entered list, and nothing checked either against an address. Matches now have to
agree with the city in Medicare's facility file:

| | Before | Now |
|---|---|---|
| Closures on the Sheps list | 197 | 198 |
| Given a hospital number | 194 | 186 |
| Number belongs to a hospital in the closure's city | 123 | 186 |
| Left unmatched, with a written reason | 3 | 12 |

Three more defects came to light while fixing this, and are fixed too: a closed hospital's
last years were dropped from the labels because it filed no later reports, the last
training year shared closures with the hold-out, and two lookup tables (state by hospital
number, ownership by control code) were wrong.

**Data provenance.** Financial features come from the CMS Healthcare Cost Report
Information System (HCRIS), 1996-2024, via the sacarny.com processed panel. Closure and
conversion labels come from the UNC Sheps Center Rural Hospital Closures database, matched to
hospital numbers with the CMS Provider of Services file. All sources are public; no proprietary claims data and no PII beyond public records are used.
Full detail in [Data sources](#data-sources).

<p align="center">
  <img src="reports/figures/eda/04_events_over_time.png" width="70%" alt="Rural hospital closures by year"><br>
  <em>Rural hospital closures and conversions by year: 185 Sheps-listed events matched into
  the panel (2005-2026). In the modelable window of 89,989 hospital-years, 309 are followed
  by one of them within two years, a 0.343% base rate. Sheps classifies each event as <code>complete</code> (facility closed)
  or <code>converted</code> (stopped inpatient care, kept some outpatient or emergency
  service). The model treats both as the positive class, since both mean loss of inpatient
  access; the distinction is preserved in the <code>closure_type</code> column
  (<a href="reports/data_dictionary.md">data dictionary</a>).</em>
</p>

---

## Published evaluation report

**https://ccallahan308.github.io/rural-hospital-distress/**

A ~28 KB static HTML page, no JavaScript and no external requests beyond a webfont.
Six numbered sections:

1. **Calibration integrity** — computed first, and it will refuse to be quiet. The page
   renders a failure banner if any model's calibration map has collapsed, because every
   metric below it would then be measuring the calibrator instead of the model.
2. **Hold-out performance** — per model, with the base rate stated. Any AUROC within
   0.001 of 0.5000 is flagged rather than reported, since that is what a constant
   predictor returns.
3. **Where the real closures ranked** — the 33 hospital-years followed by a closure and
   their position in each model's ordering. This is the question a summary metric cannot
   answer.
4. **Score distribution** — log-scaled counts, so one spike does not flatten the shape.
5. **Diagnostics** — SHAP, reliability, decision curve, and three fairness slices.
6. **How to read this** — sample size, policy shock, scope, identifiers.

It is a report, not an interactive tool: no search, no filtering, no per-hospital
drill-down. Regenerate with `python run.py dashboard`
([`src/scoring/dashboard.py`](src/scoring/dashboard.py)), which also refreshes
`docs/images/`.

---

## Results

### The cohorts, first

Every number below divides out of this table. The base rate changes with the window, so
quoting a lift without saying which window it came from is meaningless.

| Window | Purpose | Hospital-years | Events | Base rate |
|---|---|---|---|---|
| 1998-2017 | Temporal CV (training + tuning) | 74,172 | 249 | 0.336% |
| 2018 | Left out: its closures overlap the hold-out's | 3,979 | 27 | 0.679% |
| 2019-2021 | Primary hold-out | 11,838 | 33 | 0.279% |
| **1998-2021** | **Full modelable panel** | **89,989** | **309** | **0.343%** |
| 2017-2018 | Pre-COVID hold-out (sensitivity, overlaps the rows above) | 7,971 | 53 | 0.665% |

An event is a hospital-year followed by a closure within two years, so one closure can
count twice: the 33 hold-out events come from 27 hospitals. The first three rows sum to the
fourth. Source: [`reports/findings.json`](reports/findings.json).

### Cross-validation, 1998-2017, forward-chaining temporal folds

Mean PR-AUC of the best of 15 hyperparameter trials, on raw scores.

| Model | PR-AUC | Lift over the 0.336% training base rate |
|---|---|---|
| XGBoost | 0.043 | 12.9x |
| Discrete-time hazard | 0.027 | 7.9x |
| L2-penalized logistic | 0.026 | 7.8x |

A LightGBM variant was tuned during development, on the old labels, and was not carried
forward to the hold-out.

### Primary hold-out, 2019-2021

11,838 hospital-years, 33 positives, base rate 0.279%. Models were trained through 2017.

| Model | Scores | AUROC | PR-AUC | Lift | Distinct values |
|---|---|---|---|---|---|
| XGBoost | raw | 0.822 | **0.0160** | 5.7x | 11,813 |
| | calibrated | 0.804 | 0.0091 | 3.3x | 23 |
| L2-penalized logistic | raw | **0.828** | 0.0119 | 4.3x | 11,836 |
| | calibrated | 0.827 | 0.0090 | 3.2x | 19 |
| Discrete-time hazard | raw | 0.822 | 0.0122 | 4.4x | 11,836 |
| | calibrated | 0.773 | 0.0064 | 2.3x | 12 |

How many of the 33 positives each model ranks near the top, on raw scores:

| Model | Top 1% | Top 5% | Top 10% | Top 20% | Best three ranks |
|---|---|---|---|---|---|
| XGBoost | 2 | 7 | 10 | 20 | 6, 34, 143 |
| L2-penalized logistic | 2 | 8 | 12 | 24 | 44, 83, 140 |
| Discrete-time hazard | 2 | 10 | 13 | 22 | 60, 106, 130 |

Read these with three limits in mind:

- **They are imprecise.** Resampling hospitals (a one-off check, not in the pipeline) gives a 95% range of 0.77 to 0.88 for
  XGBoost's raw AUROC, and 0.006 to 0.063 for its PR-AUC. The three models cannot be told
  apart.
- **The hold-out has been scored more than once.** It was scored with the old labels, and
  again after they were corrected. Leaving 2018 out of training was decided after the first
  scoring, and it lowers the scores.
- **The probabilities are too high.** Calibrated chances average 1.8 to 3.3 times the rate
  that occurred. Use raw scores for ranking, and do not read any score as a chance of
  closing.

#### The calibration defect, as measured in July 2026

Same trained XGBoost model and same 11,760 rows, with the old labels and six positives.
Only the calibrator changed. The comparison shows what the calibrator did, not how well the
model predicts.

| Calibrator | AUROC | PR-AUC | Distinct values |
|---|---|---|---|
| Isotonic, fit **in-sample** (the defect) | 0.5000 | 0.0005 | 2 |
| None (raw scores) | 0.8425 | 0.0331 | 11,729 |
| Isotonic, fit **out-of-fold** (the fix) | 0.8669 | 0.0223 | 24 |

AUROC rises in the last row although a monotone map adds no skill. It ties scores into
blocks, and AUROC gives half credit for a tied pair.

### Sensitivity experiments

Best of three models per column, on calibrated scores.

| Experiment | Window | Positives | Base rate | AUROC | PR-AUC | Lift |
|---|---|---|---|---|---|---|
| Primary hold-out | 2019-2021 | 33 | 0.279% | 0.827 | 0.0091 | 3.3x |
| Pre-COVID hold-out | 2017-2018 | 53 | 0.665% | 0.808 | 0.0339 | 5.1x |
| One-year horizon (K=1) | 2019-2022 | 27 | 0.168% | 0.849 | 0.0067 | 4.0x |

The earlier claim that the models work before the pandemic and fail during it has no
support in the corrected results: AUROC is similar in both windows. In the K=1 run the
hazard model's calibration flattened its ranking, so that model is left out. Detail in
[`reports/modeling/sensitivity/comparison_report.md`](reports/modeling/sensitivity/comparison_report.md).

---

## How I validated it

The published models I compared against (Holmes 2017; Malone 2024) report AUROC up to
0.87, but on random train/test splits and with proprietary claims data. A random split
lets a model train on later years and test on earlier ones, and a hospital's final,
incomplete cost report can leak its own closure. I built the pipeline to rule both out:

- **Temporal validation.** Forward-chaining expanding-window cross-validation, with a
  2019-2021 hold-out. Hyperparameters were chosen only on data through 2017, asserted in
  code. 2018 is left out, because a closure in 2020 would otherwise sit on both sides.
- **A t-1 settlement lag.** To predict years t+1 and t+2, the model only sees financial
  data fully settled through t-1, so missing recent paperwork cannot become a predictor.
- **Label checks.** The crosswalk fails to build if a closure's hospital number is in
  another city or is used twice, and a test checks that matched hospitals stopped reporting.
- **A leakage audit.** Eleven checks (L1-L11) in [LEAKAGE.md](LEAKAGE.md), with the lag logic
  unit-tested in [`tests/test_feature_lag.py`](tests/test_feature_lag.py).
- **Metrics for a rare event.** PR-AUC as the primary metric (not AUROC), the base rate
  quoted next to every number, and isotonic calibration with Brier scores.
- **A calibration guard, in two layers.** Isotonic regression fit on in-sample
  predictions silently destroyed the model's ranking here, and the resulting AUROC of
  exactly 0.50 was mistaken for a finding for months.
  [`assert_calibration_not_degenerate`](src/modeling/calibration.py) fails the run if a
  calibrator collapses, and calibrators are fit on out-of-fold predictions only. That
  behavioural guard was not enough on its own: it only fires on code paths that actually
  execute, and the sensitivity script kept the defect for two days after the "fix"
  because nobody had run it. So there is a second, static layer.
  [`tests/test_no_in_sample_calibration.py`](tests/test_no_in_sample_calibration.py)
  parses each pipeline script and rejects any `.fit()` handed a model's own predictions,
  including through an intermediate variable, which is the form the real bug took. It
  carries its own negative controls, so neutering the check fails the suite.

Ruling out feature leakage was necessary but not sufficient. The features were leakage-free
the whole time and the conclusions were still wrong, because nothing checked the
post-processing or the labels.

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
  <em>Left: SHAP drivers. Occupancy rate and operating margin lead, which matches the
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

- **Unit of analysis:** hospital-year, non-federal hospitals with 150 beds or fewer, which stands
  in for "rural", plus every hospital on the closure list. 89,989 modelable rows,
  1998-2021, 309 followed by a closure or conversion.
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

## A second, smaller study in this repo

About a third of the source tree belongs to a related but separate piece of work, and it
is worth naming so the file listing is not confusing. Alongside the closure model I built
a **CAH quality benchmarking** pipeline: it matches any Critical Access Hospital to its 50
most-similar peers nationally (standardized-distance matching on occupancy, operating
margin, payer mix, ownership, Census region) and renders a two-page profile PDF comparing
CMS quality measures against that peer group.

Its results predate the January 2027 correction and have not been recomputed. It does not use
the closure matches, but it does use the ownership and region lookups.

It shares the HCRIS panel with the closure model but is a different problem — cross-sectional
regression, not rare-event temporal prediction — so it is evaluated separately.

**It also produced a second negative result.** The regression predicting a hospital's
Hybrid_HWR readmission rate from its financial profile is weak: test R² of 0.031 for
XGBoost, 0.011 for elasticnet. Financial structure does not predict readmission
performance in this data. The *benchmarking* is useful; the *prediction* is not, and the
report says so.

| What | Where |
|---|---|
| Peer matching | [`src/profiles/peer_matching.py`](src/profiles/peer_matching.py), [`tests/test_peer_matching.py`](tests/test_peer_matching.py) |
| Profile PDF rendering | [`src/profiles/pdf_builder.py`](src/profiles/pdf_builder.py), [`narrative.py`](src/profiles/narrative.py) |
| Quality panel construction | [`src/features/build_cah_quality_panel.py`](src/features/build_cah_quality_panel.py) |
| Regression results (the weak ones) | [`reports/quality/modeling_report.md`](reports/quality/modeling_report.md) |
| Three sample profiles | [`reports/profiles/`](reports/profiles/) |
| Coverage caveat: only 80% of CAHs report | [`reports/REPRESENTATIVENESS_REVIEW.md`](reports/REPRESENTATIVENESS_REVIEW.md) |

Build it with `python run.py quality`.

---

## Reproduce it

```bash
git clone https://github.com/CCallahan308/rural-hospital-distress.git
cd rural-hospital-distress

# Python 3.11
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .

ruff check .          # lint
python run.py test    # 184 passed / 5 skipped with data built; 164 / 25 on a fresh clone
python run.py all     # data -> crosswalk -> features -> train -> evaluate -> explain -> dashboard -> sensitivity
```

`run.py` is a dependency-ordered task runner with no third-party dependencies, so the
pipeline runs identically on Windows, macOS, and Linux. `python run.py --list` prints
every target; `--dry-run` prints the commands without executing them. The `Makefile` is
kept as a thin alias for the same targets, so `make all` and `python run.py all` do the
same work on platforms that have GNU make. Windows does not, which is why `run.py` is
the documented path.

Individual stages: `python run.py data`, `crosswalk`, `features`, `train`,
`evaluate`, `explain`, `sensitivity`, `findings`, `dashboard`. Fixed `SEED = 42`, pinned requirements, cached idempotent
downloads.

Install from `requirements.txt`, not `requirements-lock.txt`. Both are fully pinned, but
the lockfile does not yet capture the complete transitive closure (see the regeneration
note at the top of that file).

**On the test count.** Three numbers, all measured, and they differ for reasons worth
stating rather than hiding:

| Environment | Result |
|---|---|
| Full install + built closure data (`python run.py data crosswalk features`) | **184 passed**, 5 skipped |
| Full install, fresh clone, no data | 164 passed, 25 skipped |
| **CI** — lightweight stack, fresh clone, no data | **144 passed, 25 skipped** |

The 5 skips in the first row need the CMS quality file used by the second study, which was
not available for that run.

Two independent things shrink the number, and neither is a failure:

1. **No `xgboost` in CI.** The workflow installs only the lightweight core from
   [`requirements-ci.txt`](requirements-ci.txt) so runs finish in ~30 seconds.
   `tests/test_quality_modeling.py` (21 tests) is skipped at the module level by
   `pytest.importorskip("xgboost")` and is never collected there.
2. **No data in a fresh clone.** `data/` is gitignored — the HCRIS panel is multi-GB and
   regenerable. The tests that read the built crosswalk, quality panel, or trained
   model bundles skip themselves and say so. Run `-ra` (CI does) and every skip prints
   its reason.

So a green CI run reads `144 passed, 25 skipped`, and every skip names what it wants.

The `tests-184` badge is a static shields.io image — nothing derives it from a run, so
treat it as a claim to verify rather than as evidence. The CI badge beside it is live.

---

## Repository layout

```
src/        Library code
  data/ features/ modeling/ evaluation/ interpretability/ scoring/   closure model
  profiles/                                                          CAH quality study
run.py      Cross-platform task runner (`python run.py --list`)
scripts/    Pipeline entry points (run via run.py targets)
notebooks/  Intentionally no notebooks — see notebooks/README.md for why
tests/      189 tests (data-dependent ones skip on a fresh clone), including the
            leakage, temporal-boundary, calibration, in-sample-fit, and
            task-runner checks
reports/    Paper, model card, executive brief, figures, hold-out and sensitivity results
  quality/ profiles/                                                 CAH quality study
docs/       Static dashboard served by GitHub Pages
LEAKAGE.md  Leakage audit (L1-L11)    DECISIONS.md  Design rationale    WRITEUP.md  Write-up
```

Not committed, regenerable by `make`: `data/` (multi-GB HCRIS), `models/*.joblib`, and
`reports/**/*.csv` prediction dumps.

---

## Data sources

All public. No PII beyond public records.

- **HCRIS:** CMS Healthcare Cost Report Information System (financials, 1996-2024), via the
  sacarny.com processed panel.
- **UNC Sheps Center:** Rural Hospital Closures database (about 200 closures and
  conversions since 2005), the outcome label.

- **CMS Provider of Services file:** each hospital number's name, city, and state, used to
  match closures to hospital numbers.

## A note on identifiers

The report is keyed by CMS Certification Number (CCN), a public identifier. The
per-hospital-year prediction CSVs are **not** committed — they are regenerable via
`python run.py evaluate` and are excluded by `.gitignore`, so the only scores a visitor sees are
the ones rendered in `docs/index.html`.

All scores are historical study outputs covering 2019-2021 and are published for
reproducibility. They are not assessments of any facility's current condition, and they
should not be used to make decisions about any named hospital. See the
[model card](reports/model_card.md) for intended and out-of-scope uses.

## License

[MIT](LICENSE). The data remains the property of its public sources (CMS, UNC Sheps Center,
sacarny.com).

<!-- CODEGRAPH_START -->
## CodeGraph for AI coding agents

This repo is set up for [CodeGraph](https://github.com/colbymchenry/codegraph), a local code graph that Claude Code queries through MCP instead of running many searches and file reads. Once per machine run `npm i -g @colbymchenry/codegraph` and `codegraph telemetry off`, then `codegraph init` in this repo. The index stays in `.codegraph/`, which git ignores. `.mcp.json` starts the server with telemetry off.
<!-- CODEGRAPH_END -->
