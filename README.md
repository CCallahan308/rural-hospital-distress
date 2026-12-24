# Rural Hospital Closure-Risk Prediction

[![CI](https://github.com/CCallahan308/rural-hospital-distress/actions/workflows/ci.yml/badge.svg)](https://github.com/CCallahan308/rural-hospital-distress/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11-blue.svg)
![Tests](https://img.shields.io/badge/tests-156%20passing-brightgreen.svg)
![Code style](https://img.shields.io/badge/lint-ruff-000000.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

My master's capstone. It predicts 1-to-2-year-ahead closure or conversion risk for
U.S. rural hospitals using only public CMS cost-report financials.

> **Status, 29 July 2026.** I found a calibration defect in my own pipeline while
> reviewing this repo for publication. The fix and its regression tests are merged;
> the pipeline re-run that regenerates every downstream number is still in progress.
> Sections tagged **[pre-fix]** below carry numbers produced by the defective code and
> are labelled rather than deleted, because the before/after is the point. The
> [published report](https://ccallahan308.github.io/rural-hospital-distress/) will
> likewise show a red *degenerate calibration* banner until it is regenerated — that
> banner is the new guard working, not a rendering error.
>
> **Correction, 29 July.** My first fix was incomplete and I want that on the record.
> I repaired the calibration in the primary pipeline and in the hold-out evaluation, then
> reported the defect as closed. It was still live in `scripts/run_sensitivity.py`, which
> kept fitting isotonic on `model.predict_proba(X)` over its own training rows and kept
> producing pre-COVID numbers that looked plausible. Two lessons, and the second is the
> one I actually needed: a defect found in one code path should be searched for in every
> other path before being called fixed, and a unit test proving that a mistake *is* wrong
> is not the same as a guard proving no script *makes* it. The second guard now exists
> ([`tests/test_no_in_sample_calibration.py`](tests/test_no_in_sample_calibration.py)):
> it parses every pipeline script and fails the build if a calibrator is handed a model's
> own predictions, whether inlined or passed through a variable.

### The signal survives the hold-out. What broke was the calibration.

In temporal cross-validation XGBoost finds real signal against a 0.1625% base rate. On
the untouched 2019-2021 hold-out the result was AUROC 0.50 — exactly chance — and I
wrote that up as an honest negative result about COVID relief funding severing the
distress-to-closure link.

That conclusion was wrong, and finding out why is the more interesting result. The
isotonic calibrator was being fit on each model's **in-sample training predictions**.
XGBoost with `scale_pos_weight` separates its own training data almost perfectly, so
isotonic regression on those predictions collapses to a step function — the saved map
has 8 knots and 4 distinct outputs — which sends 11,759 of 11,760 hold-out rows to
exactly 0.0. AUROC 0.50 is what a near-constant predictor returns by definition. It was
never a statement about the model.

Refitting that calibrator on out-of-fold predictions, with the trained model and the
hold-out rows unchanged, moves the hold-out from **AUROC 0.500 to 0.867**. On raw
uncalibrated scores one of the six real closures ranks **6th of 11,760**.

The lesson I would rather have learned earlier: *a metric sitting at exactly 0.500 is a
bug report, not a finding.* The diagnosis lives in
[`src/modeling/calibration.py`](src/modeling/calibration.py), and
[`tests/test_calibration.py`](tests/test_calibration.py) now fails the build if any
calibrator flattens a ranking again.

**Data provenance.** Financial features come from the CMS Healthcare Cost Report
Information System (HCRIS), 1996-2024, via the sacarny.com processed panel. Closure and
conversion labels come from the UNC Sheps Center Rural Hospital Closures database. Both
sources are public; no proprietary claims data and no PII beyond public records are used.
Full detail in [Data sources](#data-sources).

<p align="center">
  <img src="reports/figures/eda/04_events_over_time.png" width="70%" alt="Rural hospital closures by year"><br>
  <em>Rural hospital closures and conversions by year: 176 Sheps-listed events matched into
  the panel (2005-2026). 133 fall inside the modelable window of 89,912 hospital-years, a
  0.148% base rate. Sheps classifies each event as <code>complete</code> (facility closed)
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
3. **Where the real closures ranked** — the six actual closures and their position in
   each model's ordering. This is the question a summary metric cannot answer.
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
| 1997-2018 | Temporal CV (training + tuning) | 78,152 | 127 | 0.1625% |
| 2019-2021 | Primary hold-out, touched once | 11,760 | 6 | 0.0510% |
| **1997-2021** | **Full modelable panel** | **89,912** | **133** | **0.148%** |
| 2017-2018 | Pre-COVID hold-out (sensitivity, overlaps CV) | 7,922 | 29 | 0.366% |

The first two rows sum to the third. The fourth is a separate re-split used only for the
sensitivity experiment. Source: [`reports/model_card.md`](reports/model_card.md) §Data and
[`reports/modeling/holdout_evaluation_report.md`](reports/modeling/holdout_evaluation_report.md) §1.

### Cross-validation, 1997-2018, forward-chaining temporal folds

**[pre-fix]** These were computed with the defective in-sample calibrator and
will change on re-run. Base rate 0.001625.

| Model | PR-AUC | Lift over base |
|---|---|---|
| XGBoost | 0.131 | 80.6x |
| L2-penalized logistic | 0.037 | 22.8x |
| Discrete-time hazard | 0.022 | 13.5x |

A LightGBM variant was also tuned on the same temporal folds during development
(best CV PR-AUC 0.084 vs 0.119 for XGBoost in that search) and was not carried
forward to the hold-out. Its search artifacts are under the `lightgbm` key in
[`reports/modeling/hparam_search_results.json`](reports/modeling/hparam_search_results.json).

### Primary hold-out, 2019-2021

Same trained XGBoost model, same 11,760 hold-out rows, only the calibrator changed:

| Calibrator | AUROC | PR-AUC | Lift over 0.0510% base | Distinct values |
|---|---|---|---|---|
| Isotonic, fit **in-sample** (the defect) | 0.5000 | 0.0005 | 1.0x | 2 |
| None (raw scores) | 0.8425 | 0.0331 | 64.9x | 11,729 |
| Isotonic, fit **out-of-fold** (the fix) | **0.8669** | **0.0223** | **43.7x** | 24 |

Where the six real closures rank under the fixed calibrator, out of 11,760:

| CCN | Year | Rank | Percentile |
|---|---|---|---|
| 170074 | 2019 | 6 | 99.95th |
| 340133 | 2021 | 57 | 99.5th |
| 490098 | 2019 | 134 | 98.9th |
| 140143 | 2021 | 1,546 | 86.9th |
| 160008 | 2020 | 1,546 | 86.9th |
| 390071 | 2021 | 3,224 | 72.6th |

Three of six inside the top 1.2%. Six positives is still a small evaluation set and none
of these point estimates are precise — but the model ranks, and the earlier claim that it
did not was an artifact.

#### Two things in that table look wrong. Both are real.

**"A monotone map cannot raise AUROC, so 0.8425 → 0.8669 must be a bug."** It can, and
this is the mechanism. AUROC scores a tied (positive, negative) pair as 0.5, not 0. On
raw scores the six closures rank 6, 105, 362, 2369, 2688, and 5598 — the last three sit
below thousands of negatives and earn ~0 credit on those pairs. Calibration ties them
into blocks, converting a large number of 0-credit pairs into 0.5-credit pairs. Net
AUROC rises. It is a genuine consequence of losing resolution, not a gain in skill,
which is exactly why PR-AUC is the primary metric here and PR-AUC *falls*.

**"Raw beats the calibrated version on your own primary metric, so why calibrate?"**
Correct, and worth being explicit about. Raw wins on ranking (PR-AUC 0.0331 vs 0.0223).
But raw XGBoost scores under `scale_pos_weight` are not probabilities: their mean is
0.0069 against a 0.00051 base rate, a 13.6x overstatement, and 22 hospital-years score
above 50% when one of them closed. Decision-curve analysis, any operating threshold, and
any sentence of the form "this hospital-year is at 2% risk" all require calibrated
output. The honest framing is that this project uses **raw scores for ranking and
calibrated scores for anything expressed as a probability**, and reports both.

Performance does drop from CV to hold-out (80.6x lift → 43.7x), and the hold-out base
rate is 3.2x lower, which accounts for part of that. Whether the remaining gap supports
the COVID-relief explanation is exactly what the re-run needs to re-establish.

### Pre-COVID hold-out, 2017-2018 (sensitivity experiment)

**[pre-fix]** Also produced by the defective calibrator, and for longer than the rest of
the pipeline: `run_sensitivity.py` was still fitting isotonic in-sample two days after I
reported the defect closed (see the correction at the top). It is now fixed and guarded.
Beyond recomputing, this experiment needs rethinking, because its whole purpose was to
explain a hold-out failure that turns out not to have happened.

Partial recovery: AUROC 0.728, best PR-AUC 0.072 against a 0.366% base rate, 19.5x lift.
Note the base rate is roughly 7x the primary hold-out's. This is a genuinely easier test —
more positives, denser signal — so part of the recovery reflects the easier task rather
than the policy explanation. Detail in
[`reports/modeling/sensitivity/comparison_report.md`](reports/modeling/sensitivity/comparison_report.md).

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

Ruling out leakage was necessary but not sufficient. The setup was leakage-free the whole
time and still produced a wrong conclusion, because nothing was checking that the
post-processing preserved what the model had learned.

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

## A second, smaller study in this repo

About a third of the source tree belongs to a related but separate piece of work, and it
is worth naming so the file listing is not confusing. Alongside the closure model I built
a **CAH quality benchmarking** pipeline: it matches any Critical Access Hospital to its 50
most-similar peers nationally (standardized-distance matching on occupancy, operating
margin, payer mix, ownership, Census region) and renders a two-page profile PDF comparing
CMS quality measures against that peer group.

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
python run.py test    # 156 with data built; 134 passed / 22 skipped on a fresh clone
python run.py all     # data -> features -> train -> evaluate -> explain -> dashboard -> sensitivity
```

`run.py` is a dependency-ordered task runner with no third-party dependencies, so the
pipeline runs identically on Windows, macOS, and Linux. `python run.py --list` prints
every target; `--dry-run` prints the commands without executing them. The `Makefile` is
kept as a thin alias for the same targets, so `make all` and `python run.py all` do the
same work on platforms that have GNU make. Windows does not, which is why `run.py` is
the documented path.

Individual stages: `python run.py data`, `features`, `train`, `evaluate`, `explain`,
`dashboard`, `sensitivity`. Fixed `SEED = 42`, pinned requirements, cached idempotent
downloads.

Install from `requirements.txt`, not `requirements-lock.txt`. Both are fully pinned, but
the lockfile does not yet capture the complete transitive closure (see the regeneration
note at the top of that file).

**On the test count.** Three numbers, all measured, and they differ for reasons worth
stating rather than hiding:

| Environment | Result |
|---|---|
| Full install + built data (`pip install -e .` then `python run.py data`) | **156 passed** |
| Full install, fresh clone, no data | 134 passed, 22 skipped |
| **CI** — lightweight stack, fresh clone, no data | **114 passed, 22 skipped** |

Two independent things shrink the number, and neither is a failure:

1. **No `xgboost` in CI.** The workflow installs only the lightweight core from
   [`requirements-ci.txt`](requirements-ci.txt) so runs finish in ~30 seconds.
   `tests/test_quality_modeling.py` (21 tests) is skipped at the module level by
   `pytest.importorskip("xgboost")` and is never collected there.
2. **No data in a fresh clone.** `data/` is gitignored — the HCRIS panel is multi-GB and
   regenerable. The 21 tests that read the built crosswalk, quality panel, or trained
   model bundles skip themselves and say so. Run `-ra` (CI does) and every skip prints
   its reason.

So a green CI run reads `114 passed, 22 skipped`, and every one of those 22 skips names
the artifact it wants. To see all 156, build the data first.

The `tests-156` badge is a static shields.io image — nothing derives it from a run, so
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
tests/      156 tests (data-dependent ones skip on a fresh clone), including the
            leakage, temporal-boundary, calibration, in-sample-fit, and
            task-runner checks
reports/    Paper, model card, executive brief, figures, hold-out and sensitivity results
  quality/ profiles/                                                 CAH quality study
docs/       Static dashboard served by GitHub Pages
LEAKAGE.md  Leakage audit (L1-L10)    DECISIONS.md  Design rationale    WRITEUP.md  Write-up
```

Not committed, regenerable by `make`: `data/` (multi-GB HCRIS), `models/*.joblib`, and
`reports/**/*.csv` prediction dumps.

---

## Data sources

Both public. No PII beyond public records.

- **HCRIS:** CMS Healthcare Cost Report Information System (financials, 1996-2024), via the
  sacarny.com processed panel.
- **UNC Sheps Center:** Rural Hospital Closures database (about 197 closures and
  conversions since 2005), the outcome label.

## A note on identifiers

The report is keyed by CMS Certification Number (CCN), a public identifier. The
per-hospital-year prediction CSVs are **not** committed — they are regenerable via
`python run.py evaluate` and are excluded by `.gitignore`, so the only scores a visitor sees are
the ones rendered in `docs/index.html`.

All scores are historical study outputs covering 1997-2021 and are published for
reproducibility. They are not assessments of any facility's current condition, and they
should not be used to make decisions about any named hospital. How far the model
generalizes across the COVID policy shock is an open question in this repo, not a settled
one: the original claim that it did not generalize rested on the calibration defect
described at the top, and the re-run has not yet replaced it. See the
[model card](reports/model_card.md) for intended and out-of-scope uses.

## License

[MIT](LICENSE). The data remains the property of its public sources (CMS, UNC Sheps Center,
sacarny.com).

<!-- CODEGRAPH_START -->
## CodeGraph for AI coding agents

This repo is set up for [CodeGraph](https://github.com/colbymchenry/codegraph), a local code graph that Claude Code queries through MCP instead of running many searches and file reads. Once per machine run `npm i -g @colbymchenry/codegraph` and `codegraph telemetry off`, then `codegraph init` in this repo. The index stays in `.codegraph/`, which git ignores. `.mcp.json` starts the server with telemetry off.
<!-- CODEGRAPH_END -->
