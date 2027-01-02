# Predicting Rural Hospital Closures, and Checking the Answer Key

This is a write-up of my master's capstone. It explains what I built, what I found, and how
two defects made me publish a conclusion that was wrong.

*Revised 1 January 2027. The first version reported that the model failed on 2019-2021 and
blamed the pandemic. Neither part holds up.*

---

## The problem

Since 2010, more than 150 rural U.S. hospitals have closed or stopped providing
inpatient care. When a rural hospital closes, the nearest emergency room can become an
hour away. Predicting which hospitals are at risk, early enough to do something about it,
is a real policy question, and on the surface it looks like a clean supervised-learning
task: take public financial data, label the hospitals that later closed, train a
classifier.

The complication is that closures are rare. Across about 90,000 hospital-years, only
309 are followed by a closure within two years. That is a 0.34% base rate. At that
prevalence a model that predicts "nobody closes" is 99.66% accurate and useless, and the
standard metrics will mislead you unless you pick them carefully.

<p align="center">
  <img src="reports/figures/eda/04_events_over_time.png" width="70%" alt="Closures by year">
</p>

## Two ways to get this wrong

The published literature sets an attractive target. Holmes, Kaufman and Pink (2017)
reported a validation C-statistic of 0.74, and Malone, Pink and Holmes (2024) reported
AUROC of 0.87. It would be easy to train an XGBoost model, report a similar number, and
move on. I think that would be wrong, for two reasons that are worth being explicit about.

First, random train/test splits leak the future. If you shuffle hospital-years and split
at random, the model can train on 2020 and be tested on 2008. Closure rates and financial
conditions drift over time, so a random split lets the model use information it would not
have at prediction time. The honest setup is temporal: train on the past, test on the
future.

Second, a hospital's own paperwork can leak its closure. Medicare cost reports settle on
about an 18-month lag, so a hospital's final year of data is often incomplete and flagged
as unsettled. An incomplete final report is correlated with closing. If the model is
allowed to see those unsettled values, it learns to detect missing paperwork instead of
financial distress, and that will not transfer to a live hospital I am trying to screen
today.

## How I set it up

I built the pipeline to rule out both mistakes.

- A t-1 settlement lag. To predict closure in years t+1 and t+2, the model only sees
  financial data fully settled through t-1. Unsettled years are blanked before the lag is
  applied, so recent missingness cannot become a feature.
- Forward-chaining temporal cross-validation. Expanding-window folds, always training on
  earlier years and validating on later ones, with a 2019-2021 hold-out. Each fold skips the
  year before its validation window, because that year's two-year outcome overlaps it.
- A written leakage audit. Eleven checks (no post-closure rows, no target-derived features,
  train-only preprocessing, and so on), each tied to an automated test.
- Metrics that respect the base rate. PR-AUC as the primary number, the base rate quoted
  beside it, and isotonic calibration so the probabilities mean something.

This is most of the work. It turned out not to be enough.

## Two defects

**The calibrator.** My first hold-out result was an AUROC of exactly 0.50. I explained it
with COVID relief funding, and a rerun on 2017-2018 seemed to agree. The real cause was my
own code: the isotonic calibrator was fit on the model's predictions for its own training
rows, which turned nearly every hold-out score into exactly zero.

**The labels.** The closure list gives hospital names, and the financial data uses hospital
numbers. I linked them by name similarity and a hand-entered list, and never checked either
against an address. When each number was compared with Medicare's facility file, only 123 of
194 belonged to a hospital in the closure's city. Many "closed" hospitals in the training
data were open, and many real closures were labelled as survivors. Matches now have to agree
on the city: 186 of 198 closures have a number, and the other 12 are listed with the reason.

Fixing the labels exposed three smaller defects, described in `DECISIONS.md`. Everything
below comes from the corrected data.

## What worked

Under temporal cross-validation the models found real signal. XGBoost reached a mean PR-AUC
of 0.043 against a 0.34% base rate in training, about 13 times as high. The linear models
reached 0.026 to 0.027.

<p align="center">
  <img src="reports/modeling/figures/pr_auc_comparison.png" width="60%" alt="PR-AUC by model">
</p>

The SHAP analysis puts occupancy rate and operating margin at the top, followed by revenue
and expenses. Those are drivers the clinical-finance literature points to. That is weaker
comfort than it sounds: the model trained on wrong labels had pointed to much the same
drivers.

<p align="center">
  <img src="reports/modeling/figures/shap_summary.png" width="60%" alt="SHAP summary">
</p>

Calibration is a weak spot. In cross-validation the highest scores overstate the risk, and on
the hold-out the average chance is 1.8 to 3.3 times the rate that occurred. Nobody should
read a "2% risk" from this model and act on it.

<p align="center">
  <img src="reports/modeling/figures/reliability_curves.png" width="55%" alt="Reliability curves">
</p>

## The hold-out

On 2019-2021 there are 11,838 hospital-years, and 33 of them are followed by a closure.

| Model | Raw AUROC | Raw PR-AUC | Closures in the top 10% |
|---|---|---|---|
| XGBoost | 0.822 | 0.0160 | 10 of 33 |
| L2-penalized logistic | 0.828 | 0.0119 | 12 of 33 |
| Discrete-time hazard | 0.822 | 0.0122 | 13 of 33 |

The models rank closures well above chance. They also miss most of them: a reviewer who
looked at the riskiest tenth would see about a third of the closures, among more than a
thousand hospital-years with none. With 33 positives the uncertainty is wide, and the three
models cannot be told apart.

This is also no longer a hold-out scored once. I scored it with the wrong labels first, then
again with the right ones, and I decided to leave 2018 out of training in between. That
choice lowers the scores.

## And the pandemic?

Moving the hold-out to 2017-2018 gives a best calibrated AUROC of 0.81, against 0.83 for
2019-2021. Lift is higher before the pandemic (5.1x against 3.3x), but the windows also
differ in base rate, number of closures, and training years. So the data does not support my
original story that relief funding broke the model. It does not rule out a smaller effect.

<p align="center">
  <img src="reports/modeling/figures/decision_curve.png" width="55%" alt="Decision curve">
</p>

## What I took from it

- Check the answer key. I audited the features for leakage in ten ways and never checked
  that the closures were attached to the right hospitals.
- A round number is a warning. An AUROC of exactly 0.50 was a bug report, not a finding.
- A good story makes a bad result easy to accept. The pandemic explanation was plausible, so
  I stopped looking.
- Pick metrics that cannot flatter you. An AUROC of 0.82 sounds strong. A PR-AUC of 0.016
  shows how many false alarms come with it.

## What I would do next

The published models that report higher scores used market-context features (local poverty,
distance to the nearest referral hospital, system affiliation), partly from CMS claims data
that is not public. The next step is to add the ones that are public, use a real rural flag
instead of a 150-bed limit, and validate again once outcomes from 2022 onward are complete.

---

*Code, data lineage, the leakage audit, the model card, and the full paper are in this
repository. The model scores above come from committed scripts; `reports/modeling/`
holds the raw results, and `python run.py all findings` regenerates them.*
