# Predicting Rural Hospital Closures, and Where the Signal Runs Out

This is a write-up of my master's capstone. It explains what I built, what I found,
and why the most interesting result is a model that fails on the most recent data.

---

## The problem

Since 2010, more than 150 rural U.S. hospitals have closed or stopped providing
inpatient care. When a rural hospital closes, the nearest emergency room can become an
hour away. Predicting which hospitals are at risk, early enough to do something about it,
is a real policy question, and on the surface it looks like a clean supervised-learning
task: take public financial data, label the hospitals that later closed, train a
classifier.

The complication is that closures are rare. Across about 90,000 hospital-years, only
133 are followed by a closure within two years. That is a 0.15% base rate. At that
prevalence a model that predicts "nobody closes" is 99.85% accurate and useless, and the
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

I built the pipeline so that neither mistake is possible.

- A t-1 settlement lag. To predict closure in years t+1 and t+2, the model only sees
  financial data fully settled through t-1. Unsettled years are blanked before the lag is
  applied, so recent missingness cannot become a feature.
- Forward-chaining temporal cross-validation. Seven expanding-window folds, always
  training on earlier years and validating on later ones, with a single 2019-2021 hold-out
  that nothing in development was allowed to touch.
- A written leakage audit. Ten checks (no post-closure rows, no target-derived features,
  train-only preprocessing, and so on), each tied to an automated test.
- Metrics that respect the base rate. PR-AUC as the primary number, the base rate quoted
  beside it, and isotonic calibration so the probabilities mean something.

This is most of the work, and it is the part that decides whether the eventual result can
be trusted.

## What worked

Under temporal cross-validation the models found real signal. XGBoost reached a PR-AUC of
0.131 against the 0.16% base rate, about 80 times the base rate. The linear models were
weaker but still well above chance.

<p align="center">
  <img src="reports/modeling/figures/pr_auc_comparison.png" width="60%" alt="PR-AUC by model">
</p>

What reassured me more than the number was what the model used to get there. The SHAP
analysis put operating margin and occupancy rate at the top, followed by throughput and
size. Those are the drivers the clinical-finance literature points to, so the model had
learned the distress signature rather than some artifact.

<p align="center">
  <img src="reports/modeling/figures/shap_summary.png" width="60%" alt="SHAP summary">
</p>

Calibration held up reasonably well after isotonic regression, which matters if someone is
going to read a "2% risk" and act on it.

<p align="center">
  <img src="reports/modeling/figures/reliability_curves.png" width="55%" alt="Reliability curves">
</p>

## The hold-out

Then I scored the 2019-2021 hold-out, the period the model had never seen. It failed. Of
the six hospitals that actually closed in that window, the models flagged none, at any
threshold. XGBoost, the strongest model in cross-validation, dropped to an AUROC of 0.50,
a coin flip. Its cross-validation PR-AUC of 0.131 fell to 0.0005.

I could have buried that and reported the cross-validation number instead. The more useful
question is whether the model was bad or the world had changed.

## Model, or world?

To separate those two explanations I reran the same pipeline with the hold-out moved
earlier, to 2017-2018, before the pandemic. If the model was simply bad it should fail
there too. If something changed in 2019-2021 it should recover on a pre-COVID window.

It recovered. On the 2017-2018 hold-out the best model reached AUROC 0.73, and XGBoost's
PR-AUC went from 0.0005 to 0.07, about 20 times the base rate. The distress-to-closure
relationship the model learned was intact before the pandemic.

The most likely explanation is a policy-driven shift. During 2019-2021 the CARES Act, the
Provider Relief Fund, and PPP loans put emergency money into hospitals. Closures that the
financials would have predicted did not happen, and the financial features were themselves
distorted by one-time relief inflows. A model trained on pre-pandemic data had no way to
anticipate that.

I want to be careful not to overstate this. The pre-COVID window is also an easier test:
it has a higher base rate (0.37% versus 0.05%) and 29 positive cases versus 6, so some of
the recovery reflects a larger, less noisy test set rather than the regime change alone.
And XGBoost's exact-0.50 collapse is consistent with a second possibility, that the
non-linear model overfit temporal structure in a way the linear models did not. The
evidence points most strongly at the COVID interventions, but I would call it
well-supported, not proven.

<p align="center">
  <img src="reports/modeling/figures/decision_curve.png" width="55%" alt="Decision curve">
</p>

## What I took from it

- The validation design was the most important decision in the project. Choosing temporal
  validation over a random split is the difference between a trustworthy 0.13 and a
  meaningless 0.87.
- Pick metrics that cannot flatter you. AUROC looked acceptable in places where PR-AUC,
  read against the base rate, told the real and more sobering story.
- A model inherits the assumptions of the period it was trained on. A large policy shock
  broke the link between the features and the outcome, so any deployed risk model needs a
  plan for regime changes, not just a validation score.
- A documented negative result is worth something. "Public cost-report data alone cannot
  reliably predict rural closures across a policy shock, and here is the experiment that
  shows why" is more useful to the next analyst than another leaky 0.9.

## What I would do next

The ceiling here is in the data, not the method. The published models that beat this one
used market-context features (local poverty, distance to the nearest referral hospital,
system affiliation) drawn from proprietary CMS claims data that is not public. The next
step is to add those market features and a policy-intervention indicator, then re-validate
once post-COVID outcomes from 2022 onward are fully observable. I would also test whether a
model that explicitly takes in relief-funding flows can stay calibrated through a shock.

---

*Code, data lineage, the leakage audit, the model card, and the full paper are in this
repository. Every number above is reproducible from a committed script; `reports/modeling/`
holds the raw results, and `make all` regenerates them.*
