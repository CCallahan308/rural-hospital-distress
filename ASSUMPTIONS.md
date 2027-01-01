# ASSUMPTIONS.md

This file documents every modeling and data assumption. Each assumption
should state what is assumed, why, and the risk if it is violated.

Format:

## A#: Assumption Title
- **Assumption:**
- **Basis:**
- **Risk if violated:**
- **How to test:**

---



## A1: City, State, and Reporting Dates Identify a Closed Hospital

- **Assumption:**
  The right CCN for a closure is in the closure's state and city according to the CMS
  Provider of Services (POS) file, and its last cost report falls within 3 years of the
  closure. Name similarity, reporting dates, and beds decide between candidates.

- **Basis:**
  181 of 198 closures have one clear candidate under this rule. It replaces matching by name
  and state, which attached many closures to hospitals in other cities.

- **Risk if violated:**
  A wrong match labels an open hospital as closed and a closed one as a survivor.

- **How to test:**
  `tests/test_entity_resolution.py` checks the city of every match, duplicates, and whether
  matched hospitals stopped reporting.

---

## A2: Reviewed Matches

- **Assumption:** The 5 matches decided by hand are correct.
- **Basis:** Each has a written reason in `REVIEWED_MATCHES` in
  `src/data/entity_resolution.py` and passes the same city check.
- **Risk if violated:** The same as A1, for at most 5 closures.
- **How to test:** Check each reason against state licensing records.

---

## A3: Unmatched Closures

- **Assumption:** Leaving 12 of 198 closures unmatched is better than guessing.
- **Basis:** No CCN in the city fits, or two fit equally well. `crosswalk.csv` gives each
  reason.
- **Risk if violated:** If such a hospital is in the panel, its rows are labelled as
  survivors, so the base rate is slightly too low.
- **How to test:** Ask the Sheps Center for the CCNs.

---

## A4: Withdrawn

Covered 12 low-confidence matches by name alone. No such matches remain.

---

## A5: CCN Prefix Reliably Maps to State

- **Assumption:** The first 2 digits of the CMS Certification Number (CCN)
  reliably encode the state where the hospital is located, per the CMS state
  code assignment (01-53, plus second prefixes such as 67 for Texas).

- **Basis:** CMS assigns CCN state codes administratively; they are stable
  and well-documented. Used in the fairness analysis to derive Census region
  from CCN prefix.

- **Risk if violated:** If a hospital's CCN was issued in a different state
  from its actual location (rare but possible for system-owned hospitals),
  the Census region assignment would be wrong, misclassifying the fairness
  slice.

- **How to test:** Cross-reference CCN-derived state against the HCRIS
  provider address state for all hospitals; flag mismatches.

---

## A6: L2 Penalty Is Sufficient (No Elastic Net Needed)

- **Assumption:** L2-penalized logistic regression (lbfgs solver) performs
  comparably to elastic-net (saga solver) for this prediction task.

- **Basis:** The original saga/elastic-net design was computationally
  intractable (~100x slower). L2 is the standard default for logistic
  regression. With only 11-16 features, L1 sparsity is unlikely to matter.

- **Risk if violated:** If L1 regularization would have selected a sparse
  subset of features that generalizes better, our L2 models may be
  slightly worse.

- **How to test:** Re-run with saga/elastic-net on a subsampled dataset
  and compare CV PR-AUC.

---

## A7: Withdrawn (COVID-19 Explains the Hold-out Failure)

The failure came from a calibration defect and wrong closure matches, not from the pandemic.
On corrected data the models score a similar AUROC on 2017-2018 and 2019-2021. See
DECISIONS.md, 2027-01-01.

---

## A8: Bed-Size Tier Is a Valid Rurality Proxy

- **Assumption:** Bed-size tier (small <25, medium 25-49, large 50+) is a
  reasonable proxy for rurality in the fairness analysis.

- **Basis:** Rural hospitals tend to be smaller (Sheps closers have a
  median of 25 beds). RUCA codes are only available for closers, creating
  survivorship bias if used as a feature.

- **Risk if violated:** Urban hospitals can also be small, and some rural
  hospitals are large. The bed-size proxy may conflate rurality with size.

- **How to test:** Join to Area Health Resource File for actual RUCA codes
  when available for all hospitals.
