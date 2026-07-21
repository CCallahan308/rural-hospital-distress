# Representativeness Review — Reporting vs Non-Reporting CAHs

**Date**: 2026-07-14
**Status**: ⚠️ **Material skew confirmed** — the modelled subset is NOT a random sample of the CAH universe.

This document answers the question: *are the 1,107 CAHs with a valid `Hybrid_HWR` outcome representative of all 1,378 CAHs in the universe, or does the ~20% with suppressed outcomes differ systematically?* This matters because the regression model in `reports/quality/` is trained only on the 1,107 reporting CAHs, so its conclusions only generalize to non-reporting CAHs if the two groups are similar. They are not.

---

## The split

| Group | n | % of universe |
|---|---|---|
| **Reporting** (Hybrid_HWR non-NaN) | 1,107 | 80.3% |
| **Non-reporting** (Hybrid_HWR suppressed) | 271 | 19.7% |
| Total CAH universe | 1,378 | 100% |

---

## Material differences on financial features

The non-reporting CAHs are systematically **smaller, less utilized, and more financially distressed** than the reporting CAHs. Differences are large enough to invalidate naive generalization.

| Feature | Reporting (mean) | Non-reporting (mean) | Direction |
|---|---|---|---|
| `beds_feat` | 22.2 | 18.8 | Non-reporting ~15% smaller |
| `occupancy_rate_feat` | **0.193** | **0.062** | **Non-reporting 3× lower occupancy** |
| `operating_margin_feat` | −0.072 | −0.192 | Non-reporting more distressed |
| `total_margin_feat` | 0.66 | 0.93 | (mixed signal; total margin includes non-operating items) |
| `liquidity_ratio_proxy_feat` | 1.97 | 1.56 | Non-reporting thinner liquidity |

The occupancy gap is the most striking: a 3× difference (0.19 vs 0.06) reflects the fact that many non-reporting CAHs have so few inpatient cases that CMS suppresses their readmission measure for insufficient volume ("Too Few Cases"). **The selection mechanism is directly tied to the outcome's denominator** — small-volume hospitals can't produce a stable readmission rate, so they drop out of the public data.

## Regional skew

Reporting rate varies sharply by Census region:

| Region | Reporting rate | n |
|---|---|---|
| Midwest | **88.6%** | 572 |
| Territory | 84.1% | 113 |
| Northeast | 83.3% | 102 |
| South | 76.2% | 307 |
| **West** | **65.5%** | 284 |

The West is underrepresented (only 65.5% of Western CAHs report vs 88.6% of Midwestern CAHs). This is consistent with Western CAHs being on average smaller and more remote (frontier designations, lower population density → lower volume → more suppression).

## Ownership mix

Ownership distribution differs less dramatically than size/region, but there are smaller signals — e.g. the 9 Government-Federal CAHs report at only 22% (2/9), and the 11 Government-State CAHs report at only 36% (4/11). These are small cells, so treat with caution.

---

## What this means for the modeling results

The regression results in `reports/quality/modeling_report.md` (XGBoost R²≈0.03, ElasticNet R²≈0.01 on the test set) **describe the relationship between financial features and Hybrid_HWR among the 1,107 reporting CAHs only**. Three implications:

1. **No causal claim about non-reporting CAHs.** The smallest, lowest-occupancy, most-frontier CAHs are absent from the training data. Any prediction or interpretation we make does *not* necessarily extend to them. A statement like "low operating margin is associated with higher readmission" applies to reporting CAHs; for non-reporting CAHs we have no outcome data to test it.

2. **The weak R² may partly reflect selection.** If non-reporting CAHs (the most extreme on size/occupancy/margin) have a *different* feature→outcome relationship than reporting CAHs, restricting to reporters could either attenuate or amplify the apparent signal. We cannot distinguish this from genuine weak signal without the missing outcomes.

3. **The fairness slices in `regression_slices.csv` only cover reporting CAHs.** Subgroup comparisons by region/bed-size/payer-mix are within the reporting subset; they do not include the smallest hospitals at all. The "Small (<=25)" bed-size tier in the slices is itself a subset of an already-selected population.

---

## Recommended disclosures (when writing up these results)

Any writeup of the CAH quality modeling should include, verbatim or paraphrased:

> "The model is trained on the 1,107 CAHs (80.3% of the universe) with a non-suppressed Hybrid_HWR outcome. The 271 non-reporting CAHs are systematically smaller (mean 18.8 vs 22.2 beds), lower-occupancy (0.06 vs 0.19, a 3× gap), and more financially distressed (operating margin −0.19 vs −0.07) than the reporting subset, and they are concentrated in the West. Conclusions therefore apply to the reporting subset and may not generalize to the smallest, lowest-volume, most frontier CAHs."

## Possible mitigations (future work, not done here)

- **Sensitivity analysis with inverse-propensity weighting** by reporting status (would need a reporting-propensity model — out of scope for the current pass).
- **A secondary outcome with better coverage** — `MORT_30_PN` (58% CAH coverage) or HCAHPS (25%) would have different selection patterns and could serve as a robustness cross-check, but each has its own coverage caveats (see `reports/cah_coverage_audit_findings.md`).
- **Explicit reporting-status model** — predict `outcome_reported` from features; if it has high AUC, the selection bias is severe and addressable via IPW. If low, the bias is more random. This is a one-script addition and could be a useful follow-up.

---

## Verification

The numbers in this document are reproducible via:

```python
import pandas as pd
from src.features.geography import add_geography
p = pd.read_parquet('data/processed/cah_quality_panel.parquet')
rep = p[p['outcome_reported']==1]; non = p[p['outcome_reported']==0]
# ... groupby / describe / crosstab as above
```

Generated 2026-07-14 against the panel built by `make quality`.
