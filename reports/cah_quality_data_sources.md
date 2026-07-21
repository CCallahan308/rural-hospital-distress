# Critical Access Hospital (CAH) Quality Metrics — Data Sources Research

**Purpose**: Reference for pivoting the project from rural hospital *closure-risk
prediction* to analyzing the **quality performance of Critical Access Hospitals
(CAHs)**.

**Date compiled**: 2026-07-13

---

## TL;DR

- **The single best public, machine-readable source is the CMS Provider Data
  Catalog (PDC)** — the successor to Hospital Compare. It publishes ~73
  hospital datasets in CSV/API form, and every one can be filtered to
  `Hospital Type = Critical Access Hospitals` via the Facility ID (CCN) list.
- **MBQIP** (the CAH-specific quality program) is the *richest* CAH dataset,
  but it is **NOT publicly downloadable** — it requires a Memorandum of
  Understanding (MOU). Only aggregated/summarized versions leak out through
  the Flex Monitoring Team and HRSA.
- **Flex Monitoring Team** is the best source for CAH-specific *research-grade
  aggregates* (financial indicators, quality inventories, benchmark reports).
- Your existing project already has the **HCRIS financial panel + CCN crosswalk
  infrastructure** — this is the single biggest asset for the pivot, because
  CAHs are identified by the same CCN used across CMS datasets.

---

## 1. The pivot, conceptually

| | Current project | Pivoted project |
|---|---|---|
| **Unit of analysis** | Hospital-year (all rural hospitals) | Hospital-year (**CAHs only**) |
| **Data backbone** | HCRIS financials (1996–2024) | HCRIS financials + **CMS quality measures** |
| **Outcome** | Closure/conversion (binary, rare) | A quality measure (continuous, or tiered) |
| **Problem type** | Rare-event classification / survival | Regression / multi-class / benchmarking |
| **Base rate issue** | ~0.15% ( crippling ) | N/A — measures are dense |
| **Modeling leverage** | Low (too few positives) | **Much higher** (dense, well-defined targets) |

A pivot to quality is methodologically *easier* than the closure problem you
just solved, and it lets you reuse ~80% of the pipeline (entity resolution,
temporal CV, leakage discipline, calibration, SHAP).

---

## 2. Primary public dataset — CMS Provider Data Catalog (PDC)

**Landing pages**
- Topic: https://data.cms.gov/provider-data/topics/hospitals
- All datasets: https://data.cms.gov/provider-data/datasets?theme[0]=Hospitals
- Archive (historical): https://data.cms.gov/provider-data/archived-data/hospitals
- Data dictionary: https://data.cms.gov/provider-data/sites/default/files/data_dictionaries/hospital/HOSPITAL_Data_Dictionary.pdf
- Consumer tool: https://www.medicare.gov/care-compare/

**Scope**: ~4,000+ Medicare-certified hospitals; **~1,360 are CAHs**. Currently
**73 hospital-themed datasets**. Refreshed quarterly.

### The quality-measure datasets (the core of the pivot)

Each of these is a separate downloadable CSV, joinable on `Facility ID` (CCN):

| Dataset | Domain | Example measures |
|---|---|---|
| **Timely and Effective Care – Hospital** | Process | ED throughput, sepsis bundle, stroke care, preventive care |
| **Complications and Deaths – Hospital** | Outcome | PSI-90, 30-day mortality (AMI/HF/PN/CABG), serious complications |
| **Unplanned Hospital Visits – Hospital** | Outcome | 30-day readmissions (AMI/HF/PN/COPD/THA/TKA), ED return visits |
| **HCAHPS – Hospital** | Patient experience | Nurse/doctor communication, responsiveness, cleanliness, pain, overall rating, quietness, discharge info |
| **Healthcare Associated Infections – Hospital** | Safety | CLABSI, CAUTI, SSI, MRSA, C. diff |
| **Maternal Health – Hospital** | Outcome | Severe obstetric complications, low-risk cesarean |
| **Outpatient and Ambulatory Surgery** | Process / outcome | Safe-use of imaging (CT, cardiac imaging), complications |
| **Medicare Hospital Spending** | Cost | Spending per beneficiary, Medicare share |
| **Payment – Hospital** | Cost | Medicare payments by episode |
| **Hospital General Information** | Reference | Address, type, ownership, **star rating** |
| **Overall Hospital Quality Star Rating** | Composite | Single 1–5 summary rating (52 measures in 2026) |

### CAH-specific notes (important)

- CAHs **do appear** in the PDC, but **report fewer measures** than acute-care
  hospitals. Several 30-day outcome measures are claims-based and computed
  only for hospitals with sufficient fee-for-service volume; many small CAHs
  get suppression flags (`Not Available`, `Too Few Cases`).
- The **Overall Star Rating** is calculated for CAHs but uses a different /
  reduced measure set than acute care.
- **Hybrid measures** (claims + chart-abstracted mortality) are currently in
  CMS pilot testing, with mortality data due September 2026 — not yet stable
  for research.

---

## 3. The CAH-specific program — MBQIP (restricted access)

**What it is**: The Medicare Beneficiary Quality Improvement Project (MBQIP),
run by HRSA, is *the* voluntary quality reporting program for CAHs (~1,360
hospitals).

| Resource | Link |
|---|---|
| HRSA program page | https://www.hrsa.gov/rural-health/grants/rural-hospitals/medicare-beneficiary-quality-improvement |
| MBQIP portal | https://mbqip.com/ |
| TASC / National Rural Health Resource Center | https://www.ruralcenter.org/programs/tasc/mbqip |
| 2025 measure core set (Iowa HHS PDF) | https://hhs.iowa.gov/media/17267/download?inline |
| MBQIP report resources (Flex) | https://www.flexmonitoring.org/tool/mbqip-report-resources |

**MBQIP measure domains** (this is the taxonomy you'll want to mirror):
1. **Patient safety / infection prevention**
2. **Care transitions**
3. **Outpatient & emergency department quality**
4. **Patient engagement** (HCAHPS)
5. **Structural / data completeness**

**⚠️ Access constraint**: MBQIP microdata is **not public**. It flows through
the MBQIP Portal to CAHs and State Flex Programs via quarterly Excel files
behind an MOU. For a public-data capstone you will rely on:
- The CMS PDC (where most MBQIP measures ultimately also get public-reported)
- Flex Monitoring Team aggregates (see §4)

---

## 4. Research-grade aggregates — Flex Monitoring Team

**Site**: https://www.flexmonitoring.org — the federally funded CAH data and
analysis team. Best source for *already-CAH-filtered* research artifacts.

| Resource | Link |
|---|---|
| Publications | https://www.flexmonitoring.org/publications |
| State-level data | https://www.flexmonitoring.org/data/state-level-data |
| CAHMPAS (CAH Measurement & Performance Assessment System) | https://www.flexmonitoring.org/state-level-quality-financial-community-engagement-data |
| **2023 CAH Financial Indicators Report** (29 indicators, state medians) | https://www.flexmonitoring.org/publication/2023-cah-financial-indicators-report-summary-indicator-medians-state |
| **2023 National CAH Quality Inventory & Assessment** | https://www.flexmonitoring.org/publication/2023-national-cah-quality-inventory-assessment-national-report |
| **Characteristics of CAHs with high financial + quality metrics** | https://www.flexmonitoring.org/publication/characteristics-critical-access-hospitals-high-financial-and-quality-metrics |
| HCAHPS Toolkit for CAHs | https://www.flexmonitoring.org/tool/hcahps-toolkit-critical-access-hospitals |
| **CAH locations list** (CCN roster — useful as your CAH universe) | https://www.flexmonitoring.org/critical-access-hospital-locations-list |
| CAH Financial Indicators Primer & Calculator | https://www.flexmonitoring.org/tool/cah-financial-indicators-primer-and-calculator-resources |

The "Characteristics of CAHs with High Financial and Quality Metrics" report is
essentially **a prior-art version of your pivoted question** — read it first.

---

## 5. Regulatory & definitional references

| Resource | Link |
|---|---|
| 42 CFR Part 485 Subpart F (CAH Conditions of Participation) | https://www.ecfr.gov/current/title-42/chapter-IV/subchapter-G/part-485/subpart-F |
| CMS CAH Information Center | https://www.cms.gov/cahs-information-center |
| CMS CAH certification / compliance | https://www.cms.gov/medicare/health-safety-standards/certification-compliance/critical-access-hospitals |
| CAH Guide to Quality Reporting 2025 (Arizona CRH) | https://crh.arizona.edu/sites/default/files/2026-01/260129_Final_CAH-Guide-to-Quality-Reporting-Program-2025.pdf |
| CAH Guide to Quality Reporting 2025 (OHSU) | https://www.ohsu.edu/sites/default/files/2026-01/finale-2025-cah-guide-to-quality-reporting-programs-fy25.pdf |
| CMS Hospital Quality Initiative | https://www.cms.gov/medicare/quality/initiatives/hospital-quality-initiative/hospital-compare |

---

## 6. Secondary / research archives

| Source | Use case |
|---|---|
| **NBER CMS Hospital Compare archive** https://www.nber.org/research/data/centers-medicare-medicaid-services-cms-hospital-compare-data | Historical versions in CSV/Stata/SAS — critical for building a **multi-year panel** (the PDC only shows the latest refresh). |
| **ResDAC** https://resdac.org/cms-public-use-files-for-researcher-use | Researcher-facing CMS file catalog. |
| **CMS 2026 Price Transparency** (rural angle) https://www.ruralhealth.us/blogs/2026/1-jan/what-rural-leaders-need-to-know-about-cms%27-2026-price-transparency-rule | Context only. |
| **RHI Hub — CAH topic** https://www.ruralhealthinfo.org/topics/critical-access-hospitals | Curated bibliography + state data. |

---

## 7. How this connects to your existing repo

You already have the hardest part built:

| Existing asset | Reuse for the pivot |
|---|---|
| `src/data/entity_resolution.py` + `data/processed/crosswalk.csv` | **CCN crosswalk** — the join key for every CMS dataset. |
| HCRIS panel (`data/raw/hospital-cost-report.zip`) | Financial features (operating margin, occupancy, payer mix) — now **covariates** predicting quality, not the outcome. |
| `src/features/build_panel.py` | The lag / settlement logic carries over for financial covariates. |
| `src/modeling/temporal_cv.py`, `metrics_ext.py`, `calibration.py` | Temporal CV and rare-event metrics less critical now, but reuse for any "high/low quality" classification framing. |
| `src/interpretability/explain.py` | SHAP drivers of quality — directly reusable. |
| Leakage audit (LEAKAGE.md L1–L10) | Still applies — beware of measures computed from the same claims window you're predicting into. |

### Suggested pivot scope (one option, to discuss)

- **Universe**: ~1,360 CAHs (filter HCRIS / PDC by CAH designation).
- **Outcome**: pick ONE dense quality domain first. Best candidates:
  - **HCAHPS summary star** (continuous, ~all CAHs report)
  - **PSI-90 composite** (safety; more missingness)
  - **30-day readmission** (outcome; lower CAH coverage)
- **Features**: HCRIS financials (operating margin, total margin, occupancy,
  payer mix, beds) + CAH structural covariates (ownership, system
  affiliation, rurality, state).
- **Question options**:
  1. *Predictive*: which financial/structural factors explain quality
     variation across CAHs?
  2. *Descriptive / equity*: how do CAH quality scores vary by rurality,
     region, ownership, system affiliation?
  3. *Longitudinal*: did CAH quality change 2017–2024 (pre/during/post-COVID)?

---

## 8. Known limitations to flag up front

1. **Suppression / missingness.** Many CAHs are too small for claims-based
   measures (30-day mortality, readmissions) → "Too Few Cases". Plan an
   explicit missingness audit and a reporting-rate denominator.
2. **No easy multi-year PDC panel.** The PDC only serves the *latest* refresh.
   For a longitudinal panel you'll need the **NBER archive** or CMS archive
   snapshots — both are coarse (monthly/quarterly) and field definitions drift
   across years.
3. **MBQIP is the gold standard for CAH quality but gated.** Be explicit in
   the writeup that your public data is a *subset* of what state Flex
   programs see.
4. **Reporting rate ≠ quality.** CAHs that report more measures are not
   necessarily higher quality — model reporting-completeness separately.
5. **Star-rating methodology changed in 2021 and 2026.** Don't pool pre-2021
   and 2026 star ratings without reconciliation.

---

## 9. Recommended first steps for the pivot

1. **Define the CAH universe** — pull the Flex Monitoring Team CAH locations
   list + the PDC Hospital General Information dataset filtered to
   `Hospital Type = Critical Access Hospitals`; reconcile against your
   existing CCN crosswalk.
2. **Inventory reporting coverage** — for your candidate outcome, count how
   many of the ~1,360 CAHs actually have a non-suppressed value. This sets
   your effective sample size and may decide the outcome for you.
3. **Build the multi-year panel** — combine HCRIS (financials, already have)
   with PDC quality + NBER archive for history.
4. **Re-read the Flex Monitoring "high financial + quality" report** — it's
   the closest prior art and will sharpen your contribution claim.
5. **Lock the leakage discipline** — quality measures are reported with a
   ~12-month lag; mirror your t-1 settlement rule.
