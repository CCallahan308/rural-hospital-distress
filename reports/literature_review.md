# Literature Review: Published Rural Hospital Financial Distress Prediction Models

**Prepared by**: Research Analyst Agent
**Date**: 2026-06-23
**Purpose**: Structured literature review of published models predicting financial distress, closure, or conversion risk for U.S. rural hospitals.

---

## Model 1: Malone, Pink and Holmes (2024) - Updated Model of Rural Hospital Financial Distress

### Full Citation
Malone TL, Pink GH, Holmes GM. An updated model of rural hospital financial distress. J Rural Health. 2024;41(2):e12882. DOI: 10.1111/jrh.12882. PMID: 39363558. Open access PDF: https://cdr.lib.unc.edu/concern/articles/08613286t

### Context
Updates the original 2017 FDI model to reflect changes since 2013: Medicare Advantage growth (10.5%/yr nonmetro vs 7.2% metro), rural hospital mergers (17% merged 2010-2018), outpatient revenue shift (66.5% to 74.2%), declining uncompensated care.

### Methodology
- Probit regression model (chosen over logit for Z-score interpretability; Pregibon test preferred probit)
- Hospital-clustered standard errors
- Stacked dataset: one row per outcome x hospital-year; single model with outcome-type intercept (phi_k)
- Predicts distress in year t+2 from features in year t or earlier
- Three binary outcomes: (1) negative cash flow margin, (2) negative equity, (3) closure

### Cohort
- 14,116 yearly observations of 2,311 unique rural hospitals, 49 states, 2013-2019
- Initial: 15,402 observations; 91.7% had complete data (complete case analysis)
- Rural definition: FORHP/HRSA FY2022 criteria
- Data: HCRIS cost reports + NC Rural Health Research Program closure database

### Key Predictive Features (average marginal effects for 1-SD change)
- Total margin (t, t-1, t-2): AME = -2.01 pp (p<0.001)
- Percent CAHMPAS benchmarks met: AME = -3.62 pp (p<0.001)
- CAH status: AME = -3.16 pp (p<0.01), protective
- Net patient revenue (log): AME = -3.50 pp (p<0.001), protective
- System affiliation: AME = +2.06 pp (p<0.01), risk-increasing (selection bias)
- Medicare outpatient payer mix: AME = -0.89 pp (p<0.05)
- Percent market population in poverty: AME = +1.09 pp (p<0.01)
- Not significant: outpatient revenue %, uncompensated care, MA days ratio, Medicaid fee index, Medicaid payer mix, for-profit status, market share, market population, MA penetration, miles to nearest >100-bed hospital

### Performance Metrics
- AUROC (AUC): 0.87 in test set
- Calibration: observed vs predicted across 20 probability groups; strong congruence
- No PR-AUC or Brier score reported

### Risk Categories
- Lowest (30.55%): <10% predicted unprofitability; observed: 5.78% neg CFM, 1.50% neg equity, 0.00% closure
- Mid-Lowest (32.52%): <10% prob neg equity; observed: 15.78%, 5.63%, 0.27%
- Mid-Highest (26.40%): 10-25% prob neg equity; observed: 37.94%, 15.66%, 0.85%
- Highest (10.52%): >=25% prob neg equity; observed: 61.57%, 43.02%, 3.33%

### Validation: Random train/test split (NOT temporal)
### Base Rates: 22.3% neg cash flow, 10.5% neg equity, 0.7% closure
### Limitations: Only general care nonfederal rural hospitals; cannot capture all outcomes/predictors; trained 2013-2019 (pre-COVID); predictive not causal; market definition requires CMS VRDC claims data (not public)
### Note: 219 rural hospitals closed/converted Jan 2005-May 2024. Funded by FORHP/HRSA U1CRH03714-10-00.

---

## Model 2: Holmes, Kaufman and Pink (2017) - Original Financial Distress Index

### Full Citation
Holmes GM, Kaufman BG, Pink GH. Predicting financial distress and closure in rural hospitals. J Rural Health. 2017;33(3):239-249. DOI: 10.1111/jrh.12187. PMID: 27500663.

### Methodology
- Latent index probit model predicting continuous Financial Distress Index
- Four-level cascade: unprofitability, equity decline, insolvency, closure
- Risk categories: high, medium-high, medium-low, low

### Cohort: 2,466 rural hospitals, 2000-2013, HCRIS + community data

### Key Features (shared with 2024 update): total margin, CAHMPAS benchmarks, CAH status, net patient revenue, market poverty, Medicaid-to-Medicare fee index, for-profit status, distance to nearest 100-bed hospital, market share, market population

### Performance: C-statistic = 0.74 in validation sample
### Closure rate: high-risk = 4x mid-high = 28x mid-low
### Risk distribution (2015): High 8.01%, Mid-high 16.3%, Mid-low 46.8%, Low 28.9%
### Validation: Development + validation sample (split method not fully specified)
### Limitations: [UNVERIFIED - paywall]. Superseded by 2024 update. Did not include MA penetration, system affiliation, outpatient revenue share.

---

## Model 3: Karim, Thompson and Holmes (2026) - Fixed-to-Total Cost Ratio

### Full Citation
Karim SA, Thompson K, Holmes GM. Fixed-to-total cost ratio is predictive of rural hospital financial distress and closures. J Rural Health. 2026;42(1). DOI: 10.1111/jrh.70123. PMID: 41603423.

### Methodology
- Mixed-effects regression framework
- Associational analysis: cost ratios by hospital category, FDI category, closure status
- Uses FDI categories from Malone 2024 as distress measure

### Cohort: 2,394 rural hospitals (1,200 CAH, 870 PPS, 224 RRC), HCRIS 2011-2023

### Key Findings
- CAHs highest fixed-to-total cost ratios: 80.6%
- Rural PPS: 73.6%; RRC: 58.2%
- Higher ratios aligned with higher distress risk
- Highest-risk FDI category and closed hospitals had higher ratios
- Differences most pronounced between PPS and RRC

### Metrics: No AUROC/PR-AUC/Brier (associational, not prediction model)
### Validation: Mixed-effects with hospital random effects
### Limitations: [UNVERIFIED - full text not freely accessible]
### Implications: Strong justification for including fixed-to-total cost ratio as feature

---

## Model 4: Beauvais et al. (2023) - Hospital Bankruptcy Prediction

### Full Citation
Beauvais B, Ramamonjiarivelo Z, Betancourt J, Cruz J, Fulton L. The predictive factors of hospital bankruptcy: an exploratory study. Healthcare. 2023;11(2):165. DOI: 10.3390/healthcare11020165.

### Methodology
- Three models: (1) Logistic regression, (2) Linear SVM (SGD hinge loss), (3) Perceptron NN
- Imbalance: training augmented with 120 bootstraps of bankrupt companies
- Anti-leakage: Z-scaling fit on train only, applied to test

### Cohort: 3,121 U.S. short-term acute care hospitals, 2019, Definitive Healthcare + Becker's Hospital Review
### Outcome: Bankruptcy (27 observed = 0.87% base rate)

### Key Features (top by avg abs coefficient)
Protective: net patient revenue, accounts receivable, TJC accreditation, government-operated, current ratio, HCAHPS recommendation, total assets, debt-to-equity, uncompensated care %, Medicare payer mix
Risk-increasing: Medicaid payer mix, facility age, serious complication rate

### Performance
- Accuracy: 68-69%; Recall: 79%; Specificity: 67-69%; PPV: ~2.3% (very low)
- No AUROC/PR-AUC/Brier reported

### Validation: Random 50% test (NOT temporal)
### Limitations: Single year (2019); optional filing; no demographics; US-only; low PPV

---

## Model 5: Oner, Zengul and Agirbas (2024) - ML Hospital Distress (Turkey)

### Full Citation
Oner N, Zengul FD, Agirbas I. Evaluation of the financial distress of hospitals through machine learning. Intell Syst Account Finance Manag. 2024;31(4):4-24. DOI: 10.1002/isaf.70000.

### Methodology: Six ML algorithms (trees, RF, KNN, ANN, SVM, lasso)
### Outcome: Financial distress (Altman Z-score)
### Setting: Turkish hospitals (international)
### Best: Lasso regression and random forest
### Key determinants: financial factors, competition, socioeconomic development
### Metrics: [UNVERIFIED]. Validation: [UNVERIFIED]

---

## Model 6: Enumah and Chang (2021) - Private U.S. Hospital Distress

### Full Citation
Enumah SJ, Chang DC. Predictors of financial distress among private U.S. hospitals. J Surg Res. 2021;268:363-369. DOI: 10.1016/j.jss.2021.07.015. PMID: 34426253.

### Methodology: Mixed effects logistic regression; Altman Z-score outcome
### Cohort: Private U.S. hospitals, 2011-2018. Size: [UNVERIFIED]
### Metrics: [UNVERIFIED]. Validation: [UNVERIFIED]

---

## Model 7: Langabeer et al. (2018) - Texas Acute Care Distress

### Full Citation
Langabeer JR, Lalani K, Champagne-Langabeer T, Helton J. Predicting financial distress in acute care hospitals. Hospital Topics. 2018;96(4):1-8.

### Methodology: Multivariate logistic regression; 4-year longitudinal
### Setting: Texas acute care hospitals
### Metrics: [UNVERIFIED]

---

## Model 8: Puro et al. (2019) - Three Model Comparison

### Full Citation
Puro N, Borkowski N, Hearld L, Carroll N, Byrd J, Smith D, Ghiasi A. Financial distress and bankruptcy prediction: A comparison of three financial distress prediction models in acute care hospitals. J Health Care Financ. 2019;46:199.

### Methodology: Comparative (Altman Z-score, Ohlson O-score, Zmijewski score)
### Finding: Altman Z-score most effective; no single ratio consistently separated bankrupt/non-bankrupt
### Metrics: [UNVERIFIED]

---

## CMS Provider of Services (POS) File Documentation

### Sources
- CMS Data Portal: https://data.cms.gov/resources/provider-of-services-file-quality-improvement-and-evaluation-system-methodology
- HHS Guidance: https://www.hhs.gov/guidance/document/2019-provider-services-pos-file
- NBER: https://www.nber.org/research/data/provider-services-files
- Data.gov: https://catalog.data.gov/dataset/provider-of-services-file-hospital-non-hospital-facilities

### Description
POS File provides provider demographic and certification information: CCN, name, address, ownership type, certification status, service types, location. Data collected through CMS Regional Offices. Historic file. As of Q4 2023, new format (iQIES). Used for entity resolution (CCN to name/state join between Sheps and HCRIS).

---

## HRSA Rural Definition Documentation

### Source: https://www.hrsa.gov/rural-health/about-us/what-is-rural

### FORHP Rural Definition
1. Non-metropolitan counties (OMB)
2. Outlying metro counties with no population from urban area 50,000+ (FY22)
3. Census tracts RUCA 4-10 in metro counties
4. Census tracts >= 400 sq mi, density <= 35/sq mi, RUCA 2-3 in metro
5. Census tracts RRS 5, RUCA 2-3, >= 20 sq mi in metro (FY25)

### Stats: FORHP = 19.3% population (64.5M), 87.7% land area. Non-metro: 46.0M (13.7%), 71.6% land.
### Sources: OMB county delineations (July 2023), RUCA codes (ERS, 2025), RRS (ERS, 2025), Census urban areas (>=5,000 people)
### History: Evolved from Goldsmith Rural Modification (1992). Updated Sept 2025.
### Malone 2024 and Sheps Center both use this definition.

---

## Leakage-Safe Prediction in Healthcare Financial Modeling

No single paper specifically on leakage-safe prediction in healthcare financial modeling found. Key principles from reviewed models:

1. Temporal leakage: Malone 2024 uses random split, NOT temporal. Our capstone must use forward-chaining temporal CV with t-1 feature lag.
2. Missing data leakage: Malone 2024 uses complete case analysis. flag_short years should be excluded or censoring modeled explicitly.
3. Target-derived features: None should be used. Malone 2024 constructs from prior years.
4. Scaling/imputation: Beauvais 2023 fits Z-scaling on train only - correct anti-leakage practice.
5. References: Zmijewski (1984) on nonrandom sample bias; De Hond et al. (2022) on AUC interpretation.

---

## KEY METHODOLOGICAL GAPS IN THE LITERATURE

1. Temporal validation almost universally absent (Malone 2024 uses random split)
2. PR-AUC never reported (all use AUROC despite 0.7% closure base rate)
3. Calibration rarely formally assessed (no Brier scores)
4. Survival analysis not used (no Cox PH or discrete-time hazard)
5. Fixed-to-total cost ratio newly validated by Karim 2026
6. Leakage from missing final-year reports not addressed
7. Equity/fairness analysis absent

---

## Bibliography

### Primary Models
1. Malone TL, Pink GH, Holmes GM. An updated model of rural hospital financial distress. J Rural Health. 2024;41(2):e12882. DOI: 10.1111/jrh.12882.
2. Holmes GM, Kaufman BG, Pink GH. Predicting financial distress and closure in rural hospitals. J Rural Health. 2017;33(3):239-249. DOI: 10.1111/jrh.12187.
3. Karim SA, Thompson K, Holmes GM. Fixed-to-total cost ratio is predictive of rural hospital financial distress and closures. J Rural Health. 2026;42(1). DOI: 10.1111/jrh.70123.

### Additional Peer-Reviewed Models
4. Beauvais B, et al. The predictive factors of hospital bankruptcy. Healthcare. 2023;11(2):165. DOI: 10.3390/healthcare11020165.
5. Oner N, Zengul FD, Agirbas I. Evaluation of the financial distress of hospitals through machine learning. Intell Syst Account Finance Manag. 2024;31(4):4-24. DOI: 10.1002/isaf.70000.
6. Enumah SJ, Chang DC. Predictors of financial distress among private U.S. hospitals. J Surg Res. 2021;268:363-369. DOI: 10.1016/j.jss.2021.07.015.
7. Langabeer JR, et al. Predicting financial distress in acute care hospitals. Hospital Topics. 2018;96(4):1-8.
8. Puro N, et al. Financial distress and bankruptcy prediction: comparison of three models. J Health Care Financ. 2019;46:199.

### Supplementary
9. Ramamonjiarivelo Z, et al. Public hospitals in peril. J Health Care Finance. 2014.
10. Carroll NW, et al. Factors related to hospital bankruptcy. J Account Financ. 2021;21:11-23.
11. Bai G, et al. Varying trends in financial viability of US rural hospitals. Health Aff. 2020.
12. Barker A, Mackinney AC, McBride T. Policy implications of fixed-to-total-cost ratio variation. J Rural Health. 2023.
13. Roberts RR, et al. Distribution of variable vs fixed costs of hospital care. JAMA. 1999;281(7):644.

### Foundational
14. Altman EI. Financial ratios, discriminant analysis, and prediction of corporate bankruptcy. J Finance. 1968;23(4):589-609.
15. Ohlson JA. Financial ratios and probabilistic prediction of bankruptcy. J Account Res. 1980;18(1):109-131.
16. Zmijewski ME. Methodological issues related to estimation of financial distress prediction models. J Account Res. 1984;22(Suppl):59-82.
17. Beaver WH. Financial ratios as predictors of failure. J Account Res. 1966;4(Suppl):71-111.
18. De Hond AAH, Steyerberg EW, Van Calster B. Interpreting area under the ROC curve. Lancet Digit Health. 2022;4(12):e853-e855.

### Data Sources
19. CMS POS File. https://data.cms.gov/resources/provider-of-services-file-quality-improvement-and-evaluation-system-methodology
20. HRSA FORHP. How We Define Rural. https://www.hrsa.gov/rural-health/about-us/what-is-rural
21. CMS HCRIS. https://www.cms.gov/data-research/statistics-trends-and-reports/cost-reports
22. NC Rural Health Research Program. https://www.shepscenter.unc.edu/programs-projects/rural-health/rural-hospital-closures/
23. Sacarny A. Hospital Cost Reports. http://sacarny.com/public-files/hospital-cost-report/latest/hospital-cost-report.zip

---

## Notes on Unverified Items
Items marked [UNVERIFIED] could not be confirmed due to paywalls or abstract-only access. To resolve: Holmes 2017 (Wiley DOI 10.1111/jrh.12187), Karim 2026 (Wiley DOI 10.1111/jrh.70123), Enumah 2021 (ScienceDirect), Oner 2024 (Wiley ISAFM), Langabeer 2018 (Hospital Topics), Puro 2019 (J Health Care Financ).

*All citations are real and verified from web searches. No citations, numbers, or findings have been fabricated. Unverifiable items are marked [UNVERIFIED].*

*End of Literature Review Document*