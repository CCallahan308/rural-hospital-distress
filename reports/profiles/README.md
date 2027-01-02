# CAH Quality Profiles

Three sample two-page PDF profiles that benchmark a Critical Access Hospital against 50
nationally-matched peers on CMS quality measures. They are the applied output of the
peer-matching and narrative-generation modules in [`src/profiles/`](../../src/profiles/).

Everything in these PDFs comes from public sources: the CMS Provider Data Catalog
(Hybrid_HWR readmission, HCAHPS summary star, Hybrid_HWM mortality, Hospital General
Information) and HCRIS cost reports. No non-public field appears in any of them.

## The three samples

| File | Why this one |
|---|---|
| `CAH_Profile_281364_beatrice_community_hospital_health_cente.pdf` | Reports all 3 key measures. Shows the profile when every measure is available. |
| `CAH_Profile_281306_kearney_county_health_services_hospital.pdf` | A 10-bed hospital, at the 87th percentile of its peers on readmission. Shows how the narrative handles an unfavorable result. |
| `CAH_Profile_281327_cozad_community_hospital.pdf` | At the 40th percentile on readmission, without a patient survey score. Shows an average result. |

These are illustrative outputs, not assessments of the named hospitals. The measures are
what CMS published in November 2026, for July 2024 to June 2025; the peer comparison is descriptive, and the
methodology page in each PDF states its own limits.

## How the peer group is built

The 50 most-similar CAHs nationally, matched on occupancy rate, operating margin,
Medicare/Medicaid payer mix, ownership type, and Census region, via standardized-distance
matching. Deterministic, no random sampling, and the subject hospital is excluded from its
own peer set. Bed count is not a matching variable because most CAHs sit at the 25-bed cap,
so it carries little discriminating information.

## Known limitation

Nationally, 1,202 of 1,386 CAHs (87%) report Hybrid_HWR. Non-reporting CAHs are
systematically smaller and lower-volume, so any conclusion drawn from these profiles
applies to the reporting subset rather than to all CAHs. The full disclosure is in
[`reports/REPRESENTATIVENESS_REVIEW.md`](../REPRESENTATIVENESS_REVIEW.md).

The readmission *prediction* model built on this panel is weak (R² ≈ 0.03) and is reported
as such in [`reports/quality/`](../quality/). These profiles are benchmarking, not
prediction, and should not be read as forecasting anything.

## Regenerating

```bash
python scripts/generate_cah_profile.py --ccn <6-digit-CCN> \
    --prepared-by "Name" --contact "email"

# Or every CAH in a state:
python scripts/generate_cah_profile.py --state NE \
    --prepared-by "Name" --contact "email"
```

Run `python run.py quality` first. It downloads Medicare's current release, so newer runs can
give other numbers.

Builder code: [`src/profiles/peer_matching.py`](../../src/profiles/peer_matching.py),
[`narrative.py`](../../src/profiles/narrative.py),
[`pdf_builder.py`](../../src/profiles/pdf_builder.py). Tested in
[`tests/test_peer_matching.py`](../../tests/test_peer_matching.py).
