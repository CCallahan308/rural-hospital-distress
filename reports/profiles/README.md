# CAH Quality Profiles — Sales Pitch Playbook

This directory contains the **commercial product** built on top of the CAH
quality analysis: board-ready, two-page PDF profiles that benchmark any
Critical Access Hospital against 50 nationally-matched peers. These PDFs are
the artifact you send cold to Quality Directors to start contract
conversations.

---

## The product in one sentence

> "I produce a board-ready quality profile for any CAH in the country,
> benchmarked against 50 structurally similar peers, updated quarterly. Here
> is the one I built for your hospital."

That sentence is the pitch. Everything below is execution.

---

## What's in this directory

| File | Purpose |
|---|---|
| `CAH_Profile_281364_beatrice_community_hospital_health_cente.pdf` | Sample — top performer (HWR 14.7, 24th percentile). Demonstrates the "you're doing well" framing. |
| `CAH_Profile_281327_cozad_community_hospital.pdf` | Sample — worst NE readmission (HWR 15.7, 100th percentile). The most powerful cold pitch: "you're falling behind and here's the proof." |
| `CAH_Profile_281306_kearney_county_health_services_hospital.pdf` | Sample — small CAH (10 beds). Demonstrates the tool works for the smallest hospitals. |

Generate more with:
```bash
python scripts/generate_cah_profile.py --ccn <6-digit-CCN> \
    --prepared-by "Your Name" --contact "you@email.com · 555-0100"
# Or all CAHs in a state (for a state-Flex pitch):
python scripts/generate_cah_profile.py --state NE \
    --prepared-by "Your Name" --contact "you@email.com"
```

---

## Who to pitch (in priority order)

### 1. Individual CAH Quality Directors (highest conversion)
- **Why**: They have direct budget authority for consulting engagements under
  ~$25k, they feel the MBQIP reporting pain personally, and they need
  board-ready artifacts quarterly.
- **How**: Cold email with the hospital's profile attached. Personalize ONE
  line. Don't sell the methodology up front — sell the artifact.
- **Target volume**: 5-10 cold sends per week. Expect 1-2 calls per 10 sends.

### 2. State Flex Programs (highest revenue per deal)
- **Why**: Every state has a Medicare Rural Hospital Flexibility Program
  (funded by HRSA) mandated to support CAH quality. They serve 20-80 CAHs
  each. One contract = profiles for an entire state, quarterly.
- **Find your state's Flex coordinator**: https://www.ruralcenter.org/programs/tasc/mbqip
- **Pitch**: "I produce quarterly quality profiles for every CAH in [state],
  benchmarked against national peers. Here are 3 samples from [state]."
- **Deal size**: materially larger than individual CAH contracts. State Flex
  programs have grant money specifically for this.

### 3. Hospital associations (regional)
- Nebraska Hospital Association, Plains Regional Association, etc. They
  aggregate purchasing for member CAHs. Slower sales cycle but bigger reach.

### 4. Consulting firms (partner channel)
- Chartis, Huron, ECG — they do CAH strategy work and may want this as a
  benchmarking input. White-label opportunity. Reach out only after you have
  1-2 paying CAH customers as proof.

---

## The cold email template

> **Subject**: A quality profile for [Hospital Name]
>
> Hi [Name],
>
> I build quality benchmarking tools for Critical Access Hospitals. I put
> together the attached profile for [Hospital Name] using public CMS data —
> it benchmarks your Hybrid_HWR readmission rate, HCAHPS star, and mortality
> measure against 50 structurally similar CAHs nationwide.
>
> The one-line summary: [personalized — e.g. "your readmission rate is at the
> 100th percentile of your peer group, which is likely a board focus area"]
> or [e.g. "you're at the 24th percentile — among your better-performing
> peers, which is a story worth telling your board"].
>
> I can produce this quarterly for [Hospital Name] and customize it with
> state-specific measures or your internal data. Worth a 30-minute call?
>
> [Your Name]
> [Phone] · [LinkedIn / GitHub]

**Three rules for the email:**
1. Attach the PDF. Do not link to it. The attachment IS the pitch.
2. Personalize exactly one line — the one-line summary. Everything else is
   the same template.
3. No jargon. "Hybrid_HWR" is okay (Quality Directors know it); "standardized-
   distance matching" is not. That goes in the methodology page, not the
   email.

---

## Pricing (suggested starting points — adjust to your market)

| Engagement | Suggested price | What they get |
|---|---|---|
| **Single CAH, quarterly** | $1,500–$3,000 / CAH / year | 4 profile PDFs/year, one per quarter, refreshed with each CMS data release |
| **Single CAH, one-off** | $500–$1,000 | One profile + a 60-min walkthrough call |
| **State Flex program** | $15,000–$40,000 / year | Profiles for every CAH in the state, quarterly, plus a state-aggregate rollup |
| **Customization layer** | +$2,000–$5,000 | Add state-specific measures, weight peer groups differently, integrate internal data |

Anchor on the value of the board's time. A Quality Director spending 2 days
manually pulling MBQIP comparisons costs the hospital more than your annual
fee in loaded labor. The profile saves them that time AND looks better than
what they produce internally.

---

## Customization options to offer paying clients

These are upsells. Build them only after you have a paying customer asking
for them — don't pre-build.

1. **State-specific measures** — overlay MBQIP measures that aren't in the
   public CMS data (you'd need an MOU or the hospital's own internal data).
2. **Peer-group weighting** — let the hospital choose what defines a "peer"
   (e.g., "only compare me to CAHs under 30 beds in the Plains region").
3. **Trend tracking** — once NBER historical snapshots are integrated (see
   `cah_quality_data_sources.md`), show the hospital's trajectory over time.
4. **White-labeling** — produce profiles under the hospital association's
   brand for a premium.
5. **Internal-data integration** — let a CAH hand you their internal
   quality data (which they have more of than what's public) and combine it.

---

## What NOT to pitch (the integrity lines)

1. **Don't pitch the readmission-prediction model.** Its R² is ~0.03 (weak).
   Selling prediction would undersell you and invite scrutiny you don't want
   on a sales call. The benchmarking profile is honest and strong; lead with
   that. (The model is in `reports/quality/` if a technical stakeholder
   asks, but it's never the headline.)
2. **Don't promise causal claims.** "Top performers have higher margins" is
   a correlation, not "improve your margin to improve readmission." The
   profile's methodology page says this explicitly — keep that discipline in
   verbal pitches too.
3. **Don't hide the representativeness caveat.** If a director asks "why
   don't all CAHs report?", the honest answer (smallest hospitals fall below
   the volume threshold) builds trust. Hand-wave it and you lose credibility
   when they Google it later.

---

## Methodology summary (for when they ask)

If a Quality Director or their analyst asks how the peer matching works:

> **Peer group**: the 50 most-similar CAHs nationally, matched on occupancy
> rate, operating margin, Medicare/Medicaid payer mix, ownership type, and
> Census region. Standardized-distance matching — deterministic, no random
> sampling. Bed count is not used because most CAHs sit at the 25-bed cap.
>
> **Data sources**: CMS Provider Data Catalog (Hybrid_HWR, HCAHPS, Hybrid_HWM,
> Hospital General Information) and HCRIS cost reports (financial features).
> All public. Refreshed quarterly when CMS updates.
>
> **Limitations**: 80% of CAHs nationally report Hybrid_HWR; non-reporting
> CAHs are systematically smaller and lower-volume. See
> `REPRESENTATIVENESS_REVIEW.md` for the full disclosure.

That's all the methodology a director needs. If they want the full technical
detail, point them at the `src/profiles/` modules and `LEAKAGE.md`.

---

## Quarterly refresh checklist

When CMS drops a new data refresh (typically quarterly):

1. Update the dataset URLs in `src/config.py::CMS_QUALITY_DATASETS` (the
   hash in the URL changes each refresh — re-resolve from the PDC metadata
   API as documented in `scripts/audit_cah_coverage.py`).
2. Re-run `make quality` to rebuild the panel.
3. Re-run `python scripts/generate_cah_profile.py --state NE` (or whatever
   your client states are).
4. Spot-check 2-3 profiles for sanity (do the percentile narratives still
   look right?).
5. Deliver to clients.

Total time once you're set up: ~30 minutes per quarterly refresh.

---

## Repository references (for your own use)

- **Builder code**: `src/profiles/{peer_matching,narrative,pdf_builder}.py`
- **Generator CLI**: `scripts/generate_cah_profile.py`
- **Tests**: `tests/test_peer_matching.py` (20 tests)
- **Underlying data pipeline**: `make quality` (builds the panel)
- **Limitations doc**: `reports/REPRESENTATIVENESS_REVIEW.md`
- **Data sources doc**: `reports/cah_quality_data_sources.md`

---

*Last updated: 2026-07-14. This playbook is a living document — update it as
you learn what works in actual sales conversations.*
