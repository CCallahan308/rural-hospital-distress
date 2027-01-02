#!/usr/bin/env python
"""Interactive evaluation dashboard for the rural hospital closure-risk study.

Reads ``reports/findings.json`` only — no data files, no trained models, no
network. That is deliberate: it means this app runs identically on Streamlit
Community Cloud, in CI, and on a laptop that has never built the panel.

Run locally::

    pip install -r requirements-streamlit.txt
    streamlit run streamlit_app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

FINDINGS = Path(__file__).parent / "reports" / "findings.json"

INK = "#191813"
MUTED = "#6B6862"
RULE = "#DCD8CC"
FLAG = "#8C2F16"
GOOD = "#14503F"
ACCENT = "#385E8A"

st.set_page_config(
    page_title="Rural hospital closure risk",
    page_icon="▮",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Spectral:ital,wght@0,300;0,400;0,600;1,400&family=IBM+Plex+Mono:wght@400;500&display=swap');
html, body, [class*="css"] { font-family: 'Spectral', Georgia, serif; }
.block-container { padding-top: 2.5rem; max-width: 1180px; }
h1, h2, h3 { font-family: 'Spectral', Georgia, serif !important; font-weight: 600 !important;
             letter-spacing: -0.01em; }
h1 { font-size: 2.7rem !important; line-height: 1.1 !important; }
.eyebrow { font-family: 'IBM Plex Mono', monospace; font-size: 0.68rem; letter-spacing: 0.14em;
           text-transform: uppercase; color: #8A867C; margin-bottom: 0.4rem; }
.standfirst { font-size: 1.12rem; font-style: italic; color: #54514A; max-width: 62ch;
              line-height: 1.6; }
.metric-card { border-top: 2px solid #191813; padding: 0.7rem 0 0.2rem; }
.metric-label { font-family: 'IBM Plex Mono', monospace; font-size: 0.62rem;
                letter-spacing: 0.12em; text-transform: uppercase; color: #8A867C; }
.metric-value { font-family: 'IBM Plex Mono', monospace; font-size: 1.75rem; color: #191813;
                line-height: 1.2; }
.metric-sub { font-size: 0.82rem; color: #6B6862; font-style: italic; }
.callout { border-top: 3px solid #8C2F16; background: #F6EAE5; padding: 1rem 1.2rem;
           margin: 0.6rem 0 1.2rem; }
.callout-ok { border-top: 3px solid #14503F; background: #E6EFEA; padding: 1rem 1.2rem;
              margin: 0.6rem 0 1.2rem; }
.callout-label { font-family: 'IBM Plex Mono', monospace; font-size: 0.62rem;
                 letter-spacing: 0.12em; text-transform: uppercase; font-weight: 500; }
.footnote { font-size: 0.88rem; font-style: italic; color: #8A867C; max-width: 62ch; }
[data-testid="stSidebar"] { border-right: 1px solid #DCD8CC; }
hr { border-color: #DCD8CC; margin: 2rem 0; }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_data
def load() -> dict:
    if not FINDINGS.exists():
        st.error(
            f"`{FINDINGS.relative_to(Path(__file__).parent)}` not found. "
            "Generate it with `python -m scripts.export_findings`."
        )
        st.stop()
    return json.loads(FINDINGS.read_text(encoding="utf-8"))


def metric(label: str, value: str, sub: str = "") -> None:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f'<div class="metric-sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


d = load()
models = d["models"]

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown('<div class="eyebrow">Navigate</div>', unsafe_allow_html=True)
    section = st.radio(
        "Section",
        ["Overview", "The calibration defect", "Hold-out performance",
         "Where the closures ranked", "Score distributions", "Method & limits"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown('<div class="eyebrow">Model</div>', unsafe_allow_html=True)
    model_key = st.selectbox(
        "Model", list(models),
        format_func=lambda k: models[k]["label"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption(
        f"findings.json · {d['generated']} · `{d['git_sha']}`\n\n"
        "Every figure here is read from that file. Nothing is computed live."
    )

m = models[model_key]
unhealthy = [v["label"] for v in models.values()
             if not v["calibration_audit"]["healthy"]]

# ---------------------------------------------------------------- overview
if section == "Overview":
    st.markdown('<div class="eyebrow">Held-out evaluation · 2019–2021</div>',
                unsafe_allow_html=True)
    st.title("Rural hospital closure risk")
    st.markdown(
        '<p class="standfirst">Predicting 1-to-2-year-ahead closure or conversion for '
        'U.S. rural hospitals from public CMS cost-report financials. This dashboard '
        'reports the evaluation on 2019–2021, which the models never saw during '
        'development.</p>',
        unsafe_allow_html=True,
    )
    st.write("")

    c = st.columns(4)
    with c[0]:
        metric("Hospital-years", f"{m['n_rows']:,}", "2019–2021 hold-out")
    with c[1]:
        metric("Closure events", str(m["n_positive"]), "the entire positive class")
    with c[2]:
        metric("Base rate", f"{m['base_rate']*100:.4f}%", "why PR-AUC, not accuracy")
    with c[3]:
        metric("Best raw AUROC", f"{m['holdout']['raw']['auroc']:.4f}",
               models[model_key]["label"])

    st.markdown("---")
    st.subheader("The finding")
    st.markdown(
        "This project's headline was a negative result: the model collapsed to chance "
        "on the hold-out, which I explained as pandemic relief funding severing the "
        "link between financial distress and closure.\n\n"
        "**That conclusion was wrong.** The isotonic calibrator was being fit on each "
        "model's in-sample training predictions. A strong learner separates its own "
        "training data, so the calibration map degenerated into a step function that "
        "sent 11,759 of 11,760 hold-out rows to exactly 0.0. An AUROC of 0.5000 is "
        "what a near-constant predictor returns by definition — it was never a "
        "statement about the model.\n\n"
        "**The labels were wrong too.** That first evaluation also attached many closures "
        "to the wrong hospital. The closures were matched again in January 2027 and "
        "everything except the July 2026 calibration comparison was recomputed."
    )
    cohorts = pd.DataFrame(d["cohorts"])
    cohorts["base_rate"] = (cohorts["base_rate"] * 100).round(4).astype(str) + "%"
    cohorts.columns = ["Window", "Purpose", "Hospital-years", "Events", "Base rate"]
    st.dataframe(cohorts, hide_index=True, width='stretch')
    st.markdown(
        '<p class="footnote">Rows 1 to 3 sum to row 4. Every lift quoted anywhere in '
        'this project divides out of this table.</p>', unsafe_allow_html=True)

# ---------------------------------------------------- calibration defect
elif section == "The calibration defect":
    st.markdown('<div class="eyebrow">01</div>', unsafe_allow_html=True)
    st.title("The calibration defect")
    st.markdown(
        '<p class="standfirst">Checked before anything else, because a broken '
        'calibrator silently invalidates every number downstream of it.</p>',
        unsafe_allow_html=True)

    if unhealthy:
        st.markdown(
            f'<div class="callout"><div class="callout-label" style="color:#8C2F16">'
            f'Degenerate calibration detected</div>'
            f'<p style="margin:0.4rem 0 0;color:#8C2F16">{", ".join(unhealthy)} produced a '
            f'calibration map that collapsed the model ranking. The hold-out metrics for '
            f'those models measure the calibrator, not the model.</p></div>',
            unsafe_allow_html=True)
    else:
        st.markdown(
            '<div class="callout-ok"><div class="callout-label" style="color:#14503F">'
            'All calibration maps preserved ranking</div></div>', unsafe_allow_html=True)

    audit = pd.DataFrame([
        {"Model": v["label"],
         "Distinct values": v["calibration_audit"]["n_distinct"],
         "Rank corr. vs raw": round(v["calibration_audit"]["rank_correlation"], 3),
         "Share at mode": f"{v['calibration_audit']['frac_at_mode']*100:.1f}%",
         "Verdict": "preserved" if v["calibration_audit"]["healthy"] else "collapsed"}
        for v in models.values()])
    st.dataframe(audit, hide_index=True, width='stretch')
    st.markdown(
        '<p class="footnote">Isotonic maps are monotone, so they must not reorder '
        'scores and must keep enough distinct values to threshold on. Below 0.95 rank '
        'correlation, or fewer than 10 distinct values, fails the guard in '
        '<code>src/modeling/calibration.py</code> and now breaks the build.</p>',
        unsafe_allow_html=True)

    st.markdown("---")
    exp = d["calibration_experiment"]
    st.subheader("Same model, same rows, only the calibrator changed")
    ev = pd.DataFrame(exp["variants"])
    ev.columns = ["Calibrator", "AUROC", "PR-AUC", "Lift over base", "Distinct values"]
    st.dataframe(ev, hide_index=True, width='stretch')

    chart_df = pd.DataFrame(exp["variants"])
    st.altair_chart(
        alt.Chart(chart_df).mark_bar(size=34, color=ACCENT).encode(
            x=alt.X("auroc:Q", title="Hold-out AUROC", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("name:N", title=None, sort=None),
            tooltip=["name", "auroc", "pr_auc", "lift"],
        ).properties(height=150),
        width='stretch')

    with st.expander("Why does AUROC rise when PR-AUC falls? This looks like a bug."):
        st.markdown(exp["why_auroc_rises"])

# ------------------------------------------------------------- hold-out
elif section == "Hold-out performance":
    st.markdown('<div class="eyebrow">02</div>', unsafe_allow_html=True)
    st.title("Hold-out performance")
    st.markdown(
        f'<p class="standfirst">PR-AUC is the primary metric. At a '
        f'{m["base_rate"]*100:.2f}% base rate '
        'AUROC flatters a model that ranks a few positives well while flagging '
        'thousands of negatives.</p>', unsafe_allow_html=True)

    view = st.radio("Scores", ["Raw", "Calibrated"], horizontal=True)
    kind = "raw" if view == "Raw" else "calibrated"

    rows = []
    for v in models.values():
        h = v["holdout"][kind]
        rows.append({
            "Model": v["label"],
            "CV PR-AUC": round(v["cv_pr_auc"], 4) if v["cv_pr_auc"] else None,
            "Hold-out PR-AUC": round(h["pr_auc"], 4),
            "AUROC": round(h["auroc"], 4),
            "Lift over base": f"{h['lift']:.1f}×",
            "Distinct values": f"{h['n_distinct']:,}",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')

    if kind == "calibrated" and unhealthy:
        st.warning(
            f"{', '.join(unhealthy)} shows AUROC at or near exactly 0.5000 here. "
            "That is the degenerate calibrator, not the model — switch to Raw."
        )

    st.altair_chart(
        alt.Chart(pd.DataFrame([
            {"Model": v["label"], "metric": mk.title(),
             "AUROC": v["holdout"][mk]["auroc"]}
            for v in models.values() for mk in ("raw", "calibrated")
        ])).mark_bar().encode(
            x=alt.X("AUROC:Q", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("Model:N", title=None),
            color=alt.Color("metric:N", title="Scores",
                            scale=alt.Scale(range=[ACCENT, "#B9C6D6"])),
            yOffset="metric:N",
            tooltip=["Model", "metric", "AUROC"],
        ).properties(height=220),
        width='stretch')

# -------------------------------------------------------------- closures
elif section == "Where the closures ranked":
    st.markdown('<div class="eyebrow">03</div>', unsafe_allow_html=True)
    st.title("Where the real closures ranked")
    st.markdown(
        f'<p class="standfirst">The question a summary metric cannot answer: of the '
        f'{m["n_positive"]} hospital-years followed by a closure, how near the top of '
        f'{m["label"]}\'s list did the model put them?</p>', unsafe_allow_html=True)

    pos = pd.DataFrame(m["positives"])
    if pos.empty:
        st.info("No positive events recorded for this model.")
    else:
        pos_show = pos[["ccn", "year", "region", "rank_raw", "percentile_raw"]].copy()
        pos_show.columns = ["CCN", "Year", "Region", "Rank (raw)", "Percentile"]
        pos_show["Rank (raw)"] = pos_show["Rank (raw)"].map(
            lambda r: f"{r:,} of {m['n_rows']:,}")
        st.dataframe(pos_show, hide_index=True, width='stretch')

        st.altair_chart(
            alt.Chart(pos).mark_circle(size=190, color=FLAG, opacity=0.85).encode(
                x=alt.X("percentile_raw:Q", title="Percentile of the ranking (higher is better)",
                        scale=alt.Scale(domain=[0, 100])),
                y=alt.Y("ccn:N", title="CCN", sort="-x"),
                tooltip=["ccn", "year", "region", "rank_raw", "percentile_raw"],
            ).properties(height=max(230, 22 * pos["ccn"].nunique())),
            width='stretch')

        top = int((pos["percentile_raw"] >= 98).sum())
        st.markdown(
            f'<p class="footnote">{top} of {len(pos)} inside the top 2% on raw scores. '
            f'{len(pos)} positives is a small evaluation set and none of these point '
            f'estimates are precise.</p>', unsafe_allow_html=True)

# ---------------------------------------------------------- distributions
elif section == "Score distributions":
    st.markdown('<div class="eyebrow">04</div>', unsafe_allow_html=True)
    st.title("Score distributions")
    st.markdown(
        '<p class="standfirst">40 bins. Counts are log-scaled, because one spike at '
        'zero otherwise flattens everything else into invisibility.</p>',
        unsafe_allow_html=True)

    kind = st.radio("Scores", ["raw", "calibrated"], horizontal=True,
                    format_func=str.title)
    log_scale = st.toggle("Log-scale counts", value=True)

    h = m["distribution"][kind]
    hist = pd.DataFrame({
        "lo": h["edges"][:-1], "hi": h["edges"][1:], "count": h["counts"]})
    hist["pct"] = hist["lo"] * 100
    hist["pct_hi"] = hist["hi"] * 100

    # symlog, not log: most bins hold zero hospital-years, and a log scale
    # cannot include 0 in its domain, so Vega-Lite silently draws no marks.
    # symlog is linear through zero and logarithmic beyond 1.
    st.altair_chart(
        alt.Chart(hist).mark_bar(color=ACCENT).encode(
            x=alt.X("pct:Q", bin="binned", title="Predicted risk (%)"),
            x2="pct_hi:Q",
            y=alt.Y("count:Q", title="Hospital-years",
                    scale=alt.Scale(type="symlog" if log_scale else "linear",
                                    domainMin=0)),
            tooltip=["lo", "hi", "count"],
        ).properties(height=300),
        width='stretch')

    c = st.columns(3)
    with c[0]:
        metric("Median", f"{m['distribution']['median_calibrated']*100:.3f}%",
               "calibrated")
    with c[1]:
        metric("95th pct", f"{m['distribution']['p95_calibrated']*100:.3f}%",
               "calibrated")
    with c[2]:
        metric("Distinct values", f"{m['holdout'][kind]['n_distinct']:,}",
               "resolution retained")

# --------------------------------------------------------------- method
else:
    st.markdown('<div class="eyebrow">05</div>', unsafe_allow_html=True)
    st.title("Method and limits")

    st.subheader("Sensitivity experiments")
    s = d["sensitivity"]
    st.dataframe(pd.DataFrame([
        {"Experiment": "Pre-COVID hold-out", **{
            "Window": s["precovid"]["window"], "Rows": f"{s['precovid']['rows']:,}",
            "Positives": s["precovid"]["positives"],
            "Base rate": f"{s['precovid']['base_rate']*100:.3f}%",
            "Best AUROC": s["precovid"]["best_auroc"],
            "Best lift": f"{s['precovid']['best_lift']}×"}},
        {"Experiment": "K=1 horizon", **{
            "Window": s["k1"]["window"], "Rows": f"{s['k1']['rows']:,}",
            "Positives": s["k1"]["positives"],
            "Base rate": f"{s['k1']['base_rate']*100:.3f}%",
            "Best AUROC": s["k1"]["best_auroc"],
            "Best lift": f"{s['k1']['best_lift']}×"}},
    ]), hide_index=True, width='stretch')
    st.markdown(f'<p class="footnote">{s["caveat"]}</p>', unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("How to read any number here")
    st.markdown(
        f"""
- **Sample size.** {m['n_positive']} positive events in {m['n_rows']:,} rows. Every
  point estimate carries wide uncertainty and none should be quoted without it.
- **Policy shock.** The hold-out overlaps the pandemic. CARES Act and Provider Relief
  Fund transfers altered hospital finances in ways the training data, which ends in 2017, cannot show.
- **Screening, not prediction.** Scores rank hospital-years by relative risk. They are
  not probabilities to act on.
- **Historical, not current.** All scores cover 2019–2021 and are published for
  reproducibility. They say nothing about any hospital today.
- **Identifiers.** Keyed by CMS Certification Number, a public identifier. Every input
  is public CMS data — HCRIS cost reports and the UNC Sheps Center closure list. No PII
  beyond public records.
"""
    )
    st.markdown("---")
    st.caption(
        "Validation: forward-chaining temporal CV with a 2019–2021 hold-out, a "
        "t-1 settlement lag, an eleven-check leakage audit, and a calibration guard that "
        "fails the build if a map collapses. Source: "
        "github.com/CCallahan308/rural-hospital-distress"
    )
