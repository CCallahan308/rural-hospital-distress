#!/usr/bin/env python
"""Generate the static evaluation report published to GitHub Pages.

Writes ``docs/index.html`` (the Pages payload) and a mirror at
``reports/scoring_dashboard.html``. Figures are copied to ``docs/images/`` and
referenced by relative path rather than base64-embedded, which takes the page
from ~460 KB to ~20 KB and keeps it diffable in git.

This is a *report*, not an interactive tool. There is no JavaScript. Every
number on the page is derived from the artifacts in ``reports/modeling/``, so
regenerating after a pipeline run is the only way its contents change.

Usage::

    python -m src.scoring.dashboard
"""

from __future__ import annotations

import html
import shutil
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.modeling.calibration import assert_calibration_not_degenerate
from src.utils import get_logger

log = get_logger(__name__)

PROJECT_ROOT = config.PROJECT_ROOT
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "modeling" / "figures"
PREDICTIONS_DIR = REPORTS_DIR / "modeling" / "predictions"
DOCS_DIR = PROJECT_ROOT / "docs"
DOCS_IMAGES_DIR = DOCS_DIR / "images"

MODEL_ORDER = ["xgboost", "penalized_logistic", "discrete_hazard"]
MODEL_LABELS = {
    "xgboost": "XGBoost",
    "penalized_logistic": "L2-penalized logistic",
    "discrete_hazard": "Discrete-time hazard",
}

#: (source filename, alt text, caption)
FIGURES = [
    ("shap_summary.png",
     "SHAP summary plot ranking feature contributions for the XGBoost model",
     "Feature contributions, XGBoost. Operating margin and occupancy rate lead, "
     "which matches the rural-distress literature."),
    ("reliability_curves.png",
     "Reliability diagram plotting predicted probability against observed frequency",
     "Reliability after isotonic calibration. Deviation from the diagonal at the "
     "high-score end is expected with six positive events."),
    ("decision_curve.png",
     "Decision curve plotting net benefit against threshold probability",
     "Decision-curve analysis. Net benefit against a screening threshold, versus "
     "flagging everyone and flagging no one."),
    ("fairness_census_region.png",
     "Bar chart of model performance broken out by US Census region",
     "Performance by Census region."),
    ("fairness_ownership_category.png",
     "Bar chart of model performance broken out by hospital ownership category",
     "Performance by ownership category."),
    ("fairness_bed_size_tier.png",
     "Bar chart of model performance broken out by hospital bed-size tier",
     "Performance by bed-size tier. Read all three cautiously: subgroup counts "
     "are tiny."),
]


def _esc(x: object) -> str:
    return html.escape(str(x))


def _load_predictions() -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for model in MODEL_ORDER:
        p = PREDICTIONS_DIR / f"{model}_HOLDOUT_predictions.csv"
        if p.exists():
            out[model] = pd.read_csv(p)
    return out


def _copy_figures() -> list[tuple[str, str, str]]:
    """Copy available figures into docs/images/ and return the renderable ones."""
    DOCS_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    present = []
    for fname, alt, caption in FIGURES:
        src = FIGURES_DIR / fname
        if src.exists():
            shutil.copy2(src, DOCS_IMAGES_DIR / fname)
            present.append((fname, alt, caption))
        else:
            log.warning("Figure missing, skipping: %s", src)
    log.info("Copied %d figures to %s", len(present), DOCS_IMAGES_DIR)
    return present


def _calibration_audit(pred_dfs: dict[str, pd.DataFrame]) -> list[dict]:
    """Per-model calibration diagnostics, computed not asserted."""
    rows = []
    for model, df in pred_dfs.items():
        if "y_prob_raw" not in df or "y_prob_calibrated" not in df:
            continue
        d = assert_calibration_not_degenerate(
            df["y_prob_raw"], df["y_prob_calibrated"],
            context=f"{model} holdout", raise_on_fail=False)
        rows.append({
            "model": model,
            "n_distinct": int(d["n_distinct_calibrated"]),
            "rank_corr": d["rank_correlation"],
            "frac_at_mode": d["frac_at_mode"],
            "healthy": d["n_distinct_calibrated"] >= 10 and d["rank_correlation"] >= 0.95,
        })
    return rows


def _positive_ranks(df: pd.DataFrame) -> pd.DataFrame:
    """Where the true closures landed in the model's ranking."""
    d = df.copy()
    col = "y_prob_calibrated" if "y_prob_calibrated" in d else "y_prob_raw"
    d["rank"] = d[col].rank(ascending=False, method="min").astype(int)
    d["pct"] = 100.0 * (1.0 - (d["rank"] - 1) / len(d))
    return d[d["y_true"] == 1].sort_values("rank")


def _sparkline(probs: np.ndarray, width: int = 260, height: int = 44) -> str:
    """Inline SVG histogram on a log-count scale, so a spike does not flatten it."""
    hist, _ = np.histogram(probs, bins=40)
    scaled = np.log1p(hist)
    top = scaled.max() if scaled.max() > 0 else 1.0
    bw = width / len(scaled)
    bars = []
    for i, v in enumerate(scaled):
        h = max(1.0, (v / top) * height)
        bars.append(
            f'<rect x="{i * bw:.2f}" y="{height - h:.2f}" '
            f'width="{max(1.0, bw - 1):.2f}" height="{h:.2f}" class="spark-bar"/>')
    return (f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" '
            f'role="img" aria-label="Distribution of predicted risk scores, '
            f'log-scaled counts across 40 bins" preserveAspectRatio="none">'
            f'{"".join(bars)}</svg>')


def _fmt_pct(x: float, dp: int = 4) -> str:
    return f"{x * 100:.{dp}f}%"


def generate_dashboard() -> Path:
    """Build docs/index.html from the current modeling artifacts."""
    log.info("Generating evaluation report...")

    pred_dfs = _load_predictions()
    if not pred_dfs:
        log.warning("No prediction files found. Run `python run.py evaluate` first.")
        return DOCS_DIR / "index.html"

    results_path = REPORTS_DIR / "modeling" / "holdout_results.csv"
    results = pd.read_csv(results_path) if results_path.exists() else pd.DataFrame()
    figures = _copy_figures()
    audit = _calibration_audit(pred_dfs)

    any_ref = next(iter(pred_dfs.values()))
    n_rows = len(any_ref)
    n_pos = int(any_ref["y_true"].sum())
    base_rate = n_pos / n_rows if n_rows else 0.0

    p: list[str] = [_HEAD]

    # ---- masthead -------------------------------------------------------
    p.append(f"""
<header class="masthead">
  <p class="eyebrow">Held-out evaluation &middot; Phase 5</p>
  <h1>Rural hospital closure risk</h1>
  <p class="standfirst">Predicting 1-to-2-year-ahead closure or conversion for U.S.
  rural hospitals from public CMS cost-report financials. This page reports the
  one-time evaluation on the 2019&ndash;2021 hold-out, a window the models never
  saw during development.</p>
  <dl class="meta">
    <div><dt>Hold-out window</dt><dd>2019&ndash;2021</dd></div>
    <div><dt>Hospital-years</dt><dd>{n_rows:,}</dd></div>
    <div><dt>Closure events</dt><dd>{n_pos}</dd></div>
    <div><dt>Base rate</dt><dd>{_fmt_pct(base_rate, 4)}</dd></div>
    <div><dt>Generated</dt><dd>{date.today().isoformat()}</dd></div>
  </dl>
</header>
""")

    # ---- 01 calibration integrity ---------------------------------------
    p.append(_section_open("01", "Calibration integrity",
                           "Checked before anything else, because a broken "
                           "calibrator silently invalidates every number below it."))
    unhealthy = [a for a in audit if not a["healthy"]]
    if unhealthy:
        names = ", ".join(MODEL_LABELS.get(a["model"], a["model"]) for a in unhealthy)
        p.append(f"""
<div class="alert">
  <p class="alert-label">Degenerate calibration detected</p>
  <p>{_esc(names)} produced a calibration map that collapsed the model's ranking.
  A near-constant predictor scores AUROC 0.5000 by construction, so the hold-out
  metrics for the affected models below measure the calibrator, not the model.
  This page was generated from artifacts that still carry the defect &mdash;
  re-run <code>python run.py train evaluate</code> and regenerate. The banner is the guard in
  <code>tests/test_calibration.py</code> doing its job, not a rendering error.</p>
</div>
""")
    else:
        p.append('<p class="lede">All calibration maps preserved model ranking. '
                 'Hold-out metrics below are attributable to the models.</p>')

    p.append("""
<table class="data">
<caption>Isotonic maps are monotone, so they must not reorder scores and must keep
enough distinct values to threshold on. Rank correlation below 0.95, or fewer than
10 distinct values, fails the guard in
<code>src/modeling/calibration.py</code>.</caption>
<thead><tr><th scope="col">Model</th><th scope="col">Distinct values</th>
<th scope="col">Rank corr. vs raw</th><th scope="col">Share at mode</th>
<th scope="col">Verdict</th></tr></thead><tbody>""")
    for a in audit:
        cls = "ok" if a["healthy"] else "bad"
        verdict = "preserved" if a["healthy"] else "collapsed"
        p.append(
            f'<tr><th scope="row">{_esc(MODEL_LABELS.get(a["model"], a["model"]))}</th>'
            f'<td class="num">{a["n_distinct"]:,}</td>'
            f'<td class="num">{a["rank_corr"]:.3f}</td>'
            f'<td class="num">{a["frac_at_mode"] * 100:.1f}%</td>'
            f'<td><span class="tag {cls}">{verdict}</span></td></tr>')
    p.append("</tbody></table>")
    p.append(_section_close())

    # ---- 02 hold-out performance ----------------------------------------
    p.append(_section_open("02", "Hold-out performance",
                           "PR-AUC is the primary metric. At this base rate AUROC "
                           "flatters a model that ranks a handful of positives well "
                           "while flagging thousands of negatives."))
    if not results.empty:
        p.append("""
<table class="data">
<caption>One-time evaluation on 2019&ndash;2021. Hyperparameters were selected on
&le;2018 folds only, asserted in <code>tests/test_holdout_boundary.py</code>.</caption>
<thead><tr><th scope="col">Model</th><th scope="col">CV PR-AUC</th>
<th scope="col">Hold-out PR-AUC</th><th scope="col">AUROC</th>
<th scope="col">Brier</th><th scope="col">Lift over base</th></tr></thead><tbody>""")
        for _, r in results.iterrows():
            auroc = float(r["holdout_auroc"])
            flag = ' class="num suspect"' if abs(auroc - 0.5) < 1e-3 else ' class="num"'
            p.append(
                f'<tr><th scope="row">{_esc(r["label"])}</th>'
                f'<td class="num">{float(r["best_cv_pr_auc"]):.4f}</td>'
                f'<td class="num">{float(r["holdout_pr_auc"]):.4f}</td>'
                f'<td{flag}>{auroc:.4f}</td>'
                f'<td class="num">{float(r["holdout_brier"]):.6f}</td>'
                f'<td class="num">{float(r["lift_over_base"]):.1f}&times;</td></tr>')
        p.append("</tbody></table>")
        p.append('<p class="footnote">An AUROC of exactly 0.5000 is highlighted. '
                 'It is not a result &mdash; it is what a constant predictor returns, '
                 'and it means the calibration audit above should be read first.</p>')
    p.append(_section_close())

    # ---- 03 where the real closures ranked -------------------------------
    p.append(_section_open("03", "Where the real closures ranked",
                           "The question a summary metric cannot answer: of the "
                           f"{n_pos} hospitals that actually closed, how near the "
                           "top of the list did the model put them?"))
    for model in [m for m in MODEL_ORDER if m in pred_dfs]:
        pos = _positive_ranks(pred_dfs[model])
        if pos.empty:
            continue
        p.append(f'<h3>{_esc(MODEL_LABELS.get(model, model))}</h3>')
        p.append('<table class="data compact"><thead><tr>'
                 '<th scope="col">CCN</th><th scope="col">Year</th>'
                 '<th scope="col">Region</th><th scope="col">Rank</th>'
                 '<th scope="col">Percentile</th></tr></thead><tbody>')
        for _, r in pos.iterrows():
            p.append(
                f'<tr><th scope="row">{_esc(r["pn"])}</th>'
                f'<td class="num">{int(r["ayear"])}</td>'
                f'<td>{_esc(r.get("census_region", "&mdash;"))}</td>'
                f'<td class="num">{int(r["rank"]):,} of {n_rows:,}</td>'
                f'<td class="num">{r["pct"]:.1f}</td></tr>')
        p.append("</tbody></table>")
    p.append('<p class="footnote">Ranks, not scores. A calibrated probability of 0.4% '
             'sounds like nothing until you note the base rate is '
             f'{_fmt_pct(base_rate, 3)}.</p>')
    p.append(_section_close())

    # ---- 04 score distribution ------------------------------------------
    p.append(_section_open("04", "Score distribution",
                           "40 bins, counts on a log scale so a single spike does "
                           "not flatten the rest of the shape."))
    p.append('<div class="dist-grid">')
    for model in [m for m in MODEL_ORDER if m in pred_dfs]:
        df = pred_dfs[model]
        col = "y_prob_calibrated" if "y_prob_calibrated" in df else "y_prob_raw"
        probs = df[col].to_numpy(dtype=float)
        p.append(f"""
<figure class="dist">
  <figcaption>{_esc(MODEL_LABELS.get(model, model))}</figcaption>
  {_sparkline(probs)}
  <div class="axis"><span>{_fmt_pct(float(probs.min()), 3)}</span>
  <span>{_fmt_pct(float(probs.max()), 3)}</span></div>
  <dl class="stats">
    <div><dt>median</dt><dd>{_fmt_pct(float(np.median(probs)), 3)}</dd></div>
    <div><dt>95th</dt><dd>{_fmt_pct(float(np.percentile(probs, 95)), 3)}</dd></div>
    <div><dt>distinct</dt><dd>{np.unique(probs).size:,}</dd></div>
  </dl>
</figure>""")
    p.append("</div>")
    p.append(_section_close())

    # ---- 05 figures ------------------------------------------------------
    if figures:
        p.append(_section_open("05", "Diagnostics",
                               "Interpretability, calibration, net benefit, and "
                               "fairness slices."))
        for fname, alt, caption in figures:
            p.append(f"""
<figure class="plate">
  <img src="images/{_esc(fname)}" alt="{_esc(alt)}" loading="lazy">
  <figcaption>{caption}</figcaption>
</figure>""")
        p.append(_section_close())

    # ---- 06 limits -------------------------------------------------------
    p.append(_section_open("06", "How to read this", ""))
    p.append(f"""
<div class="limits">
  <p><span class="lim">Sample size.</span> {n_pos} positive events in {n_rows:,} rows.
  Every point estimate here carries wide uncertainty and none should be quoted
  without that qualifier.</p>
  <p><span class="lim">Policy shock.</span> The hold-out overlaps the pandemic.
  CARES Act and Provider Relief Fund transfers altered hospital finances in ways
  no pre-2019 training data encodes.</p>
  <p><span class="lim">Screening, not prediction.</span> Scores rank hospital-years
  by relative risk. They are not probabilities anyone should act on, and the
  <a href="https://github.com/CCallahan308/rural-hospital-distress/blob/main/reports/model_card.md">model
  card</a> lists the out-of-scope uses explicitly.</p>
  <p><span class="lim">Historical, not current.</span> All scores cover 1997&ndash;2021
  and are published for reproducibility. They say nothing about any hospital's
  condition today.</p>
  <p><span class="lim">Identifiers.</span> Keyed by CMS Certification Number, a public
  identifier. Every input is public CMS data &mdash; HCRIS cost reports and the UNC
  Sheps Center closure list. No PII beyond public records.</p>
</div>
<p class="colophon">Generated by <code>python run.py dashboard</code>
(<code>src/scoring/dashboard.py</code>) from the artifacts in
<code>reports/modeling/</code>. No JavaScript and no tracking. The only external
request is a webfont from Google Fonts; the page renders correctly in a system
serif without it.</p>
""")
    p.append(_section_close())

    p.append(_TAIL)
    html_text = "\n".join(p)

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DOCS_DIR / "index.html"
    out_path.write_text(html_text, encoding="utf-8")
    (REPORTS_DIR / "scoring_dashboard.html").write_text(html_text, encoding="utf-8")
    log.info("Report saved: %s (%.1f KB)", out_path, len(html_text) / 1024)
    return out_path


def _section_open(num: str, title: str, standfirst: str) -> str:
    sf = f'<p class="standfirst">{standfirst}</p>' if standfirst else ""
    return (f'<section><div class="rail"><span class="num">{num}</span></div>'
            f'<div class="body"><h2>{_esc(title)}</h2>{sf}')


def _section_close() -> str:
    return "</div></section>"




_HEAD = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rural hospital closure risk — held-out evaluation</title>
<meta name="description" content="One-time held-out evaluation of models predicting
1-to-2-year-ahead closure risk for US rural hospitals from public CMS cost-report data.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet"
 href="https://fonts.googleapis.com/css2?family=Spectral:ital,wght@0,300;0,400;0,600;1,400&amp;family=IBM+Plex+Mono:wght@400;500&amp;display=swap">
<style>
:root{
  --paper:#FBFAF7; --paper-2:#F4F2EC; --ink:#191813; --ink-2:#54514A;
  --ink-3:#8A867C; --rule:#DCD8CC; --rule-2:#C4BFB0;
  --flag:#8C2F16; --flag-bg:#F6EAE5; --good:#14503F; --good-bg:#E6EFEA;
  --serif:'Spectral',Georgia,'Times New Roman',serif;
  --mono:'IBM Plex Mono',ui-monospace,'SF Mono',Menlo,monospace;
}
@media (prefers-color-scheme:dark){
  :root{
    --paper:#14140F; --paper-2:#1D1D17; --ink:#EDEAE0; --ink-2:#AFAB9F;
    --ink-3:#7E7A70; --rule:#2E2E26; --rule-2:#434237;
    --flag:#E2907A; --flag-bg:#2C1913; --good:#7FC3AA; --good-bg:#12241D;
  }
}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);
  font-family:var(--serif);font-weight:300;font-size:17px;line-height:1.65;
  -webkit-font-smoothing:antialiased}
.masthead,section{max-width:1020px;margin:0 auto;padding:0 32px}
.masthead{padding-top:72px;padding-bottom:40px}
.eyebrow{font-family:var(--mono);font-size:11px;letter-spacing:.14em;
  text-transform:uppercase;color:var(--ink-3);margin:0 0 20px}
h1{font-family:var(--serif);font-weight:600;font-size:52px;line-height:1.08;
  letter-spacing:-.02em;margin:0 0 20px;max-width:16ch}
.standfirst{font-size:19px;line-height:1.6;color:var(--ink-2);margin:0;max-width:62ch}
.masthead .standfirst{font-size:21px;font-style:italic;color:var(--ink-2)}
.meta{display:flex;flex-wrap:wrap;gap:0 40px;margin:36px 0 0;padding-top:22px;
  border-top:1px solid var(--rule)}
.meta div{margin:0}
.meta dt{font-family:var(--mono);font-size:10px;letter-spacing:.12em;
  text-transform:uppercase;color:var(--ink-3);margin-bottom:3px}
.meta dd{font-family:var(--mono);font-size:15px;margin:0;color:var(--ink)}
section{display:grid;grid-template-columns:80px minmax(0,1fr);gap:0 32px;
  padding-top:52px;padding-bottom:52px;border-top:1px solid var(--rule)}
.rail .num{font-family:var(--mono);font-size:12px;letter-spacing:.1em;
  color:var(--ink-3);position:sticky;top:24px;display:block}
h2{font-family:var(--serif);font-weight:600;font-size:30px;line-height:1.2;
  letter-spacing:-.01em;margin:0 0 12px}
h3{font-family:var(--mono);font-weight:500;font-size:12px;letter-spacing:.1em;
  text-transform:uppercase;color:var(--ink-2);margin:32px 0 10px}
.lede{font-size:18px;color:var(--ink-2);margin:20px 0 0;max-width:62ch}
table.data{width:100%;border-collapse:collapse;margin:28px 0 0;
  font-family:var(--mono);font-size:13px;font-weight:400}
table.data caption{caption-side:bottom;text-align:left;font-family:var(--serif);
  font-size:15px;font-style:italic;color:var(--ink-2);padding-top:14px;
  line-height:1.55;max-width:62ch}
table.data th[scope=col]{text-align:left;font-weight:500;font-size:10px;
  letter-spacing:.1em;text-transform:uppercase;color:var(--ink-3);
  padding:0 14px 8px 0;border-bottom:1px solid var(--rule-2)}
table.data th[scope=row]{text-align:left;font-weight:400;font-family:var(--serif);
  font-size:16px;padding:11px 14px 11px 0;color:var(--ink)}
table.data td{padding:11px 14px 11px 0;border-bottom:1px solid var(--rule);
  color:var(--ink-2)}
table.data th[scope=row]{border-bottom:1px solid var(--rule)}
table.data tbody tr:last-child td,table.data tbody tr:last-child th{border-bottom:none}
table.data.compact{font-size:12px}
.num{font-variant-numeric:tabular-nums;white-space:nowrap}
.suspect{color:var(--flag);font-weight:500;position:relative}
.suspect::after{content:'';position:absolute;left:0;right:14px;bottom:6px;
  height:1px;background:var(--flag);opacity:.5}
.tag{font-family:var(--mono);font-size:10px;letter-spacing:.08em;
  text-transform:uppercase;padding:3px 8px;white-space:nowrap}
.tag.ok{background:var(--good-bg);color:var(--good)}
.tag.bad{background:var(--flag-bg);color:var(--flag)}
.alert{margin:24px 0 0;padding:20px 24px;background:var(--flag-bg);
  border-top:3px solid var(--flag);border-radius:0}
.alert-label{font-family:var(--mono);font-size:10px;letter-spacing:.12em;
  text-transform:uppercase;color:var(--flag);margin:0 0 8px;font-weight:500}
.alert p{margin:0;color:var(--flag);font-size:16px;max-width:62ch}
.footnote{font-size:15px;font-style:italic;color:var(--ink-3);margin:22px 0 0;
  max-width:62ch}
.dist-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));
  gap:28px;margin-top:28px}
figure.dist{margin:0}
figure.dist figcaption{font-family:var(--mono);font-size:11px;letter-spacing:.08em;
  text-transform:uppercase;color:var(--ink-2);margin-bottom:10px}
.spark-bar{fill:var(--ink-2)}
.axis{display:flex;justify-content:space-between;font-family:var(--mono);
  font-size:10px;color:var(--ink-3);margin-top:5px;padding-top:5px;
  border-top:1px solid var(--rule)}
.stats{display:flex;gap:20px;margin:12px 0 0}
.stats div{margin:0}
.stats dt{font-family:var(--mono);font-size:9px;letter-spacing:.1em;
  text-transform:uppercase;color:var(--ink-3)}
.stats dd{font-family:var(--mono);font-size:13px;margin:2px 0 0;color:var(--ink)}
figure.plate{margin:36px 0 0;padding-top:0}
figure.plate img{width:100%;height:auto;display:block;background:var(--paper-2);
  border:1px solid var(--rule)}
figure.plate figcaption{font-size:15px;font-style:italic;color:var(--ink-2);
  margin-top:12px;max-width:62ch;line-height:1.55}
.limits p{margin:0 0 18px;max-width:62ch;color:var(--ink-2);font-size:17px}
.lim{font-family:var(--mono);font-size:11px;letter-spacing:.08em;
  text-transform:uppercase;color:var(--ink);margin-right:8px}
.colophon{font-family:var(--mono);font-size:11px;line-height:1.7;color:var(--ink-3);
  margin:40px 0 0;padding-top:20px;border-top:1px solid var(--rule);max-width:62ch}
code{font-family:var(--mono);font-size:.88em;background:var(--paper-2);
  padding:1px 5px;color:var(--ink-2)}
a{color:var(--ink);text-decoration:underline;text-decoration-color:var(--rule-2);
  text-underline-offset:3px}
a:hover{text-decoration-color:var(--ink)}
@media (max-width:720px){
  .masthead,section{padding-left:22px;padding-right:22px}
  .masthead{padding-top:44px}
  h1{font-size:36px}
  section{grid-template-columns:1fr;gap:0}
  .rail{margin-bottom:14px}
  .rail .num{position:static}
  .meta{gap:0 26px}
  table.data{font-size:12px}
}
@media print{
  body{background:#fff}
  section{break-inside:avoid}
}
</style>
</head>
<body>
"""

_TAIL = """
</body>
</html>
"""


def main() -> None:
    generate_dashboard()


if __name__ == "__main__":
    main()
