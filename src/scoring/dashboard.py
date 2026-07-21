#!/usr/bin/env python
"""Generate a static HTML dashboard for the rural hospital closure-risk model.

Outputs ``reports/scoring_dashboard.html`` — a self-contained static page
showing cohort risk distribution, model comparison, and worked examples.

Usage::

    python -m src.scoring.dashboard
    # or
    python src/scoring/dashboard.py
"""

from __future__ import annotations

import base64
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.utils import get_logger

log = get_logger(__name__)

PROJECT_ROOT = config.PROJECT_ROOT
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "modeling" / "figures"
PREDICTIONS_DIR = REPORTS_DIR / "modeling" / "predictions"


def _img_to_base64(path: Path) -> str:
    """Encode an image file as a base64 data URI."""
    if not path.exists():
        return ""
    data = path.read_bytes()
    ext = path.suffix.lstrip(".")
    return f"data:image/{ext};base64,{base64.b64encode(data).decode()}"


def generate_dashboard() -> Path:
    """Generate the static HTML dashboard."""
    log.info("Generating scoring dashboard...")

    # Load prediction data
    pred_dfs = {}
    for model in ["xgboost", "discrete_hazard", "penalized_logistic"]:
        p = PREDICTIONS_DIR / f"{model}_HOLDOUT_predictions.csv"
        if p.exists():
            pred_dfs[model] = pd.read_csv(p)

    if not pred_dfs:
        log.warning("No prediction files found. Run Phase 5 first.")
        return REPORTS_DIR / "scoring_dashboard.html"

    # Build HTML
    html_parts = [_HTML_HEAD]

    # Title
    html_parts.append("<h1>Rural Hospital Closure-Risk Dashboard</h1>")
    html_parts.append("<p class='subtitle'>Static view of the Phase 5 held-out "
                      "evaluation (2019-2021). All metrics carry wide uncertainty "
                      "due to only 6 positives.</p>")

    # Summary table
    html_parts.append("<h2>Model Performance Summary</h2>")
    results_path = REPORTS_DIR / "modeling" / "holdout_results.csv"
    if results_path.exists():
        results = pd.read_csv(results_path)
        html_parts.append("<table class='metrics-table'>")
        html_parts.append("<tr><th>Model</th><th>Holdout PR-AUC</th>"
                          "<th>Holdout AUROC</th><th>Holdout Brier</th>"
                          "<th>Base Rate</th><th>Positives</th></tr>")
        for _, r in results.iterrows():
            html_parts.append(
                f"<tr><td>{r['label']}</td>"
                f"<td>{r['holdout_pr_auc']:.4f}</td>"
                f"<td>{r['holdout_auroc']:.4f}</td>"
                f"<td>{r['holdout_brier']:.6f}</td>"
                f"<td>{r['base_rate']:.6f}</td>"
                f"<td>{int(r['n_positive'])}</td></tr>")
        html_parts.append("</table>")

    # Risk distribution histogram
    html_parts.append("<h2>Risk Score Distribution (Holdout 2019-2021)</h2>")
    for model, pred_df in pred_dfs.items():
        probs = pred_df["y_prob_calibrated"].values
        hist, edges = np.histogram(probs, bins=50)
        html_parts.append(f"<h3>{model}</h3>")
        html_parts.append("<div class='histogram'>")
        max_h = max(hist) if max(hist) > 0 else 1
        for i, h in enumerate(hist):
            pct = h / len(probs) * 100
            bar_h = h / max_h * 100
            html_parts.append(
                f"<div class='bar' style='height:{bar_h:.1f}%;' "
                f"title='{edges[i]:.4f}-{edges[i+1]:.4f}: {h} ({pct:.1f}%)'></div>")
        html_parts.append("</div>")
        html_parts.append(f"<p>Mean: {np.mean(probs):.4%} | "
                          f"Median: {np.median(probs):.4%} | "
                          f"Max: {np.max(probs):.4%} | "
                          f"95th pct: {np.percentile(probs, 95):.4%}</p>")

    # Top-risk hospitals
    html_parts.append("<h2>Highest-Risk Hospitals (Top 10, XGBoost)</h2>")
    if "xgboost" in pred_dfs:
        top = pred_dfs["xgboost"].nlargest(10, "y_prob_calibrated")
        html_parts.append("<table class='metrics-table'>")
        html_parts.append("<tr><th>CCN</th><th>Year</th><th>Risk Score</th>"
                          "<th>Actual</th><th>Region</th></tr>")
        for _, r in top.iterrows():
            actual = "CLOSED" if r["y_true"] == 1 else "—"
            region = r.get("census_region", "?")
            html_parts.append(
                f"<tr><td>{r['pn']}</td><td>{int(r['ayear'])}</td>"
                f"<td class='risk-cell'>{r['y_prob_calibrated']:.4%}</td>"
                f"<td>{actual}</td><td>{region}</td></tr>")
        html_parts.append("</table>")

    # Figures
    html_parts.append("<h2>Analysis Figures</h2>")

    # SHAP summary
    shap_img = _img_to_base64(FIGURES_DIR / "shap_summary.png")
    if shap_img:
        html_parts.append("<h3>SHAP Feature Importance (XGBoost)</h3>")
        html_parts.append(f"<img src='{shap_img}' class='figure' />")

    # Decision curve
    dc_img = _img_to_base64(FIGURES_DIR / "decision_curve.png")
    if dc_img:
        html_parts.append("<h3>Decision Curve / Net Benefit</h3>")
        html_parts.append(f"<img src='{dc_img}' class='figure' />")

    # Fairness
    for name in ["census_region", "ownership_category", "bed_size_tier"]:
        img = _img_to_base64(FIGURES_DIR / f"fairness_{name}.png")
        if img:
            html_parts.append(f"<h3>Fairness: {name.replace('_', ' ').title()}</h3>")
            html_parts.append(f"<img src='{img}' class='figure' />")

    # Warning footer
    html_parts.append("""
    <div class='warning-box'>
        <h3>Important Limitations</h3>
        <ul>
            <li><strong>Hold-out failure:</strong> No model identified any of
                the 6 true positives in the 2019-2021 hold-out. These scores
                are shown for transparency, not for operational use.</li>
            <li><strong>Tiny positive count:</strong> 6 positives out of 11,760
                rows. All metrics have very wide confidence intervals.</li>
            <li><strong>COVID confounding:</strong> The hold-out period overlaps
                the pandemic, which altered hospital financial dynamics.</li>
            <li><strong>Screening only:</strong> The score is a screening signal,
                not a prediction. See <code>reports/model_card.md</code>.</li>
        </ul>
    </div>
    """)

    html_parts.append(_HTML_TAIL)

    html_text = "\n".join(html_parts)
    out_path = REPORTS_DIR / "scoring_dashboard.html"
    out_path.write_text(html_text, encoding="utf-8")
    log.info("Dashboard saved: %s", out_path)
    return out_path


_HTML_HEAD = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Rural Hospital Closure-Risk Dashboard</title>
<style>
body {
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    max-width: 1100px; margin: 0 auto; padding: 20px;
    background: #f8f9fa; color: #333; line-height: 1.6;
}
h1 { color: #2c3e50; border-bottom: 3px solid #3498db; padding-bottom: 10px; }
h2 { color: #2c3e50; margin-top: 30px; }
h3 { color: #34495e; }
.subtitle { color: #7f8c8d; font-style: italic; }
table { border-collapse: collapse; width: 100%; margin: 15px 0; }
th, td { border: 1px solid #ddd; padding: 8px 12px; text-align: left; }
th { background: #3498db; color: white; }
tr:nth-child(even) { background: #ecf0f1; }
.risk-cell { font-weight: bold; color: #e74c3c; }
.figure { max-width: 100%; border: 1px solid #ddd; margin: 10px 0; }
.histogram {
    display: flex; align-items: flex-end; height: 150px; gap: 1px;
    background: #ecf0f1; padding: 10px; border-radius: 4px;
}
.bar {
    flex: 1; background: #3498db; min-height: 1px;
    border-radius: 2px 2px 0 0; transition: opacity 0.2s;
}
.bar:hover { opacity: 0.7; }
.warning-box {
    background: #fff3cd; border: 1px solid #ffc107; border-radius: 8px;
    padding: 15px 20px; margin: 20px 0;
}
.warning-box h3 { color: #856404; margin-top: 0; }
</style>
</head>
<body>
"""

_HTML_TAIL = """
</body>
</html>
"""


def main() -> None:
    generate_dashboard()


if __name__ == "__main__":
    main()
