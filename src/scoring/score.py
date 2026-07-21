#!/usr/bin/env python
"""Scoring CLI — predict closure risk for a hospital-year from CCN + year.

Usage::

    python -m src.scoring.score --ccn 010001 --year 2021
    python -m src.scoring.score --ccn 010001 --year 2021 --model xgboost

Loads the holdout model bundle, retrieves the hospital's financial features
from the panel, and prints the calibrated risk score plus top SHAP drivers.
"""

from __future__ import annotations

import argparse

import joblib
import numpy as np
import pandas as pd

from src import config
from src.features.geography import add_geography
from src.modeling.data_prep import compute_tenure, load_panel
from src.utils import get_logger

log = get_logger(__name__)

PROJECT_ROOT = config.PROJECT_ROOT
MODELS_DIR = PROJECT_ROOT / "models"


def _add_year_intercepts(df: pd.DataFrame, *, year_col: str = "ayear") -> pd.DataFrame:
    out = df.copy()
    years = sorted(out[year_col].unique())
    for y in years[1:]:
        out[f"_yr_{int(y)}"] = (out[year_col] == y).astype(float)
    return out


def score_hospital(
    ccn: str,
    year: int,
    model_name: str = "xgboost",
) -> dict:
    """Score a single hospital-year.

    Parameters
    ----------
    ccn : str
        CMS Certification Number (6-digit, zero-padded).
    year : int
        Calendar year of the prediction point.
    model_name : str
        Which model to use: 'xgboost', 'discrete_hazard', 'penalized_logistic'.

    Returns
    -------
    dict with keys: ccn, year, model, risk_raw, risk_calibrated, base_rate,
    top_drivers (list of (feature, shap_value) tuples).
    """
    bundle_path = MODELS_DIR / f"{model_name}_holdout.joblib"
    if not bundle_path.exists():
        raise FileNotFoundError(
            f"Model bundle not found: {bundle_path}\n"
            f"Run `python run_phase5_evaluation.py` first.")
    bundle = joblib.load(bundle_path)
    model = bundle["model"]
    pre = bundle["preprocessor"]
    cal = bundle["calibrator"]
    feature_names = bundle["feature_names"]

    # Load the panel and find the hospital-year row
    df = load_panel()
    df = compute_tenure(df)

    # Try to find the row — CCN may be stored as int or str
    ccn_str = str(ccn).zfill(6)
    ccn_int = int(ccn_str)
    mask = (df["pn"].astype(str).str.zfill(6) == ccn_str) & (df["ayear"] == year)
    if mask.sum() == 0:
        raise ValueError(
            f"Hospital-year not found: CCN={ccn_str}, year={year}.\n"
            f"Check that the CCN exists in the HCRIS panel for that year.")

    row = df[mask].iloc[0:1].copy()

    # Add year intercepts for discrete_hazard
    if bundle.get("add_year_intercepts", False):
        row = _add_year_intercepts(row)
        # Add missing year columns from training
        yr_cols_needed = [c for c in feature_names if c.startswith("_yr_")]
        for yc in yr_cols_needed:
            if yc not in row.columns:
                row[yc] = 0.0

    X = pre.transform(row)
    y_prob_raw = float(model.predict_proba(X)[0, 1])
    y_prob_cal = float(cal.transform(np.array([y_prob_raw]))[0])

    # SHAP drivers (XGBoost only)
    top_drivers = []
    if model_name == "xgboost":
        try:
            import shap
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(X)
            sv = sv.ravel() if sv.ndim > 1 else sv
            # Map to feature names from preprocessor output
            out_names = pre.get_feature_names_out()
            if len(sv) == len(out_names):
                ranked = sorted(zip(out_names, sv), key=lambda x: abs(x[1]), reverse=True)
                top_drivers = [(f, float(v)) for f, v in ranked[:5]
                               if not f.startswith("_yr_") and not f.endswith("__missing")]
        except Exception as e:
            log.warning("SHAP computation failed: %s", e)

    base_rate = float(bundle.get("base_rate", 0.0))

    # Add geography info
    geo = add_geography(row.copy(), ccn_col="pn")

    def _safe_get(df, col, default="?"):
        if col in df.columns and len(df) > 0:
            return str(df[col].iloc[0])
        return default

    return {
        "ccn": ccn_str,
        "year": year,
        "model": model_name,
        "hospital_name": _safe_get(row, "provider_name", "Unknown"),
        "state": _safe_get(geo, "state_code"),
        "region": _safe_get(geo, "census_region"),
        "risk_raw": y_prob_raw,
        "risk_calibrated": y_prob_cal,
        "base_rate": base_rate,
        "lift_over_base": y_prob_cal / base_rate if base_rate > 0 else float("inf"),
        "top_drivers": top_drivers,
    }


def format_report(result: dict) -> str:
    """Format the scoring result as a human-readable report."""
    lines = []
    lines.append("=" * 60)
    lines.append("RURAL HOSPITAL CLOSURE-RISK SCORE")
    lines.append("=" * 60)
    lines.append(f"CCN:           {result['ccn']}")
    lines.append(f"Year:          {result['year']}")
    lines.append(f"Hospital:      {result.get('hospital_name', 'Unknown')}")
    lines.append(f"State/Region:  {result.get('state', '?')} / {result.get('region', '?')}")
    lines.append(f"Model:         {result['model']}")
    lines.append("-" * 60)
    lines.append(f"Calibrated risk:   {result['risk_calibrated']:.4%}")
    lines.append(f"Raw model score:   {result['risk_raw']:.4%}")
    lines.append(f"Base rate (CV):    {result['base_rate']:.4%}")
    lines.append(f"Lift over base:    {result['lift_over_base']:.1f}x")
    lines.append("-" * 60)

    if result["top_drivers"]:
        lines.append("Top SHAP drivers (XGBoost):")
        for i, (feat, val) in enumerate(result["top_drivers"], 1):
            direction = "risk++" if val > 0 else "risk--"
            clean = feat.replace("_feat", "").replace("_", " ")
            lines.append(f"  {i}. {clean:30s}  {val:+.3f}  ({direction})")
    else:
        lines.append("(SHAP drivers available for XGBoost only)")

    lines.append("-" * 60)
    lines.append("NOTE: This score is a screening signal, not a prediction.")
    lines.append("      The model failed to generalize to the 2019-2021 hold-out.")
    lines.append("      Use with caution. See reports/model_card.md.")
    lines.append("=" * 60)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score a rural hospital's closure risk.")
    parser.add_argument("--ccn", required=True, type=str,
                        help="CMS Certification Number (6-digit)")
    parser.add_argument("--year", required=True, type=int,
                        help="Prediction-point year")
    parser.add_argument("--model", default="xgboost",
                        choices=["xgboost", "discrete_hazard", "penalized_logistic"],
                        help="Which model to use (default: xgboost)")
    args = parser.parse_args()

    result = score_hospital(args.ccn, args.year, args.model)
    print(format_report(result))


if __name__ == "__main__":
    main()
