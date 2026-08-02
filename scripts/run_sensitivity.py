#!/usr/bin/env python
"""Sensitivity experiments: pre-COVID holdout + K=1 horizon.

Two experiments that test the COVID-distribution-shift hypothesis:

  1. **Pre-COVID holdout (2017-2018):**  Re-select hyperparameters on <=2016
     folds, train on <=2016, score on 2017-2018.  If models recover, it
     confirms COVID broke the feature->outcome linkage.

  2. **K=1 horizon:**  Recompute targets with K=1 (closes within 1 year
     instead of 2), then run the full pipeline.  More labelable rows,
     potentially more positives, and a shorter (easier) prediction window.

Outputs go to ``reports/modeling/sensitivity/`` with distinct filenames so
the primary Phase-5 artifacts are never overwritten.

Usage::

    python scripts/run_sensitivity.py            # run both experiments
    python scripts/run_sensitivity.py --precovid # only pre-COVID holdout
    python scripts/run_sensitivity.py --k1       # only K=1 horizon
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.modeling.calibration import (
    assert_calibration_not_degenerate,
    fit_calibrator_out_of_fold,
)
from src.modeling.data_prep import (
    LOGISTIC_FEATURES,
    TREE_FEATURES,
    compute_tenure,
    filter_modelable,
    load_panel,
)
from src.modeling.hparam_search import run_hyperparameter_search
from src.modeling.metrics_ext import (
    compute_classification_metrics,
    compute_lift_at_top_k,
)
from src.modeling.models import (
    build_discrete_hazard,
    build_penalized_logistic,
    build_xgboost,
)
from src.modeling.preprocessing import LeakageSafePreprocessor
from src.modeling.temporal_cv import temporal_cv_split
from src.utils import get_logger, set_global_seed

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

log = get_logger("sensitivity")

PROJECT_ROOT = config.PROJECT_ROOT
SENSITIVITY_DIR = PROJECT_ROOT / "reports" / "modeling" / "sensitivity"
SENSITIVITY_DIR.mkdir(parents=True, exist_ok=True)

SEED = config.SEED
N_TRIALS = 15
MIN_TRAIN_YEARS = 6
VAL_WINDOW = 2
CALIBRATION_METHOD = "isotonic"

MODELS = {
    "discrete_hazard": {
        "features": LOGISTIC_FEATURES,
        "label": "Discrete-time hazard",
        "add_year_intercepts": True,
    },
    "xgboost": {
        "features": TREE_FEATURES,
        "label": "XGBoost",
        "add_year_intercepts": False,
    },
    "penalized_logistic": {
        "features": LOGISTIC_FEATURES,
        "label": "L2-penalized logistic",
        "add_year_intercepts": False,
    },
}

set_global_seed(SEED)


# ---------------------------------------------------------------------------
# Helpers (mirrors of run_phase5_evaluation.py helpers)
# ---------------------------------------------------------------------------
def _add_year_intercepts(df: pd.DataFrame, *, year_col: str = "ayear") -> pd.DataFrame:
    out = df.copy()
    years = sorted(out[year_col].unique())
    for y in years[1:]:
        out[f"_yr_{int(y)}"] = (out[year_col] == y).astype(float)
    return out


def _hazard_features(base_features: list[str], df: pd.DataFrame) -> list[str]:
    yr_cols = [c for c in df.columns if c.startswith("_yr_")]
    return list(base_features) + yr_cols


def _recompute_targets_k1(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute binary target with K=1 horizon on the existing panel.

    Uses ``event_time`` (already computed before post-closure row dropping)
    so the labelability check is correct even though post-closure rows were
    removed. For K=1:
      - Positive if the hospital closes in exactly 1 year (event_time == 1
        and event observed).
      - Labelable if event_time >= 1 (hospital observed for at least one
        more year, or we know the closure outcome).
    """
    out = df.copy()

    # event_time = closure_year - ayear for closers (>= 1 for pre-closure rows)
    # event_time = last_year - ayear for non-closers (>= 0)
    will_close_k1 = (out["event_observed"] == 1) & (out["event_time"] == 1)
    labelable_k1 = out["event_time"] >= 1

    out["target_close_within_k"] = np.where(
        labelable_k1, will_close_k1.astype(int), np.nan)
    out["target_labelable"] = labelable_k1.astype(int)
    n_pos = int(out["target_close_within_k"].fillna(0).sum())
    log.info("K=1 targets recomputed: %d labelable, %d positives",
             int(out["target_labelable"].sum()), n_pos)
    return out


# ---------------------------------------------------------------------------
# Core evaluation (parameterized)
# ---------------------------------------------------------------------------
def run_experiment(
    label: str,
    holdout_start_year: int,
    df_override: pd.DataFrame | None = None,
    holdout_end_year: int | None = None,
) -> dict[str, Any]:
    """Run a full train + holdout evaluation for one experiment.

    Parameters
    ----------
    label:
        Short label for output files (e.g. 'precovid', 'k1').
    holdout_start_year:
        First year of the holdout window.
    df_override:
        If provided, use this panel instead of loading from disk (for K=1
        where targets are recomputed).
    holdout_end_year:
        Last year of holdout (inclusive). If None, uses the max year in
        the panel where target is labelable.
    """
    t0 = time.time()
    log.info("=" * 70)
    log.info("EXPERIMENT: %s  (holdout >= %d)", label, holdout_start_year)
    log.info("=" * 70)

    out_dir = SENSITIVITY_DIR / label
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Load data ---
    if df_override is not None:
        df = df_override
    else:
        df = load_panel()
    df = compute_tenure(df)
    clf_df = filter_modelable(df, require_label=True)

    clf_cv = clf_df[clf_df["ayear"] < holdout_start_year].copy()

    if holdout_end_year is not None:
        clf_holdout = clf_df[
            (clf_df["ayear"] >= holdout_start_year) &
            (clf_df["ayear"] <= holdout_end_year)
        ].copy()
    else:
        clf_holdout = clf_df[clf_df["ayear"] >= holdout_start_year].copy()

    br_cv = clf_cv["target_close_within_k"].mean()
    br_ho = clf_holdout["target_close_within_k"].mean()
    n_pos_ho = int(clf_holdout["target_close_within_k"].sum())

    log.info("CV: %d rows, base rate=%.6f (%d pos)",
             len(clf_cv), br_cv, int(clf_cv["target_close_within_k"].sum()))
    log.info("Holdout: %d rows, base rate=%.6f (%d pos)",
             len(clf_holdout), br_ho, n_pos_ho)

    assert clf_cv["ayear"].max() < holdout_start_year, "Leakage!"
    log.info("Leakage guard PASS: max CV year=%d < holdout start=%d",
             int(clf_cv["ayear"].max()), holdout_start_year)

    # --- Temporal CV folds ---
    folds = temporal_cv_split(
        clf_cv,
        min_train_years=MIN_TRAIN_YEARS,
        val_window=VAL_WINDOW,
        holdout_start_year=holdout_start_year,
    )
    log.info("Temporal folds: %d", len(folds))
    for f in folds:
        log.info("  %s", f.description)

    # --- Hyperparameter search ---
    cv_with_yr = _add_year_intercepts(clf_cv)
    search_results: dict[str, dict[str, Any]] = {}
    for name, cfg in MODELS.items():
        log.info("--- Hparam search: %s ---", cfg["label"])
        data = cv_with_yr if cfg["add_year_intercepts"] else clf_cv
        feats = (_hazard_features(cfg["features"], cv_with_yr)
                 if cfg["add_year_intercepts"] else cfg["features"])
        search_results[name] = run_hyperparameter_search(
            name, folds, data, feats, n_trials=N_TRIALS, seed=SEED)

    with open(out_dir / "hparam_search.json", "w") as f:
        json.dump(search_results, f, indent=2, default=str)

    # --- Train final models on all CV data ---
    predictions: dict[str, pd.DataFrame] = {}
    results_rows: list[dict] = []

    for name, cfg in MODELS.items():
        log.info("Training %s on %d CV rows...", cfg["label"], len(clf_cv))
        best_params = search_results[name]["best_params"]
        data = cv_with_yr if cfg["add_year_intercepts"] else clf_cv
        feats = (_hazard_features(cfg["features"], cv_with_yr)
                 if cfg["add_year_intercepts"] else cfg["features"])

        pre = LeakageSafePreprocessor(feature_names=feats, scale=True)
        pre.fit(data)
        X = pre.transform(data)
        y = clf_cv["target_close_within_k"].values.astype(int)
        spw = (y == 0).sum() / max(1, y.sum())

        def _factory(nm=name, bp=best_params, w=spw):
            if nm == "xgboost":
                return build_xgboost(bp, seed=SEED, scale_pos_weight=w)
            if nm == "penalized_logistic":
                return build_penalized_logistic(bp, seed=SEED)
            if nm == "discrete_hazard":
                return build_discrete_hazard(bp, seed=SEED)
            raise ValueError(nm)

        model = _factory()
        model.fit(X, y)

        # Calibrate on OUT-OF-FOLD predictions, never on in-sample ones.
        #
        # This script previously did `cal.fit(y, model.predict_proba(X)[:, 1])`,
        # the same in-sample fit that collapsed the isotonic map in the primary
        # pipeline and drove hold-out AUROC to exactly 0.50. The main pipeline
        # was fixed first and this sensitivity path was missed, so every number
        # it produced before this change carries the defect. The guard below
        # fails the run rather than letting that recur silently.
        cal, cal_diag = fit_calibrator_out_of_fold(
            X, y, folds, _factory,
            method=CALIBRATION_METHOD,
            context=f"{name} sensitivity model",
        )
        log.info("  %s calibration diagnostics: %s", name, cal_diag)
        assert_calibration_not_degenerate(
            model.predict_proba(X)[:, 1],
            cal.transform(model.predict_proba(X)[:, 1]),
            context=f"{name} sensitivity model (train rows)",
        )

        # Score holdout
        ho_with_yr = _add_year_intercepts(clf_holdout)
        ho_data = ho_with_yr.copy() if cfg["add_year_intercepts"] else clf_holdout
        if cfg["add_year_intercepts"]:
            train_feat_names = feats
            yr_cols_needed = [c for c in train_feat_names if c.startswith("_yr_")]
            for yc in yr_cols_needed:
                if yc not in ho_data.columns:
                    ho_data[yc] = 0.0

        X_ho = pre.transform(ho_data)
        y_true = clf_holdout["target_close_within_k"].values.astype(int)
        y_prob_raw = model.predict_proba(X_ho)[:, 1]
        y_prob_cal = cal.transform(y_prob_raw)

        m = compute_classification_metrics(y_true, y_prob_cal, base_rate=br_ho)
        lift = compute_lift_at_top_k(y_true, y_prob_cal, k_frac=0.05)

        log.info("  %s holdout: PR-AUC=%.4f, AUROC=%.4f, lift@5%%=%.1f",
                 name, m["pr_auc"], m["auroc"], lift)

        results_rows.append({
            "model": name,
            "label": cfg["label"],
            "cv_pr_auc": search_results[name]["best_value"],
            "holdout_pr_auc": m["pr_auc"],
            "holdout_auroc": m["auroc"],
            "holdout_brier": m["brier_score"],
            "holdout_lift_5pct": lift,
            "n_holdout": m["n"],
            "n_positive": m["n_positive"],
            "base_rate": br_ho,
            "lift_over_base": m["pr_auc"] / br_ho if br_ho > 0 else np.nan,
        })

        pred_df = pd.DataFrame({
            "pn": clf_holdout["pn"].values,
            "ayear": clf_holdout["ayear"].values,
            "y_true": y_true,
            "y_prob_calibrated": y_prob_cal,
            "model": name,
        })
        pred_df.to_csv(out_dir / f"{name}_predictions.csv", index=False)
        predictions[name] = pred_df

    results = pd.DataFrame(results_rows)
    results.to_csv(out_dir / "holdout_results.csv", index=False)

    elapsed = time.time() - t0
    log.info("Experiment '%s' complete (%.1fs)", label, elapsed)
    return {
        "label": label,
        "holdout_start_year": holdout_start_year,
        "holdout_end_year": holdout_end_year,
        "results": results,
        "cv_base_rate": br_cv,
        "holdout_base_rate": br_ho,
        "n_holdout": len(clf_holdout),
        "n_positive_ho": n_pos_ho,
        "elapsed": elapsed,
    }


# ---------------------------------------------------------------------------
# Comparison report
# ---------------------------------------------------------------------------
def generate_comparison_report(
    experiments: list[dict[str, Any]],
) -> None:
    """Write a markdown report comparing all experiments to the main result."""
    log.info("Generating comparison report...")

    # Load the main (K=2, 2019-2021) results
    main_path = PROJECT_ROOT / "reports" / "modeling" / "holdout_results.csv"
    main_df = pd.read_csv(main_path) if main_path.exists() else None

    lines: list[str] = []
    lines.append("# Sensitivity Experiments — Comparison Report")
    lines.append("")
    lines.append("> Tests the COVID distribution-shift hypothesis via two "
                 "controlled experiments.")
    lines.append("")
    lines.append("---")
    lines.append("")

    # --- Main result (baseline) ---
    lines.append("## Baseline: Primary Holdout (K=2, 2019-2021)")
    lines.append("")
    if main_df is not None:
        lines.append("| Model | CV PR-AUC | Holdout PR-AUC | Holdout AUROC | "
                     "Pos | Base rate | Lift |")
        lines.append("|-------|-----------|----------------|---------------|"
                     "-----|-----------|------|")
        for _, r in main_df.iterrows():
            lines.append(
                f"| {r['label']} | {r['best_cv_pr_auc']:.4f} | "
                f"{r['holdout_pr_auc']:.4f} | {r['holdout_auroc']:.4f} | "
                f"{int(r['n_positive'])} | {r['base_rate']:.6f} | "
                f"{r['lift_over_base']:.1f}x |")
    lines.append("")
    lines.append("---")
    lines.append("")

    # --- Each experiment ---
    for exp in experiments:
        r = exp["results"]
        yr_str = str(exp["holdout_start_year"])
        if exp.get("holdout_end_year"):
            yr_str += f"-{exp['holdout_end_year']}"

        lines.append(f"## Experiment: {exp['label'].upper()} "
                     f"(holdout {yr_str})")
        lines.append("")
        lines.append(f"- Holdout rows: {exp['n_holdout']:,}")
        lines.append(f"- Holdout positives: {exp['n_positive_ho']}")
        lines.append(f"- Holdout base rate: {exp['holdout_base_rate']:.6f}")
        lines.append(f"- CV base rate: {exp['cv_base_rate']:.6f}")
        lines.append("")
        lines.append("| Model | CV PR-AUC | Holdout PR-AUC | Holdout AUROC | "
                     "Lift over base |")
        lines.append("|-------|-----------|----------------|---------------|"
                     "----------------|")
        for _, row in r.iterrows():
            lines.append(
                f"| {row['label']} | {row['cv_pr_auc']:.4f} | "
                f"{row['holdout_pr_auc']:.4f} | {row['holdout_auroc']:.4f} | "
                f"{row['lift_over_base']:.1f}x |")
        lines.append("")

        # Interpretation
        best_auroc = r["holdout_auroc"].max()
        best_pr = r["holdout_pr_auc"].max()
        br = exp["holdout_base_rate"]
        lines.append(f"**Best AUROC:** {best_auroc:.4f}  |  "
                     f"**Best PR-AUC:** {best_pr:.4f}  |  "
                     f"**Base rate:** {br:.6f}")
        if br > 0:
            lines.append(f"**Best lift over base rate:** "
                         f"{r['lift_over_base'].max():.1f}x")
        lines.append("")
        lines.append("---")
        lines.append("")

    # --- Comparison summary ---
    lines.append("## Cross-Experiment Comparison")
    lines.append("")
    lines.append("| Experiment | Holdout years | Pos | Base rate | "
                 "Best AUROC | Best PR-AUC | Best lift |")
    lines.append("|------------|---------------|-----|-----------|"
                 "------------|-------------|-----------|")

    # Baseline row
    if main_df is not None:
        lines.append(
            f"| **Baseline (K=2)** | 2019-2021 | "
            f"{int(main_df['n_positive'].iloc[0])} | "
            f"{main_df['base_rate'].iloc[0]:.6f} | "
            f"{main_df['holdout_auroc'].max():.4f} | "
            f"{main_df['holdout_pr_auc'].max():.4f} | "
            f"{main_df['lift_over_base'].max():.1f}x |")

    for exp in experiments:
        r = exp["results"]
        yr_str = str(exp["holdout_start_year"])
        if exp.get("holdout_end_year"):
            yr_str += f"-{exp['holdout_end_year']}"
        lines.append(
            f"| {exp['label']} | {yr_str} | {exp['n_positive_ho']} | "
            f"{exp['holdout_base_rate']:.6f} | "
            f"{r['holdout_auroc'].max():.4f} | "
            f"{r['holdout_pr_auc'].max():.4f} | "
            f"{r['lift_over_base'].max():.1f}x |")
    lines.append("")
    lines.append("---")
    lines.append("")

    # --- Interpretation ---
    lines.append("## Interpretation")
    lines.append("")

    # Check if pre-COVID experiment recovered
    precovid = next((e for e in experiments if e["label"] == "precovid"), None)
    if precovid:
        r = precovid["results"]
        recovered = r["holdout_auroc"].max() > 0.60
        lift = r["lift_over_base"].max()
        lines.append("### Pre-COVID holdout (2017-2018)")
        lines.append("")
        if recovered and lift > 3.0:
            lines.append("Models **recovered** on the pre-COVID holdout: "
                         f"best AUROC={r['holdout_auroc'].max():.4f}, "
                         f"lift={lift:.1f}x over base rate. "
                         "This confirms that the COVID-19 pandemic's fiscal "
                         "interventions (CARES Act, Provider Relief Fund) "
                         "broke the financial-distress-to-closure linkage "
                         "in the 2019-2021 holdout. The models learned "
                         "genuine pre-pandemic distress patterns.")
        elif recovered:
            lines.append("Models showed **partial recovery** on the pre-COVID "
                         f"holdout: AUROC={r['holdout_auroc'].max():.4f}. "
                         "The signal exists but is modest, consistent with the "
                         "inherent difficulty of predicting rare closures.")
        else:
            lines.append("Models **did not recover** on the pre-COVID holdout "
                         f"(AUROC={r['holdout_auroc'].max():.4f}). "
                         "This suggests the holdout failure is not solely "
                         "COVID-driven — the features may be fundamentally "
                         "insufficient for this prediction task.")
        lines.append("")

    # Check K=1 experiment
    k1 = next((e for e in experiments if e["label"] == "k1"), None)
    if k1:
        r = k1["results"]
        recovered = r["holdout_auroc"].max() > 0.60
        lines.append("### K=1 horizon (closes within 1 year)")
        lines.append("")
        lines.append(f"K=1 holdout has {k1['n_positive_ho']} positives "
                     f"(base rate {k1['holdout_base_rate']:.6f}) vs "
                     f"6 positives in the K=2 baseline.")
        if recovered:
            lines.append(f"Models showed signal: AUROC={r['holdout_auroc'].max():.4f}. "
                         "Shorter-horizon prediction is easier — the 1-year window "
                         "captures hospitals in more acute distress.")
        else:
            lines.append(f"Models showed weak signal: AUROC={r['holdout_auroc'].max():.4f}. "
                         "Even at K=1 the task remains hard.")
        lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("## Conclusion")
    lines.append("")
    lines.append("These sensitivity experiments contextualize the primary "
                 "holdout failure. If pre-COVID models recover, the failure "
                 "is attributable to COVID-era policy interventions rather "
                 "than model or feature inadequacy.")
    lines.append("")

    report_text = "\n".join(lines)
    report_path = SENSITIVITY_DIR / "comparison_report.md"
    report_path.write_text(report_text, encoding="utf-8")
    log.info("Comparison report saved: %s", report_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run sensitivity experiments")
    parser.add_argument("--precovid", action="store_true",
                        help="Run pre-COVID holdout (2017-2018)")
    parser.add_argument("--k1", action="store_true",
                        help="Run K=1 horizon experiment")
    args = parser.parse_args()

    # Default: run both
    run_precovid = args.precovid or (not args.precovid and not args.k1)
    run_k1 = args.k1 or (not args.precovid and not args.k1)

    experiments: list[dict[str, Any]] = []

    # --- Experiment 1: Pre-COVID holdout (2017-2018) ---
    if run_precovid:
        exp = run_experiment(
            label="precovid",
            holdout_start_year=2017,
            holdout_end_year=2018,
        )
        experiments.append(exp)

    # --- Experiment 2: K=1 horizon ---
    if run_k1:
        df = load_panel()
        df_k1 = _recompute_targets_k1(df)
        # With K=1, holdout can extend to 2022 (needs outcomes through 2023)
        exp = run_experiment(
            label="k1",
            holdout_start_year=2019,
            holdout_end_year=2022,
            df_override=df_k1,
        )
        experiments.append(exp)

    # --- Comparison report ---
    if experiments:
        generate_comparison_report(experiments)

    log.info("=" * 70)
    log.info("ALL SENSITIVITY EXPERIMENTS COMPLETE")
    for exp in experiments:
        r = exp["results"]
        log.info("  %s: best AUROC=%.4f, best PR-AUC=%.4f (%.1fs)",
                 exp["label"],
                 r["holdout_auroc"].max(),
                 r["holdout_pr_auc"].max(),
                 exp["elapsed"])
    log.info("Report: %s", SENSITIVITY_DIR / "comparison_report.md")
    log.info("=" * 70)


if __name__ == "__main__":
    main()
