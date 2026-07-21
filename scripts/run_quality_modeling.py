"""Regression modeling pipeline for the CAH quality panel.

The CAH quality analog of ``scripts/run_modeling.py`` (closure-prediction
classification). Predicts the continuous ``hybrid_hwr`` (hospital-wide
30-day readmission) outcome from leakage-safe HCRIS financial features.

Mirrors the closure pipeline's 6-step skeleton but swaps every
classification-specific line:
  - Splitter: ``cross_sectional_kfold`` (GroupKFold by ccn) instead of
    forward-chaining temporal CV. There is no time axis on a single snapshot.
  - Target: continuous ``hybrid_hwr`` instead of the rare binary
    ``target_close_within_k``.
  - Metrics: RMSE / MAE / R² / Pearson instead of PR-AUC / AUROC / Brier.
  - No calibrator — regression has no probability calibration step.
  - Grouped fairness slices (regression analog) on census region, bed-size
    tier, payer-mix quartile.

**Additive**: writes to ``reports/quality/`` and ``models/*_quality.joblib``.
Never clobbers ``reports/modeling/`` or ``*_final.joblib`` / ``*_holdout.joblib``.

Run::

    python scripts/run_quality_modeling.py
    python scripts/run_quality_modeling.py --n-trials 30 --skip-search
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Make project root importable when run directly (mirrors run_phase5_evaluation.py).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config
from src.evaluation.regression_slices import (
    compute_regression_slices,
    surface_regression_disparity,
)
from src.features.geography import add_bed_size_tier, add_geography
from src.evaluation.fairness import add_payer_mix_quartile
from src.modeling.cross_sectional_cv import (
    CrossSectionalFold,
    cross_sectional_kfold,
    train_test_split_stratified,
)
from src.modeling.data_prep import LOGISTIC_FEATURES, TREE_FEATURES
from src.modeling.hparam_search import run_regression_hyperparameter_search
from src.modeling.preprocessing import LeakageSafePreprocessor
from src.modeling.regression_metrics import compute_regression_metrics
from src.modeling.regression_models import get_regressor_builder
from src.utils import get_logger, set_global_seed

log = get_logger("quality_modeling")

# ---------------------------------------------------------------------------
# Layout constants (mirror run_modeling.py conventions but in reports/quality/)
# ---------------------------------------------------------------------------
PROJECT_ROOT = config.PROJECT_ROOT
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports" / "quality"
FIGURES_DIR = REPORTS_DIR / "figures"
PREDICTIONS_DIR = REPORTS_DIR / "predictions"
CACHE_DIR = PROJECT_ROOT / "data" / "interim" / "quality_cache"
for d in (MODELS_DIR, REPORTS_DIR, FIGURES_DIR, PREDICTIONS_DIR, CACHE_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Pipeline configuration
# ---------------------------------------------------------------------------
SEED = config.SEED
TEST_SIZE = 0.2
N_FOLDS = 5
N_TRIALS = 15
TARGET_COL = "hybrid_hwr"

# (model_name, feature_set) pairs to train. xgboost gets the tree feature
# set (no high-missingness / constant cols); elasticnet gets the logistic
# set (smaller, more interpretable).
MODELS: dict[str, tuple[str, list[str]]] = {
    "xgboost": ("xgboost", TREE_FEATURES),
    "elasticnet": ("elasticnet", LOGISTIC_FEATURES),
}

SLICE_COLS = ["census_region", "bed_size_tier", "payer_mix_quartile"]


def _df_to_markdown(df: pd.DataFrame, floatfmt: str = ".4f") -> str:
    """Render a DataFrame as a GitHub-flavored markdown table (no deps).

    ``DataFrame.to_markdown`` requires the optional ``tabulate`` package.
    This helper avoids the dependency by formatting cells directly. NaN
    floats render as "" so degenerate slices (e.g. n=1) don't pollute the
    table with "nan".
    """
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                if np.isnan(v):
                    cells.append("")
                else:
                    cells.append(format(v, floatfmt))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Step 1: Load + prepare
# ---------------------------------------------------------------------------

def load_and_prepare():
    """Load the CAH quality panel, restrict to modelable rows, derive geography."""
    panel = pd.read_parquet(config.CAH_QUALITY_PANEL_PATH)
    log.info("Loaded CAH quality panel: %d rows", len(panel))

    # Modelable set: rows with a non-NaN outcome.
    modelable = panel[panel[TARGET_COL].notna()].copy()
    log.info(
        "Modelable rows (non-NaN %s): %d / %d (%.1f%%)",
        TARGET_COL, len(modelable), len(panel), 100 * len(modelable) / max(len(panel), 1),
    )

    # Derive grouping columns used for fairness slices. add_geography needs
    # ccn_col="ccn" (default is "pn" from the closure panel).
    modelable = add_geography(modelable, ccn_col="ccn")
    modelable = add_bed_size_tier(modelable)
    modelable = add_payer_mix_quartile(modelable)
    return modelable


def make_splits(modelable):
    """Carve the one-time test set and the K CV folds."""
    test_split = train_test_split_stratified(
        modelable, test_size=TEST_SIZE, stratify_col="outcome_reported", seed=SEED,
    )
    folds = cross_sectional_kfold(test_split.train_df, n_folds=N_FOLDS, group_col="ccn", seed=SEED)
    log.info(
        "Splits: train=%d (CV), test=%d (held-out). Folds=%d.",
        len(test_split.train_df), len(test_split.test_df), len(folds),
    )
    return test_split, folds


# ---------------------------------------------------------------------------
# Step 2: Hyperparameter search
# ---------------------------------------------------------------------------

def search_hyperparameters(cv_df, folds, *, n_trials=N_TRIALS):
    """Run Optuna TPE search for each model. Returns {name: search_result}."""
    results = {}
    for name, (reg_name, feats) in MODELS.items():
        cache_path = CACHE_DIR / f"hparam_{name}.json"
        if cache_path.exists():
            log.info("Using cached hyperparameters for %s -> %s", name, cache_path)
            results[name] = json.loads(cache_path.read_text())
            results[name]["_feature_set"] = feats
            results[name]["_reg_name"] = reg_name
            continue
        log.info("=" * 60)
        log.info("Hyperparameter search: %s (%d trials)", reg_name, n_trials)
        log.info("=" * 60)
        res = run_regression_hyperparameter_search(
            reg_name, folds, cv_df, feats,
            target_col=TARGET_COL, n_trials=n_trials, seed=SEED,
        )
        # Stash feature set / reg name on the result for downstream steps.
        res["_feature_set"] = feats
        res["_reg_name"] = reg_name
        cache_path.write_text(json.dumps(res, indent=2))
        results[name] = res
    return results


# ---------------------------------------------------------------------------
# Step 3: Cross-validation evaluation
# ---------------------------------------------------------------------------

def evaluate_models(cv_df, folds, search_results):
    """Per-fold: fit preprocessor on train, fit model, score val. Returns per-fold rows."""
    rows = []
    per_model_preds = {name: [] for name in MODELS}

    for name, (reg_name, feats) in MODELS.items():
        best = search_results[name]["best_params"]
        builder = get_regressor_builder(reg_name)
        log.info("Evaluating %s with best params: %s", name, best)

        for fold in folds:
            train_df = cv_df.iloc[fold.train_idx]
            val_df = cv_df.iloc[fold.val_idx]

            pre = LeakageSafePreprocessor(feature_names=feats, scale=True)
            pre.fit(train_df)
            X_train = pre.transform(train_df)
            X_val = pre.transform(val_df)
            y_train = train_df[TARGET_COL].to_numpy(dtype=float)
            y_val = val_df[TARGET_COL].to_numpy(dtype=float)

            model = builder(best, seed=SEED)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)

            m = compute_regression_metrics(y_val, y_pred)
            rows.append({"model": name, "fold": fold.fold_id, **m})

            # Save per-row predictions for residual analysis.
            pred_df = val_df[["ccn", TARGET_COL]].copy()
            pred_df["y_pred"] = y_pred
            pred_df["fold"] = fold.fold_id
            per_model_preds[name].append(pred_df)

    cv_results = pd.DataFrame(rows)
    cv_results.to_csv(REPORTS_DIR / "cv_results.csv", index=False)
    log.info("Wrote %s", REPORTS_DIR / "cv_results.csv")

    for name, parts in per_model_preds.items():
        preds = pd.concat(parts, ignore_index=True)
        preds.to_csv(PREDICTIONS_DIR / f"{name}_predictions.csv", index=False)
        log.info("Wrote %s", PREDICTIONS_DIR / f"{name}_predictions.csv")

    return cv_results


# ---------------------------------------------------------------------------
# Step 4: Train final models on full CV set
# ---------------------------------------------------------------------------

def train_final_models(cv_df, search_results):
    """Fit each model on the full training set and persist."""
    bundles = {}
    for name, (reg_name, feats) in MODELS.items():
        best = search_results[name]["best_params"]
        builder = get_regressor_builder(reg_name)

        pre = LeakageSafePreprocessor(feature_names=feats, scale=True)
        pre.fit(cv_df)
        X = pre.transform(cv_df)
        y = cv_df[TARGET_COL].to_numpy(dtype=float)

        model = builder(best, seed=SEED)
        model.fit(X, y)

        bundle = {
            "model": model,
            "preprocessor": pre,
            "feature_names": feats,
            "best_params": best,
            "target_col": TARGET_COL,
            "n_train": int(len(cv_df)),
            "target_mean": float(np.mean(y)),
            "target_std": float(np.std(y)),
            "seed": SEED,
        }
        out_path = MODELS_DIR / f"{name}_quality.joblib"
        joblib.dump(bundle, out_path)
        log.info("Saved %s", out_path)
        bundles[name] = bundle
    return bundles


# ---------------------------------------------------------------------------
# Step 5: One-time test scoring
# ---------------------------------------------------------------------------

def score_test(test_df, bundles):
    """Score the held-out test set ONCE per model."""
    rows = []
    test_preds_parts = []
    for name, bundle in bundles.items():
        pre = bundle["preprocessor"]
        feats = bundle["feature_names"]
        model = bundle["model"]

        X_test = pre.transform(test_df)
        y_test = test_df[TARGET_COL].to_numpy(dtype=float)
        y_pred = model.predict(X_test)

        m = compute_regression_metrics(y_test, y_pred)
        rows.append({"model": name, "split": "test", **m})

        preds = test_df[["ccn", TARGET_COL]].copy()
        preds["y_pred"] = y_pred
        preds["model"] = name
        # Carry slice columns for the fairness analysis.
        for col in SLICE_COLS + ["ownership", "state"]:
            if col in test_df.columns:
                preds[col] = test_df[col].to_numpy()
        test_preds_parts.append(preds)

    test_results = pd.DataFrame(rows)
    test_results.to_csv(REPORTS_DIR / "test_results.csv", index=False)
    log.info("Wrote %s", REPORTS_DIR / "test_results.csv")

    all_test_preds = pd.concat(test_preds_parts, ignore_index=True)
    all_test_preds.to_csv(PREDICTIONS_DIR / "all_TEST_predictions.csv", index=False)
    return test_results, all_test_preds


# ---------------------------------------------------------------------------
# Step 6: Comparison, figures, fairness slices, report
# ---------------------------------------------------------------------------

def make_comparison(cv_results, test_results, all_test_preds):
    """Aggregate CV + test metrics, build figures, regression fairness slices."""
    # Per-model CV summary: mean and std of each metric across folds.
    summary = (
        cv_results.groupby("model")
        .agg(
            cv_rmse_mean=("rmse", "mean"),
            cv_rmse_std=("rmse", "std"),
            cv_mae_mean=("mae", "mean"),
            cv_r2_mean=("r2", "mean"),
            cv_r2_std=("r2", "std"),
            cv_pearson_mean=("pearson_r", "mean"),
            n_folds=("fold", "count"),
        )
        .reset_index()
    )
    summary = summary.merge(
        test_results[["model", "rmse", "mae", "r2", "pearson_r", "mean_residual"]].rename(
            columns={"rmse": "test_rmse", "mae": "test_mae", "r2": "test_r2",
                     "pearson_r": "test_pearson_r", "mean_residual": "test_mean_residual"}
        ),
        on="model",
    )
    summary.to_csv(REPORTS_DIR / "model_comparison_summary.csv", index=False)
    log.info("Wrote %s", REPORTS_DIR / "model_comparison_summary.csv")

    _plot_observed_vs_predicted(all_test_preds)
    _plot_cv_metric_comparison(cv_results)
    _plot_residuals(all_test_preds)

    # Regression fairness slices (only on the best-test model by R²).
    best_name = test_results.sort_values("r2", ascending=False).iloc[0]["model"]
    best_preds = all_test_preds[all_test_preds["model"] == best_name].copy()
    best_preds = best_preds.rename(columns={TARGET_COL: "y_true", "y_pred": "y_pred"})
    available_slices = [c for c in SLICE_COLS if c in best_preds.columns]
    if available_slices:
        slices = compute_regression_slices(
            best_preds, y_true_col="y_true", y_pred_col="y_pred", group_cols=available_slices,
        )
        slices.to_csv(REPORTS_DIR / "regression_slices.csv", index=False)
        log.info("Wrote %s", REPORTS_DIR / "regression_slices.csv")
        disparity = surface_regression_disparity(slices)
        log.info("Top subgroup biases (model=%s):\n%s", best_name, disparity.to_string(index=False))
    return summary


def _plot_observed_vs_predicted(all_test_preds):
    """One scatter per model: observed vs predicted hybrid_hwr on the test set."""
    models = sorted(all_test_preds["model"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 5), squeeze=False)
    for ax, name in zip(axes[0], models):
        d = all_test_preds[all_test_preds["model"] == name]
        ax.scatter(d[TARGET_COL], d["y_pred"], alpha=0.4, s=20, edgecolor="none")
        lo = float(min(d[TARGET_COL].min(), d["y_pred"].min()))
        hi = float(max(d[TARGET_COL].max(), d["y_pred"].max()))
        ax.plot([lo, hi], [lo, hi], color="red", linestyle="--", linewidth=1, label="y = x")
        ax.set_xlabel(f"Observed {TARGET_COL}")
        ax.set_ylabel("Predicted")
        ax.set_title(f"{name} (test)")
        ax.legend()
    fig.tight_layout()
    out = FIGURES_DIR / "observed_vs_predicted.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    log.info("Wrote %s", out)


def _plot_cv_metric_comparison(cv_results):
    """Grouped bar chart of mean R² and RMSE per model across folds."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, metric, ylabel in zip(axes, ["r2", "rmse"], ["R² (higher better)", "RMSE (lower better)"]):
        means = cv_results.groupby("model")[metric].mean()
        stds = cv_results.groupby("model")[metric].std()
        means.plot.bar(ax=ax, yerr=stds, capsize=4, color="#4C72B0", legend=False)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("")
        ax.axhline(0, color="grey", linewidth=0.8)
        ax.set_title(f"CV {metric}")
    fig.tight_layout()
    out = FIGURES_DIR / "cv_metric_comparison.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    log.info("Wrote %s", out)


def _plot_residuals(all_test_preds):
    """Residual histogram per model."""
    models = sorted(all_test_preds["model"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 4), squeeze=False)
    for ax, name in zip(axes[0], models):
        d = all_test_preds[all_test_preds["model"] == name]
        resid = d["y_pred"] - d[TARGET_COL]
        ax.hist(resid, bins=30, color="#55A868", edgecolor="white")
        ax.axvline(0, color="red", linewidth=1)
        ax.set_xlabel("Residual (predicted − observed)")
        ax.set_ylabel("Count")
        ax.set_title(f"{name} residuals")
    fig.tight_layout()
    out = FIGURES_DIR / "residuals.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    log.info("Wrote %s", out)


def generate_report(cv_results, test_results, summary, search_results):
    """Write a concise markdown report."""
    lines = [
        "# CAH Quality Modeling Report (Hybrid_HWR regression)",
        "",
        f"*Generated by `run_quality_modeling.py`. Target: `{TARGET_COL}`.",
        f" Cross-sectional panel; SEED={SEED}.*",
        "",
        "## Setup",
        f"- Panel: `{config.CAH_QUALITY_PANEL_PATH}`",
        f"- Test carve: {TEST_SIZE:.0%} stratified on `outcome_reported`",
        f"- Cross-validation: {N_FOLDS}-fold GroupKFold by `ccn`",
        f"- Optuna trials per model: {N_TRIALS}",
        f"- Models: {', '.join(MODELS.keys())}",
        "",
        "## Cross-validation results (mean across folds)",
        "",
        _df_to_markdown(summary),
        "",
        "## Held-out test results (one-time)",
        "",
        _df_to_markdown(
            test_results[
                ["model", "rmse", "mae", "r2", "pearson_r", "mean_residual", "n", "target_mean", "target_std"]
            ]
        ),
        "",
        "## Best hyperparameters",
        "",
    ]
    for name, res in search_results.items():
        lines.append(f"**{name}**: best mean R² = {res['best_value']:.4f}")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(res["best_params"], indent=2))
        lines.append("```")
        lines.append("")

    lines += [
        "## Notes",
        "",
        "- R² ≈ 0 means the model predicts no better than the mean of the",
        "  training outcomes; negative R² means worse than that. Financial",
        "  features alone may have limited explanatory power for readmission,",
        "  which is driven heavily by clinical and patient-mix factors not in",
        "  HCRIS. **The metrics below are reported honestly regardless of",
        "  whether they are flattering.**",
        "- No probability calibration step (regression). The preprocessor is",
        "  fit on the training fold only (L6 leak guard).",
        "- Subgroup fairness analysis (regression slices) is in",
        "  `regression_slices.csv`; see the disparity ranking printed at run",
        "  time and `REPRESENTATIVENESS_REVIEW.md` for the reporting-vs-non-",
        "  reporting CAH caveats.",
        "",
        "*Fully reproducible.*",
    ]
    (REPORTS_DIR / "modeling_report.md").write_text("\n".join(lines), encoding="utf-8")
    log.info("Wrote %s", REPORTS_DIR / "modeling_report.md")


def update_decisions(test_results):
    """Append a Q-1 entry to DECISIONS.md (idempotent)."""
    path = PROJECT_ROOT / "DECISIONS.md"
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8")
    if "Q-1:" in text:
        return
    r2_str = ", ".join(f"{r['model']}={r['r2']:.3f}" for _, r in test_results.iterrows())
    block = [
        "",
        f"## Q-1: CAH quality modeling pipeline ({pd.Timestamp.today().date()})",
        "",
        "Pivoted to predicting `hybrid_hwr` (CAH hospital-wide 30-day",
        "readmission) as a regression target on the cross-sectional panel.",
        "Cross-sectional GroupKFold (5 folds by ccn) + one-time 20% test",
        "carve. Models: xgboost + elasticnet. Metrics: R², RMSE, MAE, Pearson.",
        f"Test R²: {r2_str}.",
        "",
    ]
    path.write_text(text + "\n".join(block), encoding="utf-8")
    log.info("Appended Q-1 entry to %s", path)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="CAH quality regression modeling.")
    parser.add_argument("--n-trials", type=int, default=N_TRIALS)
    parser.add_argument("--skip-search", action="store_true",
                        help="Use cached hyperparameters if present; still runs CV/train/test.")
    args = parser.parse_args()

    n_trials = args.n_trials
    set_global_seed(SEED)
    config.ensure_dirs()

    modelable = load_and_prepare()
    test_split, folds = make_splits(modelable)
    cv_df = test_split.train_df
    test_df = test_split.test_df

    search_results = search_hyperparameters(cv_df, folds, n_trials=n_trials)
    cv_results = evaluate_models(cv_df, folds, search_results)
    bundles = train_final_models(cv_df, search_results)
    test_results, all_test_preds = score_test(test_df, bundles)
    summary = make_comparison(cv_results, test_results, all_test_preds)
    generate_report(cv_results, test_results, summary, search_results)
    update_decisions(test_results)

    log.info("=" * 60)
    log.info("CAH quality modeling complete.")
    log.info("=" * 60)
    log.info("Test results:\n%s", test_results.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
