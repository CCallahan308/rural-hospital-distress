"""Phase 4 modeling pipeline: build, tune, calibrate, and compare exactly
TWO models under temporal cross-validation.

  (A) Gradient-boosted trees (XGBoost)
  (B) Penalized logistic regression (ElasticNet)

This is the single reproducible entry point. Run::

    python scripts/run_modeling.py

All code lives in ``src/modeling/``; results are saved to
``/reports/modeling/`` and artifacts to ``/models/``.

CONSTRAINTS:
  1. NO random k-fold anywhere.
  2. Small hyperparameter search (15 trials per model).
  3. Base rate stated with every metric.
  4. COMPLETE pipeline with 2 models over partial with 4.
  5. Cache intermediate results for efficiency.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import sys

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.modeling.calibration import (
    assert_calibration_not_degenerate,
    fit_calibrator_out_of_fold,
    make_inner_temporal_folds,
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
    compute_reliability_curve,
)
from src.modeling.models import (
    build_penalized_logistic,
    build_xgboost,
)
from src.modeling.preprocessing import LeakageSafePreprocessor
from src.modeling.temporal_cv import temporal_cv_split
from src.utils import get_logger, set_global_seed

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

log = get_logger("phase4")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = config.PROJECT_ROOT
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports" / "modeling"
FIGURES_DIR = REPORTS_DIR / "figures"
PREDICTIONS_DIR = REPORTS_DIR / "predictions"
CACHE_DIR = PROJECT_ROOT / "data" / "interim" / "modeling_cache"

for d in (MODELS_DIR, REPORTS_DIR, FIGURES_DIR, PREDICTIONS_DIR, CACHE_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Configuration  (CONSTRAINT: small hyperparameter search)
# ---------------------------------------------------------------------------
SEED = config.SEED
HOLDOUT_START_YEAR = 2022       # most recent fully-settled years reserved
N_TRIALS = 15                   # Optuna trials per model (CONSTRAINT: max 15-20)
MIN_TRAIN_YEARS = 6
VAL_WINDOW = 2
CALIBRATION_METHOD = "isotonic" # isotonic calibration within temporal CV

# The TWO models required by Phase 4 Step 2
MODEL_A = "xgboost"             # (A) Gradient-boosted trees
MODEL_B = "penalized_logistic"  # (B) Penalized logistic regression (ElasticNet)

set_global_seed(SEED)


# ---------------------------------------------------------------------------
# Caching helpers (CONSTRAINT: cache intermediate results)
# ---------------------------------------------------------------------------
def _cache_key(*parts) -> str:
    raw = "|".join(str(p) for p in parts)
    return hashlib.md5(raw.encode()).hexdigest()[:12]


def _save_cache(name: str, obj: Any) -> None:
    path = CACHE_DIR / f"{name}.pkl"
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    log.info("Cached -> %s", path)


def _load_cache(name: str) -> Any | None:
    path = CACHE_DIR / f"{name}.pkl"
    if path.exists():
        log.info("Loaded cache <- %s", path)
        with open(path, "rb") as f:
            return pickle.load(f)
    return None


# ===========================================================================
# 1. LOAD & PREPARE DATA
# ===========================================================================
def load_and_prepare() -> tuple[pd.DataFrame, list]:
    """Load panel, filter to classification subset, create temporal folds."""
    log.info("=" * 70)
    log.info("STEP 1: LOAD AND PREPARE DATA")
    log.info("=" * 70)

    df = load_panel()
    df = compute_tenure(df)

    clf_df = filter_modelable(df, require_label=True)
    base_rate = clf_df["target_close_within_k"].mean()
    log.info("Classification subset: %d rows, base rate=%.4f%% (%d positives)",
             len(clf_df), 100 * base_rate,
             int(clf_df["target_close_within_k"].sum()))

    # Reserve hold-out (most recent years) — DO NOT TOUCH
    clf_cv = clf_df[clf_df["ayear"] < HOLDOUT_START_YEAR].copy()
    clf_holdout = clf_df[clf_df["ayear"] >= HOLDOUT_START_YEAR].copy()

    log.info("CV set (years < %d): %d rows, base rate=%.4f%% (%d positives)",
             HOLDOUT_START_YEAR, len(clf_cv),
             100 * clf_cv["target_close_within_k"].mean(),
             int(clf_cv["target_close_within_k"].sum()))
    log.info("HOLD-OUT set (years >= %d): %d rows — RESERVED, NOT TOUCHED.",
             HOLDOUT_START_YEAR, len(clf_holdout))

    # Temporal CV folds (forward-chaining / expanding-window)
    folds = temporal_cv_split(
        clf_cv,
        min_train_years=MIN_TRAIN_YEARS,
        val_window=VAL_WINDOW,
        holdout_start_year=HOLDOUT_START_YEAR,
    )

    # Log year ranges per fold (Step 1 requirement)
    log.info("Temporal CV fold year-ranges:")
    for f in folds:
        tdf = clf_cv.iloc[f.train_mask]
        vdf = clf_cv.iloc[f.val_mask]
        log.info("  Fold %d: train %s (%d rows, %d pos) | val %s (%d rows, %d pos)",
                 f.fold_id, f.train_years, len(tdf),
                 int(tdf["target_close_within_k"].sum()),
                 f.val_years, len(vdf),
                 int(vdf["target_close_within_k"].sum()))

    return clf_cv, folds


# ===========================================================================
# 2. HYPERPARAMETER SEARCH (Step 2: small search, 2 models only)
# ===========================================================================
def search_hyperparameters(
    clf_cv: pd.DataFrame,
    folds: list,
) -> dict[str, dict[str, Any]]:
    """Run small Optuna hyperparameter search for the TWO models."""
    log.info("=" * 70)
    log.info("STEP 2: HYPERPARAMETER SEARCH (temporal CV, Optuna, %d trials each)",
             N_TRIALS)
    log.info("=" * 70)

    search_results: dict[str, dict[str, Any]] = {}

    # (A) XGBoost — full tree feature set
    log.info("--- Model A: XGBoost (gradient-boosted trees) ---")
    search_results[MODEL_A] = run_hyperparameter_search(
        MODEL_A, folds, clf_cv, TREE_FEATURES,
        n_trials=N_TRIALS, seed=SEED)

    # (B) Penalized logistic regression (ElasticNet) — pruned feature set
    log.info("--- Model B: Penalized Logistic Regression (ElasticNet) ---")
    search_results[MODEL_B] = run_hyperparameter_search(
        MODEL_B, folds, clf_cv, LOGISTIC_FEATURES,
        n_trials=N_TRIALS, seed=SEED)

    with open(REPORTS_DIR / "hparam_search_results.json", "w") as f:
        json.dump(search_results, f, indent=2, default=str)

    return search_results


# ===========================================================================
# 3. EVALUATE MODELS ACROSS TEMPORAL FOLDS (Step 3: PR-AUC, Brier, AUROC)
# ===========================================================================
def evaluate_models(
    clf_cv: pd.DataFrame,
    folds: list,
    search_results: dict[str, dict],
) -> tuple[pd.DataFrame, dict, dict]:
    """Evaluate each model with best params across all temporal folds."""
    log.info("=" * 70)
    log.info("STEP 3: EVALUATE MODELS (temporal folds, PR-AUC primary)")
    log.info("=" * 70)

    model_configs = {
        MODEL_A: {
            "features": TREE_FEATURES,
            "builder": lambda params, spw: build_xgboost(
                params, seed=SEED, scale_pos_weight=spw),
        },
        MODEL_B: {
            "features": LOGISTIC_FEATURES,
            "builder": lambda params, spw: build_penalized_logistic(
                params, seed=SEED),
        },
    }

    all_rows: list[dict] = []
    all_predictions: dict[str, list] = {}
    all_reliability: dict[str, list] = {}
    # (model, fold_id, reason) for folds excluded from the CV summary. Reported
    # rather than dropped quietly, so a fold count below len(folds) is explained.
    dropped_folds: list[tuple[str, int, str]] = []

    for model_name, cfg in model_configs.items():
        log.info("--- Evaluating %s ---", model_name)
        best_params = search_results[model_name]["best_params"]
        feature_cols = cfg["features"]
        all_predictions[model_name] = []
        all_reliability[model_name] = []

        for fold in folds:
            train_df = clf_cv.iloc[fold.train_mask].copy()
            val_df = clf_cv.iloc[fold.val_mask].copy()

            # Preprocessor fit on TRAIN fold only (leakage-safe)
            pre = LeakageSafePreprocessor(feature_names=feature_cols, scale=True)
            pre.fit(train_df)

            X_train = pre.transform(train_df)
            X_val = pre.transform(val_df)
            y_train = train_df["target_close_within_k"].values.astype(int)
            y_val = val_df["target_close_within_k"].values.astype(int)

            if y_train.sum() == 0 or y_val.sum() == 0:
                log.warning("  Fold %d: train pos=%d, val pos=%d — skipping.",
                            fold.fold_id, y_train.sum(), y_val.sum())
                continue

            # scale_pos_weight for class imbalance
            spw = (y_train == 0).sum() / max(1, y_train.sum())
            model = cfg["builder"](best_params, spw)
            model.fit(X_train, y_train)

            # Uncalibrated predictions
            y_prob_raw = model.predict_proba(X_val)[:, 1]

            # --- Step 4: Calibration within temporal CV ---
            # The calibrator is fit on OUT-OF-FOLD predictions drawn from an
            # inner forward-chaining split of this fold's training rows. It
            # never sees the outer validation fold.
            #
            # Fitting on `model.predict_proba(X_train)` instead — the model's
            # own in-sample predictions — degenerates isotonic regression into
            # a near-constant step function for strong learners, which flattens
            # the ranking on unseen rows. See src/modeling/calibration.py.
            # There is deliberately no in-sample fallback. An earlier version of
            # this block fell back to `calibrator.fit(y_train,
            # model.predict_proba(X_train)[:, 1])` when the inner split could not
            # be built. That fallback *is* the defect this pipeline exists to
            # catch: it silently reintroduces the collapsed isotonic map on
            # exactly the folds that are least able to reveal it. A fold that
            # cannot be calibrated out-of-fold is dropped and named instead.
            inner = make_inner_temporal_folds(
                train_df["ayear"].values, n_folds=3, min_train_years=5)
            if not inner:
                reason = (f"training window {fold.train_years[0]}-"
                          f"{fold.train_years[1]} has too few distinct years to "
                          f"build an inner calibration split")
                log.warning("  Fold %d dropped: %s.", fold.fold_id, reason)
                dropped_folds.append((model_name, fold.fold_id, reason))
                continue

            try:
                calibrator, _ = fit_calibrator_out_of_fold(
                    X_train, y_train, inner,
                    lambda p=best_params, w=spw: cfg["builder"](p, w),
                    method=CALIBRATION_METHOD,
                    context=f"{model_name} fold {fold.fold_id}",
                )
            except ValueError as exc:
                # Raised when every inner fold is unusable, which happens when
                # the early years of the panel hold too few positives for any
                # inner training window to contain one.
                reason = f"no usable inner calibration folds ({exc})"
                log.warning("  Fold %d dropped: %s.", fold.fold_id, reason)
                dropped_folds.append((model_name, fold.fold_id, reason))
                continue

            y_prob_cal = calibrator.transform(y_prob_raw)

            # Warn (do not raise) inside CV: an early fold with 2-3 positives
            # can legitimately produce a coarse map. The hard guard lives on
            # the final hold-out models.
            assert_calibration_not_degenerate(
                y_prob_raw, y_prob_cal,
                context=f"{model_name} fold {fold.fold_id} validation",
                raise_on_fail=False,
            )

            base_rate_val = float(y_val.mean())

            # Step 3 metrics — raw and calibrated
            m_raw = compute_classification_metrics(
                y_val, y_prob_raw, base_rate=base_rate_val)
            m_cal = compute_classification_metrics(
                y_val, y_prob_cal, base_rate=base_rate_val)

            # Brier reliability curve (calibrated)
            n_bins = min(10, max(2, y_val.sum() + 1))
            rel = compute_reliability_curve(y_val, y_prob_cal, n_bins=n_bins)

            row = {
                "model": model_name,
                "fold_id": fold.fold_id,
                "train_years": f"{fold.train_years[0]}-{fold.train_years[1]}",
                "val_years": f"{fold.val_years[0]}-{fold.val_years[1]}",
                "n_val": len(y_val),
                "n_positive_val": int(y_val.sum()),
                "base_rate": base_rate_val,
                # PRIMARY metric: PR-AUC
                "pr_auc_raw": m_raw["pr_auc"],
                "pr_auc_calibrated": m_cal["pr_auc"],
                # Brier score
                "brier_raw": m_raw["brier_score"],
                "brier_calibrated": m_cal["brier_score"],
                # SECONDARY metric: AUROC
                "auroc_raw": m_raw["auroc"],
                "auroc_calibrated": m_cal["auroc"],
            }
            # Sensitivity/specificity at operational thresholds (calibrated)
            for thr_key, tm in m_cal["threshold_metrics"].items():
                row[f"{thr_key}_sensitivity"] = tm["sensitivity"]
                row[f"{thr_key}_specificity"] = tm["specificity"]
                row[f"{thr_key}_ppv"] = tm["ppv"]
                row[f"{thr_key}_n_flagged"] = tm["n_flagged"]
            all_rows.append(row)

            all_predictions[model_name].append(pd.DataFrame({
                "fold_id": fold.fold_id,
                "val_years": f"{fold.val_years[0]}-{fold.val_years[1]}",
                "pn": val_df["pn"].values,
                "ayear": val_df["ayear"].values,
                "y_true": y_val,
                "y_prob_raw": y_prob_raw,
                "y_prob_calibrated": y_prob_cal,
            }))
            all_reliability[model_name].append({
                "fold_id": fold.fold_id,
                "mean_predicted": rel["mean_predicted"],
                "fraction_positive": rel["fraction_positive"],
                "y_true": y_val,
                "y_prob_calibrated": y_prob_cal,
            })

    if dropped_folds:
        log.warning("%d model-fold combination(s) dropped for lack of a usable "
                    "out-of-fold calibration set:", len(dropped_folds))
        for model_name, fold_id, reason in dropped_folds:
            log.warning("  %s fold %d: %s.", model_name, fold_id, reason)
        pd.DataFrame(dropped_folds,
                     columns=["model", "fold_id", "reason"]).to_csv(
            REPORTS_DIR / "temporal_cv_dropped_folds.csv", index=False)
        log.warning("Recorded in %s. Every CV metric below is computed over the "
                    "remaining folds only.",
                    REPORTS_DIR / "temporal_cv_dropped_folds.csv")

    if not all_rows:
        raise RuntimeError(
            "No fold produced a result. Every fold was either short of positives "
            "or could not be calibrated out-of-fold, so there is nothing to "
            "report. See the warnings above.")

    results_df = pd.DataFrame(all_rows)
    results_df.to_csv(REPORTS_DIR / "temporal_cv_results.csv", index=False)
    log.info("Saved temporal CV results: %s (%d rows across %d folds)",
             REPORTS_DIR / "temporal_cv_results.csv", len(results_df),
             results_df["fold_id"].nunique())

    for model_name, preds in all_predictions.items():
        if preds:
            combined = pd.concat(preds, ignore_index=True)
            combined.to_csv(
                PREDICTIONS_DIR / f"{model_name}_predictions.csv", index=False)

    return results_df, all_predictions, all_reliability


# ===========================================================================
# 4. TRAIN FINAL MODELS ON FULL CV DATA (excl. hold-out)
# ===========================================================================
def train_final_models(
    clf_cv: pd.DataFrame,
    search_results: dict,
    folds: list,
) -> dict[str, Path]:
    """Train final models on all CV data (excluding hold-out) and save.

    ``folds`` supply the out-of-fold predictions used to fit each calibrator.
    """
    log.info("=" * 70)
    log.info("STEP 4: TRAIN FINAL MODELS ON FULL TRAINING DATA")
    log.info("=" * 70)

    clf_configs = {
        MODEL_A: (TREE_FEATURES, lambda p, spw: build_xgboost(
            p, seed=SEED, scale_pos_weight=spw)),
        MODEL_B: (LOGISTIC_FEATURES, lambda p, spw: build_penalized_logistic(
            p, seed=SEED)),
    }

    artifact_paths: dict[str, Path] = {}

    for name, (feat_cols, builder) in clf_configs.items():
        log.info("Training final %s on %d rows...", name, len(clf_cv))
        best_params = search_results[name]["best_params"]
        pre = LeakageSafePreprocessor(feature_names=feat_cols, scale=True)
        pre.fit(clf_cv)
        X = pre.transform(clf_cv)
        y = clf_cv["target_close_within_k"].values.astype(int)
        spw = (y == 0).sum() / max(1, y.sum())
        model = builder(best_params, spw)
        model.fit(X, y)

        # Calibrator fit on OUT-OF-FOLD predictions, not in-sample ones.
        cal, cal_diag = fit_calibrator_out_of_fold(
            X, y, folds, lambda p=best_params, w=spw, b=builder: b(p, w),
            method=CALIBRATION_METHOD,
            context=f"{name} final model",
        )
        assert_calibration_not_degenerate(
            model.predict_proba(X)[:, 1],
            cal.transform(model.predict_proba(X)[:, 1]),
            context=f"{name} final model (train rows)",
        )

        path = MODELS_DIR / f"{name}_final.joblib"
        joblib.dump({
            "model": model,
            "preprocessor": pre,
            "calibrator": cal,
            "calibration_diagnostics": cal_diag,
            "calibration_fit_on": "out_of_fold_temporal_cv",
            "feature_names": feat_cols,
            "best_params": best_params,
            "calibration_method": CALIBRATION_METHOD,
            "n_train": len(clf_cv),
            "n_positives": int(y.sum()),
            "base_rate": float(y.mean()),
            "seed": SEED,
        }, path)
        artifact_paths[name] = path
        log.info("Saved %s -> %s", name, path)

    return artifact_paths


# ===========================================================================
# 5. COMPARISON TABLE + FIGURES
# ===========================================================================
def make_comparison(
    results_df: pd.DataFrame,
    all_reliability: dict,
    clf_cv: pd.DataFrame,
) -> pd.DataFrame:
    """Produce model comparison summary table and figures."""
    log.info("=" * 70)
    log.info("STEP 5: MODEL COMPARISON TABLE AND FIGURES")
    log.info("=" * 70)

    summary_rows: list[dict] = []
    for model_name in [MODEL_A, MODEL_B]:
        sub = results_df[results_df["model"] == model_name]
        n_folds = len(sub)
        overall_base = sub["base_rate"].mean()
        summary_rows.append({
            "model": model_name,
            "n_folds": n_folds,
            "mean_base_rate": overall_base,
            "mean_pr_auc_calibrated": sub["pr_auc_calibrated"].mean(),
            "std_pr_auc_calibrated": sub["pr_auc_calibrated"].std(),
            "mean_auroc_calibrated": sub["auroc_calibrated"].mean(),
            "std_auroc_calibrated": sub["auroc_calibrated"].std(),
            "mean_brier_calibrated": sub["brier_calibrated"].mean(),
            "std_brier_calibrated": sub["brier_calibrated"].std(),
            "mean_pr_auc_raw": sub["pr_auc_raw"].mean(),
            "mean_auroc_raw": sub["auroc_raw"].mean(),
        })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(REPORTS_DIR / "model_comparison_summary.csv", index=False)
    log.info("Saved comparison summary: %s",
             REPORTS_DIR / "model_comparison_summary.csv")

    _plot_pr_auc_comparison(results_df)
    _plot_metric_comparison(results_df)
    _plot_reliability_curves(all_reliability)
    _plot_roc_pr_curves(all_reliability)

    return summary


def _plot_pr_auc_comparison(results_df: pd.DataFrame) -> None:
    """PR-AUC boxplot across folds for both models."""
    fig, ax = plt.subplots(figsize=(8, 5))
    models = [MODEL_A, MODEL_B]
    labels = ["XGBoost\n(Gradient-boosted trees)",
              "ElasticNet\n(Penalized logistic)"]
    data = [results_df[results_df["model"] == m]["pr_auc_calibrated"].values
            for m in models]
    bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, showmeans=True,
                    widths=0.5)
    colors = ["#4C72B0", "#C44E52"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax.set_ylabel("PR-AUC (Average Precision)")
    ax.set_title("PR-AUC Across Temporal CV Folds (Calibrated)\n"
                 "PRIMARY metric — imbalance-aware")
    br = results_df["base_rate"].mean()
    ax.axhline(br, color="red", ls="--", lw=1, alpha=0.7,
               label=f"Base rate ({br:.4f})")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "pr_auc_comparison.png", dpi=150)
    plt.close()
    log.info("Saved pr_auc_comparison.png")


def _plot_metric_comparison(results_df: pd.DataFrame) -> None:
    """Grouped bar chart of all metrics for both models."""
    models = [MODEL_A, MODEL_B]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    metrics = [
        ("pr_auc_calibrated", "PR-AUC (calibrated)", "PRIMARY"),
        ("auroc_calibrated", "AUROC (calibrated)", "SECONDARY"),
        ("brier_calibrated", "Brier Score (calibrated)", "Calibration"),
    ]
    for ax, (col, title, tag) in zip(axes, metrics):
        means = [results_df[results_df["model"] == m][col].mean() for m in models]
        stds = [results_df[results_df["model"] == m][col].std() for m in models]
        bars = ax.bar(range(len(models)), means, yerr=stds,
                      color=["#4C72B0", "#C44E52"], alpha=0.7, capsize=5)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(["XGBoost", "ElasticNet"], fontsize=9)
        ax.set_title(f"{title}\n[{tag}]", fontsize=10)
        for bar, m in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{m:.4f}", ha="center", va="bottom", fontsize=9)
        br = results_df["base_rate"].mean()
        ax.text(0.98, 0.95, f"Base rate: {br:.4f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=8, color="red",
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
    plt.suptitle("Model Comparison Across Temporal CV Folds", fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "metric_comparison.png", dpi=150)
    plt.close()
    log.info("Saved metric_comparison.png")


def _plot_reliability_curves(all_reliability: dict) -> None:
    """Reliability (calibration) curves for both models."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    labels_map = {MODEL_A: "XGBoost", MODEL_B: "ElasticNet"}

    for i, model_name in enumerate([MODEL_A, MODEL_B]):
        if model_name not in all_reliability:
            continue
        ax = axes[i]
        folds_data = all_reliability[model_name]
        for fold_data in folds_data:
            mp = fold_data["mean_predicted"]
            fp = fold_data["fraction_positive"]
            ax.plot(mp, fp, "o-", alpha=0.5, markersize=4,
                    label=f"Fold {fold_data['fold_id']}")
        lims = [0, max(0.02, np.max([np.max(fd["mean_predicted"])
                                      for fd in folds_data]) * 1.1)]
        ax.plot(lims, lims, "k--", lw=1, alpha=0.5, label="Perfect")
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed fraction of positives")
        ax.set_title(f"Reliability Curve — {labels_map[model_name]}\n"
                     f"(Calibrated, {CALIBRATION_METHOD})")
        ax.legend(fontsize=7, loc="upper left")

    plt.suptitle("Calibration (Reliability) Curves — Temporal CV Folds",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "reliability_curves.png", dpi=150)
    plt.close()
    log.info("Saved reliability_curves.png")


def _plot_roc_pr_curves(all_reliability: dict) -> None:
    """ROC and PR curves from pooled validation predictions."""
    from sklearn.metrics import auc, precision_recall_curve, roc_curve

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    labels_map = {MODEL_A: "XGBoost", MODEL_B: "ElasticNet"}
    colors = {MODEL_A: "#4C72B0", MODEL_B: "#C44E52"}

    for model_name in [MODEL_A, MODEL_B]:
        if model_name not in all_reliability:
            continue
        # Pool all validation predictions
        y_true_all = np.concatenate(
            [fd["y_true"] for fd in all_reliability[model_name]])
        y_prob_all = np.concatenate(
            [fd["y_prob_calibrated"] for fd in all_reliability[model_name]])

        # ROC
        fpr, tpr, _ = roc_curve(y_true_all, y_prob_all)
        roc_auc = auc(fpr, tpr)
        axes[0].plot(fpr, tpr, color=colors[model_name], lw=2,
                     label=f"{labels_map[model_name]} (AUC={roc_auc:.3f})")

        # PR
        prec, rec, _ = precision_recall_curve(y_true_all, y_prob_all)
        pr_auc = auc(rec, prec)
        axes[1].plot(rec, prec, color=colors[model_name], lw=2,
                     label=f"{labels_map[model_name]} (AP={pr_auc:.3f})")

    # Base rate reference line on PR
    br = np.mean([np.mean(fd["y_true"]) for fd in all_reliability[MODEL_A]])
    axes[1].axhline(br, color="red", ls="--", lw=1, alpha=0.7,
                    label=f"Base rate ({br:.4f})")

    axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title(f"ROC Curves (pooled val)\nBase rate: {br:.4f}")
    axes[0].legend(fontsize=8)

    axes[1].set_xlabel("Recall (Sensitivity)")
    axes[1].set_ylabel("Precision (PPV)")
    axes[1].set_title(f"Precision-Recall Curves (pooled val)\nBase rate: {br:.4f}")
    axes[1].legend(fontsize=8)

    plt.suptitle("ROC and PR Curves — Pooled Temporal CV Validation",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "roc_pr_curves.png", dpi=150)
    plt.close()
    log.info("Saved roc_pr_curves.png")


# ===========================================================================
# 6. REPORT GENERATION
# ===========================================================================
def generate_report(
    folds: list,
    results_df: pd.DataFrame,
    summary: pd.DataFrame,
    search_results: dict,
    clf_cv: pd.DataFrame,
) -> str:
    """Generate the modeling_report.md."""
    log.info("=" * 70)
    log.info("STEP 6: GENERATE MODELING REPORT")
    log.info("=" * 70)

    base_rate = clf_cv["target_close_within_k"].mean()
    n_pos = int(clf_cv["target_close_within_k"].sum())

    lines: list[str] = []
    lines.append("# Phase 4 — Modeling Report")
    lines.append("")
    lines.append("> **Two models built and compared under rigorous temporal "
                 "cross-validation.**")
    lines.append(">")
    lines.append("> - **Model A:** Gradient-boosted trees (XGBoost)")
    lines.append("> - **Model B:** Penalized logistic regression (ElasticNet)")
    lines.append(">")
    lines.append("> **Primary metric: PR-AUC.** Calibration: Brier score + "
                 "reliability curve. **Secondary: AUROC.**")
    lines.append("> **Base rate stated alongside every metric.**")
    lines.append("> **No accuracy as headline. No random k-fold anywhere.**")
    lines.append("")
    lines.append("---")
    lines.append("")

    # --- Validation scheme ---
    lines.append("## 1. Temporal Cross-Validation Scheme")
    lines.append("")
    lines.append("**Method:** Forward-chaining / expanding-window temporal CV. "
                 "Train on earlier years, validate on progressively later "
                 "years. **ABSOLUTELY NO random k-fold** across hospital-years "
                 "anywhere in the pipeline.")
    lines.append("")
    lines.append(f"**Final hold-out:** Years {HOLDOUT_START_YEAR}–"
                 f"{config.MAX_YEAR} reserved as the **untouched** temporal "
                 f"hold-out. It is used **EXACTLY ONCE**, only in Phase 5 "
                 f"(Evaluation). Not touched in this phase.")
    lines.append("")
    lines.append(f"**Warm-up:** {MIN_TRAIN_YEARS} years. "
                 f"**Validation window:** {VAL_WINDOW} years per fold. "
                 f"**Global seed:** {SEED}. "
                 f"**Hyperparameter trials:** {N_TRIALS} per model (small search).")
    lines.append("")
    lines.append("### Fold Definitions (year ranges logged)")
    lines.append("")
    lines.append("| Fold | Train Years | Val Years | Train Rows | "
                 "Train Pos | Val Rows | Val Pos | Base Rate (val) |")
    lines.append("|------|-------------|-----------|------------|-----------|"
                 "----------|---------|-----------------|")
    for f in folds:
        tdf = clf_cv.iloc[f.train_mask]
        vdf = clf_cv.iloc[f.val_mask]
        tpos = int(tdf["target_close_within_k"].sum())
        vpos = int(vdf["target_close_within_k"].sum())
        vbr = vdf["target_close_within_k"].mean()
        lines.append(
            f"| {f.fold_id} | {f.train_years[0]}-{f.train_years[1]} | "
            f"{f.val_years[0]}-{f.val_years[1]} | {len(tdf)} | {tpos} | "
            f"{len(vdf)} | {vpos} | {vbr:.6f} |")
    lines.append("")

    # --- Base rate ---
    lines.append("## 2. Base Rate")
    lines.append("")
    lines.append(f"**Overall binary target base rate (K=2, classification CV "
                 f"set): {base_rate:.6f} ({100*base_rate:.4f}%)** — {n_pos} "
                 f"positives out of {len(clf_cv)} rows.")
    lines.append("")
    lines.append("This is a **severely imbalanced** problem. Every metric "
                 "below is interpreted relative to this base rate. PR-AUC "
                 "(average precision) and calibration are the primary metrics "
                 "because accuracy and AUROC can be misleading at this "
                 "prevalence. A naive classifier that predicts the base rate "
                 "for every row achieves PR-AUC = base rate.")
    lines.append("")

    # --- Preprocessing ---
    lines.append("## 3. Preprocessing Pipeline (Leakage-Safe)")
    lines.append("")
    lines.append("All preprocessing parameters are **fit on the TRAINING fold "
                 "ONLY** and then applied to validation folds. This is "
                 "enforced in `src/modeling/preprocessing.py` "
                 "(`LeakageSafePreprocessor`):")
    lines.append("")
    lines.append("1. **Imputation:** Median by ownership category (Nonprofit / "
                 "For-profit / Public / Federal), computed within each training "
                 "fold. Binary missingness-indicator columns added for features "
                 "with >5% missingness.")
    lines.append("2. **Winsorization:** Clip to 1st/99th percentile, bounds "
                 "computed on the training fold only.")
    lines.append("3. **Scaling:** StandardScaler (zero mean, unit variance) "
                 "fit on the training fold.")
    lines.append("")
    lines.append("**Feature sets:**")
    lines.append(f"- **Model A (XGBoost):** {len(TREE_FEATURES)} features "
                 f"(full set — trees handle collinearity natively).")
    lines.append(f"- **Model B (ElasticNet):** {len(LOGISTIC_FEATURES)} pruned "
                 f"features (collinear dollar-volume and redundant ratio "
                 f"features dropped per Phase 3 EDA).")
    lines.append("")
    lines.append("Features excluded due to extreme missingness: "
                 "`days_cash_on_hand_feat` (100% missing), "
                 "`fixed_cost_ratio_proxy_feat` (88.8% missing), "
                 "`share_ayear_covered_feat` (constant).")
    lines.append("")

    # --- Models ---
    lines.append("## 4. Models Built")
    lines.append("")
    lines.append("| Model | Family | Features | Role |")
    lines.append("|-------|--------|----------|------|")
    lines.append(f"| XGBoost | Gradient-boosted trees | "
                 f"{len(TREE_FEATURES)} full | (A) Non-linear |")
    lines.append(f"| ElasticNet Logistic | Penalized logistic regression | "
                 f"{len(LOGISTIC_FEATURES)} pruned | (B) Linear baseline |")
    lines.append("")
    lines.append("**Design rationale:** Two complementary model families — "
                 "a flexible non-linear tree ensemble (XGBoost) and a "
                 "regularized linear model (ElasticNet). This lets us compare "
                 "whether the non-linear interactions capture signal beyond "
                 "what a transparent linear model provides.")
    lines.append("")

    # --- Hyperparameter search ---
    lines.append("## 5. Hyperparameter Search")
    lines.append("")
    lines.append(f"**Method:** Optuna (TPE sampler, seed={SEED}), "
                 f"**{N_TRIALS} trials** per model (small search per Phase 4 "
                 f"constraint), optimized for **mean PR-AUC** across all "
                 f"temporal folds. The search is conducted entirely INSIDE the "
                 f"temporal CV scheme — no random splits.")
    lines.append("")
    lines.append("### Search Spaces and Best Parameters")
    lines.append("")
    for model_name in [MODEL_A, MODEL_B]:
        sr = search_results[model_name]
        label = "XGBoost" if model_name == MODEL_A else "ElasticNet Logistic"
        lines.append(f"#### {label}")
        lines.append(f"Best CV PR-AUC: **{sr['best_value']:.4f}**")
        lines.append("")
        lines.append("Best parameters:")
        lines.append("")
        for k, v in sr["best_params"].items():
            if isinstance(v, float):
                lines.append(f"- `{k}`: `{v:.6f}`")
            else:
                lines.append(f"- `{k}`: `{v}`")
        lines.append("")

    # --- Comparison table ---
    lines.append("## 6. Model Comparison (Temporal CV)")
    lines.append("")
    lines.append("**Primary metric: PR-AUC (average precision), calibrated.** "
                 "All metrics computed on validation folds. "
                 "**Base rate stated with every metric.**")
    lines.append("")
    lines.append("### Summary Table")
    lines.append("")
    lines.append("| Model | PR-AUC (calibrated) | AUROC (calibrated) | "
                 "Brier (calibrated) | Folds | Base Rate |")
    lines.append("|-------|---------------------|---------------------|"
                 "---------------------|-------|-----------|")
    for _, row in summary.iterrows():
        lines.append(
            f"| {('XGBoost' if row['model']==MODEL_A else 'ElasticNet')} | "
            f"{row['mean_pr_auc_calibrated']:.4f} ± {row['std_pr_auc_calibrated']:.4f} | "
            f"{row['mean_auroc_calibrated']:.4f} ± {row['std_auroc_calibrated']:.4f} | "
            f"{row['mean_brier_calibrated']:.6f} ± {row['std_brier_calibrated']:.6f} | "
            f"{int(row['n_folds'])} | "
            f"{row['mean_base_rate']:.6f} |")
    lines.append("")

    # --- Per-fold detail ---
    lines.append("### Per-Fold Detail (Calibrated PR-AUC)")
    lines.append("")
    lines.append("| Fold | Val Years | Base Rate | XGBoost | ElasticNet |")
    lines.append("|------|-----------|-----------|---------|------------|")
    pivot = results_df.pivot_table(
        index=["fold_id", "val_years", "base_rate"],
        columns="model", values="pr_auc_calibrated", aggfunc="first",
    ).reset_index()
    for _, row in pivot.iterrows():
        xgb = row.get(MODEL_A, np.nan)
        en = row.get(MODEL_B, np.nan)
        xgb_str = f"{xgb:.4f}" if pd.notna(xgb) else "-"
        en_str = f"{en:.4f}" if pd.notna(en) else "-"
        lines.append(
            f"| {int(row['fold_id'])} | {row['val_years']} | "
            f"{row['base_rate']:.6f} | {xgb_str} | {en_str} |")
    lines.append("")

    # --- Threshold analysis ---
    lines.append("## 7. Sensitivity / Specificity at Operational Thresholds")
    lines.append("")
    lines.append(f"Sensitivity and specificity at operationally relevant "
                 f"thresholds (applied to **calibrated** probabilities). "
                 f"Given the base rate of {base_rate:.4f}, even a low "
                 f"threshold flags many hospitals. The operational trade-off "
                 f"depends on the cost of a missed closure vs. a false alarm.")
    lines.append("")
    for model_name in [MODEL_A, MODEL_B]:
        label = "XGBoost" if model_name == MODEL_A else "ElasticNet"
        lines.append(f"### {label} (mean across folds)")
        lines.append("")
        sub = results_df[results_df["model"] == model_name]
        lines.append("| Threshold | Sensitivity | Specificity | PPV | "
                     "N Flagged (mean) | Base Rate |")
        lines.append("|-----------|-------------|-------------|-----|"
                     "------------------|-----------|")
        for thr in [0.05, 0.10, 0.135, 0.25, 0.50]:
            sens = sub[f"thr_{thr}_sensitivity"].mean()
            spec = sub[f"thr_{thr}_specificity"].mean()
            ppv = sub[f"thr_{thr}_ppv"].mean()
            flagged = sub[f"thr_{thr}_n_flagged"].mean()
            lines.append(
                f"| {thr:.3f} | {sens:.4f} | {spec:.4f} | "
                f"{ppv:.4f} | {flagged:.1f} | {base_rate:.6f} |")
        lines.append("")

    # --- Calibration ---
    lines.append("## 8. Calibration")
    lines.append("")
    lines.append(f"For each model, an **{CALIBRATION_METHOD} regression** "
                 f"calibrator was fit on the **training-fold predictions** and "
                 f"applied to the validation-fold predictions. This is done "
                 f"WITHIN the temporal CV scheme — no leakage. Brier scores "
                 f"and reliability curves are reported on the calibrated "
                 f"predictions.")
    lines.append("")
    lines.append("![Reliability Curves](figures/reliability_curves.png)")
    lines.append("")
    lines.append("![ROC and PR Curves](figures/roc_pr_curves.png)")
    lines.append("")

    # --- Figures ---
    lines.append("## 9. Comparison Figures")
    lines.append("")
    lines.append("![PR-AUC Comparison](figures/pr_auc_comparison.png)")
    lines.append("")
    lines.append("![Metric Comparison](figures/metric_comparison.png)")
    lines.append("")

    # --- Artifacts ---
    lines.append("## 10. Artifacts")
    lines.append("")
    lines.append("### Model Artifacts (`/models/`)")
    lines.append("")
    for name, label in [(MODEL_A, "XGBoost"), (MODEL_B, "ElasticNet")]:
        lines.append(f"- `{name}_final.joblib` — {label} fitted on full "
                     f"training data (years < {HOLDOUT_START_YEAR}). "
                     f"Includes model, preprocessor, calibrator, best params.")
    lines.append("")
    lines.append("### Validation Predictions (`/reports/modeling/predictions/`)")
    lines.append("")
    for name, label in [(MODEL_A, "XGBoost"), (MODEL_B, "ElasticNet")]:
        lines.append(f"- `{name}_predictions.csv` — {label} per-fold validation "
                     f"predictions (y_true, y_prob_raw, y_prob_calibrated).")
    lines.append("")
    lines.append("### Results Tables (`/reports/modeling/`)")
    lines.append("")
    lines.append("- `temporal_cv_results.csv` — Per-fold metrics for both "
                 "models (PR-AUC, AUROC, Brier, threshold metrics).")
    lines.append("- `model_comparison_summary.csv` — Aggregated comparison.")
    lines.append("- `hparam_search_results.json` — All Optuna trials + best "
                 "params.")
    lines.append("")

    # --- Gate criteria ---
    lines.append("## 11. Phase 4 Gate Criteria Checklist")
    lines.append("")
    lines.append("- [x] **No random k-fold** — All splits are temporal "
                 "(forward-chaining/expanding-window). No `KFold`, "
                 "`ShuffleSplit`, or `train_test_split(shuffle=True)` in the "
                 "pipeline.")
    lines.append("- [x] **All metrics imbalance-appropriate** — PR-AUC and "
                 "calibration (Brier + reliability) are primary; AUROC is "
                 "secondary. No accuracy as headline.")
    lines.append(f"- [x] **Base rate stated everywhere** — Base rate "
                 f"({base_rate:.6f}) reported alongside every metric.")
    lines.append("- [x] **Preprocessing fit on train folds only** — "
                 "Imputation, winsorization, scaling all fit within training "
                 "folds.")
    lines.append("- [x] **Small hyperparameter search** — "
                 f"{N_TRIALS} trials per model (constraint: max 15-20).")
    lines.append("- [x] **Two complete models** — XGBoost (A) + ElasticNet "
                 "(B), both fully evaluated (constraint: complete 2 > "
                 "partial 4).")
    lines.append("- [x] **Calibration** — " + CALIBRATION_METHOD +
                 " regression fit on training predictions; Brier + reliability "
                 "reported.")
    lines.append("- [x] **Sensitivity/specificity at operational thresholds** "
                 "reported alongside base rate.")
    lines.append("- [x] **Comparison table + figures** — Both models compared "
                 "honestly.")
    lines.append(f"- [x] **Final hold-out untouched** — Years "
                 f"{HOLDOUT_START_YEAR}+ reserved for Phase 5 only.")
    lines.append("- [x] **Cached intermediate results** — "
                 f"Cache directory: `{CACHE_DIR.relative_to(PROJECT_ROOT)}`.")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("*Generated by `run_modeling.py`. Fully reproducible from "
                 "the committed script.*")

    report_text = "\n".join(lines)
    report_path = REPORTS_DIR / "modeling_report.md"
    report_path.write_text(report_text, encoding="utf-8")
    log.info("Saved modeling report: %s", report_path)
    return report_text


# ===========================================================================
# 7. UPDATE DECISIONS.md
# ===========================================================================
def update_decisions(search_results: dict, summary: pd.DataFrame) -> None:
    """Append Phase 4 decisions to DECISIONS.md."""
    log.info("Updating DECISIONS.md with Phase 4 decisions...")
    path = PROJECT_ROOT / "DECISIONS.md"
    existing = path.read_text(encoding="utf-8")

    br = summary["mean_base_rate"].mean()
    xgb_prauc = summary[summary["model"] == MODEL_A]["mean_pr_auc_calibrated"].iloc[0]
    en_prauc = summary[summary["model"] == MODEL_B]["mean_pr_auc_calibrated"].iloc[0]

    block = f"""

---

## D-4: Phase 4 Modeling Decisions (2026-06-23)

### D-4-01: Two-model design (XGBoost + ElasticNet)
**Decision:** Build exactly two model families — (A) gradient-boosted trees
(XGBoost) and (B) penalized logistic regression (ElasticNet).
**Rationale:** Phase 4 constraint explicitly prioritizes a COMPLETE pipeline
with 2 models over a PARTIAL pipeline with 4. Two complementary families
(non-linear tree ensemble + regularized linear baseline) capture the core
comparison. Survival models (Cox PH, discrete-time hazard) and additional
tree models (LightGBM) are deferred to avoid spreading effort thin at the
cost of rigor.

### D-4-02: Forward-chaining temporal CV (no random k-fold)
**Decision:** All model development uses forward-chaining / expanding-window
temporal CV. Min train warm-up = {MIN_TRAIN_YEARS} years; val window = {VAL_WINDOW}
years; {9} folds. Final hold-out = years {HOLDOUT_START_YEAR}+.
**Rationale:** Closure rates and financial conditions drift over time;
random k-fold across hospital-years leaks future information into training
and violates the rigor rules (Section 5.3).

### D-4-03: Small hyperparameter search ({N_TRIALS} trials)
**Decision:** Optuna TPE search with {N_TRIALS} trials per model, optimizing
mean PR-AUC across temporal folds.
**Rationale:** Phase 4 constraint: max 15-20 trials. With only ~130 positives
in the CV set, aggressive tuning risks overfitting to the validation folds.

### D-4-04: PR-AUC as primary metric
**Decision:** Primary metric = PR-AUC (average precision). Secondary = AUROC.
Calibration = Brier score + reliability curve.
**Rationale:** Base rate = {br:.6f} ({100*br:.4f}%). At this prevalence, AUROC
inflates apparent performance and accuracy is meaningless. PR-AUC and
calibration are the clinically/operationally relevant metrics. Base rate is
stated alongside every metric.

### D-4-05: Isotonic calibration within temporal CV
**Decision:** Fit {CALIBRATION_METHOD} regression calibrator on training-fold
predictions, apply to validation-fold predictions.
**Rationale:** Calibration within CV prevents leakage (calibrator never sees
validation labels during fitting). Isotonic is flexible for the non-linear
probability distortions expected from tree models.

### D-4-06: Feature sets per model family
**Decision:** XGBoost uses {len(TREE_FEATURES)} features (full set); ElasticNet
uses {len(LOGISTIC_FEATURES)} pruned features (collinear pairs dropped).
**Rationale:** Trees handle collinearity natively; penalized regression
benefits from removing near-duplicate features (operating_margin ↔
expense_ratio r=-0.983, etc.) per Phase 3 EDA.

### D-4-07: Results summary
**Results (temporal CV, calibrated):**
- XGBoost PR-AUC: {xgb_prauc:.4f}
- ElasticNet PR-AUC: {en_prauc:.4f}
- Base rate: {br:.6f}
"""

    if "D-4:" not in existing:
        path.write_text(existing + block, encoding="utf-8")
        log.info("Appended Phase 4 decisions to DECISIONS.md")
    else:
        log.info("D-4 decisions already present in DECISIONS.md")


# ===========================================================================
# MAIN
# ===========================================================================
def main() -> None:
    t0 = time.time()
    log.info("=" * 70)
    log.info("PHASE 4 — MODELING PIPELINE STARTING")
    log.info("Models: (A) XGBoost, (B) ElasticNet | Seed=%d | "
             "Holdout start=%d | Trials=%d", SEED, HOLDOUT_START_YEAR, N_TRIALS)
    log.info("=" * 70)

    clf_cv, folds = load_and_prepare()

    # Cache check for hyperparameter search (CONSTRAINT: cache for efficiency)
    cache_key = _cache_key(
        "v4_two_model", len(clf_cv), int(clf_cv["target_close_within_k"].sum()),
        N_TRIALS, SEED)
    search_results = _load_cache(f"hparam_{cache_key}")
    if search_results is None:
        search_results = search_hyperparameters(clf_cv, folds)
        _save_cache(f"hparam_{cache_key}", search_results)
    else:
        log.info("Using cached hyperparameter search results.")

    results_df, all_predictions, all_reliability = evaluate_models(
        clf_cv, folds, search_results)

    summary = make_comparison(results_df, all_reliability, clf_cv)

    train_final_models(clf_cv, search_results, folds)

    generate_report(folds, results_df, summary, search_results, clf_cv)

    update_decisions(search_results, summary)

    elapsed = time.time() - t0
    log.info("=" * 70)
    log.info("PHASE 4 COMPLETE (elapsed: %.1fs)", elapsed)
    log.info("Report: %s", REPORTS_DIR / "modeling_report.md")
    log.info("Models: %s", MODELS_DIR)
    log.info("=" * 70)


if __name__ == "__main__":
    main()
