"""Hyperparameter search spaces and temporal-CV search.

Uses Optuna with a custom temporal-CV objective. NO random k-fold —
the search evaluates each trial across all temporal folds and selects
the trial with the best mean PR-AUC.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import optuna

from src import config
from src.modeling.metrics_ext import compute_classification_metrics
from src.modeling.models import (
    build_discrete_hazard,
    build_lightgbm,
    build_penalized_logistic,
    build_xgboost,
)
from src.modeling.preprocessing import LeakageSafePreprocessor
from src.utils import get_logger

log = get_logger(__name__)

optuna.logging.set_verbosity(optuna.logging.WARNING)


# ---------------------------------------------------------------------------
# Search spaces
# ---------------------------------------------------------------------------

SEARCH_SPACES: dict[str, dict] = {
    "xgboost": {
        "n_estimators": (50, 400),
        "max_depth": (2, 8),
        "learning_rate": (0.005, 0.3),
        "subsample": (0.5, 1.0),
        "colsample_bytree": (0.4, 1.0),
        "min_child_weight": (1, 20),
        "reg_alpha": (0.0, 5.0),
        "reg_lambda": (0.0, 10.0),
        "gamma": (0.0, 5.0),
    },
    "lightgbm": {
        "n_estimators": (50, 400),
        "max_depth": (2, 10),
        "num_leaves": (7, 63),
        "learning_rate": (0.005, 0.3),
        "subsample": (0.5, 1.0),
        "colsample_bytree": (0.4, 1.0),
        "min_child_samples": (5, 100),
        "reg_alpha": (0.0, 5.0),
        "reg_lambda": (0.0, 10.0),
    },
    "penalized_logistic": {
        "C": (0.001, 100.0),
    },
    "discrete_hazard": {
        "C": (0.001, 100.0),
    },
    "coxph": {
        "penalizer": (0.001, 10.0),
        "l1_ratio": (0.0, 1.0),
    },
}


def sample_params(trial: optuna.Trial, model_name: str) -> dict[str, Any]:
    """Sample hyperparameters from the defined search space."""
    space = SEARCH_SPACES[model_name]
    params: dict[str, Any] = {}
    for key, bounds in space.items():
        lo, hi = bounds
        if key in ("max_depth", "n_estimators", "min_child_weight",
                   "num_leaves", "min_child_samples"):
            params[key] = trial.suggest_int(key, int(lo), int(hi))
        else:
            params[key] = trial.suggest_float(key, lo, hi, log=(lo > 0))
    return params


# ---------------------------------------------------------------------------
# Temporal CV objective
# ---------------------------------------------------------------------------

def _objective_classification(
    trial: optuna.Trial,
    model_name: str,
    folds: list,
    df: Any,
    feature_cols: list[str],
    target_col: str = "target_close_within_k",
    seed: int = config.SEED,
) -> float:
    """Optuna objective: mean PR-AUC across temporal folds."""
    params = sample_params(trial, model_name)

    pr_aucs: list[float] = []
    for fold in folds:
        train_df = df.iloc[fold.train_mask]
        val_df = df.iloc[fold.val_mask]

        # fit preprocessor on TRAIN fold only
        pre = LeakageSafePreprocessor(feature_names=feature_cols, scale=True)
        pre.fit(train_df)

        X_train = pre.transform(train_df)
        X_val = pre.transform(val_df)
        y_train = train_df[target_col].values.astype(int)
        y_val = val_df[target_col].values.astype(int)

        if y_train.sum() == 0:
            continue

        scale_pos_weight = (y_train == 0).sum() / max(1, y_train.sum())

        if model_name == "xgboost":
            model = build_xgboost(params, seed=seed,
                                  scale_pos_weight=scale_pos_weight)
        elif model_name == "lightgbm":
            model = build_lightgbm(params, seed=seed,
                                   scale_pos_weight=scale_pos_weight)
        elif model_name == "penalized_logistic":
            model = build_penalized_logistic(params, seed=seed)
        elif model_name == "discrete_hazard":
            model = build_discrete_hazard(params, seed=seed)
        else:
            raise ValueError(model_name)

        try:
            model.fit(X_train, y_train)
            y_prob = model.predict_proba(X_val)[:, 1]
        except Exception as e:
            log.warning("Trial failed on fold %d: %s", fold.fold_id, e)
            return 0.0

        if y_val.sum() == 0:
            continue
        m = compute_classification_metrics(y_val, y_prob)
        pr_aucs.append(m["pr_auc"])

    if not pr_aucs:
        return 0.0
    score = float(np.mean(pr_aucs))
    return score


def run_hyperparameter_search(
    model_name: str,
    folds: list,
    df: Any,
    feature_cols: list[str],
    *,
    n_trials: int = 30,
    seed: int = config.SEED,
) -> dict[str, Any]:
    """Run Optuna hyperparameter search under temporal CV.

    Returns
    -------
    dict with ``best_params``, ``best_value``, ``all_params``.
    """
    log.info("Starting hyperparameter search for '%s' (%d trials, %d folds).",
             model_name, n_trials, len(folds))

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(
        lambda trial: _objective_classification(
            trial, model_name, folds, df, feature_cols, seed=seed),
        n_trials=n_trials,
        show_progress_bar=False,
    )

    log.info("Best PR-AUC for %s: %.4f", model_name, study.best_value)
    log.info("Best params: %s", study.best_params)

    all_params = []
    for t in study.trials:
        all_params.append({
            "number": t.number,
            "value": t.value,
            "params": t.params,
        })

    return {
        "best_params": dict(study.best_params),
        "best_value": float(study.best_value),
        "all_params": all_params,
        "n_trials": n_trials,
    }


# ---------------------------------------------------------------------------
# Regression CV objective (CAH quality pipeline; additive, no edits above)
# ---------------------------------------------------------------------------

from src.modeling.regression_metrics import compute_regression_metrics  # noqa: E402
from src.modeling.regression_models import (  # noqa: E402
    REGRESSION_SEARCH_SPACES,
    get_regressor_builder,
)


def sample_regression_params(trial: optuna.Trial, model_name: str) -> dict[str, Any]:
    """Sample regression hyperparameters from ``REGRESSION_SEARCH_SPACES``.

    Mirrors :func:`sample_params` but reads the regression spaces. Int-keys
    (``n_estimators``, ``max_depth``, ``min_child_weight``) are sampled as
    ints; float keys are sampled log-uniform when their lower bound > 0 and
    spans >=2 orders of magnitude, else uniform.
    """
    space = REGRESSION_SEARCH_SPACES[model_name]
    int_keys = {"n_estimators", "max_depth", "min_child_weight"}
    params: dict[str, Any] = {}
    for key, bounds in space.items():
        lo, hi = bounds
        if key in int_keys:
            params[key] = trial.suggest_int(key, int(lo), int(hi))
        else:
            log_scale = lo > 0 and hi / lo >= 100.0
            params[key] = trial.suggest_float(key, lo, hi, log=log_scale)
    return params


def _objective_regression(
    trial: optuna.Trial,
    model_name: str,
    folds: list,
    df: Any,
    feature_cols: list[str],
    target_col: str = "hybrid_hwr",
    seed: int = config.SEED,
) -> float:
    """Optuna objective: mean R² across cross-sectional folds.

    Returns the mean R² over folds; higher is better. A model that predicts
    the global mean gets R²≈0, so negative scores indicate worse-than-constant
    predictions. R² is used (rather than −RMSE) because it is scale-free and
    the cross-fold objective should not be dominated by the outcome's
    absolute scale.
    """
    params = sample_regression_params(trial, model_name)
    builder = get_regressor_builder(model_name)

    r2s: list[float] = []
    for fold in folds:
        train_df = df.iloc[fold.train_idx]
        val_df = df.iloc[fold.val_idx]

        # Preprocessor fit on TRAIN fold only (L6 leak guard, target-agnostic).
        pre = LeakageSafePreprocessor(feature_names=feature_cols, scale=True)
        pre.fit(train_df)
        X_train = pre.transform(train_df)
        X_val = pre.transform(val_df)
        y_train = train_df[target_col].to_numpy(dtype=float)
        y_val = val_df[target_col].to_numpy(dtype=float)

        model = builder(params, seed=seed)
        try:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)
        except Exception as exc:  # noqa: BLE001
            log.warning("Regression trial failed on fold %d: %s", fold.fold_id, exc)
            return 0.0

        m = compute_regression_metrics(y_val, y_pred)
        r2s.append(m["r2"])

    if not r2s:
        return 0.0
    return float(np.mean(r2s))


def run_regression_hyperparameter_search(
    model_name: str,
    folds: list,
    df: Any,
    feature_cols: list[str],
    *,
    target_col: str = "hybrid_hwr",
    n_trials: int = 30,
    seed: int = config.SEED,
) -> dict[str, Any]:
    """Run Optuna regression hyperparameter search under cross-sectional CV.

    Returns the same dict shape as :func:`run_hyperparameter_search`:
    ``best_params``, ``best_value`` (mean R²), ``all_params``, ``n_trials``.
    """
    log.info(
        "Starting regression hyperparameter search for '%s' (%d trials, %d folds).",
        model_name, n_trials, len(folds),
    )
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(
        lambda trial: _objective_regression(
            trial, model_name, folds, df, feature_cols,
            target_col=target_col, seed=seed,
        ),
        n_trials=n_trials,
        show_progress_bar=False,
    )

    log.info("Best mean R² for %s: %.4f", model_name, study.best_value)
    log.info("Best params: %s", study.best_params)

    all_params = [
        {"number": t.number, "value": t.value, "params": t.params}
        for t in study.trials
    ]
    return {
        "best_params": dict(study.best_params),
        "best_value": float(study.best_value),
        "all_params": all_params,
        "n_trials": n_trials,
    }
