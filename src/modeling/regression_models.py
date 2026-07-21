"""Regressor builders and search spaces for the CAH quality pipeline.

The closure-prediction pipeline's :mod:`src.modeling.models` exposes only
classifiers (XGBClassifier, LGBMClassifier, LogisticRegression) and survival
models (CoxPHFitter). The quality target ``hybrid_hwr`` is continuous, so we
need regressors. This module mirrors the builder + registry pattern of
``models.py`` for three regressors that span the regularization spectrum:

  - **XGBoost** (``XGBRegressor``): non-linear, gradient boosting.
  - **Ridge** (``Ridge``): L2-regularized linear; the regression analog of
    the closure pipeline's penalized logistic.
  - **ElasticNet** (``ElasticNet``): L1+L2 regularized linear; sparse
    coefficient profile, useful as a feature-selection cross-check.

All builders share the signature ``build_*(params, seed) -> estimator`` to
match ``models.py``'s contract. ``REGRESSION_SEARCH_SPACES`` provides the
Optuna bounds per model in the same ``(lo, hi)`` shape as
``hparam_search.SEARCH_SPACES``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from sklearn.linear_model import ElasticNet, Ridge
from xgboost import XGBRegressor

from src import config

# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------

def build_xgb_regressor(params: dict[str, Any], seed: int = config.SEED):
    """Build an XGBoost regressor.

    Hyperparameters consumed from ``params``: ``n_estimators``,
    ``max_depth``, ``learning_rate``, ``subsample``, ``colsample_bytree``,
    ``min_child_weight``, ``reg_alpha``, ``reg_lambda``.
    """
    return XGBRegressor(
        objective="reg:squarederror",
        tree_method="hist",
        random_state=seed,
        n_jobs=config.N_JOBS,
        **params,
    )


def build_ridge(params: dict[str, Any], seed: int = config.SEED):
    """Build a Ridge (L2) regressor.

    Consumes ``alpha`` from ``params``. ``seed`` is accepted for signature
    parity but Ridge is deterministic.
    """
    return Ridge(alpha=params["alpha"], random_state=seed)


def build_elasticnet_regressor(params: dict[str, Any], seed: int = config.SEED):
    """Build an ElasticNet (L1+L2) regressor.

    Consumes ``alpha``, ``l1_ratio`` from ``params``. ``seed`` is accepted
    for signature parity.
    """
    return ElasticNet(
        alpha=params["alpha"],
        l1_ratio=params["l1_ratio"],
        random_state=seed,
        max_iter=10000,
    )


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

QUALITY_REGRESSORS: dict[str, Callable[[dict[str, Any], int], Any]] = {
    "xgboost": build_xgb_regressor,
    "ridge": build_ridge,
    "elasticnet": build_elasticnet_regressor,
}


def get_regressor_builder(name: str) -> Callable[[dict[str, Any], int], Any]:
    """Return the builder for a registered regressor name."""
    if name not in QUALITY_REGRESSORS:
        raise KeyError(
            f"Unknown regressor '{name}'. Registered: {sorted(QUALITY_REGRESSORS)}"
        )
    return QUALITY_REGRESSORS[name]


# ---------------------------------------------------------------------------
# Optuna search spaces
# ---------------------------------------------------------------------------
# Each entry maps a hyperparameter name to a (low, high) tuple. The sampler
# in ``hparam_search.sample_params`` infers log-vs-linear from the bounds:
# bounds spanning >=2 orders of magnitude are sampled log-scale. Mirror the
# convention used by the closure pipeline's SEARCH_SPACES.

REGRESSION_SEARCH_SPACES: dict[str, dict[str, tuple[float, float]]] = {
    "xgboost": {
        "n_estimators": (50, 500),
        "max_depth": (2, 8),
        "learning_rate": (0.005, 0.3),
        "subsample": (0.5, 1.0),
        "colsample_bytree": (0.5, 1.0),
        "min_child_weight": (1, 20),
        "reg_alpha": (1e-4, 10.0),
        "reg_lambda": (1e-4, 10.0),
    },
    "ridge": {
        "alpha": (1e-3, 1e3),
    },
    "elasticnet": {
        "alpha": (1e-3, 1e2),
        "l1_ratio": (0.0, 1.0),
    },
}
