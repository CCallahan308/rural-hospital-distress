"""Model factory: Cox PH, discrete-time hazard, XGBoost, LightGBM,
penalized logistic regression.

Each model family exposes a uniform ``build(params, seed)`` function
that returns an unfitted estimator.
"""

from __future__ import annotations

from typing import Any

from src import config
from src.utils import get_logger

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# (A) Cox Proportional Hazards (lifelines)
# ---------------------------------------------------------------------------

def build_coxph(params: dict[str, Any] | None = None,
                seed: int = config.SEED) -> Any:
    """Build a Cox PH model via lifelines.

    ``standardize=False`` because features are already scaled by the
    leakage-safe preprocessor. A moderate ``penalizer`` improves
    convergence with near-collinear financial features.

    Parameters
    ----------
    params:
        ``penalizer`` (default 0.5) and ``l1_ratio``.
    """
    from lifelines import CoxPHFitter

    p = params or {}
    penalizer = p.get("penalizer", 0.5)
    l1_ratio = p.get("l1_ratio", 0.0)
    return CoxPHFitter(penalizer=penalizer, l1_ratio=l1_ratio)


# ---------------------------------------------------------------------------
# (B) Discrete-time hazard model (logistic regression with year-specific
#     intercepts)
# ---------------------------------------------------------------------------

def build_discrete_hazard(params: dict[str, Any] | None = None,
                           seed: int = config.SEED) -> Any:
    """Build a logistic-regression discrete-time hazard model.

    The year-specific intercepts are handled by adding the year column
    as a one-hot feature during preprocessing.

    Uses ``lbfgs`` solver (L2 penalty) for speed on large panels.
    """
    from sklearn.linear_model import LogisticRegression

    p = params or {}
    C = p.get("C", 1.0)
    return LogisticRegression(
        C=C,
        penalty="l2",
        solver="lbfgs",
        max_iter=1000,
        tol=1e-4,
        random_state=seed,
        n_jobs=-1,
    )


# ---------------------------------------------------------------------------
# (C) Gradient-boosted trees
# ---------------------------------------------------------------------------

def build_xgboost(params: dict[str, Any] | None = None,
                  seed: int = config.SEED,
                  scale_pos_weight: float = 1.0) -> Any:
    """Build an XGBoost binary classifier."""
    from xgboost import XGBClassifier

    p = params or {}
    n_jobs = getattr(config, "N_JOBS", -1)
    return XGBClassifier(
        n_estimators=int(p.get("n_estimators", 200)),
        max_depth=int(p.get("max_depth", 4)),
        learning_rate=p.get("learning_rate", 0.05),
        subsample=p.get("subsample", 0.8),
        colsample_bytree=p.get("colsample_bytree", 0.8),
        min_child_weight=int(p.get("min_child_weight", 3)),
        reg_alpha=p.get("reg_alpha", 0.0),
        reg_lambda=p.get("reg_lambda", 1.0),
        gamma=p.get("gamma", 0.0),
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        tree_method="hist",
        random_state=seed,
        n_jobs=n_jobs,
        verbosity=0,
    )


def build_lightgbm(params: dict[str, Any] | None = None,
                   seed: int = config.SEED,
                   scale_pos_weight: float = 1.0) -> Any:
    """Build a LightGBM binary classifier."""
    from lightgbm import LGBMClassifier

    p = params or {}
    n_jobs = getattr(config, "N_JOBS", -1)
    return LGBMClassifier(
        n_estimators=int(p.get("n_estimators", 200)),
        max_depth=int(p.get("max_depth", 4)),
        num_leaves=int(p.get("num_leaves", 15)),
        learning_rate=p.get("learning_rate", 0.05),
        subsample=p.get("subsample", 0.8),
        subsample_freq=1,
        colsample_bytree=p.get("colsample_bytree", 0.8),
        min_child_samples=int(p.get("min_child_samples", 20)),
        reg_alpha=p.get("reg_alpha", 0.0),
        reg_lambda=p.get("reg_lambda", 1.0),
        scale_pos_weight=scale_pos_weight,
        objective="binary",
        metric="average_precision",
        random_state=seed,
        n_jobs=n_jobs,
        verbosity=-1,
    )


# ---------------------------------------------------------------------------
# (D) Penalized logistic regression (L2)
# ---------------------------------------------------------------------------

def build_penalized_logistic(params: dict[str, Any] | None = None,
                             seed: int = config.SEED) -> Any:
    """Build a penalized logistic regression (L2).

    Uses ``lbfgs`` solver for speed on large panels.  The original
    ElasticNet (``saga``) variant is retained in version history for
    reproducibility audits but was ~100x slower under temporal CV.
    """
    from sklearn.linear_model import LogisticRegression

    p = params or {}
    C = p.get("C", 1.0)
    return LogisticRegression(
        C=C,
        penalty="l2",
        solver="lbfgs",
        max_iter=1000,
        tol=1e-4,
        random_state=seed,
        n_jobs=-1,
    )


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

MODEL_BUILDERS = {
    "coxph": build_coxph,
    "discrete_hazard": build_discrete_hazard,
    "xgboost": build_xgboost,
    "lightgbm": build_lightgbm,
    "penalized_logistic": build_penalized_logistic,
}


def get_model_builder(name: str):
    """Look up a model builder by name."""
    if name not in MODEL_BUILDERS:
        raise KeyError(f"Unknown model '{name}'. "
                       f"Available: {list(MODEL_BUILDERS)}")
    return MODEL_BUILDERS[name]
