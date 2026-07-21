"""Orchestrate model training (Phase 4 model development under temporal CV).

This is the entry point for ``make train``. Delegates to the Phase 4
modeling script which performs hyperparameter search, calibration, and
temporal-CV comparison for the three canonical model families.
"""

from __future__ import annotations

import subprocess
import sys

from src import config
from src.utils import get_logger

log = get_logger("train_pipeline")


def run_train_pipeline() -> str:
    """Run Phase 4 model development (temporal-CV training + tuning).

    Delegates to ``scripts/run_modeling.py`` which performs:
    - Forward-chaining temporal CV (7 folds, 6-year warm-up)
    - Optuna TPE hyperparameter search (15 trials per model)
    - Isotonic calibration within each fold
    - Model comparison report generation
    """
    script = config.PROJECT_ROOT / "scripts" / "run_modeling.py"
    log.info("Running Phase 4 model development: %s", script)
    subprocess.run(
        [sys.executable, str(script)],
        cwd=str(config.PROJECT_ROOT),
        check=True,
    )
    out_dir = config.PROJECT_ROOT / "models"
    return str(out_dir)


if __name__ == "__main__":
    run_train_pipeline()
