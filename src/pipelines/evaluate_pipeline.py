"""Orchestrate evaluation (temporal hold-out, imbalance-aware metrics).

This is the entry point for ``make evaluate``. Delegates to the Phase 5
hold-out evaluation script.
"""

from __future__ import annotations

import subprocess
import sys

from src import config
from src.utils import get_logger

log = get_logger("evaluate_pipeline")


def run_evaluate_pipeline() -> str:
    """Run the Phase 5 held-out evaluation.

    Delegates to ``scripts/run_phase5_evaluation.py`` which performs:
    - Hyperparameter re-selection on <=2018 temporal folds
    - One-time scoring on the 2019-2021 hold-out
    - Fairness slicing, decision-curve analysis, literature benchmark
    - Evaluation report generation
    """
    script = config.PROJECT_ROOT / "scripts" / "run_phase5_evaluation.py"
    log.info("Running Phase 5 evaluation: %s", script)
    subprocess.run(
        [sys.executable, str(script)],
        cwd=str(config.PROJECT_ROOT),
        check=True,
    )
    out_dir = config.PROJECT_ROOT / "reports" / "modeling"
    return str(out_dir)


if __name__ == "__main__":
    run_evaluate_pipeline()
