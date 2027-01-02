#!/usr/bin/env python
"""Cross-platform task runner. Mirrors the Makefile so Windows needs no `make`.

    python run.py --list
    python run.py train
    python run.py all
    python run.py evaluate explain sensitivity
    python run.py all --dry-run

Every target here is the same command the corresponding Makefile target runs, so
`python run.py all` and `make all` do the same work. Targets are executed in
dependency order and each one runs at most once per invocation.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
PY = sys.executable  # the active interpreter, so an activated venv is respected


class Target:
    def __init__(self, help: str, cmd: list[str] | None = None,
                 deps: tuple[str, ...] = (), func=None):
        self.help = help
        self.cmd = cmd
        self.deps = deps
        self.func = func


def _clean() -> int:
    for rel in ("data/interim", "data/processed", "models", ".pytest_cache"):
        shutil.rmtree(PROJECT_ROOT / rel, ignore_errors=True)
    print("Removed data/interim, data/processed, models, .pytest_cache")
    return 0


TARGETS: dict[str, Target] = {
    # Install the pinned dependencies. requirements.txt, not requirements-lock.txt:
    # the lockfile is missing pyarrow, rapidfuzz, optuna and reportlab, so it does
    # not produce a working environment. Both files are fully pinned.
    "install": Target("Install pinned dependencies and the project (editable).",
                      [PY, "-m", "pip", "install", "-r", "requirements.txt"]),
    "data": Target("Download + cache raw datasets (HCRIS, Sheps closures, CMS facilities).",
                   [PY, "-m", "src.pipelines.data_pipeline"]),
    "crosswalk": Target("Match each Sheps closure to its CCN.",
                        [PY, "-m", "src.data.entity_resolution"]),
    "features": Target("Build the leakage-safe hospital-year feature panel.",
                       [PY, "-m", "src.pipelines.feature_pipeline"]),
    "quality": Target("Build the CAH quality analysis panel (outcome: Hybrid_HWR).",
                      [PY, "-m", "src.pipelines.quality_pipeline"],
                      deps=("features",)),
    "quality-model": Target("Train regression models for CAH quality.",
                            [PY, "scripts/run_quality_modeling.py"],
                            deps=("quality",)),
    "quality-explain": Target("SHAP + interpretability for CAH quality models.",
                              [PY, "scripts/run_quality_interpretability.py"],
                              deps=("quality-model",)),
    "train": Target("Train models under temporal CV (Phase 4 development).",
                    [PY, "scripts/run_modeling.py"]),
    "evaluate": Target("Evaluate on the 2019-2021 temporal hold-out (Phase 5).",
                       [PY, "scripts/run_phase5_evaluation.py"]),
    "explain": Target("Generate SHAP and interpretability reports (Phase 6).",
                      [PY, "scripts/run_phase6_interpretability.py"]),
    "sensitivity": Target("Sensitivity experiments (pre-COVID hold-out + K=1).",
                          [PY, "scripts/run_sensitivity.py"]),
    "score": Target("Score a sample hospital (smoke test).",
                    [PY, "-m", "src.scoring.score", "--ccn", "10007",
                     "--year", "2021"]),
    "dashboard": Target("Generate the static HTML report served from docs/.",
                        [PY, "-m", "src.scoring.dashboard"]),
    "findings": Target("Export every published number to reports/findings.json.",
                       [PY, "-m", "scripts.export_findings"]),
    "test": Target("Run the test suite.", [PY, "-m", "pytest"]),
    "lint": Target("Lint and format-check.", [PY, "-m", "ruff", "check", "src", "tests"]),
    "app": Target("Run the interactive Streamlit dashboard locally.",
                  [PY, "-m", "streamlit", "run", "streamlit_app.py"]),
    "clean": Target("Remove intermediate/processed data, models, caches.", func=_clean),
    "publish": Target("Regenerate findings.json and the static Pages report.",
                      deps=("findings", "dashboard")),
    "all": Target(
        "Full pipeline: data -> crosswalk -> features -> quality -> train -> evaluate -> "
        "explain -> dashboard -> sensitivity.",
        deps=("data", "crosswalk", "features", "quality", "quality-model", "quality-explain",
              "train", "evaluate", "explain", "dashboard", "sensitivity"),
    ),
}


def resolve(names: list[str]) -> list[str]:
    """Expand targets into dependency order, each appearing at most once."""
    order: list[str] = []
    visiting: set[str] = set()

    def visit(name: str, chain: tuple[str, ...] = ()) -> None:
        if name not in TARGETS:
            sys.exit(f"Unknown target: {name!r}. Try: python run.py --list")
        if name in order:
            return
        if name in visiting:
            sys.exit(f"Circular dependency: {' -> '.join((*chain, name))}")
        visiting.add(name)
        for dep in TARGETS[name].deps:
            visit(dep, (*chain, name))
        visiting.discard(name)
        order.append(name)

    for n in names:
        visit(n)
    return order


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Cross-platform equivalent of the Makefile.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("targets", nargs="*", default=[], help="one or more targets")
    ap.add_argument("--list", action="store_true", help="list targets and exit")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the commands without running them")
    args = ap.parse_args()

    if args.list or not args.targets:
        width = max(len(k) for k in TARGETS)
        print("Targets:\n")
        for name, t in TARGETS.items():
            print(f"  {name:<{width}}  {t.help}")
        print("\nUsage: python run.py <target> [<target> ...] [--dry-run]")
        return 0

    # Subprocesses need the project root importable, matching the Makefile's
    # `export PYTHONPATH := $(CURDIR)`.
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (f"{PROJECT_ROOT}{os.pathsep}{existing}"
                         if existing else str(PROJECT_ROOT))

    plan = resolve(args.targets)
    print(f"Plan: {' -> '.join(plan)}\n")

    for name in plan:
        target = TARGETS[name]
        if target.func is None and target.cmd is None:
            continue  # aggregate target, e.g. `all` or `publish`

        label = "(python)" if target.func else subprocess.list2cmdline(target.cmd)
        print(f"==> {name}: {label}")
        if args.dry_run:
            continue

        started = time.monotonic()
        if target.func is not None:
            code = target.func()
        else:
            code = subprocess.call(target.cmd, cwd=PROJECT_ROOT, env=env)
        elapsed = time.monotonic() - started

        if code != 0:
            print(f"\nFAILED: {name} exited {code} after {elapsed:.1f}s")
            return code
        print(f"    ok ({elapsed:.1f}s)\n")

        # `install` puts the project on the path; do it in a second step so the
        # editable install sees the dependencies that were just installed.
        if name == "install" and not args.dry_run:
            code = subprocess.call([PY, "-m", "pip", "install", "-e", "."],
                                   cwd=PROJECT_ROOT, env=env)
            if code != 0:
                return code

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
