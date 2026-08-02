"""The task runner is the documented reproduction path, so it is asserted here.

Two things can rot silently:

1. A target is added to the ``Makefile`` but not to ``run.py`` (or the reverse),
   so ``make X`` and ``python run.py X`` stop meaning the same thing.
2. A target names a ``scripts/`` entry point that has been renamed or removed,
   which a reader only discovers when the command fails halfway through a run.

Neither needs the built data or the heavy ML stack to check, so these run in CI.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

run = pytest.importorskip("run", reason="run.py must be importable from the repo root")


def _makefile_targets() -> set[str]:
    text = (PROJECT_ROOT / "Makefile").read_text(encoding="utf-8")
    match = re.search(r"^TARGETS\s*:=\s*((?:.*\\\n)*.*)$", text, re.MULTILINE)
    assert match, "Makefile no longer declares a TARGETS list"
    return set(match.group(1).replace("\\", " ").split())


class TestParityWithMakefile:
    def test_every_makefile_target_exists_in_run_py(self) -> None:
        missing = _makefile_targets() - set(run.TARGETS)
        assert not missing, f"Makefile exposes targets run.py does not define: {sorted(missing)}"

    def test_every_run_py_target_is_exposed_by_the_makefile(self) -> None:
        missing = set(run.TARGETS) - _makefile_targets()
        assert not missing, f"run.py defines targets the Makefile does not expose: {sorted(missing)}"


class TestTargetsAreWellFormed:
    def test_referenced_scripts_exist(self) -> None:
        for name, target in run.TARGETS.items():
            if not target.cmd:
                continue
            for arg in target.cmd:
                if arg.endswith(".py") and "/" in arg:
                    assert (PROJECT_ROOT / arg).is_file(), \
                        f"target {name!r} points at a missing script: {arg}"

    def test_module_targets_reference_real_modules(self) -> None:
        """Only project modules are checked; pip/pytest/ruff/streamlit are external."""
        for name, target in run.TARGETS.items():
            if not target.cmd or "-m" not in target.cmd:
                continue
            module = target.cmd[target.cmd.index("-m") + 1]
            if not module.startswith(("src.", "scripts.")):
                continue
            path = PROJECT_ROOT / Path(*module.split("."))
            assert path.with_suffix(".py").is_file() or (path / "__init__.py").is_file(), \
                f"target {name!r} references a missing module: {module}"

    def test_dependencies_all_resolve(self) -> None:
        for name, target in run.TARGETS.items():
            for dep in target.deps:
                assert dep in run.TARGETS, f"target {name!r} depends on unknown {dep!r}"

    def test_every_target_does_something(self) -> None:
        for name, target in run.TARGETS.items():
            assert target.cmd or target.func or target.deps, \
                f"target {name!r} has no command, function, or dependencies"
            assert target.help, f"target {name!r} has no help text"


class TestResolution:
    def test_all_is_ordered_and_deduplicated(self) -> None:
        order = run.resolve(["all"])
        assert len(order) == len(set(order)), "resolve() emitted a duplicate target"
        # features builds the panel the quality panel is derived from.
        assert order.index("features") < order.index("quality")
        assert order.index("quality") < order.index("quality-model")
        assert order.index("quality-model") < order.index("quality-explain")

    def test_dependencies_precede_their_dependents(self) -> None:
        order = run.resolve(list(run.TARGETS))
        position = {name: i for i, name in enumerate(order)}
        for name, target in run.TARGETS.items():
            for dep in target.deps:
                assert position[dep] < position[name], \
                    f"{dep!r} must run before {name!r}"

    def test_repeated_requests_run_once(self) -> None:
        assert run.resolve(["evaluate", "evaluate"]) == ["evaluate"]

    def test_unknown_target_exits_nonzero(self) -> None:
        with pytest.raises(SystemExit):
            run.resolve(["no-such-target"])
