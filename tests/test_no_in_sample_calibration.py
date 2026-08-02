"""Static guard: no pipeline script may fit a calibrator on in-sample predictions.

``tests/test_calibration.py`` proves that an in-sample isotonic fit collapses a
strong learner's ranking. It cannot prove that no script *does* it. That gap is
why the defect survived in two places at once: the main pipeline was fixed while
``run_sensitivity.py`` kept the original
``cal.fit(y, model.predict_proba(X)[:, 1])`` and went on producing numbers that
looked plausible.

This test reads the pipeline scripts as text and fails if the pattern reappears.
It is deliberately syntactic, needs no data and no ML stack, and runs in CI.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Scripts that train a model and then calibrate it.
PIPELINE_SCRIPTS = [
    "scripts/run_modeling.py",
    "scripts/run_phase5_evaluation.py",
    "scripts/run_sensitivity.py",
]

# The only sanctioned way to fit a calibrator outside src/modeling/calibration.py.
SANCTIONED = "fit_calibrator_out_of_fold"


def _sources() -> list[tuple[str, str]]:
    out = []
    for rel in PIPELINE_SCRIPTS:
        path = PROJECT_ROOT / rel
        if path.is_file():
            out.append((rel, path.read_text(encoding="utf-8")))
    return out


def test_pipeline_scripts_exist() -> None:
    found = {rel for rel, _ in _sources()}
    missing = set(PIPELINE_SCRIPTS) - found
    assert not missing, (
        f"expected pipeline scripts are missing: {sorted(missing)}. If a script "
        f"was renamed, update PIPELINE_SCRIPTS so this guard keeps covering it."
    )


PREDICT_METHODS = {"predict_proba", "predict"}


def _is_predict_call(node: ast.AST) -> bool:
    """True for `<something>.predict_proba(...)`, ignoring any trailing subscript."""
    inner = node.value if isinstance(node, ast.Subscript) else node
    return (isinstance(inner, ast.Call)
            and isinstance(inner.func, ast.Attribute)
            and inner.func.attr in PREDICT_METHODS)


def find_in_sample_fits(source: str, label: str = "<source>") -> list[str]:
    """Flag `.fit()` calls handed a model's own predictions, direct or via a name.

    The historical defect was written across two statements::

        y_train_pred = model.predict_proba(X)[:, 1]
        cal.fit(y, y_train_pred)

    so matching only the inlined form would not have caught the bug this guard
    exists to prevent. Names bound to a predict call are tracked per module and
    treated as tainted.
    """
    tree = ast.parse(source, filename=label)

    tainted: dict[str, int] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and _is_predict_call(node.value):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    tainted[target.id] = node.lineno

    offenders: list[str] = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "fit"):
            continue
        receiver = getattr(node.func.value, "id", "<expr>")
        for arg in node.args:
            bare = arg.value if isinstance(arg, ast.Subscript) else arg
            if _is_predict_call(arg):
                offenders.append(
                    f"{label}:{node.lineno}: {receiver}.fit(...) is handed the "
                    f"output of a predict call directly. Use {SANCTIONED}()."
                )
            elif isinstance(bare, ast.Name) and bare.id in tainted:
                offenders.append(
                    f"{label}:{node.lineno}: {receiver}.fit(...) is handed "
                    f"{bare.id!r}, assigned from a predict call at line "
                    f"{tainted[bare.id]}. Use {SANCTIONED}()."
                )
    return offenders


@pytest.mark.parametrize("rel", PIPELINE_SCRIPTS)
def test_no_calibrator_fit_on_model_predictions(rel: str) -> None:
    path = PROJECT_ROOT / rel
    if not path.is_file():
        pytest.skip(f"{rel} not present")
    offenders = find_in_sample_fits(path.read_text(encoding="utf-8"), rel)
    assert not offenders, "\n".join(offenders)


@pytest.mark.parametrize("rel", PIPELINE_SCRIPTS)
def test_script_uses_the_sanctioned_helper(rel: str) -> None:
    path = PROJECT_ROOT / rel
    if not path.is_file():
        pytest.skip(f"{rel} not present")
    source = path.read_text(encoding="utf-8")
    assert SANCTIONED in source, (
        f"{rel} calibrates models but never calls {SANCTIONED}(). Either it is "
        f"calibrating some other way, or it stopped calibrating at all."
    )


class TestTheGuardActuallyWorks:
    """Negative controls. Without these, a refactor could neuter the guard above
    and every other test in this file would still pass."""

    def test_catches_the_exact_historical_defect(self) -> None:
        """The real code removed from run_sensitivity.py must be rejected."""
        historical = (
            "y_train_pred = model.predict_proba(X)[:, 1]\n"
            "cal = Calibrator(method=CALIBRATION_METHOD)\n"
            "cal.fit(y, y_train_pred)\n"
        )
        offenders = find_in_sample_fits(historical, "historical")
        assert offenders, "the guard no longer catches the two-statement form"
        assert "y_train_pred" in offenders[0]

    def test_catches_the_inlined_form(self) -> None:
        inlined = "cal.fit(y, model.predict_proba(X)[:, 1])\n"
        assert find_in_sample_fits(inlined, "inlined")

    def test_catches_a_renamed_calibrator(self) -> None:
        renamed = (
            "p = clf.predict_proba(X_train)[:, 1]\n"
            "whatever_i_call_it.fit(y_train, p)\n"
        )
        assert find_in_sample_fits(renamed, "renamed")

    def test_allows_the_sanctioned_helper(self) -> None:
        ok = (
            "cal, diag = fit_calibrator_out_of_fold(\n"
            "    X, y, folds, _factory, method='isotonic')\n"
            "assert_calibration_not_degenerate(\n"
            "    model.predict_proba(X)[:, 1], cal.transform(p))\n"
        )
        assert not find_in_sample_fits(ok, "ok")

    def test_allows_fitting_a_model_on_real_data(self) -> None:
        """`model.fit(X, y)` is normal training and must not be flagged."""
        assert not find_in_sample_fits("model.fit(X_train, y_train)\n", "train")
