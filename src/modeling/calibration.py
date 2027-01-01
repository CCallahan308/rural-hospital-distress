"""Probability calibration for classification models.

Fits Platt scaling (logistic) or isotonic regression WITHIN the temporal
CV scheme — the calibrator is fit on the training-fold predictions and
applied to validation-fold predictions.

**A calibrator must never be fit on a model's in-sample predictions.**
A strong learner (XGBoost with ``scale_pos_weight`` on a rare-event target)
separates its own training data almost perfectly. Isotonic regression fit on
those predictions degenerates into a near-constant step function: it maps
everything below the extreme tail to 0.0 and only the tail to a positive
value. Applied to unseen data, this destroys the model's ranking and drives
AUROC to exactly 0.50, which looks like model failure but is a calibration
artifact.

This module therefore exposes :func:`fit_calibrator_out_of_fold`, which fits
the calibrator on forward-chaining out-of-fold predictions, and
:func:`assert_calibration_not_degenerate`, a guard that fails loudly rather
than silently publishing a flattened ranking.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from src import config
from src.modeling.temporal_cv import last_train_year
from src.utils import get_logger

log = get_logger(__name__)

#: A calibrated vector with fewer distinct values than this has lost so much
#: resolution that downstream ranking, thresholding, and decision-curve
#: analysis are meaningless.
MIN_DISTINCT_CALIBRATED_VALUES = 10

#: Calibration is monotone, so it must preserve rank order almost exactly.
#: Anything below this indicates the map has collapsed.
MIN_RANK_CORRELATION = 0.95


class Calibrator:
    """Probability calibrator (Platt or isotonic).

    Fit on (y_train_fold, pred_train_fold) — NOT on validation.
    """

    def __init__(self, method: str = "isotonic") -> None:
        self.method = method
        self._calibrator: Any = None

    def fit(self, y_true: np.ndarray, y_prob: np.ndarray) -> Calibrator:
        y_true = np.asarray(y_true).astype(int)
        y_prob = np.asarray(y_prob, dtype=float)

        if self.method == "isotonic":
            self._calibrator = IsotonicRegression(
                out_of_bounds="clip", y_min=0.0, y_max=1.0,
            )
            self._calibrator.fit(y_prob, y_true)
        elif self.method == "platt":
            self._calibrator = LogisticRegression(C=1e10, solver="lbfgs")
            self._calibrator.fit(y_prob.reshape(-1, 1), y_true)
        else:
            raise ValueError(f"Unknown calibration method: {self.method}")
        log.info("Fitted %s calibrator on %d samples (%d positives).",
                 self.method, len(y_true), int(y_true.sum()))
        return self

    def transform(self, y_prob: np.ndarray) -> np.ndarray:
        y_prob = np.asarray(y_prob, dtype=float)
        if self.method == "isotonic":
            return self._calibrator.transform(y_prob)
        return self._calibrator.predict_proba(y_prob.reshape(-1, 1))[:, 1]

    def fit_transform(self, y_true: np.ndarray,
                      y_prob: np.ndarray) -> np.ndarray:
        """Fit and transform the *same* array.

        Only valid when ``y_prob`` is itself out-of-sample with respect to the
        model that produced it (e.g. pooled out-of-fold predictions). Fitting
        on in-sample predictions and transforming them will appear to work and
        will silently destroy ranking on new data — see the module docstring.
        """
        self.fit(y_true, y_prob)
        return self.transform(y_prob)


def assert_calibration_not_degenerate(
    y_prob_raw: np.ndarray,
    y_prob_calibrated: np.ndarray,
    *,
    context: str = "",
    raise_on_fail: bool = True,
) -> dict[str, float]:
    """Verify a calibration map preserved the model's ranking.

    Calibration is monotone by construction, so it must not reorder scores and
    must retain enough distinct values to threshold on. A degenerate isotonic
    fit violates the second condition and, once ties dominate, effectively the
    first as well.

    Returns the computed diagnostics. Raises :class:`ValueError` on failure
    unless ``raise_on_fail`` is False, in which case it logs an error.
    """
    raw = np.asarray(y_prob_raw, dtype=float)
    cal = np.asarray(y_prob_calibrated, dtype=float)

    n_distinct = int(np.unique(cal).size)
    # Spearman is undefined against a constant vector; treat that as total loss.
    if n_distinct < 2:
        rank_corr = 0.0
    else:
        rank_corr = float(spearmanr(raw, cal).statistic)
        if np.isnan(rank_corr):
            rank_corr = 0.0

    diagnostics = {
        "n_distinct_calibrated": float(n_distinct),
        "n_distinct_raw": float(np.unique(raw).size),
        "rank_correlation": rank_corr,
        "frac_at_mode": float((cal == _mode(cal)).mean()),
    }

    failures = []
    if n_distinct < MIN_DISTINCT_CALIBRATED_VALUES:
        failures.append(
            f"only {n_distinct} distinct calibrated values "
            f"(minimum {MIN_DISTINCT_CALIBRATED_VALUES})")
    if rank_corr < MIN_RANK_CORRELATION:
        failures.append(
            f"rank correlation with raw scores is {rank_corr:.4f} "
            f"(minimum {MIN_RANK_CORRELATION})")

    if failures:
        msg = (
            f"Degenerate calibration{f' [{context}]' if context else ''}: "
            + "; ".join(failures)
            + ". The calibrator has flattened the model's ranking. This is "
              "almost always caused by fitting the calibrator on in-sample "
              "predictions from an over-fit model; fit it on out-of-fold "
              "predictions instead (see fit_calibrator_out_of_fold)."
        )
        if raise_on_fail:
            raise ValueError(msg)
        log.error(msg)

    return diagnostics


def _mode(a: np.ndarray) -> float:
    vals, counts = np.unique(a, return_counts=True)
    return float(vals[int(np.argmax(counts))])


class _SimpleFold:
    """Minimal fold object with the two attributes the calibrator needs."""

    def __init__(self, fold_id: int, train_mask: np.ndarray, val_mask: np.ndarray):
        self.fold_id = fold_id
        self.train_mask = train_mask
        self.val_mask = val_mask


def make_inner_temporal_folds(
    years: np.ndarray,
    *,
    n_folds: int = 3,
    min_train_years: int = 5,
    horizon: int = config.PREDICTION_HORIZON_YEARS,
) -> list[_SimpleFold]:
    """Build forward-chaining folds *inside* a training window.

    Used to obtain out-of-fold predictions for calibration without touching
    the outer validation fold or the hold-out. Each fold validates on a cut
    year and trains on the years whose labels share no closure with it.
    """
    years = np.asarray(years)
    uniq = np.sort(np.unique(years))
    if len(uniq) <= min_train_years:
        return []
    cut_years = uniq[min_train_years:]
    if len(cut_years) > n_folds:
        # Use the most recent n_folds cut years — closest to the period the
        # calibrator will actually be applied to.
        cut_years = cut_years[-n_folds:]
    folds = []
    for i, cy in enumerate(cut_years):
        folds.append(_SimpleFold(i, years <= last_train_year(int(cy), horizon), years == cy))
    return folds


def fit_calibrator_out_of_fold(
    X: np.ndarray,
    y: np.ndarray,
    folds: list,
    model_factory: Callable[[], Any],
    *,
    method: str = "isotonic",
    context: str = "",
) -> tuple[Calibrator, dict[str, float]]:
    """Fit a calibrator on pooled out-of-fold predictions.

    For each temporal fold, a *fresh* model is trained on the fold's training
    rows and used to predict the fold's validation rows. Those predictions are
    out-of-sample by construction. Pooling them across folds gives a
    calibration set that reflects how the model behaves on unseen data, which
    is the only thing a calibrator should be fit on.

    Parameters
    ----------
    X, y
        Design matrix and binary target for the full training window.
    folds
        Sequence of :class:`~src.modeling.temporal_cv.TemporalFold`. Each must
        expose boolean ``train_mask`` and ``val_mask`` over the rows of ``X``.
    model_factory
        Zero-argument callable returning an unfitted estimator with
        ``fit``/``predict_proba``. A new instance is built per fold so no state
        leaks between folds.
    method
        ``"isotonic"`` or ``"platt"``.

    Returns
    -------
    (calibrator, diagnostics)
        The fitted calibrator and the diagnostics from the degeneracy check
        run against the out-of-fold predictions themselves.
    """
    y = np.asarray(y).astype(int)
    oof_prob: list[np.ndarray] = []
    oof_true: list[np.ndarray] = []

    for fold in folds:
        tr, va = fold.train_mask, fold.val_mask
        if y[tr].sum() == 0 or va.sum() == 0:
            log.warning("Fold %s has no positives in train or no val rows; "
                        "skipping for calibration.", getattr(fold, "fold_id", "?"))
            continue
        m = model_factory()
        m.fit(X[tr], y[tr])
        oof_prob.append(m.predict_proba(X[va])[:, 1])
        oof_true.append(y[va])

    if not oof_prob:
        raise ValueError("No usable folds for out-of-fold calibration.")

    p_oof = np.concatenate(oof_prob)
    y_oof = np.concatenate(oof_true)
    log.info("Out-of-fold calibration set: %d rows, %d positives (%.4f%%).",
             len(y_oof), int(y_oof.sum()), 100 * y_oof.mean())

    cal = Calibrator(method=method).fit(y_oof, p_oof)
    diagnostics = assert_calibration_not_degenerate(
        p_oof, cal.transform(p_oof),
        context=context or "out-of-fold calibration set",
        raise_on_fail=False,
    )
    return cal, diagnostics
