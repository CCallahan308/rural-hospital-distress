"""Probability calibration for classification models.

Fits Platt scaling (logistic) or isotonic regression WITHIN the temporal
CV scheme — the calibrator is fit on the training-fold predictions and
applied to validation-fold predictions.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from src.utils import get_logger

log = get_logger(__name__)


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
        # For isotonic/platt, fit on same data we transform is fine in-CV
        # because the calibrator is fit on TRAIN fold then applied to VAL fold.
        self.fit(y_true, y_prob)
        return self.transform(y_prob)
