"""Temporal (forward-chaining / expanding-window) cross-validation.

ABSOLUTELY NO random k-fold across hospital-years. Every fold is
defined by explicit year ranges: train on earlier years, validate on
progressively later years.

The most recent fully-settled years are reserved as a final untouched
temporal hold-out and are NEVER seen during model development or
hyperparameter search.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import config
from src.utils import get_logger

log = get_logger(__name__)


@dataclass
class TemporalFold:
    """A single temporal CV fold."""

    fold_id: int
    train_years: tuple[int, int]   # inclusive range
    val_years: tuple[int, int]     # inclusive range
    train_mask: np.ndarray
    val_mask: np.ndarray

    @property
    def description(self) -> str:
        return (f"Fold {self.fold_id}: train {self.train_years[0]}-"
                f"{self.train_years[1]} ({self.train_mask.sum()} rows) | "
                f"val {self.val_years[0]}-{self.val_years[1]} "
                f"({self.val_mask.sum()} rows)")


def last_train_year(eval_start_year: int, horizon: int = config.PREDICTION_HORIZON_YEARS) -> int:
    """Last year whose label shares no closure with years from *eval_start_year* on.

    Year ``t`` is positive for a closure in ``t+1 .. t+horizon``. With a
    horizon of 2, a hospital that closes in 2020 is positive in 2018 and in
    2019. Training on 2018 and testing on 2019 would put the same closure, and
    almost the same features, on both sides.
    """
    return eval_start_year - horizon


def temporal_cv_split(
    df: pd.DataFrame,
    *,
    time_col: str = "ayear",
    min_train_years: int = 6,
    val_window: int = 2,
    holdout_start_year: int = 2022,
    step: int = 1,
    horizon: int = config.PREDICTION_HORIZON_YEARS,
) -> list[TemporalFold]:
    """Generate forward-chaining temporal CV folds.

    The data is sorted by year. Each fold trains on all years up to
    ``T``, then validates on the next ``val_window`` years (T+1 …
    T+val_window). The starting year of the first training window is
    the minimum year in the data. The validation years never overlap
    with the hold-out (``>= holdout_start_year``).

    The label of year ``t`` looks ahead to ``t + horizon``. The last
    ``horizon - 1`` years before a validation window are therefore left out
    of its training rows (see :func:`last_train_year`).

    Parameters
    ----------
    df:
        Panel DataFrame.
    time_col:
        Column with the year.
    min_train_years:
        Minimum number of years in the first training fold (warm-up).
    val_window:
        Number of consecutive years in each validation window.
    holdout_start_year:
        First year of the untouched hold-out. Folds never extend into
        this region.
    step:
        How many years to advance the fold boundary each iteration.
    horizon:
        Years that the target looks ahead.

    Returns
    -------
    list of :class:`TemporalFold`
    """
    years = np.sort(df[time_col].unique())
    min_year = int(years.min())
    max_val_year = holdout_start_year - 1  # last year usable for validation

    folds: list[TemporalFold] = []
    fold_id = 0

    # first training window ends at min_year + min_train_years - 1
    train_end = min_year + min_train_years - 1
    val_start = train_end + 1

    while val_start + val_window - 1 <= max_val_year:
        val_end = val_start + val_window - 1
        # clamp val_end to max_val_year
        val_end = min(val_end, max_val_year)

        last_train = last_train_year(val_start, horizon)
        train_mask = (
            (df[time_col] >= min_year) & (df[time_col] <= last_train)
        ).values
        val_mask = (
            (df[time_col] >= val_start) & (df[time_col] <= val_end)
        ).values

        folds.append(TemporalFold(
            fold_id=fold_id,
            train_years=(min_year, last_train),
            val_years=(val_start, val_end),
            train_mask=train_mask,
            val_mask=val_mask,
        ))
        fold_id += 1
        train_end = val_end  # expanding window: next train includes all prior val
        val_start = train_end + 1

    log.info("Generated %d temporal folds (expanding window).", len(folds))
    for f in folds:
        log.info("  %s", f.description)
    return folds


def temporal_cv_split_classification(
    df: pd.DataFrame,
    **kwargs: object,
) -> list[TemporalFold]:
    """Temporal folds for classification (same logic, convenience alias)."""
    return temporal_cv_split(df, **kwargs)
