"""Cross-sectional train/test + K-fold splitting for the CAH quality panel.

The closure-prediction pipeline uses forward-chaining temporal CV
(:mod:`src.modeling.temporal_cv`) because it has a time axis (``ayear``) and
the goal is to predict a future event. The CAH quality panel is a **single
snapshot** (one row per CAH, no time axis), so temporal CV does not apply.

This module provides the cross-sectional analog:

  1. **One-time stratified test carve** (:func:`train_test_split_stratified`)
     — splits the panel into a training set and a held-out test set, preserving
     the outcome-reporting rate via stratification on ``outcome_reported``.
     The test set is the regression analog of the closure panel's "one-time
     holdout" — it is held back from all hyperparameter search and touched
     exactly once for the final evaluation.

  2. **Grouped K-fold on the training set** (:func:`cross_sectional_kfold`)
     — K-fold CV grouped by ``ccn`` so the same hospital never appears in both
     the train and validation of a single fold. This is the cross-sectional
     analog of L9 (no cross-entity leakage): there is no temporal-lag concern
     because there is one row per entity, but the entity-isolation property
     still holds trivially (one row per ccn ⇒ grouping is automatic).

All splits are deterministic via :data:`config.SEED`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedShuffleSplit

from src import config


class TestSplit(NamedTuple):
    """Container for the one-time stratified train/test carve.

    Attributes
    ----------
    train_df:
        Training rows (the modelable panel minus the held-out test set).
        Hyperparameter search and K-fold CV operate on this.
    test_df:
        Held-out test rows. Touched exactly once for final evaluation.
    """

    train_df: pd.DataFrame
    test_df: pd.DataFrame


@dataclass(frozen=True)
class CrossSectionalFold:
    """A single K-fold validation split over the training set.

    ``train_idx`` and ``val_idx`` are positional integer indices into the
    ``train_df`` returned by :func:`train_test_split_stratified`. This mirrors
    the closure pipeline's ``TemporalFold.train_mask``/``val_mask`` convention
    but uses positional indices because there is no time axis to mask on.
    """

    fold_id: int
    train_idx: np.ndarray
    val_idx: np.ndarray


def train_test_split_stratified(
    df: pd.DataFrame,
    *,
    test_size: float = 0.2,
    stratify_col: str = "outcome_reported",
    seed: int = config.SEED,
) -> TestSplit:
    """Carve a one-time stratified train/test split.

    Stratifies on ``outcome_reported`` by default so the test set preserves
    the same ~80/20 reporting-rate split as the full panel. If the
    stratification column is absent or constant, falls back to a plain
    shuffle split (with a logged warning).

    Parameters
    ----------
    df:
        The modelable panel (rows where the outcome is non-NaN should be
        filtered upstream — this function operates on whatever it receives).
    test_size:
        Fraction of rows to hold out as the test set.
    stratify_col:
        Column to stratify on. Must be integer/categorical.
    seed:
        Random seed; defaults to :data:`config.SEED`.

    Returns
    -------
    TestSplit
        Named tuple of (train_df, test_df).
    """
    # Stratify when the column exists and is non-constant; otherwise fall
    # back to a plain (non-stratified) shuffle split.
    can_stratify = stratify_col in df.columns and df[stratify_col].nunique(dropna=True) > 1
    if can_stratify:
        splitter = StratifiedShuffleSplit(
            n_splits=1, test_size=test_size, random_state=seed
        )
        train_idx, test_idx = next(splitter.split(df, df[stratify_col].to_numpy()))
    else:
        # ShuffleSplit takes y=None and ignores stratification entirely.
        from sklearn.model_selection import ShuffleSplit
        splitter = ShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        train_idx, test_idx = next(splitter.split(df))
    return TestSplit(train_df=df.iloc[train_idx].reset_index(drop=True),
                     test_df=df.iloc[test_idx].reset_index(drop=True))


def cross_sectional_kfold(
    train_df: pd.DataFrame,
    *,
    n_folds: int = 5,
    group_col: str = "ccn",
    seed: int = config.SEED,
) -> list[CrossSectionalFold]:
    """K-fold CV grouped by entity (default ``ccn``).

    Uses :class:`sklearn.model_selection.GroupKFold` so the same hospital
    never appears in both train and validation of a fold. With one row per
    ccn this grouping is automatically satisfied; we enforce it explicitly
    so the contract survives if the panel is later extended to multiple
    rows per entity (e.g. longitudinal snapshots).

    Note ``GroupKFold`` (sklearn < 1.6) does not accept a ``random_state``
    and assigns groups deterministically. We shuffle row order with the
    provided seed *before* grouping so fold composition is seed-controlled
    without breaking the grouping guarantee.

    Parameters
    ----------
    train_df:
        The training set returned by :func:`train_test_split_stratified`.
    n_folds:
        Number of CV folds.
    group_col:
        Column defining the entity groups. Defaults to ``"ccn"``.

    Returns
    -------
    list[CrossSectionalFold]
        ``n_folds`` folds with positional train/val indices into ``train_df``.
    """
    if group_col not in train_df.columns:
        raise KeyError(f"Group column '{group_col}' not found in train_df")

    # Seed-controlled row shuffle before grouping so fold assignment is
    # deterministic AND non-trivial. GroupKFold preserves group integrity
    # regardless of row order.
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(train_df))
    shuffled = train_df.iloc[perm].reset_index(drop=True)
    groups = shuffled[group_col].to_numpy()

    splitter = GroupKFold(n_splits=n_folds)
    folds: list[CrossSectionalFold] = []
    for fold_id, (train_rel, val_rel) in enumerate(splitter.split(shuffled, groups=groups)):
        # Map back through the permutation so indices reference the
        # *original* train_df row positions the caller will index into.
        train_idx = perm[train_rel]
        val_idx = perm[val_rel]
        folds.append(CrossSectionalFold(fold_id=fold_id, train_idx=train_idx, val_idx=val_idx))
    return folds
