"""Leakage-safe preprocessing pipeline.

All imputation, scaling, and winsorization parameters are fit on the
TRAINING fold ONLY and then applied to validation/test folds.

Preprocessing steps (in order):
  1. Imputation: median by ownership category, computed on training fold.
     Missingness-indicator columns added for features with >5% missingness.
  2. Winsorization: clip to 1st/99th percentile computed on training fold.
  3. Scaling: StandardScaler fit on training fold.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

from src.utils import get_logger

log = get_logger(__name__)


class LeakageSafePreprocessor(BaseEstimator, TransformerMixin):
    """Full leakage-safe preprocessing pipeline.

    Steps applied in ``fit`` (on training fold only):
      1. Compute ownership-stratified medians for imputation.
      2. Compute 1st/99th percentile clipping bounds.
      3. Compute StandardScaler mean/std.

    All parameters stored and reused in ``transform``.
    """

    def __init__(
        self,
        feature_names: list[str],
        ownership_col: str = "ownership_type_feat",
        scale: bool = True,
        winsorize: bool = True,
        lower_pct: float = 0.01,
        upper_pct: float = 0.99,
        add_indicators: bool = True,
        indicator_threshold: float = 0.05,
    ) -> None:
        self.feature_names = feature_names
        self.ownership_col = ownership_col
        self.scale = scale
        self.winsorize = winsorize
        self.lower_pct = lower_pct
        self.upper_pct = upper_pct
        self.add_indicators = add_indicators
        self.indicator_threshold = indicator_threshold

    def _ownership_cat(self, s: pd.Series) -> pd.Series:
        # HCRIS type of control: 1-2 nonprofit, 3-6 proprietary, 7 federal,
        # 8-13 other government.
        mapping = {1: "NP", 2: "NP",
                   3: "FP", 4: "FP", 5: "FP", 6: "FP",
                   7: "FED",
                   **dict.fromkeys(range(8, 14), "PUB")}
        return s.map(mapping).fillna("UNK")

    def _impute(self, X: pd.DataFrame, own: pd.Series) -> pd.DataFrame:
        """Apply median-by-ownership imputation (using fitted medians)."""
        X = X.copy()
        for col in self.feature_names:
            fill_series = own.map(self.medians_.get(col, {}))
            fill_series = fill_series.fillna(self.global_medians_[col])
            X[col] = X[col].fillna(fill_series)
            X[col] = X[col].fillna(self.global_medians_[col])
        return X

    def fit(self, X: pd.DataFrame, y: Any = None) -> LeakageSafePreprocessor:
        X = X.copy()
        own = self._ownership_cat(X[self.ownership_col])

        # --- 1. Imputation medians ---
        self.medians_: dict[str, dict[str, float]] = {}
        self.global_medians_: dict[str, float] = {}
        for col in self.feature_names:
            grp = X[col].groupby(own).median()
            self.medians_[col] = {k: v for k, v in grp.items() if pd.notna(v)}
            self.global_medians_[col] = float(X[col].median())

        # high-missingness indicator columns
        self.high_missing_: list[str] = []
        if self.add_indicators:
            for col in self.feature_names:
                if X[col].isna().mean() > self.indicator_threshold:
                    self.high_missing_.append(col)

        self.out_feature_names_ = list(self.feature_names) + (
            [f"{c}__missing" for c in self.high_missing_]
            if self.add_indicators else []
        )

        # Apply imputation
        X_imp = self._impute(X, own)

        # Add indicator columns to X_imp (from original missingness)
        if self.add_indicators:
            for col in self.high_missing_:
                X_imp[f"{col}__missing"] = X[col].isna().astype(float)

        # --- 2. Winsorization bounds ---
        self.clip_bounds_: dict[str, tuple[float, float]] = {}
        if self.winsorize:
            for col in self.feature_names:
                lo = X_imp[col].quantile(self.lower_pct)
                hi = X_imp[col].quantile(self.upper_pct)
                self.clip_bounds_[col] = (float(lo), float(hi))
                X_imp[col] = X_imp[col].clip(lo, hi)

        # --- 3. Scaling ---
        self.scaler_ = StandardScaler() if self.scale else None
        if self.scaler_ is not None:
            data = X_imp[self.out_feature_names_].values
            self.scaler_.fit(data)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        X = X.copy()
        # capture original missingness BEFORE imputation
        missing_flags = {}
        if self.add_indicators:
            for col in self.high_missing_:
                missing_flags[col] = X[col].isna().astype(float).values

        own = self._ownership_cat(X[self.ownership_col])
        X = self._impute(X, own)

        if self.winsorize:
            for col, (lo, hi) in self.clip_bounds_.items():
                X[col] = X[col].clip(lo, hi)

        # attach indicator columns
        if self.add_indicators:
            for col in self.high_missing_:
                X[f"{col}__missing"] = missing_flags[col]

        data = X[self.out_feature_names_].values
        if self.scaler_ is not None:
            data = self.scaler_.transform(data)
        return data

    def get_feature_names_out(self, input_features=None) -> list[str]:
        return list(self.out_feature_names_)


def build_preprocessor(
    feature_names: list[str],
    *,
    scale: bool = True,
    **kwargs: Any,
) -> LeakageSafePreprocessor:
    """Convenience factory."""
    return LeakageSafePreprocessor(
        feature_names=feature_names, scale=scale, **kwargs,
    )
