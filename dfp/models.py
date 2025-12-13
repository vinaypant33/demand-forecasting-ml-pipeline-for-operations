"""Forecasting models behind one small interface: fit(X, y) and predict(X).

Baselines read their answer straight from a history feature, so they run
through exactly the same recursive forecasting loop as the learned models.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import FEATURES


class SeasonalNaive:
    """Same day last week."""
    name = "seasonal_naive"

    def fit(self, X: pd.DataFrame, y) -> "SeasonalNaive":
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X["lag_7"].to_numpy(float)


class MovingAverage:
    """Mean of the last 28 days."""
    name = "moving_average"

    def fit(self, X: pd.DataFrame, y) -> "MovingAverage":
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X["roll_mean_28"].to_numpy(float)


REGISTRY = {
    "seasonal_naive": SeasonalNaive,
    "moving_average": MovingAverage,
}


def make_model(name: str, **params):
    if name not in REGISTRY:
        raise KeyError(f"unknown model {name!r}; choose from {sorted(REGISTRY)}")
    return REGISTRY[name](**params)


def feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    return df[FEATURES]
