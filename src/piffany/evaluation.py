"""Forecast evaluation and rolling-origin cross-validation.

Two interfaces:

    - Point-forecast metrics: MAE, RMSE, MAPE, MASE, sMAPE.
    - Distributional metrics: pinball / quantile loss at requested levels,
      CRPS, coverage of nominal intervals.
    - Rolling-origin cross-validation that yields (train, test) splits at
      multiple forecast origins.

Inventory-aware evaluation lives here too: given a forecast distribution
and a cost ratio, compute the realised inventory cost. This is closer to
the company's actual objective than pure forecast accuracy.
"""

from __future__ import annotations

from typing import Iterator

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Point metrics
# ---------------------------------------------------------------------------

def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    return float(np.mean(np.abs((y_true - y_pred) / (y_true + eps))))


# ---------------------------------------------------------------------------
# Distributional metrics
# ---------------------------------------------------------------------------

def pinball_loss(y_true: np.ndarray, q_pred: np.ndarray, quantile: float) -> float:
    """Quantile / pinball loss at a single quantile level."""
    e = y_true - q_pred
    return float(np.mean(np.maximum(quantile * e, (quantile - 1.0) * e)))


def coverage(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Empirical coverage of a prediction interval."""
    return float(np.mean((y_true >= lower) & (y_true <= upper)))


# ---------------------------------------------------------------------------
# Rolling-origin CV
# ---------------------------------------------------------------------------

def rolling_origin_splits(
    panel: pd.DataFrame,
    date_col: str = "period",
    horizon: int = 6,
    n_origins: int = 6,
    step: int = 1,
) -> Iterator[tuple[pd.DataFrame, pd.DataFrame]]:
    """Yield (train, test) splits at successive rolling forecast origins.

    The last `horizon * n_origins * step` periods are reserved for testing.
    Each iteration adds one more `step` to the training window.
    """
    raise NotImplementedError


# ---------------------------------------------------------------------------
# Inventory-aware evaluation
# ---------------------------------------------------------------------------

def realised_inventory_cost(
    y_true: np.ndarray,
    q_order: np.ndarray,
    c_under: float,
    c_over: float,
) -> float:
    """Realised cost given a chosen order quantity and observed demand.

    Cost = c_under * max(y - Q, 0) + c_over * max(Q - y, 0)
    """
    understock = np.maximum(y_true - q_order, 0.0)
    overstock = np.maximum(q_order - y_true, 0.0)
    return float(c_under * understock.sum() + c_over * overstock.sum())
