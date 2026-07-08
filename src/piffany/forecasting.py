"""Forecasting models.

Layered from interpretable baselines to global panel models, in the order
recommended by `project_notes.md`:

    1. Naive / seasonal-naive / ETS / SARIMA — sanity baselines.
    2. Dynamic regression (regression with ARIMA errors) at firm and country
       aggregate level. Implemented via statsmodels SARIMAX with an
       exogenous regressor matrix.
    3. Global LightGBM on the customer x item x month panel with static and
       dynamic covariates. The M5-winning recipe.
    4. Probabilistic deep models (DeepAR, TFT) via pytorch-forecasting when
       (a) the simpler layers have been exhausted and (b) the 95% CI
       requirement justifies the engineering cost.

Each model exposes the same minimal interface so they can be slotted into
the evaluation harness in evaluation.py:

    model.fit(panel, target_col, ...)
    model.predict(horizon, return_quantiles=...)
"""

from __future__ import annotations

import pandas as pd


def fit_dynamic_regression(
    y: pd.Series,
    exog: pd.DataFrame,
    order: tuple[int, int, int] = (1, 0, 1),
    seasonal_order: tuple[int, int, int, int] = (0, 1, 1, 12),
):
    """Fit regression with ARIMA errors via statsmodels SARIMAX.

    Returns the fitted results object; use `.get_forecast(steps, exog=...)`
    for prediction intervals.
    """
    raise NotImplementedError


def fit_lightgbm_panel(panel: pd.DataFrame, target: str, features: list[str]):
    """Fit a single LightGBM model across the full customer x item panel."""
    raise NotImplementedError


def fit_tft(panel: pd.DataFrame, target: str, static_cols: list[str], time_varying_cols: list[str]):
    """Fit a Temporal Fusion Transformer via pytorch-forecasting.

    Requires the optional torch / pytorch-forecasting dependencies in
    requirements.txt — uncomment them before using this function.
    """
    raise NotImplementedError


def newsvendor_quantity(forecast_cdf, c_under: float, c_over: float) -> float:
    """Translate a probabilistic forecast into an inventory order quantity.

    Q* = F^{-1}( c_u / (c_u + c_o) )

    Parameters
    ----------
    forecast_cdf : callable or array-like
        Either an inverse-CDF callable or sampled draws from the forecast
        distribution.
    c_under : float
        Per-unit understock cost (lost margin from a stockout).
    c_over : float
        Per-unit overstock cost (carrying / markdown / write-off).
    """
    raise NotImplementedError
