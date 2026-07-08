"""Customer-base analysis.

Tools for the Workstream 2 plan in project_notes.md:

    - RFM segmentation as a transparent baseline.
    - BG/NBD (preferred over Pareto/NBD for ease) for repeat-buying behaviour
      in a noncontractual B2B setting. Implemented via the `lifetimes`
      package.
    - Gamma-Gamma submodel for order value.
    - Customer lifetime value combining the two.
    - Loyalty definition: composite of P(alive), tenure, frequency, and
      product breadth.

The "Poisson count + Gamma size" annotation on the company's slide aligns
exactly with this machinery: the NBD distribution is the marginal of a
Poisson process with Gamma-distributed rate.
"""

from __future__ import annotations

import pandas as pd


def compute_rfm(transactions: pd.DataFrame, as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    """Compute recency, frequency, monetary value per customer.

    Parameters
    ----------
    transactions : DataFrame
        Long-form transactions with at least customer_no, date, amount.
    as_of : Timestamp, optional
        Reference date for recency; defaults to max(date).
    """
    raise NotImplementedError


def fit_bg_nbd(rfm: pd.DataFrame):
    """Fit a BG/NBD model on RFM data using the lifetimes package."""
    raise NotImplementedError


def fit_gamma_gamma(rfm: pd.DataFrame):
    """Fit the Gamma-Gamma model on customers with > 1 purchase."""
    raise NotImplementedError


def predict_clv(bgf, ggf, rfm: pd.DataFrame, months: int = 12, discount_rate: float = 0.01) -> pd.Series:
    """Project customer lifetime value over `months` ahead."""
    raise NotImplementedError


def loyalty_score(
    rfm: pd.DataFrame,
    p_alive: pd.Series,
    breadth: pd.Series | None = None,
) -> pd.Series:
    """Composite loyalty score.

    Default formulation: percentile-rank-and-average of P(alive), frequency,
    tenure, and (optionally) product-breadth. Exact weights are a managerial
    choice; expose them as parameters.
    """
    raise NotImplementedError
