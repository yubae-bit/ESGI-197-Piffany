"""Feature engineering on the panel.

Three families of features:

    - Time features: month, quarter, year, sin/cos month cycle, Q4 flag. For
      52 countries with different calendars, country-specific holiday flags
      can be layered on later.
    - Lag and rolling features: shift / rolling-mean / rolling-std at several
      windows, computed per (customer, item) series. Always shifted by 1 so
      the current period is never used as a feature for itself.
    - Cross-sectional / static encodings: tenure of customer (months since
      first transaction), item age (months since first sale), stockout flag
      from the inventory ledger.

External signals to be joined here once available:
    - Country-level macro / FX series.
    - Marketing campaign log (per-product, per-country, per-period flags).
    - Fashion-trend proxies (Google Trends, industry indices) if sourced.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

DEFAULT_GROUP_COLS = ("Customer_No", "Item_No")


def add_calendar_features(
    df: pd.DataFrame,
    date_col: str = "period",
) -> pd.DataFrame:
    """Append calendar columns derived from ``date_col``.

    Adds ``year``, ``month`` (1–12), ``quarter`` (1–4), ``days_in_month``,
    cyclical encodings ``month_sin`` / ``month_cos``, and a ``is_q4`` flag
    (the dominant wholesale-ordering quarter for Piffany's business).
    """
    out = df.copy()
    d = pd.to_datetime(out[date_col])
    out["year"] = d.dt.year.astype("int16")
    out["month"] = d.dt.month.astype("int8")
    out["quarter"] = d.dt.quarter.astype("int8")
    out["days_in_month"] = d.dt.days_in_month.astype("int8")
    out["month_sin"] = np.sin(2 * np.pi * d.dt.month / 12)
    out["month_cos"] = np.cos(2 * np.pi * d.dt.month / 12)
    out["is_q4"] = (d.dt.quarter == 4).astype("int8")
    return out


def add_lags(
    df: pd.DataFrame,
    target_col: str,
    lags: Iterable[int],
    group_cols: Iterable[str] = DEFAULT_GROUP_COLS,
    date_col: str = "period",
) -> pd.DataFrame:
    """Append ``{target_col}_lag{k}`` columns, lagged within each series.

    Assumes the panel is balanced — each (group, period) appears exactly once
    per group, with the periods in order. Use
    :func:`balanced_panel_zero_fill` first if you started from a sparse panel.
    """
    out = df.sort_values([*group_cols, date_col]).reset_index(drop=True).copy()
    grouped = out.groupby(list(group_cols), sort=False)[target_col]
    for k in lags:
        out[f"{target_col}_lag{k}"] = grouped.shift(k)
    return out


def add_rolling(
    df: pd.DataFrame,
    target_col: str,
    windows: Iterable[int],
    group_cols: Iterable[str] = DEFAULT_GROUP_COLS,
    date_col: str = "period",
    stats: Iterable[str] = ("mean", "std"),
) -> pd.DataFrame:
    """Append rolling-window features over the prior periods.

    Each rolling stat is computed on values shifted by 1 so the current
    period is never included in its own rolling window (no leakage).
    Column names: ``{target}_r{stat}{window}`` (e.g. ``qty_rmean3``).
    """
    out = df.sort_values([*group_cols, date_col]).reset_index(drop=True).copy()
    for w in windows:
        for stat in stats:
            col = f"{target_col}_r{stat}{w}"
            out[col] = out.groupby(list(group_cols))[target_col].transform(
                lambda s, w=w, stat=stat: getattr(
                    s.shift(1).rolling(w, min_periods=1), stat
                )()
            )
    return out


def add_stockout_flag(
    panel: pd.DataFrame,
    inventory: pd.DataFrame,
    item_col: str = "Item_No",
    period_col: str = "period",
    exclude_entry_types: tuple[str, ...] = ("History",),
) -> pd.DataFrame:
    """Flag (item, period) cells where the item was out of stock.

    Method: drop ``History`` entries (which are pre-2021 sales unrelated to
    current stock), build a per-item cumulative-quantity series, take the
    *minimum* cumulative stock seen during each period, and flag the period
    as a stockout if that minimum is at or below zero.

    Caveat: cumulative stock is *relative* to the start of the available
    inventory data (Jun 2021 onwards). The flag captures "ran out at some
    point in the period given the inflows / outflows seen so far"; it does
    not know the actual opening balance. Months marked False might still
    have hidden stockouts in the deeper past, and the earliest months will
    over-flag.
    """
    inv = inventory.copy()
    if exclude_entry_types and "Entry_Type" in inv.columns:
        inv = inv[~inv["Entry_Type"].isin(exclude_entry_types)]
    inv = inv.dropna(subset=[item_col, "Posting_Date", "Quantity"]).copy()
    inv = inv.sort_values([item_col, "Posting_Date"])
    inv["cum_stock"] = inv.groupby(item_col)["Quantity"].cumsum()
    inv[period_col] = inv["Posting_Date"].dt.to_period("M").dt.to_timestamp()

    per_period_min = (
        inv.groupby([item_col, period_col])["cum_stock"]
        .min()
        .rename("min_cum_stock")
        .reset_index()
    )
    per_period_min["stockout_month"] = (per_period_min["min_cum_stock"] <= 0).astype("int8")
    return panel.merge(
        per_period_min[[item_col, period_col, "stockout_month", "min_cum_stock"]],
        on=[item_col, period_col],
        how="left",
    )


def add_p_alive(
    panel: pd.DataFrame,
    p_alive_series: pd.Series,
    customer_col: str = "Customer_No",
) -> pd.DataFrame:
    """Join the BG/NBD P(alive) signal as a customer-level covariate.

    ``p_alive_series`` is expected to be indexed by ``customer_col``. Will be
    populated by ``04_customer_behaviour.ipynb`` once that runs.
    """
    return panel.merge(
        p_alive_series.rename("p_alive").reset_index().rename(columns={p_alive_series.index.name or "index": customer_col}),
        on=customer_col,
        how="left",
    )


def balanced_panel_zero_fill(
    sparse: pd.DataFrame,
    target_cols: Iterable[str],
    group_cols: Iterable[str] = DEFAULT_GROUP_COLS,
    period_col: str = "period",
    period_start: pd.Timestamp | None = None,
    period_end: pd.Timestamp | None = None,
    static_cols: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Expand a sparse panel to a balanced (group × period) grid, zero-filled.

    Each (group_cols) combination is expanded across its own active window —
    from its first observed period to ``period_end`` (or its last observed
    period if ``period_end`` is None). Pass ``period_start`` / ``period_end``
    to override the per-group window with a fixed range.

    Static columns (country, brand, etc.) are forward-filled per group;
    target columns (quantity, revenue) are filled with zero.
    """
    static_cols = list(static_cols or [])
    group_cols = list(group_cols)
    target_cols = list(target_cols)

    sparse = sparse.copy()
    sparse[period_col] = pd.to_datetime(sparse[period_col])

    # Build per-group active window
    spans = (
        sparse.groupby(group_cols)[period_col]
        .agg(["min", "max"])
        .rename(columns={"min": "_p_start", "max": "_p_end"})
        .reset_index()
    )
    if period_start is not None:
        spans["_p_start"] = pd.Timestamp(period_start)
    if period_end is not None:
        spans["_p_end"] = pd.Timestamp(period_end)

    # Cartesian: each group × its monthly range
    spans["periods"] = spans.apply(
        lambda r: pd.date_range(r["_p_start"], r["_p_end"], freq="MS"),
        axis=1,
    )
    grid = spans[group_cols + ["periods"]].explode("periods")
    grid = grid.rename(columns={"periods": period_col})
    grid[period_col] = pd.to_datetime(grid[period_col])

    # Left-join sparse onto the grid
    merged = grid.merge(sparse, on=group_cols + [period_col], how="left")
    for c in target_cols:
        if c in merged.columns:
            merged[c] = merged[c].fillna(0)

    # Forward-fill static columns within each group
    for c in static_cols:
        if c in merged.columns:
            merged[c] = (
                merged.sort_values([*group_cols, period_col])
                .groupby(group_cols)[c]
                .ffill()
                .bfill()
                .values
            )
    return merged.sort_values([*group_cols, period_col]).reset_index(drop=True)
