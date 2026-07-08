"""Piffany-styled matplotlib helpers.

Palette extracted directly from the Piffany ESGI deck:

    SLATE  = "#3A4740"  primary dark — slide background, headline accents
    CREAM  = "#EFE4DE"  body text on dark backgrounds; light surfaces
    SAGE   = "#A8AB8F"  muted olive — labels, secondary bars
    INK    = "#1F2622"  near-black for body text on light backgrounds
    PAPER  = "#FAF6F2"  warm off-white background

Use::

    from piffany.plotting import set_piffany_style, PALETTE
    set_piffany_style()                 # light background, slate + sage bars
    set_piffany_style(theme="dark")     # slate background, cream + sage bars

Or call ``annual_invoice_summary`` directly to recreate the
revenue / line-count figure in this style.
"""

from __future__ import annotations

from typing import Literal

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import pandas as pd

PALETTE = {
    "slate": "#3A4740",
    "cream": "#EFE4DE",
    "sage":  "#A8AB8F",
    "ink":   "#1F2622",
    "paper": "#FAF6F2",
    # Secondary accent — warm terracotta, useful when a 3rd series is needed.
    "clay":  "#B5805F",
}

# Extended categorical palette for figures with up to 8 series. Ordered so
# that adjacent colours are perceptually distinct on a light background.
EXTENDED_PALETTE = [
    "#3A4740",  # slate
    "#B5805F",  # clay
    "#A8AB8F",  # sage
    "#5C6E64",  # forest
    "#C99880",  # rose-clay
    "#8A9986",  # heather
    "#C9B79C",  # stone
    "#D6C6B5",  # light cream
]


def set_piffany_style(theme: Literal["light", "dark"] = "light") -> None:
    """Configure matplotlib rcParams for the Piffany look."""
    base = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "axes.titleweight": "regular",
        "axes.titlesize": 13,
        "axes.titlepad": 14,
        "axes.labelsize": 11,
        "axes.labelweight": "regular",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "legend.fontsize": 10,
        "figure.dpi": 120,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.linestyle": "-",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
    }

    if theme == "dark":
        base.update({
            "figure.facecolor": PALETTE["slate"],
            "axes.facecolor": PALETTE["slate"],
            "savefig.facecolor": PALETTE["slate"],
            "axes.edgecolor": PALETTE["cream"],
            "axes.labelcolor": PALETTE["cream"],
            "text.color": PALETTE["cream"],
            "xtick.color": PALETTE["cream"],
            "ytick.color": PALETTE["cream"],
            "grid.color": PALETTE["cream"],
            "grid.alpha": 0.12,
            "axes.prop_cycle": mpl.cycler(
                color=[PALETTE["cream"], PALETTE["sage"], PALETTE["clay"]]
            ),
        })
    else:  # light
        base.update({
            "figure.facecolor": PALETTE["paper"],
            "axes.facecolor": PALETTE["paper"],
            "savefig.facecolor": PALETTE["paper"],
            "axes.edgecolor": PALETTE["slate"],
            "axes.labelcolor": PALETTE["ink"],
            "text.color": PALETTE["ink"],
            "xtick.color": PALETTE["ink"],
            "ytick.color": PALETTE["ink"],
            "grid.color": PALETTE["slate"],
            "grid.alpha": 0.10,
            "axes.prop_cycle": mpl.cycler(
                color=[PALETTE["slate"], PALETTE["sage"], PALETTE["clay"]]
            ),
        })

    mpl.rcParams.update(base)


def _thin_y_grid(ax):
    """Hide the x-grid; keep a subtle horizontal grid only."""
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", visible=True)


def annual_invoice_summary(
    invoices: pd.DataFrame,
    *,
    date_col: str = "Posting_Date",
    amount_col: str = "Amount_DKK_ExclTax",
    full_data_year: int = 2021,
    partial_year: int | None = None,
    theme: Literal["light", "dark"] = "light",
    figsize: tuple[float, float] = (12, 6.5),
):
    """Two-panel annual summary: revenue (top) and invoice line count (bottom).

    Bars before ``full_data_year`` are rendered in muted sage to signal the
    historical gap; ``partial_year`` (typically the current year) is also
    sage and slightly transparent. The "full data" boundary is annotated.

    Returns ``(fig, (ax_rev, ax_lines))``.
    """
    set_piffany_style(theme=theme)
    bar_full = PALETTE["cream"] if theme == "dark" else PALETTE["slate"]
    bar_muted = PALETTE["sage"]

    df = invoices.copy()
    df["year"] = pd.to_datetime(df[date_col]).dt.year
    annual = df.groupby("year").agg(
        revenue=(amount_col, "sum"),
        lines=(amount_col, "size"),
    ).sort_index()

    if partial_year is None:
        partial_year = int(annual.index.max())

    def _bar_colors(years):
        return [
            bar_muted if (y < full_data_year or y == partial_year) else bar_full
            for y in years
        ]
    def _bar_alphas(years):
        return [0.55 if y == partial_year else 1.0 for y in years]

    fig, (ax_rev, ax_lines) = plt.subplots(
        2, 1, figsize=figsize, sharex=True,
        gridspec_kw={"hspace": 0.30},
    )

    # --- Revenue panel ----------------------------------------------------
    years = annual.index.to_numpy()
    rev_m = (annual["revenue"] / 1e6).to_numpy()
    bars = ax_rev.bar(
        years, rev_m,
        color=_bar_colors(years),
        edgecolor="none", width=0.78,
    )
    for bar, alpha in zip(bars, _bar_alphas(years)):
        bar.set_alpha(alpha)
    for x, y in zip(years, rev_m):
        ax_rev.text(
            x, y + max(rev_m) * 0.02, f"{y:,.1f}",
            ha="center", va="bottom", fontsize=9, color=PALETTE["ink"] if theme == "light" else PALETTE["cream"],
        )

    title_suffix = f"; {partial_year} partial" if partial_year else ""
    ax_rev.set_title(
        f"Annual invoice revenue — {int(years.min())} → {int(years.max())}{title_suffix}",
        loc="left",
    )
    ax_rev.set_ylabel("Revenue (MDKK)")
    ax_rev.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}"))
    ax_rev.yaxis.set_major_locator(MaxNLocator(nbins=6))
    _thin_y_grid(ax_rev)

    # Boundary line + annotation
    ax_rev.axvline(full_data_year - 0.5, color=PALETTE["slate"] if theme == "light" else PALETTE["cream"],
                   linestyle=(0, (1, 2)), linewidth=0.8, alpha=0.55)
    ax_rev.text(
        full_data_year - 0.45, max(rev_m) * 0.92,
        f"full data from {full_data_year}",
        fontsize=9, color=PALETTE["sage"], style="italic",
    )

    # --- Lines panel ------------------------------------------------------
    lines_k = (annual["lines"] / 1e3).to_numpy()
    bars2 = ax_lines.bar(
        years, lines_k,
        color=_bar_colors(years),
        edgecolor="none", width=0.78,
    )
    for bar, alpha in zip(bars2, _bar_alphas(years)):
        bar.set_alpha(alpha)

    ax_lines.set_title("Annual invoice line count", loc="left")
    ax_lines.set_ylabel("Invoice lines (thousands)")
    ax_lines.set_xlabel("Year")
    ax_lines.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax_lines.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}"))
    _thin_y_grid(ax_lines)
    ax_lines.axvline(full_data_year - 0.5, color=PALETTE["slate"] if theme == "light" else PALETTE["cream"],
                     linestyle=(0, (1, 2)), linewidth=0.8, alpha=0.55)

    return fig, (ax_rev, ax_lines)


# Inventory entry-type buckets (per DataDescriptions.docx):
#   ingoing (positive net): Purchase, Positive Adjmt, Assembly Output
#   outgoing (negative net): Sale, Negative Adjmt, Assembly Consumption,
#                            Transfer (treated as outgoing — items leave the
#                            inventory aggregate of interest)
#   neutral / pre-period:    History (pre-2021 historical entries only)
INGOING_ENTRY_TYPES = ("Purchase", "Positive Adjmt", "Assembly Output")
OUTGOING_ENTRY_TYPES = (
    "Sale", "Negative Adjmt", "Assembly Consumption", "Transfer",
)
NEUTRAL_ENTRY_TYPES = ("History",)

# A stable colour map for the eight Entry_Type values. Sale dominates the
# outgoing side and gets the slate anchor; Purchase dominates the ingoing
# side and gets the warm clay anchor. The remaining six categories get
# muted neutrals so the dominant pair reads first.
ENTRY_TYPE_COLOURS = {
    "Sale":                "#3A4740",  # slate
    "Purchase":            "#B5805F",  # clay
    "Transfer":            "#A8AB8F",  # sage
    "History":             "#C9B79C",  # stone
    "Positive Adjmt":      "#C99880",  # rose-clay
    "Negative Adjmt":      "#5C6E64",  # forest
    "Assembly Output":     "#D6C6B5",  # light cream
    "Assembly Consumption": "#8A9986",  # heather
}


def inventory_yearly_summary(
    inventory: pd.DataFrame,
    *,
    date_col: str = "Posting_Date",
    type_col: str = "Entry_Type",
    qty_col: str = "Quantity",
    partial_year: int | None = None,
    theme: Literal["light", "dark"] = "light",
    figsize: tuple[float, float] = (13, 8.5),
):
    """Two-panel inventory summary.

    Top panel: stacked bar chart of *entry count* per year split by
    ``Entry_Type``. Bottom panel: net inventory movement per year, with
    ingoing entry types stacked above zero and outgoing stacked below.

    Colours are taken from ``ENTRY_TYPE_COLOURS`` so the figure can be
    rendered consistently across notebooks.

    Returns ``(fig, (ax_count, ax_net))``.
    """
    set_piffany_style(theme=theme)
    label_colour = PALETTE["cream"] if theme == "dark" else PALETTE["ink"]

    df = inventory.copy()
    df["year"] = pd.to_datetime(df[date_col]).dt.year
    df = df.dropna(subset=[type_col, "year"])

    if partial_year is None:
        partial_year = int(df["year"].max())

    # ------- Top panel: entry counts -------
    counts = (
        df.groupby(["year", type_col]).size().unstack(fill_value=0)
    )

    # Order the columns so the dominant categories sit at the bottom of the
    # stack and the small ones at the top.
    col_order = (
        counts.sum().sort_values(ascending=False).index.tolist()
    )
    counts = counts[col_order]
    colours_top = [
        ENTRY_TYPE_COLOURS.get(c, PALETTE["sage"]) for c in counts.columns
    ]

    fig, (ax_count, ax_net) = plt.subplots(
        2, 1, figsize=figsize, sharex=True,
        gridspec_kw={"hspace": 0.32},
    )

    bottom = pd.Series(0.0, index=counts.index)
    for col, colour in zip(counts.columns, colours_top):
        ax_count.bar(
            counts.index, counts[col].values, bottom=bottom.values,
            color=colour, edgecolor="none", width=0.78, label=col,
            alpha=0.55 if counts.index[-1] == partial_year else 1.0,
        )
        bottom = bottom + counts[col]

    # Fade the partial-year column on the top panel
    for bar_container in ax_count.containers:
        for rect, year in zip(bar_container, counts.index):
            rect.set_alpha(0.55 if year == partial_year else 1.0)

    ax_count.set_title(
        f"Inventory entries per year, split by Entry_Type "
        f"({int(counts.index.min())}–{int(counts.index.max())}"
        f"{'; ' + str(partial_year) + ' partial' if partial_year else ''})",
        loc="left",
    )
    ax_count.set_ylabel("Entry count")
    ax_count.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax_count.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax_count.grid(axis="x", visible=False)
    ax_count.legend(
        title="Entry type", loc="upper left", ncols=2,
        title_fontsize=9, fontsize=9,
    )

    # ------- Bottom panel: net quantity, signed -------
    net = (
        df.assign(net=lambda d: d[qty_col].astype(float))
          .groupby(["year", type_col])["net"].sum().unstack(fill_value=0.0)
    )

    # Split into positive and negative stacks
    pos_types = [c for c in net.columns if c in INGOING_ENTRY_TYPES]
    neg_types = [c for c in net.columns if c in OUTGOING_ENTRY_TYPES]
    neu_types = [c for c in net.columns if c in NEUTRAL_ENTRY_TYPES]

    # History (neutral) may go either direction; let its sign decide which
    # stack it joins per year.
    pos = net[pos_types].clip(lower=0)
    neg = net[neg_types].clip(upper=0)
    if neu_types:
        neu = net[neu_types]
        pos = pd.concat(
            [pos, neu.clip(lower=0).rename(columns={c: c for c in neu_types})],
            axis=1,
        )
        neg = pd.concat(
            [neg, neu.clip(upper=0).rename(columns={c: c for c in neu_types})],
            axis=1,
        )

    # Stack positives above zero
    bottom_pos = pd.Series(0.0, index=net.index)
    for col in pos.columns:
        ax_net.bar(
            net.index, pos[col].values, bottom=bottom_pos.values,
            color=ENTRY_TYPE_COLOURS.get(col, PALETTE["clay"]),
            edgecolor="none", width=0.78,
            alpha=0.55 if net.index[-1] == partial_year else 1.0,
        )
        bottom_pos = bottom_pos + pos[col]

    # Stack negatives below zero
    bottom_neg = pd.Series(0.0, index=net.index)
    for col in neg.columns:
        ax_net.bar(
            net.index, neg[col].values, bottom=bottom_neg.values,
            color=ENTRY_TYPE_COLOURS.get(col, PALETTE["slate"]),
            edgecolor="none", width=0.78,
            alpha=0.55 if net.index[-1] == partial_year else 1.0,
        )
        bottom_neg = bottom_neg + neg[col]

    # Fade partial-year bars
    for bar_container in ax_net.containers:
        for rect, year in zip(bar_container, net.index):
            rect.set_alpha(0.55 if year == partial_year else 1.0)

    ax_net.axhline(0, color=PALETTE["slate"] if theme == "light" else PALETTE["cream"],
                   linewidth=0.6, alpha=0.45)
    ax_net.set_title(
        "Net inventory movement per year "
        "(positive = ingoing: Purchase / Positive Adjmt / Assembly Output; "
        "negative = outgoing: Sale / Negative Adjmt / Assembly Consumption / Transfer)",
        loc="left", fontsize=10,
    )
    ax_net.set_ylabel("Net quantity (units)")
    ax_net.set_xlabel("Year")
    ax_net.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax_net.yaxis.set_major_formatter(
        FuncFormatter(lambda v, _: f"{v/1e6:.1f}M" if abs(v) >= 1e6
                      else f"{v/1e3:.0f}k" if abs(v) >= 1e3 else f"{int(v)}")
    )
    ax_net.grid(axis="x", visible=False)

    return fig, (ax_count, ax_net)
