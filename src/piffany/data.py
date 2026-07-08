"""Data loading from the raw Excel exports.

The Power BI exports come with bracketed column names (e.g. ``Invoices[Customer_No]``);
loaders here normalise those, coerce mixed-type ID columns to strings, drop any
``Total`` summary rows, and concatenate multi-file tables.

Conventions
-----------
- All datetimes are pandas Timestamps.
- ``Customer_No`` and ``Item_No`` are kept as strings throughout (the raw data
  mixes integer customer IDs with codes like ``"WEB-DK"`` and item codes like
  ``"UL-RE00001"``).
- Monetary amounts are in DKK (Danish krone), excluding tax.
- Inventory ``Quantity`` is signed: positive = ingoing, negative = outgoing.

Reading Excel is slow on these file sizes. Each loader takes a few seconds the
first time; in a notebook, assign the result to a variable so you don't pay
the cost twice.
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_INTERIM = PROJECT_ROOT / "data" / "interim"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"


def _read_excel(path: Path, *, retries: int = 30, delay: float = 3.0, **kwargs):
    """``pd.read_excel`` with retries for transient OneDrive / Excel locks.

    The raw data folder lives under OneDrive, which periodically holds sync
    locks for up to a minute. Each call retries up to ``retries`` times with
    ``delay`` seconds between attempts (default ~90 seconds total) before
    re-raising the underlying error.
    """
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            return pd.read_excel(path, **kwargs)
        except (PermissionError, OSError) as exc:
            last_exc = exc
            if attempt < retries - 1:
                time.sleep(delay)
            else:
                raise
    raise RuntimeError(f"unreachable: {path}") from last_exc


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip Power BI bracket prefixes and convert spaces to underscores."""
    df = df.copy()
    df.columns = [
        c.split("[")[-1].rstrip("]").strip().replace(" ", "_") for c in df.columns
    ]
    return df


def _drop_summary_rows(df: pd.DataFrame, numeric_col: str) -> pd.DataFrame:
    """Drop summary / filter footer rows.

    Power BI exports often append rows like ``"Total"``, ``"Applied filters:
    Year is less than or equal to..."``, or blanks after the last data row.
    These have non-numeric values in columns that should be numeric (e.g.
    Company, Quantity, Entry_No). We detect them by coercing ``numeric_col``
    to numeric and dropping rows where the coercion produced NaN.
    """
    coerced = pd.to_numeric(df[numeric_col], errors="coerce")
    return df[coerced.notna()].reset_index(drop=True)


def _to_str_id(s: pd.Series) -> pd.Series:
    """Coerce an ID column to clean string form, preserving NaN as <NA>."""
    out = s.astype("object").where(s.notna(), other=pd.NA)
    # numeric IDs imported as float -> '12345.0'; strip the '.0' tail
    out = out.astype("string").str.replace(r"\.0$", "", regex=True)
    return out


# ---------------------------------------------------------------------------
# Public loaders
# ---------------------------------------------------------------------------

def load_customers() -> pd.DataFrame:
    """Customers table.

    Columns: ``Customer_No``, ``Country_Code``, ``Customer_Type``.

    Notes
    -----
    - ``Customer_Type`` is only populated for customers active from 2025
      onwards (per the data description); ~79% are missing.
    - ``Country_Code`` is the two-letter ISO code.
    """
    df = _read_excel(DATA_RAW / "Customers.xlsx")
    df.columns = [c.strip().replace(" ", "_") for c in df.columns]
    df = df.rename(columns={"CUSTOMER_TYPE": "Customer_Type"})
    df["Customer_No"] = _to_str_id(df["Customer_No"])
    # Drop footer rows: blank Customer_No, or the literal "No filters applied" sentinel.
    df = df[df["Customer_No"].notna()].copy()
    df = df[~df["Customer_No"].str.lower().isin(["no filters applied", "total"])].copy()
    return df.reset_index(drop=True)


def load_vendor_pricelist() -> pd.DataFrame:
    """Vendor (supplier-side) pricelist with volume-tier pricing.

    Columns: ``Item_No`` plus price columns for each minimum-buy tier
    (``1000PCS``, ``2000PCS``, ``3000PCS``, ``5000PCS``, ``10000PCS``,
    ``15000PCS``, ``50000PCS``). Prices are in DKK.

    Some price cells contain malformed strings (e.g. ``"4..41"``) — these are
    coerced to ``NaN``.
    """
    df = _read_excel(DATA_RAW / "VendorPricelist.xlsx", sheet_name="Prices")
    price_cols = [c for c in df.columns if c != "Item_No"]
    for c in price_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["Item_No"] = df["Item_No"].astype("string")
    # Trailing rows in the workbook echo prices without an Item_No — drop them.
    df = df[df["Item_No"].notna()].copy()
    return df.reset_index(drop=True)


def load_invoice_lines() -> pd.DataFrame:
    """Sales invoice lines, concatenated across the three export files.

    The three files cover non-overlapping date ranges despite their filenames:
        - Sales Invoices (Y11-Y22): 2011-01-06 to 2022-12-31
        - Sales Invoices (Y23-Y24): 2023-01-01 to 2024-12-31
        - Sales Invoices (Y15-Y26): 2025-01-02 to 2026-05-13 (mislabelled)

    Columns (normalised): ``Customer_No``, ``Invoice_No``, ``Quantity``,
    ``Item_No``, ``Posting_Date``, ``Order_No``, ``Company``, ``Fair``,
    ``Amount_DKK_ExclTax``.

    ``Order_No`` is missing for some invoices (the "direct-to-invoice"
    channel flagged on the data slide).
    """
    files = sorted(DATA_RAW.glob("Sales Invoices*.xlsx"))
    parts = []
    for f in files:
        # Power BI sometimes renames the export sheet (e.g. "Ark1" in
        # Danish-locale Excel). Try "Export" first, fall back to the first
        # non-"Export Details" sheet. Retry on transient OneDrive locks.
        last_exc: Exception | None = None
        for attempt in range(30):
            try:
                xl = pd.ExcelFile(f)
                break
            except (PermissionError, OSError) as exc:
                last_exc = exc
                if attempt < 29:
                    time.sleep(3.0)
                else:
                    raise
        sheet = "Export" if "Export" in xl.sheet_names else next(
            (s for s in xl.sheet_names if s != "Export Details"),
            xl.sheet_names[0],
        )
        df = _read_excel(f, sheet_name=sheet)
        df = _normalise_columns(df)
        df = _drop_summary_rows(df, "Invoice_No")
        # Newer exports drop the "Sum...DKK" prefix in favour of a plain
        # "Amount" column; accept either.
        df = df.rename(columns={
            "SumAmountExcludingTaxDKK": "Amount_DKK_ExclTax",
            "Amount": "Amount_DKK_ExclTax",
        })
        df["source_file"] = f.name
        parts.append(df)
    out = pd.concat(parts, ignore_index=True)
    # Type coercion
    out["Customer_No"] = _to_str_id(out["Customer_No"])
    out["Item_No"] = out["Item_No"].astype("string")
    out["Order_No"] = _to_str_id(out["Order_No"])
    out["Invoice_No"] = _to_str_id(out["Invoice_No"])
    out["Posting_Date"] = pd.to_datetime(out["Posting_Date"])
    out["Quantity"] = pd.to_numeric(out["Quantity"], errors="coerce")
    out["Amount_DKK_ExclTax"] = pd.to_numeric(out["Amount_DKK_ExclTax"], errors="coerce")
    out["Company"] = pd.to_numeric(out["Company"], errors="coerce").astype("Int64")
    return out


def load_order_lines() -> pd.DataFrame:
    """Order archive lines, concatenated across the three export files.

    Columns (normalised): ``Company``, ``Date_Archived``, ``Order_No``,
    ``Fair``, ``Customer_No``, ``Item_No``, ``Quantity``, ``Line_Amount``
    (DKK). Some rows have missing ``Item_No`` / ``Quantity`` (order headers
    without lines, or cancelled orders).
    """
    files = sorted(DATA_RAW.glob("OrderArchieve_*.xlsx"))
    parts = []
    for f in files:
        df = _read_excel(f, sheet_name="Export")
        df = _normalise_columns(df)
        df = _drop_summary_rows(df, "Company")
        df["source_file"] = f.name
        parts.append(df)
    out = pd.concat(parts, ignore_index=True)
    out["Customer_No"] = _to_str_id(out["Customer_No"])
    out["Item_No"] = _to_str_id(out["Item_No"])
    out["Order_No"] = _to_str_id(out["Order_No"])
    out["Date_Archived"] = pd.to_datetime(out["Date_Archived"])
    out["Quantity"] = pd.to_numeric(out["Quantity"], errors="coerce")
    out["Line_Amount"] = pd.to_numeric(out["Line_Amount"], errors="coerce")
    out["Company"] = pd.to_numeric(out["Company"], errors="coerce").astype("Int64")
    return out


def load_inventory_entries() -> pd.DataFrame:
    """Inventory movement entries, concatenated across the three export files.

    Columns (normalised): ``Item_No``, ``Posting_Date``, ``Vendor``,
    ``Customer`` (= Customer_No on Sale entries), ``Entry_Type``,
    ``Entry_No``, ``Item_No_Replacers``, ``Quantity``.

    ``Quantity`` is signed: positive = ingoing (Purchase, Positive Adjmt,
    Assembly Output, History on positive side), negative = outgoing (Sale,
    Negative Adjmt, Transfer out, Assembly Consumption).

    Entry types observed: Assembly Consumption, Assembly Output, History,
    Negative Adjmt, Positive Adjmt, Purchase, Sale, Transfer.
    """
    files = sorted(DATA_RAW.glob("Inventory_*.xlsx"))
    parts = []
    for f in files:
        df = _read_excel(f, sheet_name="Export")
        df = _normalise_columns(df)
        df = _drop_summary_rows(df, "Entry_No")
        df = df.rename(columns={"SumQuantity": "Quantity"})
        df["source_file"] = f.name
        parts.append(df)
    out = pd.concat(parts, ignore_index=True)
    out["Item_No"] = out["Item_No"].astype("string")
    out["Customer"] = _to_str_id(out["Customer"])
    out["Vendor"] = _to_str_id(out["Vendor"])
    out["Posting_Date"] = pd.to_datetime(out["Posting_Date"])
    out["Quantity"] = pd.to_numeric(out["Quantity"], errors="coerce")
    out["Item_No_Replacers"] = out["Item_No_Replacers"].astype("string")
    return out


def load_items() -> pd.DataFrame:
    """Items master from ``Items.xlsx``.

    Columns: ``Item_No`` (string), ``Description``, ``Item_Category_Code``
    (brand: e.g. ``"MR. WATTSON"``, ``"UYUNI LIGHTING"``, ``"FUNC"``),
    ``Product_Type``, ``ABC`` (A/B/C plus X/Y/P/PM/SP/E/K/SAM), ``Colour_Name``,
    ``Colour_Category``, ``Vendor_No`` (string, joinable to
    :func:`load_vendors`), ``Safety_Stock``, ``Battery_Included`` /
    ``Battery_Count``, ``Current_Forecast_Type`` (``History``,
    ``Manual from Excel``, ``Grouped``, ``No forcast`` [sic]), ``ProduktColli``
    (master pack count), and master-pack dimensions ``Masterbox_CBM_HxBxL``,
    ``Masterbox_Height_m``, ``Masterbox_Width_m``, ``Masterbox_Length_m``.

    The ``Total`` and ``Applied filters`` footer rows are dropped.
    """
    df = _read_excel(DATA_RAW / "Items.xlsx", sheet_name="Export")
    df = df.rename(
        columns={
            "Masterbox_Height_[M]": "Masterbox_Height_m",
            "Masterbox_Width_[M]": "Masterbox_Width_m",
            "Masterbox_Length_[M]": "Masterbox_Length_m",
        }
    )
    df["Item_No"] = _to_str_id(df["Item_No"])
    # Drop footer rows: NaN Item_No, "Total", or "Applied filters:..." sentinel.
    df = df[df["Item_No"].notna()].copy()
    df = df[~df["Item_No"].str.lower().isin(["total"])].copy()
    df = df[~df["Item_No"].str.lower().str.startswith("applied filters")].copy()
    df["Vendor_No"] = _to_str_id(df["Vendor_No"])
    return df.reset_index(drop=True)


def load_vendors() -> pd.DataFrame:
    """Vendors master from ``Vendor.xlsx``.

    Columns: ``Vendor_No`` (string), ``Lead_Time_Calculation`` (the raw
    string, e.g. ``"22W"``), and a derived ``Lead_Time_Weeks`` (int) parsed
    from it.
    """
    df = _read_excel(DATA_RAW / "Vendor.xlsx", sheet_name="Export")
    df["Vendor_No"] = _to_str_id(df["Vendor_No"])
    df = df[df["Vendor_No"].notna()].copy()
    df = df[~df["Vendor_No"].str.lower().str.startswith("applied filters")].copy()
    df["Lead_Time_Weeks"] = (
        df["Lead_Time_Calculation"]
        .astype("string")
        .str.extract(r"(\d+)", expand=False)
        .astype("Int64")
    )
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Convenience: build an Items master from the transactions, enriched with the
# Items / Vendor tables when available.
# ---------------------------------------------------------------------------

def build_items_master(
    invoices: pd.DataFrame | None = None,
    orders: pd.DataFrame | None = None,
    inventory: pd.DataFrame | None = None,
    *,
    items: pd.DataFrame | None = None,
    vendors: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Items master keyed on ``Item_No``, derived from transactions and enriched.

    For every ``Item_No`` that appears in any of the transaction streams, this
    returns ``first_seen`` / ``last_seen`` / ``n_appearances`` plus the SKU-stem
    ``brand_prefix``. If the Items master from ``Items.xlsx`` is available, the
    brand (``Item_Category_Code``), product type, ABC class, colour, vendor,
    safety stock, current forecast type, master-pack count and master-pack
    dimensions are left-joined on. If the Vendors master is available,
    ``Lead_Time_Weeks`` is left-joined via ``Vendor_No``.

    Pass ``items=False`` / ``vendors=False`` to skip the enrichment even when
    those files are on disk (useful for the early "transactions-only" view).
    """
    frames = []
    if invoices is not None:
        frames.append(
            invoices[["Item_No", "Posting_Date"]].rename(columns={"Posting_Date": "date"})
        )
    if orders is not None:
        frames.append(
            orders[["Item_No", "Date_Archived"]].rename(columns={"Date_Archived": "date"})
        )
    if inventory is not None:
        frames.append(
            inventory[["Item_No", "Posting_Date"]].rename(columns={"Posting_Date": "date"})
        )
    if not frames:
        raise ValueError("Provide at least one transaction table.")
    long = pd.concat(frames, ignore_index=True)
    long = long.dropna(subset=["Item_No"])
    out = long.groupby("Item_No", as_index=False).agg(
        first_seen=("date", "min"),
        last_seen=("date", "max"),
        n_appearances=("date", "size"),
    )
    out["brand_prefix"] = out["Item_No"].str.extract(r"^([A-Z]+)", expand=False)

    # Items enrichment. Catch OSError so we don't crash if the .xlsx file is
    # momentarily locked by Excel or OneDrive — the cell still returns the
    # transactions-only items master in that case.
    if items is None:
        try:
            items = load_items()
        except (FileNotFoundError, PermissionError, OSError) as exc:
            import warnings
            warnings.warn(
                f"build_items_master: could not load Items.xlsx ({exc!s}); "
                "returning transactions-only items master. Close the file in "
                "Excel and re-run the cell to get the enriched view.",
                stacklevel=2,
            )
            items = None
    if isinstance(items, pd.DataFrame):
        item_cols = [
            c
            for c in (
                "Item_No",
                "Description",
                "Item_Category_Code",
                "Product_Type",
                "ABC",
                "Colour_Name",
                "Colour_Category",
                "Vendor_No",
                "Safety_Stock",
                "Current_Forecast_Type",
                "ProduktColli",
                "Masterbox_CBM_HxBxL",
                "Masterbox_Height_m",
                "Masterbox_Width_m",
                "Masterbox_Length_m",
            )
            if c in items.columns
        ]
        out = out.merge(items[item_cols], on="Item_No", how="left")

    # Vendor enrichment via Vendor_No. Same OSError handling as Items.
    if vendors is None and "Vendor_No" in out.columns:
        try:
            vendors = load_vendors()
        except (FileNotFoundError, PermissionError, OSError) as exc:
            import warnings
            warnings.warn(
                f"build_items_master: could not load Vendor.xlsx ({exc!s}); "
                "Lead_Time_Weeks will not be joined. Close the file in Excel "
                "and re-run.",
                stacklevel=2,
            )
            vendors = None
    if isinstance(vendors, pd.DataFrame) and "Vendor_No" in out.columns:
        out = out.merge(
            vendors[["Vendor_No", "Lead_Time_Weeks"]],
            on="Vendor_No",
            how="left",
        )

    return out
