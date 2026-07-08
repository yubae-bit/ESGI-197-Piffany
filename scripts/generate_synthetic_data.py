"""Generate a small, fully synthetic dataset for the Piffany project.

The real Piffany exports are confidential and are not shipped with this
repository. This script fabricates the tables used by the sales-forecasting,
customer-segmentation and dashboard notebooks (Customers, Items, Vendors, Sales
invoice lines and Order archive lines) so the code runs end to end on fake
data. It matches the schema expected by ``piffany.data`` (same columns, sheet
names and dtypes). No real customer, product or sales information is used or
reproduced.

Run from the repository root:

    python scripts/generate_synthetic_data.py

It writes .xlsx files into ``data/raw/``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 197
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

N_CUSTOMERS = 300
N_ITEMS = 120
N_VENDORS = 12
N_INVOICE_LINES = 4000
N_ORDER_LINES = 3000

BRANDS = {"UL": "UYUNI LIGHTING", "MW": "MR. WATTSON", "FU": "FUNC"}
COUNTRIES = ["DK", "SE", "NO", "DE", "NL", "FI", "GB", "FR"]
CUSTOMER_TYPES = ["Retail", "Wholesale", "Online", "Distributor"]
PRODUCT_TYPES = ["Table Lamp", "Floor Lamp", "Pendant", "Wall Lamp", "Accessory", "Battery Pack"]
ABC_CLASSES = ["A", "B", "C", "X", "Y"]
COLOURS = {
    "Matte Black": "Dark", "White": "Light", "Brushed Brass": "Metallic",
    "Chrome": "Metallic", "Sage Green": "Colour", "Terracotta": "Colour",
    "Sand": "Light", "Navy": "Dark",
}
FORECAST_TYPES = ["History", "Manual from Excel", "Grouped", "No forcast"]


def make_vendors(rng):
    vno = [f"V{n:03d}" for n in range(1, N_VENDORS + 1)]
    lw = rng.choice([6, 8, 10, 12, 16, 22, 26], size=N_VENDORS)
    return pd.DataFrame({"Vendor_No": vno, "Lead_Time_Calculation": [f"{w}W" for w in lw]})


def make_items(rng, vendors):
    prefixes = list(BRANDS)
    rows = []
    counters = {p: 0 for p in prefixes}
    for _ in range(N_ITEMS):
        pfx = rng.choice(prefixes, p=[0.45, 0.4, 0.15])
        counters[pfx] += 1
        item_no = f"{pfx}-RE{counters[pfx]:05d}"
        colour = rng.choice(list(COLOURS))
        battery = rng.random() < 0.35
        rows.append({
            "Item_No": item_no,
            "Description": f"{BRANDS[pfx]} {rng.choice(PRODUCT_TYPES)} {colour}",
            "Item_Category_Code": BRANDS[pfx],
            "Product_Type": rng.choice(PRODUCT_TYPES),
            "ABC": rng.choice(ABC_CLASSES, p=[0.3, 0.3, 0.25, 0.1, 0.05]),
            "Colour_Name": colour,
            "Colour_Category": COLOURS[colour],
            "Vendor_No": rng.choice(vendors["Vendor_No"]),
            "Safety_Stock": int(rng.integers(0, 500)),
            "Battery_Included": "Yes" if battery else "No",
            "Battery_Count": int(rng.integers(1, 4)) if battery else 0,
            "Current_Forecast_Type": rng.choice(FORECAST_TYPES),
            "ProduktColli": int(rng.choice([4, 6, 8, 12, 24])),
            "Masterbox_CBM_HxBxL": round(float(rng.uniform(0.01, 0.2)), 4),
            "Masterbox_Height_[M]": round(float(rng.uniform(0.1, 0.6)), 3),
            "Masterbox_Width_[M]": round(float(rng.uniform(0.1, 0.6)), 3),
            "Masterbox_Length_[M]": round(float(rng.uniform(0.1, 0.8)), 3),
        })
    return pd.DataFrame(rows)


def make_customers(rng):
    ids = [str(10000 + n) for n in range(N_CUSTOMERS - 4)] + ["WEB-DK", "WEB-SE", "WEB-DE", "POS-DK"]
    country = rng.choice(COUNTRIES, size=N_CUSTOMERS, p=[0.4, 0.15, 0.1, 0.1, 0.08, 0.07, 0.05, 0.05])
    populated = rng.random(N_CUSTOMERS) < 0.21
    ctype = np.array([rng.choice(CUSTOMER_TYPES) if p else None for p in populated], dtype=object)
    return pd.DataFrame({"Customer_No": ids, "Country_Code": country, "Customer_Type": ctype})


def make_invoice_lines(rng, customers, items, unit_price):
    dates = pd.to_datetime("2021-01-04") + pd.to_timedelta(
        rng.integers(0, 5 * 365, size=N_INVOICE_LINES), unit="D")
    cust = rng.choice(customers["Customer_No"], size=N_INVOICE_LINES)
    item = rng.choice(items["Item_No"], size=N_INVOICE_LINES)
    qty = rng.integers(1, 60, size=N_INVOICE_LINES)
    amount = np.array([unit_price[i] for i in item]) * qty * rng.uniform(0.9, 1.1, N_INVOICE_LINES)
    ino = 500000 + np.arange(N_INVOICE_LINES)
    ono = np.where(rng.random(N_INVOICE_LINES) < 0.15, np.nan, 700000 + np.arange(N_INVOICE_LINES))
    comp = rng.choice([1, 2], size=N_INVOICE_LINES, p=[0.8, 0.2])
    fair = np.where(rng.random(N_INVOICE_LINES) < 0.1, "Yes", "No")
    df = pd.DataFrame({
        "Customer_No": cust, "Invoice_No": ino, "Quantity": qty, "Item_No": item,
        "Posting_Date": dates, "Order_No": ono, "Company": comp, "Fair": fair,
        "Amount": np.round(amount, 2),
    })
    return df.sort_values("Posting_Date").reset_index(drop=True)


def make_order_lines(rng, customers, items, unit_price):
    dates = pd.to_datetime("2021-01-04") + pd.to_timedelta(
        rng.integers(0, 5 * 365, size=N_ORDER_LINES), unit="D")
    cust = rng.choice(customers["Customer_No"], size=N_ORDER_LINES)
    item = rng.choice(items["Item_No"], size=N_ORDER_LINES)
    qty = rng.integers(1, 80, size=N_ORDER_LINES)
    line_amount = np.array([unit_price[i] for i in item]) * qty * rng.uniform(0.9, 1.1, N_ORDER_LINES)
    ono = 700000 + np.arange(N_ORDER_LINES)
    comp = rng.choice([1, 2], size=N_ORDER_LINES, p=[0.8, 0.2])
    fair = np.where(rng.random(N_ORDER_LINES) < 0.1, "Yes", "No")
    df = pd.DataFrame({
        "Company": comp, "Date_Archived": dates, "Order_No": ono, "Fair": fair,
        "Customer_No": cust, "Item_No": item, "Quantity": qty,
        "Line_Amount": np.round(line_amount, 2),
    })
    return df.sort_values("Date_Archived").reset_index(drop=True)


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    vendors = make_vendors(rng)
    items = make_items(rng, vendors)
    customers = make_customers(rng)
    unit_price = {i: float(rng.uniform(80, 1200)) for i in items["Item_No"]}
    invoices = make_invoice_lines(rng, customers, items, unit_price)
    orders = make_order_lines(rng, customers, items, unit_price)

    vendors.to_excel(RAW / "Vendor.xlsx", sheet_name="Export", index=False)
    items.to_excel(RAW / "Items.xlsx", sheet_name="Export", index=False)
    customers.to_excel(RAW / "Customers.xlsx", index=False)
    invoices.to_excel(RAW / "Sales Invoices (synthetic).xlsx", sheet_name="Export", index=False)
    orders.to_excel(RAW / "OrderArchieve_synthetic.xlsx", sheet_name="Export", index=False)

    print("Wrote synthetic data to", RAW)
    for name, n in [
        ("Vendor.xlsx", len(vendors)), ("Items.xlsx", len(items)),
        ("Customers.xlsx", len(customers)),
        ("Sales Invoices (synthetic).xlsx", len(invoices)),
        ("OrderArchieve_synthetic.xlsx", len(orders)),
    ]:
        print(f"  {name:<34} {n:>6} rows")


if __name__ == "__main__":
    main()
