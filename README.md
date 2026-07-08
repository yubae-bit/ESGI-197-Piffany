# Piffany (ESGI-197): Sales Forecasting, Customer Segmentation and Dashboard

Work from the European Study Group with Industry (ESGI-197) with Piffany, a Danish design-lighting company. This repository holds three parts of that project:

- Sales forecasting: baseline demand and sales forecasting from the invoice history (`notebooks/03_sales_forecasting_baseline.ipynb`, `src/piffany/forecasting.py`).
- Customer segmentation: RFM, customer-base modelling and segmentation (`notebooks/04_customer_behaviour.ipynb`, `src/piffany/customer.py`).
- Dashboard: an interactive notebook dashboard over the same data (`notebooks/06_dashboard.ipynb`).

## Synthetic data

The real Piffany exports are confidential and are not included. Instead this repository ships a small, fully synthetic dataset that matches the schema of the real exports (same tables, columns, sheet names and dtypes), so the code and notebooks run end to end on fake data. No real customer, product or sales information is used or reproduced. The notebooks are stored with their outputs cleared for the same reason.

The synthetic files live in `data/raw/` and are produced by `scripts/generate_synthetic_data.py`. Regenerate them with:

```
python scripts/generate_synthetic_data.py
```

## Layout

- `src/piffany/` — the package. `data.py` (loaders), `features.py` (panel and feature construction), `forecasting.py` (forecasting models and the newsvendor order quantity), `customer.py` (RFM, BG/NBD, Gamma-Gamma, CLV, loyalty), `evaluation.py` (error and inventory-cost metrics), `plotting.py`, `utils.py`.
- `notebooks/` — `03` sales forecasting, `04` customer segmentation, `06` dashboard.
- `scripts/generate_synthetic_data.py` — builds the synthetic dataset.
- `data/raw/` — synthetic exports.

## Quickstart

```
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
pip install -e .
python scripts/generate_synthetic_data.py
jupyter lab                    # then open notebooks/03, 04 or 06
```

Load the data directly:

```python
from piffany import data
invoices = data.load_invoice_lines()
customers = data.load_customers()
orders = data.load_order_lines()
```
