"""Download, load and clean the UCI Online Retail transactions."""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

UCI_URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"


def download(dest: Path) -> Path:
    """Fetch the UCI zip once and extract 'Online Retail.xlsx' into dest."""
    dest.mkdir(parents=True, exist_ok=True)
    xlsx = dest / "Online Retail.xlsx"
    if xlsx.exists():
        return xlsx
    with urllib.request.urlopen(UCI_URL, timeout=120) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        name = next(n for n in zf.namelist() if n.endswith(".xlsx"))
        xlsx.write_bytes(zf.read(name))
    return xlsx


def load(xlsx: Path) -> pd.DataFrame:
    """Read the raw file, caching a CSV copy for faster reloads."""
    cache = xlsx.with_suffix(".csv")
    if cache.exists():
        df = pd.read_csv(cache, dtype={"InvoiceNo": str, "StockCode": str}, parse_dates=["InvoiceDate"])
    else:
        df = pd.read_excel(xlsx, dtype={"InvoiceNo": str, "StockCode": str})
        df.to_csv(cache, index=False)
    return df


def clean(df: pd.DataFrame) -> dict:
    """Split raw lines into purchases, cancellations and unidentified lines.

    * Invoices starting with "C" are cancellations, handled explicitly rather
      than inferred from a negative quantity.
    * Non-cancellation lines with quantity or price <= 0 are stock adjustments
      and are dropped.
    * Lines without a CustomerID are kept aside: they behave differently
      (postage and service codes such as DOT) and are not customers.
    """
    df = df.copy()
    df["InvoiceNo"] = df["InvoiceNo"].astype(str)
    df["Description"] = df["Description"].fillna("").astype(str)
    df["LineValue"] = df["Quantity"] * df["UnitPrice"]
    is_cancel = df["InvoiceNo"].str.startswith("C")
    has_id = df["CustomerID"].notna()

    purchases = df[~is_cancel & has_id & (df["Quantity"] > 0) & (df["UnitPrice"] > 0)].copy()
    cancellations = df[is_cancel & has_id].copy()
    unidentified = df[~has_id].copy()
    for part in (purchases, cancellations):
        part["CustomerID"] = part["CustomerID"].astype(int)
    return {"raw": df, "purchases": purchases, "cancellations": cancellations,
            "unidentified": unidentified}


CATEGORY_KEYWORDS = [  # first match wins
    ("bags", "bag"), ("cups", "cup"), ("plates", "plate"), ("clocks", "clock"),
    ("lights", "light"), ("home accessories", "holder"), ("home accessories", "handle"),
    ("sets", "set"), ("glass", "glass"),
]


def product_category(description: str) -> str:
    d = description.lower()
    return next((cat for cat, kw in CATEGORY_KEYWORDS if kw in d), "other")
