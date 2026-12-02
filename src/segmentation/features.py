"""Customer-level features and the redundancy check that chooses which to cluster on."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import product_category


def customer_features(purchases: pd.DataFrame, cancellations: pd.DataFrame,
                      reference_date: pd.Timestamp) -> pd.DataFrame:
    """One row per customer. Spend is gross (non-cancelled) purchase value."""
    p = purchases.copy()
    p["Category"] = p["Description"].map(product_category)
    g = p.groupby("CustomerID")

    orders = p.groupby(["CustomerID", "InvoiceNo"]).agg(date=("InvoiceDate", "max"),
                                                        value=("LineValue", "sum")).reset_index()
    og = orders.groupby("CustomerID")

    def mean_gap_days(dates: pd.Series) -> float:
        d = dates.sort_values().diff().dt.days.dropna()
        return float(d.mean()) if len(d) else np.nan

    f = pd.DataFrame({
        "Recency": (reference_date - g["InvoiceDate"].max()).dt.days,
        "Frequency": og["InvoiceNo"].nunique(),
        "Monetary": g["LineValue"].sum(),
        "AvgOrderValue": og["value"].sum() / og["InvoiceNo"].nunique(),   # per order, not per line
        "AvgDaysBetweenOrders": og["date"].apply(mean_gap_days),
        "UniqueProducts": g["StockCode"].nunique(),
        "TenureDays": (g["InvoiceDate"].max() - g["InvoiceDate"].min()).dt.days,
        "NumCategories": g["Category"].nunique(),
    })
    returned = (-cancellations.groupby("CustomerID")["LineValue"].sum()).reindex(f.index).fillna(0.0)
    f["ReturnValueRatio"] = (returned / f["Monetary"]).clip(lower=0)
    f["CancelledOrders"] = cancellations.groupby("CustomerID")["InvoiceNo"].nunique() \
        .reindex(f.index).fillna(0).astype(int)
    return f


def redundancy_filter(features: pd.DataFrame, priority: list, threshold: float = 0.85):
    """Keep features in priority order, dropping any whose |Spearman rho| with an
    already-kept feature exceeds the threshold. Returns (kept, dropped, corr)."""
    corr = features[priority].corr(method="spearman")
    kept, dropped = [], {}
    for col in priority:
        clash = next((k for k in kept if abs(corr.loc[col, k]) > threshold), None)
        if clash is None:
            kept.append(col)
        else:
            dropped[col] = (clash, round(float(corr.loc[col, clash]), 3))
    return kept, dropped, corr


def transform(features: pd.DataFrame, columns: list) -> np.ndarray:
    """log1p then standardise. Nobody is removed: heavy spenders stay in the data."""
    x = np.log1p(features[columns].clip(lower=0).to_numpy(dtype=float))
    return (x - x.mean(axis=0)) / x.std(axis=0)
