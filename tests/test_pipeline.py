"""Unit tests on a tiny hand-made transaction table (no download needed)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from segmentation import data as D, features as F, segment as S  # noqa: E402


def toy():
    rows = [  # InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID
        ("1", "A", "RED BAG", 2, "2011-01-01", 5.0, 1),
        ("1", "B", "TEA CUP", 1, "2011-01-01", 10.0, 1),
        ("2", "A", "RED BAG", 1, "2011-02-01", 5.0, 1),
        ("C3", "A", "RED BAG", -1, "2011-02-02", 5.0, 1),
        ("4", "C", "CLOCK", 3, "2011-03-01", 2.0, 2),
        ("5", "DOT", "DOTCOM POSTAGE", 1, "2011-03-01", 50.0, None),
        ("6", "D", "ADJUST", -5, "2011-03-01", 1.0, 2),
    ]
    df = pd.DataFrame(rows, columns=["InvoiceNo", "StockCode", "Description", "Quantity",
                                     "InvoiceDate", "UnitPrice", "CustomerID"])
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    return df


def test_clean_splits_cancellations_and_unidentified():
    parts = D.clean(toy())
    assert set(parts["cancellations"]["InvoiceNo"]) == {"C3"}
    assert len(parts["unidentified"]) == 1
    assert "6" not in set(parts["purchases"]["InvoiceNo"])  # negative non-cancel line dropped


def test_features_aov_is_per_order_and_returns_ratio():
    parts = D.clean(toy())
    f = F.customer_features(parts["purchases"], parts["cancellations"], pd.Timestamp("2011-03-02"))
    c1 = f.loc[1]
    assert c1["Frequency"] == 2 and c1["Monetary"] == 25.0
    assert c1["AvgOrderValue"] == 12.5          # 25 spend / 2 orders, not / 3 lines
    assert c1["ReturnValueRatio"] == 5.0 / 25.0
    assert c1["CancelledOrders"] == 1
    assert f.loc[2, "Recency"] == 1


def test_redundancy_filter_drops_near_duplicate():
    rng = np.random.default_rng(0)
    a = rng.normal(size=200)
    df = pd.DataFrame({"a": a, "a_copy": a * 2 + 0.01 * rng.normal(size=200), "b": rng.normal(size=200)})
    kept, dropped, _ = F.redundancy_filter(df, ["a", "a_copy", "b"], 0.85)
    assert kept == ["a", "b"] and "a_copy" in dropped


def test_segments_are_named_by_behaviour_and_ordered():
    rng = np.random.default_rng(1)
    feats = pd.DataFrame({
        "Recency": np.r_[rng.integers(1, 20, 50), rng.integers(150, 300, 50)],
        "Frequency": np.r_[rng.integers(5, 20, 50), rng.integers(1, 2, 50)],
        "Monetary": np.r_[rng.uniform(2000, 5000, 50), rng.uniform(50, 200, 50)],
        "AvgOrderValue": rng.uniform(100, 300, 100),
    })
    x = F.transform(feats, ["Recency", "Frequency", "Monetary"])
    labels = S.kmeans(x, 2, seed=0)
    prof = S.profile(feats, labels)
    names = S.name_segments(prof)
    assert [names[s] for s in prof.index] == ["High value", "Lapsed"]
    assert abs(prof["revenue_share"].sum() - 1) < 1e-9
    assert S.stability(x, 2, range(3), 2)["seed_ari_mean"] > 0.99
