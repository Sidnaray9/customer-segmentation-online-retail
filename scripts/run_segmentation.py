"""End-to-end segmentation run: download, clean, features, k choice, method
comparison, stability, profiles and charts.

    python scripts/run_segmentation.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from segmentation import data as D  # noqa: E402
from segmentation import features as F  # noqa: E402
from segmentation import segment as S  # noqa: E402

INK, SUB, GRID, BLUE = "#191919", "#666666", "#eeeeee", "#257de0"


def style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#cccccc")
    ax.tick_params(colors=SUB, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    out = ROOT / "results"
    out.mkdir(exist_ok=True)

    raw = D.load(D.download(ROOT / cfg["data_dir"]))
    parts = D.clean(raw)
    p, c, u = parts["purchases"], parts["cancellations"], parts["unidentified"]
    ident = raw[raw["CustomerID"].notna()]
    data_facts = {
        "rows": len(raw), "customers": int(p["CustomerID"].nunique()),
        "first_date": str(raw["InvoiceDate"].min().date()), "last_date": str(raw["InvoiceDate"].max().date()),
        "unidentified_row_share": round(len(u) / len(raw), 4),
        "unidentified_mean_quantity": round(float(u["Quantity"].mean()), 2),
        "identified_mean_quantity": round(float(ident["Quantity"].mean()), 2),
        "unidentified_mean_price": round(float(u["UnitPrice"].mean()), 2),
        "identified_mean_price": round(float(ident["UnitPrice"].mean()), 2),
        "unidentified_top_stockcode": u["StockCode"].value_counts().index[0],
        "unidentified_top_stockcode_count": int(u["StockCode"].value_counts().iloc[0]),
        "cancellation_lines": len(c), "cancelled_invoices": int(c["InvoiceNo"].nunique()),
        "purchase_lines": len(p),
    }

    ref = raw["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
    feats = F.customer_features(p, c, ref)
    feats.to_csv(out / "customer_features.csv")
    kept, dropped, corr = F.redundancy_filter(feats, cfg["feature_priority"], cfg["redundancy_threshold"])
    corr.round(3).to_csv(out / "feature_spearman.csv")
    x = F.transform(feats, kept)

    k_table = S.choose_k(x, range(cfg["k_min"], cfg["k_max"] + 1), range(cfg["seeds"]))
    k_table.round(4).to_csv(out / "k_selection.csv", index=False)
    k = int(k_table.loc[k_table["silhouette_mean"].idxmax(), "k"])

    methods = S.compare_methods(x, k, seed=0)
    methods.round(4).to_csv(out / "method_comparison.csv", index=False)
    stab = S.stability(x, k, range(cfg["seeds"]), cfg["bootstraps"])

    labels = S.kmeans(x, k, seed=0)
    prof = S.profile(feats, labels)
    names = S.name_segments(prof)
    prof.insert(0, "name", [names[s] for s in prof.index])
    prof.round(3).to_csv(out / "segment_profiles.csv")
    feats[["Recency", "Frequency", "Monetary"]].assign(segment=[names[l] for l in labels]) \
        .to_csv(out / "customer_segments.csv")

    summary = {"data": data_facts, "cluster_features": kept, "dropped_as_redundant": dropped,
               "chosen_k": k, "stability_kmeans": stab,
               "methods": methods.to_dict(orient="records"),
               "segments": prof.reset_index().to_dict(orient="records")}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print(json.dumps(summary, indent=2, default=float))

    # Chart 1: k selection (silhouette mean +/- std over seeds)
    fig, ax = plt.subplots(figsize=(6, 3.2), dpi=200)
    ax.errorbar(k_table["k"], k_table["silhouette_mean"], yerr=k_table["silhouette_std"], color=BLUE,
                lw=2, marker="o", ms=5, capsize=3)
    ax.axvline(k, color=SUB, lw=1, ls=(0, (3, 3)))
    ax.set_xlabel("Number of clusters k", color=SUB, fontsize=9)
    ax.set_ylabel("Silhouette (mean over 5 seeds)", color=SUB, fontsize=9)
    ax.set_title(f"K-Means: k = {k} has the highest silhouette", loc="left", fontsize=10, color=INK)
    style(ax)
    fig.tight_layout()
    fig.savefig(ROOT / "assets" / "k_selection.png", facecolor="white")

    # Chart 2: customer share vs revenue share per segment
    fig, ax = plt.subplots(figsize=(7, 0.7 + 0.55 * len(prof)), dpi=200)
    yy = np.arange(len(prof))
    ax.barh(yy - 0.18, prof["customer_share"] * 100, height=0.34, color="#a6c8f0", label="Share of customers",
            edgecolor="white", linewidth=2)
    ax.barh(yy + 0.18, prof["revenue_share"] * 100, height=0.34, color=BLUE, label="Share of revenue",
            edgecolor="white", linewidth=2)
    for i, (cs, rs) in enumerate(zip(prof["customer_share"], prof["revenue_share"])):
        ax.text(cs * 100 + 0.8, i - 0.18, f"{cs:.0%}", va="center", fontsize=8, color=INK)
        ax.text(rs * 100 + 0.8, i + 0.18, f"{rs:.0%}", va="center", fontsize=8, color=INK)
    ax.set_yticks(yy)
    ax.set_yticklabels(prof["name"], fontsize=9, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel("%", color=SUB, fontsize=9)
    ax.set_title("Who the segments are, and how much revenue each brings", loc="left", fontsize=10, color=INK, pad=24)
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.2)
    fig.tight_layout()
    fig.savefig(ROOT / "assets" / "segment_shares.png", facecolor="white")


if __name__ == "__main__":
    main()
