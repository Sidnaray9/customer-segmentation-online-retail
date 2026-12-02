"""Choosing k, comparing clustering methods, stability checks and segment naming."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors


def kmeans(x: np.ndarray, k: int, seed: int) -> np.ndarray:
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(x)


def dunn_index(x: np.ndarray, labels: np.ndarray) -> float:
    """Smallest between-cluster distance / largest within-cluster diameter."""
    groups = [x[labels == c] for c in np.unique(labels)]
    diam = max(cdist(g, g).max() for g in groups if len(g) > 1)
    sep = min(cdist(a, b).min() for i, a in enumerate(groups) for b in groups[i + 1:])
    return float(sep / diam)


def scores(x: np.ndarray, labels: np.ndarray) -> dict:
    return {"silhouette": float(silhouette_score(x, labels)),
            "davies_bouldin": float(davies_bouldin_score(x, labels)),
            "dunn": dunn_index(x, labels)}


def choose_k(x: np.ndarray, ks=range(2, 9), seeds=range(5)) -> pd.DataFrame:
    """Silhouette and inertia for each k, as mean and std over seeds."""
    rows = []
    for k in ks:
        sil, inertia = [], []
        for s in seeds:
            km = KMeans(n_clusters=k, n_init=10, random_state=s).fit(x)
            sil.append(silhouette_score(x, km.labels_))
            inertia.append(km.inertia_)
        rows.append({"k": k, "silhouette_mean": np.mean(sil), "silhouette_std": np.std(sil),
                     "inertia_mean": np.mean(inertia)})
    return pd.DataFrame(rows)


def dbscan_eps(x: np.ndarray, min_samples: int) -> float:
    """eps at the knee of the sorted k-distance curve (point farthest from the chord)."""
    d = np.sort(NearestNeighbors(n_neighbors=min_samples).fit(x).kneighbors(x)[0][:, -1])
    i = np.arange(len(d))
    line = d[0] + (d[-1] - d[0]) * i / (len(d) - 1)
    return float(d[np.argmax(line - d)]) if (line - d).max() > 0 else float(np.median(d))


def compare_methods(x: np.ndarray, k: int, seed: int = 0) -> pd.DataFrame:
    rows = []
    km = kmeans(x, k, seed)
    rows.append({"method": f"K-Means (k={k})", **scores(x, km), "clusters": k, "noise_share": 0.0})
    ag = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(x)
    rows.append({"method": f"Agglomerative, Ward (k={k})", **scores(x, ag), "clusters": k,
                 "noise_share": 0.0})
    min_samples = 2 * x.shape[1]
    eps = dbscan_eps(x, min_samples)
    db = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(x)
    core = db != -1  # metrics on clustered points only; noise reported separately
    n_clusters = len(set(db[core]))
    row = {"method": f"DBSCAN (eps={eps:.2f}, min_samples={min_samples})", "clusters": n_clusters,
           "noise_share": float((~core).mean())}
    row.update(scores(x[core], db[core]) if n_clusters > 1 else
               {"silhouette": np.nan, "davies_bouldin": np.nan, "dunn": np.nan})
    rows.append(row)
    return pd.DataFrame(rows)


def stability(x: np.ndarray, k: int, seeds=range(5), n_boot: int = 5) -> dict:
    """Seed stability (silhouette, pairwise ARI) and bootstrap stability (ARI vs the
    full-data solution on the resampled customers)."""
    labels = [kmeans(x, k, s) for s in seeds]
    sil = [silhouette_score(x, l) for l in labels]
    ari_seed = [adjusted_rand_score(a, b) for i, a in enumerate(labels) for b in labels[i + 1:]]
    rng = np.random.default_rng(0)
    ari_boot = []
    for b in range(n_boot):
        idx = rng.choice(len(x), size=len(x), replace=True)
        boot = KMeans(n_clusters=k, n_init=10, random_state=b).fit(x[idx])
        ari_boot.append(adjusted_rand_score(labels[0], boot.predict(x)))
    return {"silhouette_mean": float(np.mean(sil)), "silhouette_std": float(np.std(sil)),
            "seed_ari_mean": float(np.mean(ari_seed)), "seed_ari_std": float(np.std(ari_seed)),
            "bootstrap_ari_mean": float(np.mean(ari_boot)), "bootstrap_ari_std": float(np.std(ari_boot))}


def profile(features: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Segment table ordered by median spend, so segment ids are stable across runs."""
    f = features.assign(segment=labels)
    total = f["Monetary"].sum()
    prof = f.groupby("segment").agg(
        customers=("Monetary", "size"), median_recency_days=("Recency", "median"),
        median_orders=("Frequency", "median"), median_spend=("Monetary", "median"),
        median_order_value=("AvgOrderValue", "median"), revenue=("Monetary", "sum"))
    prof["customer_share"] = prof["customers"] / len(f)
    prof["revenue_share"] = prof["revenue"] / total
    prof = prof.sort_values("median_spend", ascending=False).drop(columns="revenue")
    return prof


def name_segments(prof: pd.DataFrame) -> dict:
    """Behavioural names from the profile, not plot colours.

    The highest-spend segment is "High value"; among the rest, a segment whose
    median recency is above the overall median of segment recencies is "Lapsed",
    otherwise "Developing". Duplicate names get a numeric suffix.
    """
    names, used = {}, {}
    rec_cut = prof["median_recency_days"].median()
    for i, (seg, row) in enumerate(prof.iterrows()):
        if i == 0:
            base = "High value"
        elif row["median_recency_days"] > rec_cut:
            base = "Lapsed"
        else:
            base = "Developing"
        used[base] = used.get(base, 0) + 1
        names[seg] = base if used[base] == 1 else f"{base} {used[base]}"
    return names
