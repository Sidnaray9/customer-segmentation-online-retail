# Customer Segmentation on UK Online Retail Transactions

I segmented 4,338 customers of a UK online gift retailer from 397,884 purchase lines. The split is stable: 43% of customers bring 88% of revenue, and the other 57% have mostly bought once and not come back for about three months.

![Share of customers vs share of revenue by segment](assets/segment_shares.png)

## Why I built this
A business that knows which customers drive revenue and which are drifting away can spend its retention budget where it matters. This is the same customer-level view a lender uses to prioritise collections and retention. I first built this project during my data science diploma. Later I reviewed it critically and rebuilt it, fixing the methodological problems listed below.

## What I did
- **Cleaned the transactions explicitly.**
  - Invoices starting with `C` are treated as cancellations, and other lines with negative quantity are dropped.
  - Rows with no customer ID (24.9% of all lines) are kept out of the segmentation. They behave differently: mean quantity 2.0 vs 12.1, and mean unit price £8.08 vs £3.46. Their most common stock code is `DOT` (postage, 694 lines), so they are service lines rather than customers.
- **Built customer-level features:**
  - recency, number of orders, gross spend;
  - average order value (spend per invoice, not per line);
  - unique products, tenure, days between orders, product categories;
  - cancelled value as a share of spend.
- **Chose clustering features by redundancy, not by guesswork.** I ranked candidates by business priority and dropped any feature whose Spearman correlation with a kept feature exceeded 0.85. This removed tenure (rho = 0.89 with number of orders). The 6 features clustered on are recency, orders, spend, average order value, unique products and cancelled-value ratio.
- **Kept every customer.** Spend is heavily skewed, so I applied a log transform and standardisation instead of removing outliers. Outlier removal would have deleted the highest-value customers.
- **Picked k once, and used it everywhere.** I chose k by the K-Means silhouette averaged over 5 seeds, then used the same k for agglomerative clustering. I scored DBSCAN on its clustered points only and reported its noise share separately.
- **Checked stability:**
  - across 5 seeds (silhouette, plus pairwise adjusted Rand index);
  - across 5 bootstrap resamples (ARI against the full-data solution).
- **Named segments by behaviour** from their profiles, ordered by median spend, so the names and order are the same on every run.

## Results
Data: UCI Online Retail, 541,909 lines, 1 Dec 2010 to 9 Dec 2011. 4,338 identified customers; 3,654 cancelled invoices.

**Choosing k.** Silhouette peaks clearly at k = 2: 0.329 against 0.236 to 0.243 for k = 3 and 4. See `assets/k_selection.png` and `results/k_selection.csv`.

| Method (k = 2) | Silhouette | Davies-Bouldin | Notes |
|---|---|---|---|
| K-Means | 0.329 ± 0.000 (5 seeds) | 1.17 | seed ARI 0.994 ± 0.004, bootstrap ARI 0.958 ± 0.022 |
| Agglomerative (Ward) | 0.300 | 1.15 | deterministic, single run |
| DBSCAN (knee eps = 1.77) | n/a | n/a | found 1 dense cluster plus 1.1% noise |

**Segments (K-Means, k = 2):**

| Segment | Customers | Median days since last order | Median orders | Median spend | Median order value | Share of revenue |
|---|---|---|---|---|---|---|
| High value | 1,848 (43%) | 19 | 5 | £1,924 | £369 | 88% |
| Lapsed | 2,490 (57%) | 98 | 1 | £338 | £223 | 12% |

The structure is real and stable: different seeds and resamples give almost the same partition. It is also coarse. Silhouette is modest, and DBSCAN finds no density-separated groups, so the customer base is a continuum split into "active repeat buyers" and "one-off buyers who have gone quiet", not distinct tribes. If a business needs finer groups, k = 4 is the next-best option (silhouette 0.243), but I would not claim those groups are natural.

**What each segment needs:** High value: protect with retention offers and early warning on rising recency. Lapsed: a low-cost win-back sequence, measured against a hold-out group.

## Tech stack
Python, pandas, NumPy, scikit-learn, SciPy, matplotlib, PyYAML, pytest

## How to run
```bash
git clone https://github.com/Sidnaray9/customer-segmentation-online-retail.git
cd customer-segmentation-online-retail
pip install -r requirements.txt
python scripts/run_segmentation.py   # downloads the UCI data (~23 MB) on first run, writes results/ and assets/
pytest -q
```

## Project structure
```
config.yaml                 feature priority, redundancy threshold, k range, seeds
src/segmentation/data.py    download, load, clean (cancellations, unidentified lines)
src/segmentation/features.py customer features, Spearman redundancy filter, log + standardise
src/segmentation/segment.py k selection, method comparison, stability, profiles, naming
scripts/run_segmentation.py end-to-end run
results/                    k table, method comparison, segment profiles, summary.json
assets/                     charts used here
tests/                      unit tests on a hand-made transaction table
```

## What I'd do next
- **Churn prediction:** build features from transactions before a cutoff date, label customers by whether they buy in the next 90 days, and compare logistic regression with gradient boosting (ROC-AUC, PR-AUC, recall in the top decile over rolling cutoffs), with SHAP explanations.
- Rank a "contact first" list by churn probability times customer value, per segment.
- A small Streamlit dashboard showing segments and churn risk.

## Acknowledgements
Data: Chen, D. (2015). *Online Retail*. UCI Machine Learning Repository, https://doi.org/10.24432/C5BW33 (CC BY 4.0). Libraries: pandas, NumPy, scikit-learn, SciPy, matplotlib, PyYAML.

## License
MIT

---
Built by Sid Narayanan · [LinkedIn](https://www.linkedin.com/in/siddharth-narayanan-19b86722a/) · [GitHub](https://github.com/Sidnaray9)
