# Part C: Customer Intelligence Report

## 1. Customer Segmentation (K-Means & PCA)

- **Customers Segmented:** `1800` across `4` clusters using `12` standardized RFM & behavioral features.
- **Cluster Separation Quality:** Dunn Index = `0.1758` | PCA 2D Cumulative Variance = `40.19%` (PC1 `22.34%`, PC2 `17.85%`).

### K-Selection Sweep (Elbow Inertia & Silhouette Score)

| k | Inertia | Silhouette Score |
| ---: | ---: | ---: |
| 2 | 17,806.6 | 0.4382 |
| 3 | 14,416.8 | 0.2256 |
| 4 | 11,874.5 | 0.2848 |
| 5 | 11,014.5 | 0.2320 |
| 6 | 10,422.9 | 0.1926 |
| 7 | 9,865.0 | 0.2095 |
| 8 | 9,357.6 | 0.1803 |

### Segment Profiles & Actionable Personas

| Cluster | Customers | Avg Orders | Avg Total Spend (INR) | Avg Order Value (INR) | Cancel Rate | Suggested Business Action |
| ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 0 | 788 | 6.59 | INR 5,067 | INR 770 | 6.92% | Value-conscious regulars: offer bundled meal combos |
| 1 | 326 | 6.62 | INR 5,225 | INR 780 | 6.38% | High-value loyalists: enroll in VIP priority delivery tier |
| 2 | 109 | 7.20 | INR 32,715 | INR 5,225 | 6.54% | High-value loyalists: enroll in VIP priority delivery tier |
| 3 | 577 | 6.63 | INR 5,075 | INR 764 | 5.91% | Value-conscious regulars: offer bundled meal combos |

## 2. Unsupervised Order Anomaly Detection

- **Evaluated Orders:** `11960` matched with `data/anomaly_truth.csv` (`120` ground-truth anomalies).

| Detector | Flagged | Precision | Recall | F1-Score | PR-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Isolation Forest** | 120 | 0.9000 | 0.9000 | 0.9000 | 0.9586 |
| **Multivariate Z-Score Rule** | 120 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| **Tukey 1.5x IQR Rule** | 614 | 0.1954 | 1.0000 | 0.3270 | 1.0000 |

## 3. Item-Based Collaborative Filtering Recommender

- **Interaction Matrix:** `2996` users x `80` restaurants (`19694` interactions, cosine similarity with top-10 neighbors).
- **Leave-One-Out Evaluation (`n = 2387` active users):** `Precision@5 = 0.0167`, `Recall@5 = 0.0834`, `NDCG@5 = 0.0501`, `Global-Mean Baseline RMSE = 1.2396` vs. `Item-Based CF RMSE = 1.1931`.
- **Saved Artifact:** `models/recommender.joblib` (`0.104 MB` < 25 MB limit).

### Sample Top-5 Recommendations for `1`

| Rank | Restaurant ID | Predicted Score | City | Cuisine |
| ---: | :--- | ---: | :--- | :--- |
| 1 | `58` | 2.2552 | - | Chinese |
| 2 | `71` | 2.2374 | - | Chinese |
| 3 | `11` | 2.2332 | - | Pizza |
| 4 | `48` | 2.2280 | - | North Indian |
| 5 | `4` | 2.2271 | - | Biryani |
