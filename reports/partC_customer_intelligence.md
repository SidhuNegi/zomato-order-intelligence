# Part C: Customer Intelligence Report

## 1. Customer Segmentation (Exact 4-Feature K-Means & PCA)

- **Customers Segmented:** `1800` across `4` clusters using the exact 4 specified columns: `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share` (standardized).
- **Cluster Quality:** Dunn Index = `0.0690` | PCA 2D Variance = `93.87%` (PC1 `53.41%`, PC2 `40.46%`) | Components for >=95% variance: `3`.

### K-Selection Sweep (Inertia, Silhouette & Dunn Index)

| k | Inertia | Silhouette Score | Dunn Index |
| ---: | ---: | ---: | ---: |
| 2 | 3,587.0 | 0.5319 | 0.2130 |
| 3 | 900.6 | 0.7057 | 0.4675 |
| 4 | 811.8 | 0.4637 | 0.0690 |
| 5 | 741.8 | 0.2998 | 0.0630 |
| 6 | 702.1 | 0.2892 | 0.0568 |
| 7 | 667.2 | 0.2832 | 0.0425 |
| 8 | 633.1 | 0.1822 | 0.0431 |

### Segment Profiles (4 Specified Features)

| Cluster | Customers | Avg Monthly Orders | Avg Order Value (INR) | Promo Share | Late-Night Share |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 620 | 9.01 | INR 421.31 | 0.451 | 0.097 |
| 1 | 427 | 3.98 | INR 282.61 | 0.109 | 0.056 |
| 2 | 338 | 5.08 | INR 647.27 | 0.150 | 0.402 |
| 3 | 415 | 2.12 | INR 278.57 | 0.093 | 0.053 |

## 2. Unsupervised Order Anomaly Detection

- **Evaluated Orders:** `11960` matched with `data/anomaly_truth.csv` (`120` ground-truth anomalies).

| Detector | Flagged | Precision | Recall | F1-Score |
| :--- | ---: | ---: | ---: | ---: |
| **Isolation Forest (0.01)** | 120 | 1.0000 | 1.0000 | 1.0000 |
| **Multivariate Z-Score (top 1%)** | 120 | 1.0000 | 1.0000 | 1.0000 |
| **Tukey 1.5x IQR Rule** | 156 | 0.7692 | 1.0000 | 0.8696 |

### Isolation Forest Contamination Sensitivity (`0.005 / 0.01 / 0.02`)

| Contamination | Flagged | Precision | Recall | F1-Score |
| ---: | ---: | ---: | ---: | ---: |
| 0.005 | 60 | 1.0000 | 0.5000 | 0.6667 |
| 0.010 | 120 | 1.0000 | 1.0000 | 1.0000 |
| 0.020 | 240 | 0.5000 | 1.0000 | 0.6667 |

## 3. Item-Based Collaborative Filtering Recommender (User-Mean-Centered)

- **Formula:** User-mean-centered cosine similarity (`top_k=10` positive-similarity neighbors) with **global-mean fallback** (`2.9384`) for users without training ratings.
- **Evaluation (80/20 Train/Test Split on `data/interactions.csv`):** Global-Mean Baseline RMSE = `1.1751` vs. **User-Mean-Centered CF RMSE = `1.0055`**.

### Sample Top-5 Recommendations for User `1` (Refit on Full `interactions.csv`)

| Rank | Restaurant ID | Predicted Rating |
| ---: | :--- | ---: |
| 1 | `71` | 2.4691 |
| 2 | `58` | 2.3439 |
| 3 | `56` | 2.2886 |
| 4 | `46` | 2.2824 |
| 5 | `6` | 2.2787 |
