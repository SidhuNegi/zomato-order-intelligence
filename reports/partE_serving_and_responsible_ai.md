# Part E: MLOps Monitoring, API Latency & Responsible AI Fairness Report

## 1. Automated CI/CD Release Gates

| Gate | Measured Value | Threshold | Status |
| :--- | ---: | ---: | :---: |
| Artifact Size < 25 MB | 0.16 MB | < 25.00 MB | **PASS** |
| ETA RMSE Gain >= 30% | 66.08% | >= 30.00% | **PASS** |
| Cancel PR-AUC > 0.25 | 0.3194 | > 0.2500 | **PASS** |

## 2. Production API Latency Benchmark (`100` Sequential Requests)

| Metric | Latency (ms) | SLA Target |
| :--- | ---: | :--- |
| **P50 (Median)** | 31.44 ms | < 50 ms |
| **P95** | 39.97 ms | < 100 ms |
| **P99** | 47.18 ms | < 150 ms |

## 3. Data Drift Monitoring (PSI & Two-Sample KS Test)

### Holdout Test Split vs. Training Baseline (Expected Stable)

| Feature | PSI | KS Statistic | KS p-value | Drift Status |
| :--- | ---: | ---: | ---: | :--- |
| `distance_km` | 0.0033 | 0.0138 | 0.8566 | Stable |
| `prep_time_min` | 0.0038 | 0.0138 | 0.8566 | Stable |
| `rider_load` | 0.0011 | 0.0060 | 1.0000 | Stable |
| `order_value_inr` | 0.0017 | 0.0133 | 0.8861 | Stable |
| `items` | 0.0007 | 0.0080 | 0.9996 | Stable |
| `promo_used` | 0.0000 | 0.0080 | 0.9996 | Stable |

### Simulated Peak Rain-Surge Stress Test (Alert Verification)

| Feature | PSI | KS Statistic | KS p-value | Drift Status |
| :--- | ---: | ---: | ---: | :--- |
| `rider_load` | 1.2574 | 0.2899 | 0.0000 | **Significant Drift** |
| `distance_km` | 0.0352 | 0.1117 | 0.0000 | **Stable** |

## 4. Responsible AI: Cross-City Fairness & Error Parity Audit

- **Demographic Parity Difference (Max - Min Flag Rate):** `7.52%` (`0.0752`)
- **Equal-Opportunity Difference (Max - Min TPR):** `20.90%` (`0.2090`)
- **Selection Ratio (Min / Max Flag Rate):** `0.6274` -- **FLAGGED (< 0.80 four-fifths threshold)**
- **Max ETA MAE Disparity:** `0.72 min` | **Max FPR Disparity:** `6.99%`

| City | Orders | ETA MAE (min) | Actual Cancel Rate | Predicted Flag Rate | True Positive Rate (TPR) | Precision | False Positive Rate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bengaluru | 518 | 3.64 | 6.37% | 16.80% | 51.52% | 19.54% | 14.43% |
| Delhi | 450 | 3.32 | 5.56% | 12.67% | 52.00% | 22.81% | 10.35% |
| Hyderabad | 426 | 3.59 | 6.81% | 15.73% | 72.41% | 31.34% | 11.59% |
| Mumbai | 525 | 3.54 | 5.52% | 20.19% | 68.97% | 18.87% | 17.34% |
| Pune | 473 | 4.04 | 8.67% | 15.43% | 56.10% | 31.51% | 11.57% |
