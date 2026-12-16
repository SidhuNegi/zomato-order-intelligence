# Part E: MLOps Monitoring, API Latency & Responsible AI Fairness Report

## 1. Automated CI/CD Release Gates

| Gate | Measured Value | Threshold | Status |
| :--- | ---: | ---: | :---: |
| Artifact Size < 25 MB | 0.16 MB | < 25.00 MB | **PASS** |
| ETA RMSE Gain >= 30% | 66.04% | >= 30.00% | **PASS** |
| Cancel PR-AUC > 0.25 | 0.3194 | > 0.2500 | **PASS** |

## 2. Production API Latency Benchmark (`100` Sequential Requests)

| Metric | Latency (ms) | SLA Target |
| :--- | ---: | :--- |
| **P50 (Median)** | 87.62 ms | < 50 ms |
| **P95** | 131.39 ms | < 100 ms |
| **P99** | 218.72 ms | < 150 ms |

## 3. Data Drift Monitoring (PSI & Two-Sample KS Test)

### Holdout Test Split vs. Training Baseline (Expected Stable)

| Feature | PSI | KS Statistic | KS p-value | Drift Status |
| :--- | ---: | ---: | ---: | :--- |
| `distance_km` | 0.0033 | 0.0138 | 0.8566 | Stable |
| `prep_time_min` | 0.0038 | 0.0138 | 0.8566 | Stable |
| `rider_load` | 0.0011 | 0.0060 | 1.0000 | Stable |
| `order_value_inr` | 0.0017 | 0.0133 | 0.8861 | Stable |
| `items` | 0.0007 | 0.0080 | 0.9996 | Stable |

### Simulated Peak Rain-Surge Stress Test (Alert Verification)

| Feature | PSI | KS Statistic | KS p-value | Drift Status |
| :--- | ---: | ---: | ---: | :--- |
| `rider_load` | 3.7609 | 0.4594 | 0.0000 | **Significant Drift** |
| `distance_km` | 0.1159 | 0.1560 | 0.0000 | **Moderate Drift** |

## 4. Responsible AI: Cross-City Fairness & Error Parity Audit

- **Max ETA MAE Disparity across Cities:** `0.70 min`
- **Max Cancellation False Positive Rate Disparity:** `6.99%`

| City | Orders | ETA MAE (min) | Actual Cancel Rate | Predicted Flag Rate | False Positive Rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Bengaluru | 518 | 3.61 | 6.37% | 16.80% | 14.43% |
| Delhi | 450 | 3.32 | 5.56% | 12.67% | 10.35% |
| Hyderabad | 426 | 3.59 | 6.81% | 15.73% | 11.59% |
| Mumbai | 525 | 3.56 | 5.52% | 20.19% | 17.34% |
| Pune | 473 | 4.02 | 8.67% | 15.43% | 11.57% |
