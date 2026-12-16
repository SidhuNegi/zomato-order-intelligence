# Part B — Stage 2: Cancellation Risk Classification Report

- **Class Imbalance:** Training cancellation rate = `6.54%` (`scale_pos_weight = 14.28`).

## 1. Model Comparison (5-Fold Stratified CV & Holdout Test Set)

| Model | CV PR-AUC | CV ROC-AUC | Test PR-AUC | Test ROC-AUC | F2 (t=0.5) | Brier Score |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy Stratified Baseline | 0.0651 | 0.4947 | 0.0651 | 0.4953 | 0.0573 | 0.1242 |
| Logistic Regression (balanced) | 0.2654 | 0.7875 | 0.3194 | 0.8096 | 0.4399 | 0.1760 |
| Random Forest (balanced) | 0.2508 | 0.7720 | 0.2722 | 0.7868 | 0.4158 | 0.1226 |
| XGBoost (scale_pos_weight) | 0.2518 | 0.7660 | 0.3003 | 0.7827 | 0.4270 | 0.1385 |

## 2. Business Cost Threshold Optimization

- **Cost Assumptions:** False Positive (unnecessary coupon/intervention) = `₹40` | False Negative (missed cancellation) = `₹220` (5.5x asymmetric penalty).
- **Optimal OOF Threshold ($t^*$):** `0.680` (selected on out-of-fold train predictions to prevent test leakage).

| Operating Point | Threshold | TP | FP | FN | Precision | Recall | F2-Score | Total Test Cost (INR) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Default Cutoff | 0.500 | 115 | 553 | 42 | 0.172 | 0.732 | 0.444 | ₹31,360 |
| **Cost-Optimal Cutoff** | **0.680** | **88** | **252** | **69** | **0.259** | **0.561** | **0.455** | **₹25,260** |

### Threshold Sweep Summary (Train OOF)

| Threshold | TP | FP | FN | Precision | Recall | Cost / Order (INR) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.10 | 618 | 8097 | 8 | 0.071 | 0.987 | ₹34.03 |
| 0.10 | 618 | 8013 | 8 | 0.072 | 0.987 | ₹33.68 |
| 0.20 | 592 | 6374 | 34 | 0.085 | 0.946 | ₹27.43 |
| 0.20 | 592 | 6293 | 34 | 0.086 | 0.946 | ₹27.09 |
| 0.21 | 591 | 6222 | 35 | 0.087 | 0.944 | ₹26.82 |
| 0.29 | 552 | 4760 | 74 | 0.104 | 0.882 | ₹21.60 |
| 0.30 | 548 | 4699 | 78 | 0.104 | 0.875 | ₹21.44 |
| 0.30 | 547 | 4630 | 79 | 0.106 | 0.874 | ₹21.17 |
| 0.40 | 505 | 3468 | 121 | 0.127 | 0.807 | ₹17.28 |
| 0.40 | 494 | 3412 | 132 | 0.126 | 0.789 | ₹17.30 |
| 0.40 | 490 | 3357 | 136 | 0.127 | 0.783 | ₹17.16 |
| 0.49 | 432 | 2399 | 194 | 0.153 | 0.690 | ₹14.49 |
| 0.50 | 428 | 2345 | 198 | 0.154 | 0.684 | ₹14.36 |
| 0.51 | 422 | 2294 | 204 | 0.155 | 0.674 | ₹14.28 |
| 0.60 | 370 | 1544 | 256 | 0.193 | 0.591 | ₹12.34 |
| 0.60 | 367 | 1508 | 259 | 0.196 | 0.586 | ₹12.26 |
| 0.70 | 288 | 867 | 338 | 0.249 | 0.460 | ₹11.40 |
| 0.70 | 279 | 840 | 347 | 0.249 | 0.446 | ₹11.49 |
| 0.71 | 272 | 806 | 354 | 0.252 | 0.435 | ₹11.51 |
| 0.80 | 180 | 404 | 446 | 0.308 | 0.288 | ₹11.94 |
| 0.80 | 175 | 381 | 451 | 0.315 | 0.280 | ₹11.96 |
| 0.81 | 169 | 359 | 457 | 0.320 | 0.270 | ₹12.01 |
| 0.90 | 90 | 109 | 536 | 0.452 | 0.144 | ₹12.78 |
| 0.90 | 86 | 99 | 540 | 0.465 | 0.137 | ₹12.83 |

## 3. Probability Calibration Check (Quantile Bins on Test Set)

| Quantile Bin | Mean Predicted Prob | Observed Cancel Rate |
| ---: | ---: | ---: |
| Bin 1 | 0.0939 | 0.0146 |
| Bin 2 | 0.2005 | 0.0146 |
| Bin 3 | 0.3236 | 0.0272 |
| Bin 4 | 0.4824 | 0.0649 |
| Bin 5 | 0.7564 | 0.2067 |

## 4. Top 10 Cancellation Drivers (Permutation Importance (PR-AUC drop))

| Rank | Feature | Mean Impact | Direction |
| :--- | :--- | ---: | :--- |
| 1 | `items` | 0.1279 | Predictive driver |
| 2 | `distance_km` | 0.1213 | Predictive driver |
| 3 | `rider_load` | 0.1057 | Predictive driver |
| 4 | `payment_mode` | 0.0980 | Predictive driver |
| 5 | `value_per_item` | 0.0879 | Predictive driver |
| 6 | `order_value_inr` | 0.0830 | Predictive driver |
| 7 | `weather` | 0.0359 | Predictive driver |
| 8 | `promo_used` | 0.0274 | Predictive driver |
| 9 | `prep_time_min` | 0.0083 | Predictive driver |
| 10 | `is_weekend` | 0.0059 | Predictive driver |

**Saved Artifact:** `models/cancel_pipeline.joblib` (`0.00 MB` < 25 MB limit, winner: `Logistic Regression (balanced)`).
