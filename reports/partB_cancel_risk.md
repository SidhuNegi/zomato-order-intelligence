# Part B - Stage 2: Cancellation Risk Classification Report

- **Class Imbalance:** Training cancellation rate = `6.54%` (`scale_pos_weight = 14.28`).

## 1. Five-Approach Imbalance Handling Comparison (5-Fold Stratified CV & Test Set)

| Approach | CV PR-AUC | CV ROC-AUC | Test PR-AUC | Test ROC-AUC | F2 (t=0.5) | Brier Score |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy Stratified Baseline | 0.0651 | 0.4947 | 0.0651 | 0.4953 | 0.0573 | 0.1242 |
| 1. Plain Logistic Regression (unweighted) | 0.2803 | 0.7897 | 0.3277 | 0.8098 | 0.0924 | 0.0522 |
| 2. Logistic Regression (class_weight=balanced) | 0.2654 | 0.7875 | 0.3194 | 0.8096 | 0.4399 | 0.1760 |
| 3. Logistic Regression (In-Fold Oversampling) | 0.2654 | 0.7872 | 0.3209 | 0.8094 | 0.4343 | 0.1764 |
| 4. Random Forest (class_weight=balanced) | 0.2508 | 0.7720 | 0.2722 | 0.7868 | 0.4158 | 0.1226 |
| 5. XGBoost (scale_pos_weight) | 0.2518 | 0.7660 | 0.3147 | 0.7868 | 0.4334 | 0.1377 |

## 2. Interpretable Pruned Decision Tree & Hand-Verified Gini Impurity

- **Pruned Tree (`max_depth=3, min_samples_leaf=25, ccp_alpha=0.0005`):** Test PR-AUC = `0.2071`.
- **Root Split Hand-Verified Gini Impurity (`num__dist_x_load <= 0.9813`):**
  - Parent Gini ($N = 9568$, $p_1 = 0.0654$): `1 - (0.0654^2 + 0.9346^2) = 0.122292`
  - Left Child ($N_L = 8349$): `Gini_L = 0.090145` | Right Child ($N_R = 1219$): `Gini_R = 0.307179`
  - Weighted Child Gini: `0.117796` | **Impurity Reduction ($\Delta G$):** `+0.004495`

```text
|--- num__dist_x_load <= 0.98
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.03
|   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.03
|   |   |   |--- class: 1
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__order_value_inr <= -0.10
|   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  -0.10
|   |   |   |--- class: 1
|--- num__dist_x_load >  0.98
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__dist_x_load <= 1.81
|   |   |   |--- class: 1
|   |   |--- num__dist_x_load >  1.81
|   |   |   |--- class: 1
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- class: 1
```

## 3. Business Cost Threshold Optimization

- **Cost Assumptions:** False Positive (unnecessary retention coupon) = `INR 15` | False Negative (missed cancellation) = `INR 120` (`8.0x` asymmetric penalty).
- **Optimal OOF Threshold ($t^*$):** `0.640` (selected on out-of-fold train predictions via clean `0.05 -> 0.95, step=0.01` grid).

| Operating Point | Threshold | TP | FP | FN | Precision | Recall | F2-Score | Total Test Cost (INR) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Default Cutoff | 0.500 | 115 | 564 | 42 | 0.169 | 0.732 | 0.440 | INR 13,500 |
| **Cost-Optimal Cutoff** | **0.640** | **94** | **296** | **63** | **0.241** | **0.599** | **0.462** | **INR 12,000** |

### Threshold Sweep Summary (Train OOF, `0.05 -> 0.95` Deduplicated Grid)

| Threshold | TP | FP | FN | Precision | Recall | Cost / Order (INR) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.05 | 623 | 8716 | 3 | 0.067 | 0.995 | INR 13.70 |
| 0.10 | 618 | 8013 | 8 | 0.072 | 0.987 | INR 12.66 |
| 0.20 | 592 | 6293 | 34 | 0.086 | 0.946 | INR 10.29 |
| 0.30 | 548 | 4699 | 78 | 0.104 | 0.875 | INR 8.35 |
| 0.40 | 494 | 3412 | 132 | 0.126 | 0.789 | INR 7.00 |
| 0.50 | 428 | 2345 | 198 | 0.154 | 0.684 | INR 6.16 |
| 0.60 | 367 | 1508 | 259 | 0.196 | 0.586 | INR 5.61 |
| 0.70 | 279 | 840 | 347 | 0.249 | 0.446 | INR 5.67 |
| 0.80 | 175 | 381 | 451 | 0.315 | 0.280 | INR 6.25 |
| 0.90 | 86 | 99 | 540 | 0.465 | 0.137 | INR 6.93 |
| 0.95 | 26 | 34 | 600 | 0.433 | 0.042 | INR 7.58 |

## 4. SHAP Explainability: Additivity Check & 3-Order Breakdown

- **SHAP Additivity Assertion (`n = 2392` test orders):** `max |base_value + sum(SHAP) - decision_function| = 9.33e-15 < 1e-4` (**PASS**).

| Case | Order ID | Predicted Risk | Top-3 Feature SHAP Contributions (Log-Odds) | Plain-Language Explanation |
| :--- | :--- | ---: | :--- | :--- |
| **Highest-Risk Test Order** | `108498` | 98.40% | `num__distance_km` (+2.231), `cat__payment_mode_cod` (+0.781), `cat__weather_heavy_rain` (+0.650) | Order `108498` (predicted risk `98.4%`, actual `cancelled=1`) had its log-odds primarily elevated by `num__distance_km` alongside `cat__payment_mode_cod` (+0.781), `cat__weather_heavy_rain` (+0.650). |
| **Median-Risk Test Order** | `104327` | 32.85% | `cat__payment_mode_cod` (+0.781), `num__distance_km` (-0.575), `num__avg_prep_min` (-0.562) | Order `104327` (predicted risk `32.8%`, actual `cancelled=0`) had its log-odds primarily elevated by `cat__payment_mode_cod` alongside `num__distance_km` (-0.575), `num__avg_prep_min` (-0.562). |
| **Lowest-Risk Test Order** | `107441` | 0.75% | `num__order_value_inr` (-19.930), `num__value_per_item` (+9.286), `num__items` (+7.054) | Order `107441` (predicted risk `0.8%`, actual `cancelled=0`) had its log-odds primarily suppressed by `num__order_value_inr` alongside `num__value_per_item` (+9.286), `num__items` (+7.054). |

## 5. Probability Calibration Check (Quantile Bins on Test Set)

| Quantile Bin | Mean Predicted Prob | Observed Cancel Rate |
| ---: | ---: | ---: |
| Bin 1 | 0.1005 | 0.0146 |
| Bin 2 | 0.2092 | 0.0209 |
| Bin 3 | 0.3293 | 0.0209 |
| Bin 4 | 0.4867 | 0.0607 |
| Bin 5 | 0.7513 | 0.2109 |

## 6. Top 10 Cancellation Drivers (Permutation Importance, PR-AUC Drop)

| Rank | Feature | Mean Impact | Direction |
| :--- | :--- | ---: | :--- |
| 1 | `items` | 0.1318 | Predictive driver |
| 2 | `distance_km` | 0.1136 | Predictive driver |
| 3 | `rider_load` | 0.1079 | Predictive driver |
| 4 | `payment_mode` | 0.0996 | Predictive driver |
| 5 | `value_per_item` | 0.0962 | Predictive driver |
| 6 | `order_value_inr` | 0.0864 | Predictive driver |
| 7 | `weather` | 0.0368 | Predictive driver |
| 8 | `promo_used` | 0.0332 | Predictive driver |
| 9 | `prep_time_min` | 0.0065 | Predictive driver |
| 10 | `is_weekend` | 0.0056 | Predictive driver |

**Saved Artifact:** `models/cancel_pipeline.joblib` (`0.00 MB` < 25 MB limit, winner: `Logistic Regression (balanced)`).
