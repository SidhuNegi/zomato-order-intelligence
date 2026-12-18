# Part B - Stage 2: Cancellation Risk Classification Report

- **Class Imbalance:** Training cancellation rate = `6.54%` (`scale_pos_weight = 14.28`).

## 1. Five-Approach Imbalance Handling Comparison (5-Fold Stratified CV & Test Set)

| Approach | CV PR-AUC | CV ROC-AUC | Test PR-AUC | Test ROC-AUC | F2 (t=0.5) | Brier Score |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy Stratified Baseline | 0.0651 | 0.4947 | 0.0651 | 0.4953 | 0.0573 | 0.1242 |
| 1. Plain Logistic Regression (unweighted) | 0.2808 | 0.7901 | 0.3282 | 0.8098 | 0.0924 | 0.0522 |
| 2. Logistic Regression (class_weight=balanced) | 0.2652 | 0.7876 | 0.3195 | 0.8096 | 0.4399 | 0.1760 |
| 3. Logistic Regression (In-Fold Oversampling) | 0.2654 | 0.7876 | 0.3196 | 0.8098 | 0.4403 | 0.1760 |
| 4. Random Forest (class_weight=balanced) | 0.2467 | 0.7762 | 0.2794 | 0.7935 | 0.4197 | 0.1209 |
| 5. XGBoost (scale_pos_weight) | 0.2493 | 0.7673 | 0.3178 | 0.7876 | 0.4315 | 0.1381 |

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

- **Hand-Verified P/R/F1 Assertion (at `t*`):** `P=0.2486`, `R=0.5732`, `F1=0.3468` (matches `sklearn` within `< 1e-9`, **PASS**).
- **Cost Assumptions:** False Positive (unnecessary retention coupon) = `INR 15` | False Negative (missed cancellation) = `INR 120` (`8.0x` asymmetric penalty).
- **Optimal OOF Threshold ($t^*$):** `0.660` (selected on out-of-fold train predictions via clean `0.05 -> 0.95, step=0.01` grid).

| Operating Point | Threshold | TP | FP | FN | Precision | Recall | F2-Score | Total Test Cost (INR) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Default Cutoff | 0.500 | 115 | 564 | 42 | 0.169 | 0.732 | 0.440 | INR 13,500 |
| **Cost-Optimal Cutoff** | **0.660** | **90** | **272** | **67** | **0.249** | **0.573** | **0.455** | **INR 12,120** |

### Threshold Sweep Summary (Train OOF, `0.05 -> 0.95` Deduplicated Grid)

| Threshold | TP | FP | FN | Precision | Recall | Cost / Order (INR) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.05 | 623 | 8717 | 3 | 0.067 | 0.995 | INR 13.70 |
| 0.10 | 618 | 8016 | 8 | 0.072 | 0.987 | INR 12.67 |
| 0.20 | 592 | 6299 | 34 | 0.086 | 0.946 | INR 10.30 |
| 0.30 | 549 | 4697 | 77 | 0.105 | 0.877 | INR 8.33 |
| 0.40 | 494 | 3409 | 132 | 0.127 | 0.789 | INR 7.00 |
| 0.50 | 429 | 2350 | 197 | 0.154 | 0.685 | INR 6.15 |
| 0.60 | 367 | 1509 | 259 | 0.196 | 0.586 | INR 5.61 |
| 0.70 | 279 | 837 | 347 | 0.250 | 0.446 | INR 5.66 |
| 0.80 | 175 | 380 | 451 | 0.315 | 0.280 | INR 6.25 |
| 0.90 | 86 | 99 | 540 | 0.465 | 0.137 | INR 6.93 |
| 0.95 | 25 | 33 | 601 | 0.431 | 0.040 | INR 7.59 |

## 4. SHAP Explainability: Additivity Check & 3-Order Breakdown

- **SHAP Additivity Assertion (`n = 2392` test orders):** `max |base_value + sum(SHAP) - decision_function| = 5.33e-15 < 1e-4` (**PASS**).

| Case | Order ID | Predicted Risk | Top-3 Feature SHAP Contributions (Log-Odds) | Plain-Language Explanation |
| :--- | :--- | ---: | :--- | :--- |
| **Highest-Risk Test Order** | `108498` | 98.39% | `num__distance_km` (+2.234), `cat__weather_heavy_rain` (+1.010), `cat__payment_mode_cod` (+1.008) | Order `108498` (predicted risk `98.4%`, actual `cancelled=1`) had its log-odds primarily elevated by `num__distance_km` alongside `cat__weather_heavy_rain` (+1.010), `cat__payment_mode_cod` (+1.008). |
| **Median-Risk Test Order** | `104588` | 32.82% | `num__distance_km` (-0.274), `num__day_of_week` (+0.263), `num__avg_prep_min` (+0.254) | Order `104588` (predicted risk `32.8%`, actual `cancelled=0`) had its log-odds primarily suppressed by `num__distance_km` alongside `num__day_of_week` (+0.263), `num__avg_prep_min` (+0.254). |
| **Lowest-Risk Test Order** | `107441` | 0.76% | `num__order_value_inr` (-19.916), `num__value_per_item` (+9.292), `num__items` (+7.043) | Order `107441` (predicted risk `0.8%`, actual `cancelled=0`) had its log-odds primarily suppressed by `num__order_value_inr` alongside `num__value_per_item` (+9.292), `num__items` (+7.043). |

## 5. Probability Calibration Check (Quantile Bins on Test Set)

| Quantile Bin | Mean Predicted Prob | Observed Cancel Rate |
| ---: | ---: | ---: |
| Bin 1 | 0.1006 | 0.0146 |
| Bin 2 | 0.2093 | 0.0209 |
| Bin 3 | 0.3293 | 0.0230 |
| Bin 4 | 0.4867 | 0.0586 |
| Bin 5 | 0.7511 | 0.2109 |

## 6. Top 10 Cancellation Drivers (Permutation Importance, PR-AUC Drop)

| Rank | Feature | Mean Impact | Direction |
| :--- | :--- | ---: | :--- |
| 1 | `items` | 0.1319 | Predictive driver |
| 2 | `distance_km` | 0.1142 | Predictive driver |
| 3 | `rider_load` | 0.1084 | Predictive driver |
| 4 | `payment_mode` | 0.1000 | Predictive driver |
| 5 | `value_per_item` | 0.0965 | Predictive driver |
| 6 | `order_value_inr` | 0.0866 | Predictive driver |
| 7 | `weather` | 0.0367 | Predictive driver |
| 8 | `promo_used` | 0.0332 | Predictive driver |
| 9 | `prep_time_min` | 0.0067 | Predictive driver |
| 10 | `is_weekend` | 0.0058 | Predictive driver |

**Saved Artifact:** `models/cancel_pipeline.joblib` (`0.00 MB` < 25 MB limit, winner: `Logistic Regression (balanced)`).


## 7. Task 10 Leakage Audit Demo (`refund_issued` & `delivery_time_min`)

| Feature Set | Test ROC-AUC | Test PR-AUC | Verdict |
| :--- | ---: | ---: | :--- |
| **With Leaky Features (`refund_issued`, `delivery_time_min`)** | **0.9983** | **0.9657** | Artificially inflated (post-outcome target leakage) |
| Clean Dispatch-Time Features (Production) | 0.8096 | 0.3195 | Realistic, deployable performance |

Both `refund_issued` and `delivery_time_min` are recorded only *after* an order resolves and are therefore excluded from `build_feature_frame()`.

## 8. XGBoost `shap.TreeExplainer` Verification & 3-Order Breakdown

- **Additivity Assertion (`n = 2392` test orders):** `max |expected_value + sum(SHAP) - raw_margin| = 2.13e-06 < 1e-4` (**PASS**).

| Case | Order ID | XGB Predicted Risk | Top-3 `TreeExplainer` SHAP Contributions (Log-Odds) |
| :--- | :--- | ---: | :--- |
| **Highest-Risk Test Order** | `110762` | 93.58% | `num__dist_x_load` (+0.859), `cat__payment_mode_cod` (+0.605), `num__order_value_inr` (+0.591) |
| **Median-Risk Test Order** | `111227` | 24.94% | `cat__payment_mode_cod` (-0.396), `cat__weather_heavy_rain` (-0.157), `num__late_night_share` (-0.131) |
| **Lowest-Risk Test Order** | `108067` | 1.19% | `num__dist_x_load` (-1.067), `num__order_value_inr` (-0.816), `num__prep_time_min_was_missing` (-0.579) |

### Global Top-5 Features by Mean `|SHAP|` Value (`XGBoost` `TreeExplainer`)

| Rank | Feature | Mean `|SHAP|` (Log-Odds) |
| ---: | :--- | ---: |
| 1 | `num__dist_x_load` | 0.4210 |
| 2 | `cat__payment_mode_cod` | 0.4063 |
| 3 | `num__order_value_inr` | 0.4051 |
| 4 | `num__distance_km` | 0.2271 |
| 5 | `num__promo_used` | 0.2191 |
