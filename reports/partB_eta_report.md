# Part B — Stage 1: Delivery Time (ETA) Regression Report

## 1. Model Comparison (5-Fold CV & Holdout Test Set)

| Model | CV RMSE (min) | CV MAE (min) | Test RMSE (min) | Test MAE (min) | Test $R^2$ | Within ±5 min (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy Mean Baseline | 14.555 | 11.447 | 14.750 | 11.362 | -0.0001 | 28.0% |
| Linear Regression | 4.905 | 3.685 | 5.085 | 3.698 | 0.8811 | 74.4% |
| Ridge Regression (alpha=10) | 4.905 | 3.685 | 5.084 | 3.698 | 0.8812 | 74.5% |
| Random Forest | 5.346 | 4.012 | 5.431 | 3.957 | 0.8644 | 71.2% |
| Gradient Boosting | 4.950 | 3.723 | 5.033 | 3.652 | 0.8836 | 75.9% |
| XGBoost Regressor | 4.952 | 3.713 | 5.035 | 3.644 | 0.8834 | 75.3% |

## 2. Winning Model & Target Verification

- **Selected Production Model:** `Gradient Boosting` saved to `models/eta_model.joblib` (`0.14 MB` < 25 MB limit).
- **Baseline vs. Best RMSE:** Reduced from `14.750` min to `5.033` min (**`65.88%` reduction**, exceeding the `>= 30%` requirement).

## 3. Slice Error Analysis by Weather Condition (Test Set)

| Weather | Orders | MAE (min) | RMSE (min) |
| :--- | ---: | ---: | ---: |
| clear | 1670 | 3.58 | 5.00 |
| heavy_rain | 184 | 3.69 | 4.67 |
| rain | 492 | 3.80 | 5.20 |

## 4. Top 10 Feature Importances

| Rank | Feature | Importance |
| :--- | :--- | ---: |
| 1 | `num__distance_km` | 0.6284 |
| 2 | `num__prep_time_min` | 0.1449 |
| 3 | `num__dist_x_load` | 0.0804 |
| 4 | `cat__weather_clear` | 0.0548 |
| 5 | `cat__weather_heavy_rain` | 0.0344 |
| 6 | `num__is_dinner_peak` | 0.0225 |
| 7 | `num__avg_prep_min` | 0.0116 |
| 8 | `num__order_hour` | 0.0070 |
| 9 | `num__rider_load` | 0.0027 |
| 10 | `num__avg_order_value_inr` | 0.0018 |
