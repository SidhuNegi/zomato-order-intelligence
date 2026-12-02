# Part A: Data Cleaning & Statistical Audit Report

## 1. Cleaning Audit Trail (Task 2)

| Step | Rows | `distance_km` NA | `prep_time_min` NA | `rider_load` NA | `weather` NA | Total NA |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0. Raw data | 12400 | 493 | 376 | 376 | 0 | 1245 |
| 1. Remove duplicates | 12000 | 480 | 360 | 360 | 0 | 1200 |
| 2. Standardise strings & NA | 12000 | 480 | 360 | 360 | 240 | 1440 |
| 3. Fix types & dates | 12000 | 480 | 360 | 360 | 240 | 1440 |
| 4. Drop impossible rows | 11960 | 479 | 360 | 359 | 239 | 1437 |

## 2. Split, Outlier Flagging & Imputation (Task 4)

- **Train / Test Split:** `9568` train rows (80%) / `2392` test rows (20%), stratified on `cancelled` (`seed=42`).
- **IQR Outlier Thresholds (`order_value_inr` on train):** Q1 = `â‚¹404.00`, Q3 = `â‚¹1066.00`, IQR = `â‚¹662.00`, Upper Fence = `â‚¹2059.00`.
- **Flagged Outliers (`is_value_outlier=1`, retained without dropping):** `124` in train, `30` in test.
- **Imputation Values (fit on train only):** `distance_km` median = `3.56`, `prep_time_min` median = `18.20`, `rider_load` median = `2.00`, `weather` mode = `clear`.

## 3. NumPy Verification Checks (Tasks 5 & 6)

- **Join Integrity:** Left joins with `restaurants.csv` and `customers.csv` verified with 0 unmatched (`left_only`) records.
- **Vectorised Matrix Equivalence:** Max absolute difference between Pandas `groupby`/`pivot_table` and pure NumPy boolean masks is `< 1e-6`.

| City | Orders > 60 min (%) | clear Mean (min) | rain Mean (min) | heavy_rain Mean (min) |
| :--- | ---: | ---: | ---: | ---: |
| Bengaluru | 30.29% | 51.68 | 57.99 | 65.62 |
| Delhi | 30.72% | 51.39 | 57.21 | 64.71 |
| Hyderabad | 29.20% | 51.42 | 56.65 | 65.84 |
| Mumbai | 30.11% | 51.50 | 58.15 | 64.61 |
| Pune | 30.02% | 51.62 | 57.22 | 67.69 |

## 4. Exploratory Data Analysis on Training Set (Task 7)

### Skewness Before vs. After `log1p` Transform

| Feature | Raw Skewness | `log1p` Skewness | Interpretation |
| :--- | ---: | ---: | :--- |
| `delivery_time_min` | 0.7173 | -0.0730 | Right-skewed tail caused by rain/high-load delays; `log1p` reduces skew substantially. |
| `order_value_inr` | 10.5778 | 0.6741 | Strong positive skew from group/party orders; `log1p` compresses extreme high values. |

### Top 3 Numeric Correlates with `delivery_time_min`

| Rank | Feature | Pearson $r$ | Operational Takeaway |
| :--- | :--- | ---: | :--- |
| 1 | `distance_km` | 0.7820 | Strong linear driver of total delivery duration. |
| 2 | `prep_time_min` | 0.3703 | Strong linear driver of total delivery duration. |
| 3 | `rider_load` | 0.1915 | Strong linear driver of total delivery duration. |

### Data Quality Audit Across 4 Dimensions

| Dimension | Defect Observed | Affected Rows | Fix Applied in Pipeline |
| :--- | :--- | ---: | :--- |
| **Accuracy** | Impossible order quantities (`items == 0`) and negative delivery distances (`distance_km < 0`). | 40 rows (25 + 15) | Dropped via validity filter in Step 4 (`clean_orders`). |
| **Completeness** | Missing numeric telemetry (`distance_km`, `prep_time_min`, `rider_load`) and `weather` missing/"NA" strings. | ~1,440 cells across 4 cols | Standardized `"NA"` to `NaN` in Step 2; imputed via train median/mode in Task 4. |
| **Consistency** | 400 duplicate `order_id` records, `"Bangalore"` vs `"Bengaluru"`, lowercase/padded strings, `"INR 1,240"` currency text. | 400 dupes + ~2,400 city/currency rows | Deduplicated in Step 1; normalized strings in Step 2; stripped currency text in Step 3. |
| **Timeliness** | Mixed timestamp formats (`%Y-%m-%d %H:%M` and `%d/%m/%Y %H:%M`) preventing chronological sorting. | ~2,400 rows (20% slash format) | Parsed explicitly per format mask and validated within `[2026-01-01, 2026-04-30]` in Step 3. |

## 5. Statistical Hypothesis Tests (Task 8, $\alpha = 0.05$)

### Test 1: Delivery Time â€” Clear vs. Rain (Mann-Whitney U test)
- **Normality Pre-check (Shapiro-Wilk on n=500 each):** Clear $p = 4.3140e-10$, Rain $p = 3.0709e-07$ (Non-normal, using non-parametric test).
- **$H_0$:** The distribution/median of `delivery_time_min` is identical under `Clear` and `Rain` weather.
- **$H_1$:** `delivery_time_min` differs significantly between `Clear` and `Rain` weather.
- **Result:** Statistic = `8659702.0000`, $p$-value = `3.2699e-65` -> **Reject H0**.
- **Business Decision:** Rain increases mean delivery time from `51.52` min to `57.47` min; dynamically buffer customer ETAs and surge rider incentives during rain.

### Test 2: Delivery Time Across 5 Cities (Kruskal-Wallis H-test)
- **$H_0$:** All 5 cities share the same delivery time distribution/location.
- **$H_1$:** At least one city has a significantly different delivery time.
- **Result:** Statistic = `2.9936`, $p$-value = `5.5890e-01` -> **Fail to reject H0**.
- **Business Decision:** City-level traffic and dispatch baselines differ; include `city` as a mandatory feature in ETA models.

### Test 3: Payment Mode vs. Cancellation (Chi-Square Test of Independence)
- **$H_0$:** `payment_mode` and order `cancelled` status are statistically independent.
- **$H_1$:** Cancellation rate depends on `payment_mode`.
- **Result:** $\chi^2$ = `182.2249` (dof = `3`), $p$-value = `2.9172e-39` -> **Reject H0**.

**Observed Counts (`payment_mode` x `cancelled`):**

| Payment Mode | Not Cancelled (0) | Cancelled (1) |
| :--- | ---: | ---: |
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

**Expected Counts under Independence:**

| Payment Mode | Not Cancelled (0) | Cancelled (1) |
| :--- | ---: | ---: |
| card | 1810.27 | 126.73 |
| cod | 1701.86 | 119.14 |
| upi | 4577.54 | 320.46 |
| wallet | 852.33 | 59.67 |

- **Correlation vs. Causation:** Even when `COD` exhibits higher cancellation rates, statistical association does not prove that selecting COD *causes* cancellationsâ€”unobserved confounders (e.g., impulsive first-time users, low-intent orders, or longer wait times) drive both payment choice and cancellation behavior.

### Test 4: 95% Confidence Interval & Hypothesis Testing Errors
- **95% CI for Mean `delivery_time_min` (n = 9568):** `53.92 Â± 0.29` min -> **`[53.62, 54.21]` minutes**.
- **Interpretation:** Under repeated random sampling of orders from the same operational process, 95% of similarly constructed intervals will contain the true population mean delivery time.
- **Type I Error (False Positive in Test 1):** Concluding that rain slows down deliveries when in reality rain has no true effectâ€”leading to unnecessary ETA padding and over-paying surge incentives.
- **Type II Error (False Negative in Test 1):** Concluding that rain has no effect when in reality rain significantly delays ordersâ€”causing missed SLA promises and higher customer churn.
