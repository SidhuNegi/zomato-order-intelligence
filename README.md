# Zomato-like Order Intelligence Platform (Capstone Project)

End-to-end Machine Learning, Customer Intelligence, RAG Support Assistant, and MLOps platform built for quick-commerce food delivery operations.

---

## Part A: Data Dictionary & Dataset Overview

### 1. `data/orders.csv` (Raw: 12,400 rows | Clean: 11,960 rows)

| Column | Raw Dtype | Clean Dtype | Unit / Range / Categories | Raw Missing % | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `order_id` | `object` (str) | `object` (str) | `ORD00001` – `ORD12000` | 0.00% | Unique order identifier; 400 exact duplicate rows removed in Step 1. |
| `customer_id` | `object` (str) | `object` (str) | `CUST0001` – `CUST1800` | 0.00% | Foreign key linking to `customers.csv`. |
| `restaurant_id` | `object` (str) | `object` (str) | `REST001` – `REST240` | 0.00% | Foreign key linking to `restaurants.csv`. |
| `city` | `object` (str) | `object` (str) | `Bengaluru`, `Mumbai`, `Delhi`, `Hyderabad`, `Pune` | 0.00% | Standardized casing/whitespace; `"Bangalore"` mapped to `"Bengaluru"`. |
| `order_ts` | `object` (str) | `datetime64[ns]` | `2026-01-01 00:00` – `2026-04-30 23:59` | 0.00% | Parsed from mixed `%Y-%m-%d %H:%M` (80%) and `%d/%m/%Y %H:%M` (20%) formats. |
| `items` | `int64` | `int64` | Count (`1` – `10`+) | 0.00% | 25 impossible rows with `items == 0` removed in Step 4. |
| `order_value_inr` | `object` (str) | `float64` | INR (`₹50` – `₹15,000`+) | 0.00% | Parsed from `"INR 1,240"` formatted strings; extreme right-tail outliers flagged. |
| `distance_km` | `float64` | `float64` | Kilometers (`> 0` km) | ~2.42% (300 rows) | 15 impossible rows (`distance_km < 0`) removed; missing imputed via train median. |
| `prep_time_min` | `float64` | `float64` | Minutes (`5` – `60` min) | ~2.42% (300 rows) | Kitchen preparation duration; missing values imputed via train median. |
| `rider_load` | `float64` | `float64` | Active orders per rider (`0.0` – `1.0`+) | ~2.42% (300 rows) | Fleet congestion metric at order timestamp; missing imputed via train median. |
| `weather` | `object` (str) | `object` (str) | `Clear`, `Rain`, `Haze` | ~4.35% (540 rows)* | *300 empty cells + ~240 literal `"NA"` strings converted to `NaN`; imputed via train mode. |
| `payment_mode` | `object` (str) | `object` (str) | `UPI`, `Card`, `Wallet`, `COD` | 0.00% | Customer payment method at checkout. |
| `delivery_time_min` | `float64` | `float64` | Minutes (`10` – `150`+ min) | 0.00% | Regression target for Stage 1 ETA prediction. |
| `cancelled` | `int64` | `int64` | Binary (`0` = Completed, `1` = Cancelled) | 0.00% | Imbalanced classification target (~6.53% positive rate) for Stage 2 & 3. |

### 2. Supporting Datasets (`data/`)

* **`data/customers.csv` (1,800 rows):** Customer profile attributes including home city, tenure (`tenure_days`), historical order count, loyalty tier, and diet preference.
* **`data/restaurants.csv` (240 rows):** Partner restaurant metadata including city, cuisine type, average rating, price tier, and baseline preparation speed.
* **`data/interactions.csv` (19,694 rows):** Implicit and explicit customer–restaurant rating/order interaction matrix (`~91.79%` sparsity) for collaborative filtering.
* **`data/anomaly_truth.csv`:** Ground-truth binary labels (`is_anomaly`) identifying injected anomalous orders for evaluating Part C anomaly detection.
* **`data/tickets.csv` (600 rows):** Historical customer support tickets with free-text complaints and ground-truth category labels across 6 triage classes.
* **`data/help_center.json` (18 documents):** Official platform policy and FAQ knowledge base articles indexed into ChromaDB for RAG retrieval.
* **`data/golden_set.json` (16 queries):** Curated evaluation benchmark of support queries with expected answers and source document IDs for RAG grading.