# Model Card: Order Cancellation Risk Classifier

## 1. Model Overview & Intended Use
- **Artifact:** `models/cancel_pipeline.joblib` (`LogisticRegression(class_weight="balanced")`) paired with calibrated threshold `models/cancel_threshold.json` ($t^* = 0.64$).
- **Cost-Sensitive Optimization:** Tuned on validation split using business cost matrix **FN (missed cancellation) = ?120** vs. **FP (unnecessary retention nudge) = ?15**, lowering holdout test cost from `?13,500` (at default `0.50`) to `?12,000`.
- **Overall Holdout Metrics:** PR-AUC `0.3194` (vs. random baseline `0.0651`), ROC-AUC `0.8096`.

## 2. Performance by Geographic Segment (Holdout Test Split)

| City Segment | Holdout Orders ($n$) | Actual Cancel Rate | PR-AUC | False Positive Intervention Rate |
| :--- | :---: | :---: | :---: | :---: |
| Bengaluru | 518 | 6.37% | 0.2268 | 13.51% |
| Delhi | 450 | 5.56% | 0.3272 | 9.78% |
| Hyderabad | 426 | 6.81% | 0.4493 | 10.80% |
| Mumbai | 525 | 5.52% | 0.2914 | 16.38% |
| Pune | 473 | 8.67% | 0.4344 | 10.57% |

## 3. Ethical Considerations & Guardrails
- **Non-Punitive Intervention Policy:** High risk scores (`cancel_prob >= 0.64`) are strictly restricted to supportive actions (proactive ETA transparency, priority dispatch checks, or small retention vouchers).
- **Payment Mode Neutrality:** Model outputs must never be used to disable Cash-on-Delivery (COD) or restrict account access for specific user segments.

## 4. Limitations & Failure Modes
- Class imbalance (`~6.5%` positive cancellation rate) means probability calibration can drift during festival surge windows; requires weekly PSI monitoring (`mlops/monitoring.py`).
