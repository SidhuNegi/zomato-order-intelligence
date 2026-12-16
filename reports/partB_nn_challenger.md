# Part B — Stage 3: PyTorch Neural Network Challenger Report

## 1. Architecture & Training Setup

- **Architecture:** `Input(43) -> [Linear(128)-BN-ReLU-Drop(0.3)] -> [Linear(64)-BN-ReLU-Drop(0.25)] -> [Linear(32)-BN-ReLU-Drop(0.15)] -> Linear(1)`
- **Loss & Optimizer:** `BCEWithLogitsLoss(pos_weight)` to counter ~6.5% positive class rate, `AdamW(lr=1e-3, weight_decay=1e-4)`, batch size `128`, early stopping (`patience=8`) on validation PR-AUC.
- **Saved Weights:** `models/cancel_mlp.pt` (`0.077 MB` < 25 MB limit).

## 2. Training Curve Milestones

| Epoch | Train BCE Loss | Val PR-AUC | Val ROC-AUC |
| ---: | ---: | ---: | ---: |
| 1 | 1.2263 | 0.2105 | 0.7795 |
| 7 | 0.9769 | 0.2704 | 0.7903 |
| 13 | 0.9165 | 0.3041 | 0.7880 |
| 19 | 0.8489 | 0.3129 | 0.7750 |
| 25 | 0.8178 | 0.3302 | 0.7867 |
| 31 | 0.7713 | 0.3319 | 0.7775 |
| 36 | 0.7336 | 0.3166 | 0.7825 |

## 3. Head-to-Head Comparison: Classical Winner vs. PyTorch MLP (Test Set)

| Metric | Stage 2 Winner (`Logistic Regression (balanced)`) | Stage 3 Challenger (`PyTorch MLP`) |
| :--- | ---: | ---: |
| **Test PR-AUC** | **0.3170** | **0.3122** |
| **Test ROC-AUC** | 0.8074 | 0.7544 |
| **Optimal Threshold** | 0.680 | 0.725 |
| **F2-Score (at $t^*$)** | 0.4545 | 0.3954 |
| **Precision / Recall** | 0.259 / 0.561 | 0.228 / 0.484 |
| **Brier Score (lower=better)** | 0.1751 | 0.1691 |
| **Total Test Cost (INR)** | **₹25,260** | **₹28,100** |
| **Batch Inference (2,392 rows)** | 14.42 ms | 3.20 ms |
| **Artifact Size** | 0.003 MB | 0.077 MB |

## 4. Production Selection Decision

- **Retained Primary Model:** Classical tabular classifier (`models/cancel_pipeline.joblib`) is kept as the primary serving model, while `models/cancel_mlp.pt` is retained as a shadow challenger.
- **Rationale:** On ~9.5k tabular rows with engineered interaction terms (`dist_x_load`, `value_per_item`) and one-hot categoricals, linear/tree models achieve strong PR-AUC with deterministic sub-millisecond single-row latency, native explainability, and zero PyTorch runtime overhead in the serving container.
