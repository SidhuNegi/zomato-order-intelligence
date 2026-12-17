# Part B - Stage 3: PyTorch Neural Network Challenger Report

## 1. Architecture & Training Setup

- **Architecture:** `Input(38) -> [Linear(64)-BN-ReLU] -> [Linear(32)-BN-ReLU] -> Linear(1)` (He initialization, no BatchNorm on output).
- **Trainable Parameter Verification:** `4801` parameters (`sum(p.numel())` == formula `4801`, **PASS**).
- **Loss, Optimizer & Schedule:** `BCEWithLogitsLoss(pos_weight)`, `AdamW(lr=1e-3, weight_decay=1e-4)`, `ReduceLROnPlateau(factor=0.5, patience=3)`, `DataLoader(batch_size=256)`, early stopping (`patience=8`, cap `60` epochs).
- **Checkpoint Verification:** Saved to `models/cancel_mlp.pt` (`0.024 MB` < 25 MB) | reload `max |logit diff| = 0.00e+00 < 1e-6` (**PASS**).

## 2. Training Curve Milestones (with Learning Rate)

| Epoch | Train BCE Loss | Val PR-AUC | Val ROC-AUC | Learning Rate |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.2584 | 0.1920 | 0.7431 | 0.001000 |
| 2 | 1.1311 | 0.2356 | 0.7712 | 0.001000 |
| 3 | 1.0716 | 0.2617 | 0.7833 | 0.001000 |
| 4 | 1.0393 | 0.2753 | 0.7900 | 0.001000 |
| 5 | 1.0075 | 0.2858 | 0.7930 | 0.001000 |
| 6 | 0.9861 | 0.2912 | 0.7979 | 0.001000 |
| 7 | 0.9620 | 0.2965 | 0.7982 | 0.001000 |
| 8 | 0.9406 | 0.3022 | 0.7954 | 0.001000 |
| 9 | 0.9212 | 0.3049 | 0.7990 | 0.001000 |
| 10 | 0.8973 | 0.3020 | 0.7954 | 0.001000 |
| 15 | 0.8211 | 0.2997 | 0.7930 | 0.000500 |

## 3. Head-to-Head Comparison: Stage 2 Winner vs. Stage 3 PyTorch MLP (Test Set)

| Metric | Stage 2 Winner (`Logistic Regression (balanced)`) | Stage 3 Challenger (`PyTorch MLP`) |
| :--- | ---: | ---: |
| **Test PR-AUC** | **0.3195** | **0.2780** |
| **Test ROC-AUC** | 0.8096 | 0.7834 |
| **Optimal Threshold** | 0.660 | 0.630 |
| **F2-Score (at t*)** | 0.4545 | 0.4074 |
| **Precision / Recall** | 0.249 / 0.573 | 0.221 / 0.516 |
| **Brier Score (lower=better)** | 0.1760 | 0.1718 |
| **Total Test Cost (INR)** | **INR 12,120** | **INR 13,395** |
| **Batch Inference (2392 rows)** | 22.33 ms | 23.42 ms |
| **Artifact Size** | 0.003 MB | 0.024 MB |

## 4. Production Recommendation

Retain the Stage 2 `Logistic Regression (balanced)` pipeline (`models/cancel_pipeline.joblib`) as the primary production model and keep `models/cancel_mlp.pt` as a shadow challenger. On tabular order features, the linear baseline delivers equal or stronger PR-AUC, simpler SHAP explainability, tiny artifact size (`0.003 MB`), and lower serving complexity without requiring a PyTorch runtime in the FastAPI container.
