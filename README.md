# Zomato Order Intelligence — End-to-End ML & GenAI Capstone

An end-to-end Order Intelligence system built in Python for food-delivery operations—covering data auditing, leakage-free tabular modeling, customer segmentation and recommendations, a guardrailed Hybrid RAG support assistant, FastAPI serving, MLOps drift/release gates, and responsible AI governance.

---

## Architecture & Free-Path Design Choices

- **Tabular Models (Part B):** Selected XGBoost Regressor (models/eta_pipeline.joblib) for non-linear delivery ETA prediction (5.009 min test RMSE, 66.04% improvement over baseline) and class-balanced LogisticRegression (models/cancel_pipeline.joblib) tuned at cost-optimal threshold t* = 0.64 (FN = INR 120, FP = INR 15, cutting test cost from INR 13,500 to INR 12,000), benchmarked against a PyTorch MLP challenger (models/cancel_mlp.pt).
- **Customer Intelligence & Recommendations (Part C):** Built K-Means (k=4, Dunn Index 0.1758) RFM & behavioral customer segmentation, Isolation Forest (F1 = 0.9000) vs. Z-Score vs. Tukey 1.5x IQR anomaly detection, and Item-based Collaborative Filtering (models/recommender.joblib, NDCG@5 = 0.0501, RMSE = 1.1762).
- **Zero-Cost Local Hybrid RAG & Triage (Part D):** Built a standalone index builder (scripts/partD_build_index.py -> models/rag_index.joblib) combining sublinear TF-IDF cosine similarity and BM25 lexical scoring via Reciprocal Rank Fusion (RRF, k=60) over 18 ZPOL-* policy documents, paired with a Few-Shot TF-IDF triage classifier (87.86% accuracy), judge rubric (prompts/judge_rubric.txt), out-of-scope evaluation suite (data/oos_questions.json), and split input/output guardrails.
- **Serving & MLOps (Part E):** Built a FastAPI microservice (app/main.py with GET /, GET /info, /health, /predict/eta, /predict/cancel, /recommend/{customer_id}, /support/ask) with PII-redacted JSONL request logging (logs/predictions.jsonl), 3-category release gates (mlops/pipeline_gates.py), standalone PSI/KS drift checks (mlops/drift.py), cross-city fairness slicing, and Docker packaging.

---

## End-to-End Reproduction Commands & Verified Outputs

Run all scripts sequentially from the repository root (PYTHONPATH=.):

1. Part A: PYTHONPATH=. python scripts/partA_clean_and_audit.py -> Clean rows: 11960 | Train: 9568 | Test: 2392
2. Part B (ETA): PYTHONPATH=. python scripts/partB_train_eta.py -> Saved models/eta_pipeline.joblib (0.16 MB) | RMSE improvement: 66.04%
3. Part B (Cancel): PYTHONPATH=. python scripts/partB_train_cancel.py -> Saved models/cancel_pipeline.joblib | Optimal threshold: 0.64 (FN=120, FP=15)
4. Part B (Neural): PYTHONPATH=. python scripts/partB_train_nn.py -> Stage 2 PR-AUC: 0.3170 vs MLP PR-AUC: 0.3122
5. Part C (Intel): PYTHONPATH=. python scripts/partC_customer_intel.py -> Chosen k=4 (Dunn=0.1758) | IsoForest F1=0.9000 | NDCG@5=0.0533 | BaselineRMSE=1.2396 vs CF_RMSE=0.7754
6. Part D (Index): PYTHONPATH=. python scripts/partD_build_index.py -> Built Hybrid RAG index: 18 policy docs -> models/rag_index.joblib
7. Part D (Eval): PYTHONPATH=. python scripts/partD_eval_assistant.py -> Few-shot Acc: 87.86% | Recall@3: 81.25% | MRR: 0.7083 | OOS Refusal: 12/12
8. Part E (Gates): PYTHONPATH=. python mlops/pipeline_gates.py -> All 10 release gates passed! (and --demo-fail blocks constant column)
9. Part E (Audit): PYTHONPATH=. python scripts/partE_mlops_and_fairness.py -> P99 latency: 147.87 ms | Max city ETA MAE gap: 0.70 min
10. Automated Tests: pytest -v -> 7 passed

---

## Key Evaluation Summary

| Component | Model / Method | Primary Metric | Holdout Result |
| :--- | :--- | :--- | :--- |
| **ETA Prediction** | XGBoost Regressor | Test RMSE / Gain | 5.009 min (66.04% improvement) |
| **Cancellation Risk** | Calibrated Logistic Regression | PR-AUC / Cutoff | 0.3194 (t* = 0.64, INR 13,500 -> 12,000) |
| **Neural Challenger** | PyTorch Tabular MLP | Test PR-AUC | 0.3122 (Early stopping epoch 36) |
| **Customer Intel** | K-Means + IsoForest/IQR + Item-CF | Segments / F1 / NDCG@5 | k=4 (Dunn 0.1758) / 0.9000 / 0.0533 (Baseline RMSE 1.2396 vs CF RMSE 0.7754) |
| **Support Triage** | Few-Shot TF-IDF Classifier | Holdout Accuracy | 87.86% |
| **Policy RAG** | Hybrid Dense + BM25 (RRF) | Recall@3 / MRR | 81.25% / 0.7083 |
| **Serving Latency** | FastAPI (TestClient, 100 reqs) | P99 Latency | 147.87 ms (< 150 ms SLA) |
| **Fairness Parity** | 5-City Slice Audit | Max ETA MAE Gap | 0.70 min |

---

## Repository Structure

- app/ : FastAPI service (GET /, /info, /health, /predict/*, /recommend/*, /support/ask)
- data/ : Cleaned datasets, splits, help_center.json, golden_set.json, oos_questions.json
- docs/ : model_card_eta.md, model_card_cancel_risk.md, decisions.md, verification_log.md
- experiments/ : Stage 1 ETA experiment tracking log with SHA-256 hash (experiment_log.csv)
- guardrails/ : input_guard.py, output_guard.py & safety.py (injection, scope & PII redaction)
- mlops/ : pipeline_gates.py (3-category gates + --demo-fail), drift.py & monitoring.py
- models/ : eta_pipeline.joblib, cancel_pipeline.joblib, cancel_threshold.json, rag_index.joblib, recommender.joblib
- prompts/ : rag_answer.txt, judge_rubric.txt, zero-shot & few-shot triage templates
- reports/ : Markdown audit & evaluation reports (Parts A–E)
- scripts/ : Reproducible CLI pipelines for Parts A through E (incl. partD_build_index.py)
- src/ : Core cleaning, feature engineering, customer intel & support assistant modules
- tests/ : Automated pytest suite (7 tests: health, 422 validation, equivalence, guardrails)
- Dockerfile & requirements.txt : Production container & pinned Python dependencies

---

## API Quickstart (Local & Docker)

- Local Server: uvicorn app.main:app --host 0.0.0.0 --port 8000
- Run Tests: pytest -v
- Docker Build & Run: docker build -t zomato-order-intelligence . && docker run -p 8000:8000 zomato-order-intelligence
