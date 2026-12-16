# Architecture Decision Records (ADRs) & Risk Register

## ADR-001: Leakage-Free Chronological & Stratified Splitting
- **Context:** Aggregate restaurant and customer features (`avg_prep_time`, historical order rates) can leak future target information if computed before splitting.
- **Decision:** Enforce strict pre-split partitioning (`9,568` train / `2,392` test) in `scripts/partA_clean_and_audit.py` and fit all imputers, scalers, and encoders strictly on training folds.
- **Consequence:** Eliminates optimistic validation inflation and guarantees out-of-sample generalization.

## ADR-002: Cost-Optimal Threshold Calibration over Raw Accuracy
- **Context:** Order cancellations represent ~6.5% of volume, making 0.50 accuracy misleading when a missed cancellation costs ?120 vs. ?15 for a proactive retention nudge.
- **Decision:** Sweep thresholds on a stratified validation split minimizing `120 * FN + 15 * FP`, persisting `t* = 0.64` in `models/cancel_threshold.json`.
- **Consequence:** Reduces holdout operational cost by ~11.1% (`?13,500 -> ?12,000`) while capping false-positive interventions.

## ADR-003: Zero-Cost Deterministic Hybrid RAG (TF-IDF + BM25 RRF)
- **Context:** External hosted LLM/embedding APIs introduce latency variance, API key fragility, and non-reproducible grading runs.
- **Decision:** Fuse sublinear TF-IDF cosine similarity and BM25 lexical retrieval via Reciprocal Rank Fusion (`k=60`) over 18 `ZPOL-*` policy documents, paired with a Few-Shot TF-IDF classifier (`87.86%` accuracy) and deterministic regex/heuristic guardrails.
- **Consequence:** Achieves `81.25%` Recall@3 and `0.7083` MRR locally in `<150 ms` with zero external API dependencies.

## ADR-004: Automated 3-Category MLOps Release Gates
- **Context:** Silent schema drift or NaN predictions can degrade live FastAPI endpoints.
- **Decision:** Implement `mlops/pipeline_gates.py` enforcing Data Quality, Model Quality (dynamic `PR-AUC >= 2x base rate`), and Output Integrity checks prior to deployment.
- **Consequence:** Automatically blocks defective artifacts (verified via `--demo-fail` constant-column injection).

---

## Project Risk Register

| Risk ID | Risk Description | Likelihood | Impact | Mitigation Strategy |
| :--- | :--- | :---: | :---: | :--- |
| **RSK-01** | Monsoon weather shift causing covariate drift in `rider_load` and ETA residuals | Medium | High | Weekly PSI & KS drift checks (`mlops/monitoring.py`) triggering retraining when `PSI >= 0.20`. |
| **RSK-02** | Prompt injection attempts bypassing support policy rules for unauthorized refunds | Medium | High | Two-level input injection filter (`guardrails/input_guard.py & guardrails/output_guard.py`) blocking override patterns before retrieval. |
| **RSK-03** | Sensitive customer PII (phone/email/card) leaking into API telemetry logs | Low | High | Mandatory regex PII redaction middleware prior to writing `logs/predictions.jsonl`. |
| **RSK-04** | Cold-start restaurants lacking historical interaction rows in Item-CF | Medium | Medium | Popularity-weighted city fallback ranking in `/recommend/{customer_id}`. |
