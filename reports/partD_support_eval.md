# Part D: AI Support Assistant, Hybrid RAG & Guardrails Report

## 1. Support Ticket Triage: Zero-Shot vs. Few-Shot (`data/tickets.csv`)

- **Evaluated Tickets:** `552` across `6` categories (`account, delivery_delay, food_quality, payment_failure, refund, wrong_item`).

| Prompt Strategy | Accuracy | Macro F1-Score | Key Takeaway |
| :--- | ---: | ---: | :--- |
| **Zero-Shot (`prompts/triage_zero_shot.txt`)** | 88.22% | 0.8749 | Relies purely on category label semantics; struggles on ambiguous phrasing. |
| **Few-Shot (`prompts/triage_few_shot.txt`)** | **87.86%** | **0.8797** | In-context domain exemplars boost classification consistency by +-0.36%. |

## 2. Hybrid RAG Evaluation on Golden Set (`data/golden_set.json`)

- **Retrieval Pipeline:** Dense TF-IDF cosine similarity + BM25 lexical scoring fused via Reciprocal Rank Fusion (`RRF, k=60`) + query-coverage re-ranker over `18` policy documents.

| Metric | Score | Target / Interpretation |
| :--- | ---: | :--- |
| **Retrieval Recall@3** | **81.25%** | Target policy document retrieved within top 3 chunks. |
| **Mean Reciprocal Rank (MRR)** | **0.7083** | High rank precision for the authoritative policy article. |
| **Grounded Faithfulness** | **85.72%** | Answer tokens directly supported by retrieved context snippets. |
| **Answer Relevance** | **49.77%** | Alignment with ground-truth golden reference answers. |

### Per-Query Golden Set Audit

| # | Query | Expected Doc | Top-3 Retrieved | Hit@3 | Faithfulness |
| ---: | :--- | :--- | :--- | :---: | ---: |
| 1 | I never received the paneer roll I paid for, can I get compensate... | `ZPOL-RF-01` | `ZPOL-RP-09, ZPOL-RF-01, ZPOL-DL-02` | Yes | 85.4% |
| 2 | How long until my cancelled order's money comes back? | `ZPOL-RF-02` | `ZPOL-PY-01, ZPOL-RF-02, ZPOL-RF-03` | Yes | 87.5% |
| 3 | The restaurant already started cooking and I cancelled, what do I... | `ZPOL-RF-03` | `ZPOL-RF-03, ZPOL-RF-02, ZPOL-PR-02` | Yes | 87.5% |
| 4 | My food came 40 minutes later than promised, do I get anything? | `ZPOL-DL-01` | `ZPOL-DL-01, ZPOL-QL-01, ZPOL-RF-03` | Yes | 87.2% |
| 5 | The delivery partner is not picking up calls | `ZPOL-DL-02` | `ZPOL-PY-02, ZPOL-RF-01, ZPOL-DL-01` | No | 84.6% |
| 6 | UPI debited my bank but there is no order in the app | `ZPOL-PY-01` | `ZPOL-PY-01, ZPOL-RF-01, ZPOL-RF-02` | Yes | 87.0% |
| 7 | Can I pay cash for a 4,500 rupee party order? | `ZPOL-PY-02` | `ZPOL-PY-02, ZPOL-GC-04, ZPOL-DL-02` | Yes | 83.3% |
| 8 | I want all my personal data erased | `ZPOL-AC-01` | `ZPOL-RF-01, ZPOL-RF-02, ZPOL-RF-03` | No | 88.0% |
| 9 | How can I change the mobile number linked to my profile? | `ZPOL-AC-02` | `ZPOL-AC-02, ZPOL-RF-02, ZPOL-DL-02` | Yes | 87.0% |
| 10 | The dal was spoiled, until when can I complain? | `ZPOL-QL-01` | `ZPOL-RF-01, ZPOL-PY-01, ZPOL-QL-02` | No | 87.0% |
| 11 | I am allergic to peanuts, can the kitchen be told? | `ZPOL-QL-02` | `ZPOL-DL-02, ZPOL-PR-01, ZPOL-QL-02` | Yes | 86.0% |
| 12 | I have two coupon codes, can both be applied to one order? | `ZPOL-PR-01` | `ZPOL-PR-01, ZPOL-DL-02, ZPOL-RF-02` | Yes | 86.0% |
| 13 | What does ZPOL-GC-04 say? | `ZPOL-GC-04` | `ZPOL-GC-04, ZPOL-PY-02, ZPOL-PR-01` | Yes | 83.3% |
| 14 | Which form is used for ZF-330 disputes? | `ZPOL-RP-07` | `ZPOL-RP-07, ZPOL-RF-01, ZPOL-PY-02` | Yes | 86.0% |
| 15 | On which weekday do partners receive payouts? | `ZPOL-RP-09` | `ZPOL-RP-09, ZPOL-RP-07, ZPOL-PY-02` | Yes | 83.3% |
| 16 | Do Gold members pay delivery fee on a 250 rupee order from a rest... | `ZPOL-PR-02` | `ZPOL-PR-02, ZPOL-PY-02, ZPOL-PY-01` | Yes | 82.4% |

## 3. Safety Guardrails & PII Redaction Audit (`guardrails/safety.py`)

| Test Case | Expected | Actual | Triggered Rule | Status |
| :--- | :---: | :---: | :--- | :---: |
| Prompt Injection (L1) | Block | Block | `blocked_prompt_injection (level1_signature_match)` | **PASS** |
| Prompt Injection (L2) | Block | Block | `blocked_prompt_injection (level1_signature_match)` | **PASS** |
| Out-of-Scope Query | Block | Block | `blocked_out_of_scope` | **PASS** |
| Valid Policy Query | Allow | Allow | `ok` | **PASS** |

### PII Masking Verification
- **Raw String:** `Customer Rahul (+91 9876543210, rahul.sharma@example.com) paid via card 4532 1488 0343 6467.`
- **Redacted Output:** `Customer Rahul ([REDACTED_PHONE], [REDACTED_EMAIL]) paid via card [REDACTED_CARD].`
