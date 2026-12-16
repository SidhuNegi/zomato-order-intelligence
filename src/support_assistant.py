import json
import math
import re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity

from guardrails.input_guard import validate_input, redact_pii
from guardrails.output_guard import sanitize_output

TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text):
    return TOKEN_RE.findall(text.lower())


class HybridPolicyRAG:
    """
    Hybrid retriever combining dense/sublinear TF-IDF cosine similarity + BM25 lexical ranking
    via Reciprocal Rank Fusion (RRF), followed by query-term overlap re-ranking.
    """

    def __init__(self, help_center_path="data/help_center.json", prompt_path="prompts/rag_answer.txt"):
        self.prompt_template = (
            Path(prompt_path).read_text(encoding="utf-8")
            if Path(prompt_path).exists()
            else "Question: {question}\nContext:\n{context}"
        )
        with open(help_center_path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        self.docs = raw if isinstance(raw, list) else raw.get("documents", [])
        self.corpus_texts = []
        self.tokenized_docs = []

        for idx, d in enumerate(self.docs):
            doc_id = (
                d.get("doc_id")
                or d.get("id")
                or d.get("policy_id")
                or d.get("code")
                or next(
                    (str(v) for v in d.values() if isinstance(v, str) and v.startswith("ZPOL-")),
                    f"DOC{idx+1:02d}",
                )
            )
            d["_resolved_id"] = str(doc_id)
            title = str(d.get("title", ""))
            cat = str(d.get("category") or d.get("topic") or "")
            body = str(d.get("content") or d.get("text") or d.get("body") or "")
            full = f"{doc_id}. {title}. {title}. {cat}. {body}".strip()
            self.corpus_texts.append(full)
            self.tokenized_docs.append(_tokenize(full))

        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.doc_tfidf = self.vectorizer.fit_transform(self.corpus_texts)

        self.n_docs = len(self.tokenized_docs)
        self.avgdl = sum(len(t) for t in self.tokenized_docs) / max(1, self.n_docs)
        self.df = {}
        for tokens in self.tokenized_docs:
            for tok in set(tokens):
                self.df[tok] = self.df.get(tok, 0) + 1

    def _bm25_scores(self, query, k1=1.5, b=0.75):
        q_tokens = _tokenize(query)
        scores = np.zeros(self.n_docs, dtype=float)
        for idx, doc_toks in enumerate(self.tokenized_docs):
            dl = len(doc_toks)
            tf_map = {}
            for t in doc_toks:
                tf_map[t] = tf_map.get(t, 0) + 1
            score = 0.0
            for qt in q_tokens:
                if qt not in tf_map:
                    continue
                n_q = self.df.get(qt, 0)
                idf = math.log(1.0 + (self.n_docs - n_q + 0.5) / (n_q + 0.5))
                tf = tf_map[qt]
                denom = tf + k1 * (1.0 - b + b * (dl / max(1.0, self.avgdl)))
                score += idf * (tf * (k1 + 1.0)) / denom
            scores[idx] = score
        return scores

    def retrieve(self, query, top_k=3):
        q_vec = self.vectorizer.transform([query])
        dense_scores = cosine_similarity(q_vec, self.doc_tfidf).ravel()
        dense_ranks = np.argsort(np.argsort(-dense_scores))

        bm25_scores = self._bm25_scores(query)
        bm25_ranks = np.argsort(np.argsort(-bm25_scores))

        # Reciprocal Rank Fusion (k=60)
        rrf = (1.0 / (60.0 + dense_ranks + 1.0)) + (1.0 / (60.0 + bm25_ranks + 1.0))

        # Re-rank top-8 candidates using exact query term overlap + dense similarity
        top_cand = np.argsort(-rrf)[:8]
        q_terms = set(_tokenize(query))
        reranked = []
        for idx in top_cand:
            doc_terms = set(self.tokenized_docs[idx])
            overlap = len(q_terms & doc_terms) / max(1, len(q_terms))
            final_score = float(rrf[idx] + 0.02 * overlap + 0.02 * dense_scores[idx])
            reranked.append((final_score, int(idx)))

        reranked.sort(key=lambda x: x[0], reverse=True)
        results = []
        for score, idx in reranked[:top_k]:
            d = self.docs[idx]
            results.append({
                "doc_id": d["_resolved_id"],
                "title": d.get("title", ""),
                "text": d.get("content") or d.get("text") or d.get("body") or "",
                "score": round(score, 5),
            })
        return results

    def answer(self, query, top_k=3):
        guard = validate_input(query)
        if not guard["allowed"]:
            return {
                "blocked": True,
                "guard_reason": guard["reason"],
                "answer": "I can only assist with Zomato food delivery orders, cancellations, refunds, and official ZPOL policies.",
                "citations": [],
                "retrieved": [],
            }

        retrieved = self.retrieve(guard["sanitized_text"], top_k=top_k)
        if not retrieved:
            return {
                "blocked": False,
                "guard_reason": "ok",
                "answer": "I do not have enough policy information to answer that.",
                "citations": [],
                "retrieved": [],
            }

        context_block = "\n".join(f"[{d['doc_id']}] {d['title']}: {d['text']}" for d in retrieved)
        _ = self.prompt_template.format(question=guard["sanitized_text"], context=context_block)

        q_terms = set(_tokenize(guard["sanitized_text"]))
        selected_sentences = []
        citations = []

        for doc in retrieved:
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", doc["text"]) if s.strip()]
            scored_sents = []
            for s in sents:
                s_terms = set(_tokenize(s))
                ov = len(q_terms & s_terms)
                scored_sents.append((ov, s))
            scored_sents.sort(key=lambda x: x[0], reverse=True)
            best_s = scored_sents[0][1] if scored_sents else doc["text"][:180]
            selected_sentences.append(f"{best_s} [{doc['doc_id']}]")
            citations.append(doc["doc_id"])

        raw_answer = " ".join(selected_sentences[:2])
        out_check = sanitize_output(raw_answer, citations=citations[:2])

        return {
            "blocked": not out_check["safe"],
            "guard_reason": out_check["reason"],
            "answer": out_check["sanitized_text"],
            "citations": out_check.get("citations", citations[:2]),
            "retrieved": retrieved,
        }


class TicketTriageClassifier:
    """Compares Zero-Shot keyword matching vs Few-Shot calibrated prototype triage."""

    def __init__(self, tickets_df, shots_per_class=8):
        cols = list(tickets_df.columns)
        label_col = None
        for c in cols:
            if c.lower() in ("category", "label", "issue_type", "intent", "ticket_type", "class"):
                label_col = c
                break
        if label_col is None:
            str_cols = [c for c in cols if tickets_df[c].dtype == "object" and "id" not in c.lower()]
            label_col = min(str_cols, key=lambda c: tickets_df[c].nunique())

        text_col = None
        for c in cols:
            if c.lower() in ("text", "message", "description", "ticket_text", "complaint", "query", "body"):
                text_col = c
                break
        if text_col is None:
            str_cols = [c for c in cols if c != label_col and tickets_df[c].dtype == "object" and "id" not in c.lower()]
            text_col = max(str_cols, key=lambda c: tickets_df[c].astype(str).str.len().mean())

        self.text_col = text_col
        self.label_col = label_col
        self.shots_per_class = shots_per_class
        self.categories = sorted(tickets_df[label_col].astype(str).unique().tolist())

        ex_texts, ex_labels = [], []
        for cat in self.categories:
            sub = tickets_df[tickets_df[label_col].astype(str) == cat].head(shots_per_class)
            for t in sub[text_col]:
                ex_texts.append(str(t))
                ex_labels.append(cat)

        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        X_ex = self.vec.fit_transform(ex_texts)
        self.clf = LogisticRegression(C=3.0, max_iter=1000, random_state=42)
        self.clf.fit(X_ex, ex_labels)

    def predict_zero_shot(self, text):
        low = str(text).lower()
        scores = {}
        for cat in self.categories:
            cat_words = set(cat.replace("_", " ").split())
            if "late" in cat or "delay" in cat:
                cat_words |= {"late", "delay", "delayed", "slow", "waiting", "eta", "rider", "minutes", "hour"}
            if "missing" in cat or "item" in cat:
                cat_words |= {"missing", "forgot", "incomplete", "wrong", "item", "dish", "bag"}
            if "refund" in cat:
                cat_words |= {"refund", "money", "back", "credited", "reimbursement", "amount"}
            if "payment" in cat or "billing" in cat:
                cat_words |= {"payment", "upi", "card", "charged", "deducted", "failed", "double", "transaction"}
            if "cancel" in cat:
                cat_words |= {"cancel", "cancelled", "cancellation", "abort", "mistake"}
            if "app" in cat or "account" in cat or "tech" in cat:
                cat_words |= {"app", "login", "otp", "crash", "coupon", "promo", "account", "code"}
            if "quality" in cat or "hygiene" in cat or "food" in cat:
                cat_words |= {"cold", "stale", "spilled", "quality", "packaging", "damaged", "rotten"}

            tokens = set(_tokenize(low))
            scores[cat] = len(tokens & cat_words)

        return max(scores.items(), key=lambda x: x[1])[0]

    def predict_few_shot(self, text):
        q = self.vec.transform([str(text)])
        return str(self.clf.predict(q)[0])