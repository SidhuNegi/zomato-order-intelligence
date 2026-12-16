import json
import math
import os
import re
from collections import Counter
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def build_hybrid_index(help_center_path: str = "data/help_center.json", out_path: str = "models/rag_index.joblib") -> dict:
    with open(help_center_path, "r", encoding="utf-8-sig") as f:
        raw = json.load(f)

    docs = raw["articles"] if isinstance(raw, dict) and "articles" in raw else raw

    corpus = []
    for d in docs:
        pid = d.get("policy_id") or d.get("id") or d.get("doc_id") or ""
        title = d.get("title", "")
        cat = d.get("category", "")
        body = d.get("content") or d.get("body") or d.get("text") or ""
        corpus.append(f"{pid} {title} {cat} {body}".strip())

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(corpus)

    tokenized_docs = [_tokenize(text) for text in corpus]
    doc_lens = [len(t) for t in tokenized_docs]
    avgdl = float(np.mean(doc_lens)) if doc_lens else 1.0
    n_docs = len(tokenized_docs)

    df = Counter()
    for tokens in tokenized_docs:
        for tok in set(tokens):
            df[tok] += 1

    idf = {
        tok: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
        for tok, freq in df.items()
    }

    artifact = {
        "docs": docs,
        "vectorizer": vectorizer,
        "tfidf_matrix": tfidf_matrix,
        "tokenized_docs": tokenized_docs,
        "doc_lens": doc_lens,
        "avgdl": avgdl,
        "idf": idf,
        "bm25_k1": 1.5,
        "bm25_b": 0.75,
        "rrf_k": 60,
    }

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    joblib.dump(artifact, out_path)
    return artifact


if __name__ == "__main__":
    art = build_hybrid_index()
    print(f"Built Hybrid RAG index: {len(art['docs'])} policy docs | Vocab: {len(art['vectorizer'].vocabulary_)} terms -> models/rag_index.joblib")