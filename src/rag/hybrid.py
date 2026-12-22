"""Lightweight, pure-Python BM25 keyword search + Reciprocal Rank Fusion (RRF).

Zero extra dependencies (uses only stdlib). Combined with ChromaDB cosine search
in `src/rag/service.py` so exact Kubernetes terms (e.g. "workloads",
"maxUnavailable", "pod-template-hash") and semantic meaning both drive ranking.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

# Common English words ignored during keyword matching so unrelated questions
# (e.g. "What is the capital of France?") do not get fake keyword hits.
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "me", "my", "of", "on",
    "or", "that", "the", "this", "to", "use", "using", "what", "when",
    "where", "which", "who", "why", "with", "you", "your",
}

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9._/-]*")


def tokenize(text: str) -> list[str]:
    """Lowercase text, split into keyword tokens, and drop common stopwords."""
    tokens = []
    for raw in TOKEN_RE.findall(text.lower()):
        cleaned = raw.strip("._/-")
        if cleaned and len(cleaned) > 1 and cleaned not in STOPWORDS:
            tokens.append(cleaned)
    return tokens


@dataclass
class IndexedDoc:
    doc_id: str
    text: str
    metadata: dict
    tokens: list[str]
    tf: Counter


class BM25Index:
    """Simple BM25 index over all chunks stored in ChromaDB."""

    def __init__(self, ids: list[str], documents: list[str], metadatas: list[dict], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs: list[IndexedDoc] = []
        self.doc_freq: Counter = Counter()

        total_length = 0
        for doc_id, text, meta in zip(ids, documents, metadatas):
            tokens = tokenize(text)
            tf = Counter(tokens)
            self.docs.append(IndexedDoc(doc_id=doc_id, text=text, metadata=meta, tokens=tokens, tf=tf))
            total_length += len(tokens)
            for token in tf:
                self.doc_freq[token] += 1

        self.num_docs = len(self.docs)
        self.avg_dl = (total_length / self.num_docs) if self.num_docs else 1.0

    def search(self, query: str, top_k: int) -> list[tuple[IndexedDoc, float]]:
        """Return up to `top_k` docs that match at least one query keyword, best first."""
        query_tokens = tokenize(query)
        if not query_tokens or self.num_docs == 0:
            return []

        scored: list[tuple[IndexedDoc, float]] = []
        for doc in self.docs:
            score = 0.0
            dl = len(doc.tokens)
            for term in query_tokens:
                freq = doc.tf.get(term, 0)
                if freq == 0:
                    continue
                df = self.doc_freq.get(term, 0)
                # Standard BM25 IDF (always positive)
                idf = math.log(1.0 + (self.num_docs - df + 0.5) / (df + 0.5))
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
                score += idf * ((freq * (self.k1 + 1.0)) / denom)

            if score > 0.0:
                scored.append((doc, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]


def reciprocal_rank_fusion(
    semantic_ids: list[str],
    keyword_ids: list[str],
    rrf_k: int = 60,
) -> list[str]:
    """Combine semantic and keyword rankings using Reciprocal Rank Fusion (RRF).

    Items that rank high in BOTH lists float right to the top.
    """
    scores: dict[str, float] = {}

    for rank, doc_id in enumerate(semantic_ids, start=1):
        scores[doc_id] = scores.get(doc_id, 0.0) + (1.0 / (rrf_k + rank))

    for rank, doc_id in enumerate(keyword_ids, start=1):
        scores[doc_id] = scores.get(doc_id, 0.0) + (1.0 / (rrf_k + rank))

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return [doc_id for doc_id, _ in ranked]
