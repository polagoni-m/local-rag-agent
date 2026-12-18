"""Sparse (BM25), dense (embedding) and hybrid (reciprocal rank fusion) retrieval."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .chunking import Chunk

_TOKEN = re.compile(r"[a-z0-9_]+")
# a small stop list; technical tokens such as "ros2", "qos", "id" are kept
STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i in is it its of on or that the this to "
    "what when where which who why will with you your".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens; also splits snake_case and dotted names into parts.

    ``ros2 topic pub`` -> [ros2, topic, pub];  ``ROS_DOMAIN_ID`` -> [ros_domain_id, ros, domain, id]
    """
    out: list[str] = []
    for tok in _TOKEN.findall(text.lower()):
        if tok in STOPWORDS:
            continue
        out.append(tok)
        if "_" in tok:
            out.extend(p for p in tok.split("_") if p and p not in STOPWORDS)
    return out


@dataclass
class Hit:
    chunk: Chunk
    score: float
    rank: int


class Retriever(Protocol):
    def search(self, query: str, k: int) -> list[Hit]: ...


class BM25Index:
    """Okapi BM25 over chunk text (header + body)."""

    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.2, b: float = 0.75):
        self.chunks = list(chunks)
        self.k1, self.b = k1, b
        self.tfs: list[Counter] = []
        df: Counter = Counter()
        for c in self.chunks:
            tf = Counter(tokenize(c.indexed_text))
            self.tfs.append(tf)
            df.update(tf.keys())
        self.doc_len = np.array([sum(tf.values()) for tf in self.tfs], dtype=float)
        self.avgdl = float(self.doc_len.mean()) if len(self.doc_len) else 0.0
        n = len(self.chunks)
        # BM25+ style idf that stays positive for very common terms
        self.idf = {t: math.log(1.0 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for i, tf in enumerate(self.tfs):
            for t, f in tf.items():
                self.postings.setdefault(t, []).append((i, f))

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(len(self.chunks))
        for t in set(tokenize(query)):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, f in self.postings[t]:
                denom = f + self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avgdl)
                s[i] += idf * f * (self.k1 + 1) / denom
        return s

    def search(self, query: str, k: int) -> list[Hit]:
        return _top_k(self.chunks, self.scores(query), k)


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class DenseIndex:
    """Cosine similarity over L2-normalised embeddings (exact search; the corpus is small)."""

    def __init__(self, chunks: Sequence[Chunk], embedder: Embedder, matrix: np.ndarray | None = None):
        self.chunks = list(chunks)
        self.embedder = embedder
        if matrix is None:
            matrix = embedder.embed_documents([c.indexed_text for c in self.chunks])
        self.matrix = _normalise(np.asarray(matrix, dtype=np.float32))
        if self.matrix.shape[0] != len(self.chunks):
            raise ValueError("embedding matrix rows do not match chunk count")

    def scores(self, query: str) -> np.ndarray:
        q = _normalise(np.asarray(self.embedder.embed_query(query), dtype=np.float32)[None, :])[0]
        return self.matrix @ q

    def search(self, query: str, k: int) -> list[Hit]:
        return _top_k(self.chunks, self.scores(query), k)


class HybridRetriever:
    """Weighted reciprocal rank fusion of several retrievers.

    score(chunk) = sum_r  w_r / (rrf_k + rank_r(chunk)),  rank starting at 1,
    using the top ``depth`` candidates of each retriever.
    """

    def __init__(self, retrievers: Sequence[Retriever], weights: Sequence[float] | None = None,
                 rrf_k: int = 60, depth: int = 50):
        self.retrievers = list(retrievers)
        self.weights = list(weights) if weights else [1.0] * len(self.retrievers)
        if len(self.weights) != len(self.retrievers):
            raise ValueError("one weight per retriever")
        self.rrf_k, self.depth = rrf_k, depth

    def search(self, query: str, k: int) -> list[Hit]:
        ranked = [r.search(query, self.depth) for r in self.retrievers]
        return rrf_fuse(ranked, self.weights, self.rrf_k, k)


def rrf_fuse(ranked_lists: Sequence[Sequence[Hit]], weights: Sequence[float], rrf_k: int, k: int) -> list[Hit]:
    fused: dict[str, float] = {}
    by_id: dict[str, Chunk] = {}
    for hits, w in zip(ranked_lists, weights, strict=True):
        for h in hits:
            cid = h.chunk.chunk_id
            by_id[cid] = h.chunk
            fused[cid] = fused.get(cid, 0.0) + w / (rrf_k + h.rank)
    order = sorted(fused, key=lambda c: (-fused[c], c))[:k]
    return [Hit(by_id[c], fused[c], i + 1) for i, c in enumerate(order)]


def _normalise(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return m / n


def _top_k(chunks: list[Chunk], scores: np.ndarray, k: int) -> list[Hit]:
    k = min(k, len(chunks))
    if k <= 0:
        return []
    # stable tie-break on index so results are deterministic
    idx = np.lexsort((np.arange(len(scores)), -scores))[:k]
    return [Hit(chunks[i], float(scores[i]), r + 1) for r, i in enumerate(idx)]
