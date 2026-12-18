"""Wiring: corpus -> chunks -> indexes -> retrievers -> tools / RAG prompts."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .chunking import Chunk, chunk_docs
from .config import Config
from .corpus import load_docs
from .llm import ChatModel, ChatResult
from .retrieval import BM25Index, DenseIndex, Embedder, Hit, HybridRetriever
from .tools import DistroTable

DISTRO_CSV = "data/ros2_distros.csv"

RAG_SYSTEM = """You are a careful assistant for ROS 2 (Jazzy) developers.
Answer the question using only the numbered documentation passages below.
If the passages do not contain the answer, say that the documentation does not cover it.
Keep the answer short (one to three sentences or one command) and cite passage ids like [doc#3].

{context}"""

CLOSED_BOOK_SYSTEM = """You are a careful assistant for ROS 2 (Jazzy) developers.
Answer from your own knowledge. If you do not know, say so.
Keep the answer short (one to three sentences or one command)."""


def load_chunks(cfg: Config) -> list[Chunk]:
    docs = load_docs(cfg.repo_path(cfg["corpus"]["snapshot"]))
    c = cfg["chunking"]
    return chunk_docs(docs, c["max_words"], c["overlap_words"], c["min_words"])


def chunks_fingerprint(chunks: list[Chunk], extra: str = "") -> str:
    h = hashlib.sha256(extra.encode())
    for c in chunks:
        h.update(c.chunk_id.encode())
        h.update(c.indexed_text.encode())
    return h.hexdigest()[:16]


def embedding_matrix(cfg: Config, chunks: list[Chunk], embedder: Embedder) -> tuple[np.ndarray, dict]:
    """Embed chunks once and cache the matrix under data_dir/index/ keyed by chunk content + model."""
    e = cfg["embedding"]
    key = chunks_fingerprint(chunks, e["model_file"] + e["doc_prefix"])
    path = cfg.data_path(f"index/emb_{key}.npy")
    info = {"cache": str(path.name), "n_chunks": len(chunks)}
    if path.exists():
        info["cached"] = True
        return np.load(path), info
    t0 = time.perf_counter()
    m = embedder.embed_documents([c.indexed_text for c in chunks])
    info.update(cached=False, embed_seconds=round(time.perf_counter() - t0, 2),
                chunks_per_second=round(len(chunks) / (time.perf_counter() - t0), 2))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, m)
    return m, info


@dataclass
class Retrievers:
    chunks: list[Chunk]
    bm25: BM25Index
    dense: DenseIndex | None
    hybrid: HybridRetriever | None

    def get(self, name: str):
        r = {"bm25": self.bm25, "dense": self.dense, "hybrid": self.hybrid}[name]
        if r is None:
            raise ValueError(f"retriever '{name}' is not available (no embedder)")
        return r


def build_retrievers(cfg: Config, chunks: list[Chunk], embedder: Embedder | None,
                     matrix: np.ndarray | None = None) -> Retrievers:
    r = cfg["retrieval"]
    bm25 = BM25Index(chunks, r["bm25_k1"], r["bm25_b"])
    if embedder is None:
        return Retrievers(chunks, bm25, None, None)
    dense = DenseIndex(chunks, embedder, matrix)
    hybrid = HybridRetriever([bm25, dense], [r["w_bm25"], r["w_dense"]], r["rrf_k"], r["fusion_depth"])
    return Retrievers(chunks, bm25, dense, hybrid)


def hits_to_passages(hits: list[Hit], max_words: int = 220) -> list[dict]:
    out = []
    for h in hits:
        words = h.chunk.text.split(" ")
        text = " ".join(words[:max_words]) + (" ..." if len(words) > max_words else "")
        out.append({"id": h.chunk.chunk_id, "title": h.chunk.header, "text": text})
    return out


def make_search_fn(retriever):
    def search(query: str, k: int = 4) -> list[dict]:
        return hits_to_passages(retriever.search(query, k))
    return search


def format_context(passages: list[dict]) -> str:
    return "\n\n".join(f"[{p['id']}] {p['title']}\n{p['text']}" for p in passages)


def rag_answer(model: ChatModel, retriever, question: str, k: int, max_tokens: int) -> tuple[ChatResult, list[dict]]:
    passages = hits_to_passages(retriever.search(question, k))
    messages = [{"role": "system", "content": RAG_SYSTEM.format(context=format_context(passages))},
                {"role": "user", "content": question}]
    return model.chat(messages, max_tokens=max_tokens), passages


def closed_book_answer(model: ChatModel, question: str, max_tokens: int) -> ChatResult:
    messages = [{"role": "system", "content": CLOSED_BOOK_SYSTEM}, {"role": "user", "content": question}]
    return model.chat(messages, max_tokens=max_tokens)


def load_distro_table(cfg: Config) -> DistroTable:
    return DistroTable.load(cfg.repo_path(DISTRO_CSV))


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
