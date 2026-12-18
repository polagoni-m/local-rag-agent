"""Model back-ends. The real ones wrap llama-cpp-python (GGUF); tests use stubs with the same interface.

llama-cpp-python is imported lazily so the package, its tests and CI work without it.
"""

from __future__ import annotations

import ctypes
import glob
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np


@dataclass
class ChatResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    seconds: float


class ChatModel(Protocol):
    def chat(self, messages: list[dict], max_tokens: int = 384, stop: list[str] | None = None) -> ChatResult: ...


def _preload_cuda_libs() -> None:
    """Make pip-installed cuBLAS (nvidia-cublas wheel) visible to a CUDA build of llama.cpp.

    Looks in $RAGAGENT_CUDA_LIB_DIR and in the ``nvidia/*/lib`` folders of site-packages,
    loading libcublasLt then libcublas with RTLD_GLOBAL. Silently does nothing if absent.
    """
    dirs = [os.environ["RAGAGENT_CUDA_LIB_DIR"]] if os.environ.get("RAGAGENT_CUDA_LIB_DIR") else []
    try:
        import nvidia  # type: ignore

        for base in nvidia.__path__:
            dirs += glob.glob(os.path.join(base, "*", "lib"))
    except ImportError:
        pass
    for d in dirs:
        for name in ("libcublasLt.so.*", "libcublas.so.*"):
            for f in sorted(glob.glob(os.path.join(d, name))):
                try:
                    ctypes.CDLL(f, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


def _llama_module():
    _preload_cuda_libs()
    import llama_cpp  # noqa: PLC0415

    return llama_cpp


class LlamaChat:
    """Chat completion with a local GGUF model through llama-cpp-python (greedy decoding by default)."""

    def __init__(self, model_path: Path, n_ctx: int = 8192, n_gpu_layers: int = -1, seed: int = 0,
                 temperature: float = 0.0, top_k: int = 1):
        llama_cpp = _llama_module()
        t0 = time.perf_counter()
        self.llm = llama_cpp.Llama(model_path=str(model_path), n_ctx=n_ctx, n_gpu_layers=n_gpu_layers,
                                   seed=seed, verbose=False, flash_attn=True)
        self.load_seconds = time.perf_counter() - t0
        self.seed, self.temperature, self.top_k = seed, temperature, top_k
        self.model_path = Path(model_path)

    def chat(self, messages: list[dict], max_tokens: int = 384, stop: list[str] | None = None) -> ChatResult:
        t0 = time.perf_counter()
        out = self.llm.create_chat_completion(messages=messages, max_tokens=max_tokens, temperature=self.temperature,
                                              top_k=self.top_k, top_p=1.0, min_p=0.0, repeat_penalty=1.0,
                                              seed=self.seed, stop=stop or [])
        dt = time.perf_counter() - t0
        usage = out.get("usage", {})
        return ChatResult(out["choices"][0]["message"]["content"] or "", usage.get("prompt_tokens", 0),
                          usage.get("completion_tokens", 0), dt)

    def count_tokens(self, text: str) -> int:
        return len(self.llm.tokenize(text.encode("utf-8"), add_bos=False))


class LlamaEmbedder:
    """Sentence embeddings from a GGUF embedding model (nomic-embed-text-v1.5) with task prefixes."""

    def __init__(self, model_path: Path, query_prefix: str = "search_query: ", doc_prefix: str = "search_document: ",
                 n_ctx: int = 2048, n_gpu_layers: int = 0, batch_size: int = 32):
        llama_cpp = _llama_module()
        self.llm = llama_cpp.Llama(model_path=str(model_path), embedding=True, n_ctx=n_ctx, n_batch=n_ctx,
                                   n_ubatch=n_ctx, n_gpu_layers=n_gpu_layers, verbose=False)
        self.query_prefix, self.doc_prefix, self.batch_size = query_prefix, doc_prefix, batch_size
        self.n_ctx = n_ctx

    def _embed(self, texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), self.batch_size):
            batch = [self._truncate(t) for t in texts[i:i + self.batch_size]]
            out.extend(self.llm.embed(batch))
        return np.asarray(out, dtype=np.float32)

    def _truncate(self, text: str) -> str:
        toks = self.llm.tokenize(text.encode("utf-8"), add_bos=False)
        limit = self.n_ctx - 8
        if len(toks) <= limit:
            return text
        return self.llm.detokenize(toks[:limit]).decode("utf-8", errors="ignore")

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed([self.doc_prefix + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([self.query_prefix + text])[0]
