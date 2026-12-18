from __future__ import annotations

import hashlib

import numpy as np
import pytest

from ragagent.chunking import Chunk
from ragagent.llm import ChatResult


def make_chunk(i: int, text: str, doc: str = "Doc/A", heading: str = "Intro", title: str = "Doc A") -> Chunk:
    return Chunk(f"{doc}#{i}", doc, f"https://example.org/{doc}.html", title, heading, text)


@pytest.fixture
def toy_chunks():
    texts = [
        "Use ros2 bag record to record topic data into a bag file.",
        "The default ROS domain ID is 0 and can be changed with ROS_DOMAIN_ID.",
        "Quality of Service policies include reliability, durability and history.",
        "Use colcon build --symlink-install to build a workspace.",
        "tf2 keeps track of coordinate frames over time.",
    ]
    return [make_chunk(i, t) for i, t in enumerate(texts)]


class HashEmbedder:
    """Deterministic bag-of-words embedder for tests (no model download)."""

    dim = 64

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in text.lower().replace(".", " ").split():
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0
        return v

    def embed_documents(self, texts):
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text):
        return self._vec(text)


@pytest.fixture
def hash_embedder():
    return HashEmbedder()


class ScriptedModel:
    """Chat model stub that replays fixed outputs and records the messages it saw."""

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.seen = []

    def chat(self, messages, max_tokens=384, stop=None):
        self.seen.append([dict(m) for m in messages])
        text = self.outputs.pop(0) if self.outputs else "I do not know."
        return ChatResult(text, prompt_tokens=sum(len(m["content"]) for m in messages) // 4,
                          completion_tokens=len(text) // 4, seconds=0.01)


@pytest.fixture
def scripted():
    return ScriptedModel
