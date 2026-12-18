"""Section-aware chunking with a word-window and overlap.

Each documentation section (text under one heading) is split into windows of at
most ``max_words`` words, consecutive windows overlapping by ``overlap_words``.
Chunks never cross a section boundary. Each chunk carries a header line
("<page title> > <section heading>") that is prepended for embedding and BM25,
because the heading often holds the key term that the body only implies.
Trailing windows shorter than ``min_words`` are merged into the previous window.
"""

from __future__ import annotations

from dataclasses import dataclass

from .corpus import Doc


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    url: str
    title: str
    heading: str
    text: str

    @property
    def header(self) -> str:
        return self.title if self.heading == self.title else f"{self.title} > {self.heading}"

    @property
    def indexed_text(self) -> str:
        return f"{self.header}\n{self.text}"


def window_words(words: list[str], max_words: int, overlap_words: int, min_words: int) -> list[list[str]]:
    """Split a word list into overlapping windows. Pure function, easy to test."""
    if max_words <= 0:
        raise ValueError("max_words must be positive")
    if not 0 <= overlap_words < max_words:
        raise ValueError("overlap_words must be in [0, max_words)")
    if not words:
        return []
    step = max_words - overlap_words
    out: list[list[str]] = []
    start = 0
    while True:
        out.append(words[start:start + max_words])
        if start + max_words >= len(words):
            break
        start += step
    # merge a too-short tail (only the part not already covered by the overlap)
    if len(out) > 1:
        tail_new = len(words) - (len(out) - 1) * step - overlap_words
        if tail_new < min_words:
            prev_start = (len(out) - 2) * step
            out = out[:-2] + [words[prev_start:]]
    return out


def chunk_docs(docs: list[Doc], max_words: int = 180, overlap_words: int = 40, min_words: int = 12) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in docs:
        n = 0
        for sec in doc.sections:
            # keep line structure (code blocks, table rows): the last word of each line carries "\n"
            words: list[str] = []
            for line in sec.text.split("\n"):
                lw = line.split()
                if lw:
                    lw[-1] += "\n"
                    words.extend(lw)
            for win in window_words(words, max_words, overlap_words, min_words):
                text = " ".join(win).replace("\n ", "\n").strip()
                chunks.append(Chunk(f"{doc.doc_id}#{n}", doc.doc_id, doc.url, doc.title, sec.heading, text))
                n += 1
    return chunks
