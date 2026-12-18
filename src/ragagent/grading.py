"""Deterministic graders: evidence relevance, retrieval metrics and the keyword answer rubric."""

from __future__ import annotations

import re
from collections.abc import Sequence

from .chunking import Chunk

ABSTAIN = "__ABSTAIN__"
# phrases that count as "the documentation does not contain this" for unanswerable questions
ABSTAIN_PATTERNS = [
    r"\bnot (?:been )?(?:mention|mentioned|covered|documented|described|specified|provided|found|available|present|included)\b",
    r"\b(?:does|do|did)(?: not|n't) (?:mention|cover|document|describe|specify|provide|contain|include|exist|say|appear|have)\b",
    r"\bno (?:information|mention|details?|documentation|reference|such|data|record|evidence)\b",
    r"\b(?:could|can|was|were)(?: not|n't|not) (?:find|locate|be found)\b",
    r"\bunable to (?:find|locate|answer|determine)\b",
    r"\b(?:don't|do not|cannot|can't) (?:know|answer|determine|confirm)\b",
    r"\bnot (?:in|part of) the (?:provided |retrieved |available )?(?:documentation|docs|context|sources)\b",
    r"\bthere is no\b",
]
_ABSTAIN_RE = [re.compile(p) for p in ABSTAIN_PATTERNS]

_QUOTES = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "–": "-", "—": "-",
                         "`": "", "*": ""})


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.translate(_QUOTES).lower()).strip()


def contains_term(text_norm: str, term: str) -> bool:
    """Token-boundary containment: a term that starts (ends) with a letter or digit may not be glued
    to another letter or digit on that side. Terms that end in punctuation, such as ``__node:=``,
    are prefixes by design and may be followed by anything."""
    t = normalize(term)
    if not t:
        return False
    before = r"(?<![a-z0-9])" if t[0].isalnum() else ""
    after = r"(?![a-z0-9])" if t[-1].isalnum() else ""
    return re.search(before + re.escape(t) + after, text_norm) is not None


def is_abstention(answer: str) -> bool:
    a = normalize(answer)
    return any(r.search(a) for r in _ABSTAIN_RE)


def keyword_correct(answer: str | None, groups: Sequence[Sequence[str]]) -> bool:
    """True if every group has at least one alternative in the answer (see eval/questions/README.md)."""
    if not answer:
        return False
    if len(groups) == 1 and list(groups[0]) == [ABSTAIN]:
        return is_abstention(answer)
    a = normalize(answer)
    return all(any(contains_term(a, alt) for alt in group) for group in groups)


def chunk_is_relevant(chunk: Chunk, gold_docs: Sequence[str], evidence: Sequence[str], strict: bool = True) -> bool:
    if strict and chunk.doc_id not in gold_docs:
        return False
    text = normalize(chunk.indexed_text)
    return all(normalize(e) in text for e in evidence)


def first_relevant_rank(ranked: Sequence[Chunk], gold_docs, evidence, strict: bool = True) -> int | None:
    for i, c in enumerate(ranked):
        if chunk_is_relevant(c, gold_docs, evidence, strict):
            return i + 1
    return None


def retrieval_metrics(first_ranks: Sequence[int | None], ks: Sequence[int]) -> dict:
    """Hit rate@k (= recall@k with one relevant passage per question) and MRR@max(k)."""
    n = len(first_ranks)
    out: dict = {"n": n}
    for k in ks:
        out[f"recall@{k}"] = sum(1 for r in first_ranks if r is not None and r <= k) / n if n else 0.0
    kmax = max(ks)
    out[f"mrr@{kmax}"] = sum(1.0 / r for r in first_ranks if r is not None and r <= kmax) / n if n else 0.0
    return out


def cohens_kappa(a: Sequence[bool], b: Sequence[bool]) -> float:
    """Cohen's kappa for two binary raters; 1.0 when both raters are constant and identical."""
    if len(a) != len(b) or not a:
        raise ValueError("need two equal, non-empty label lists")
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    if pe == 1.0:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1 - pe)
