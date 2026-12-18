"""The evaluation sets are frozen: checksums, schema, and evidence must exist in the committed corpus."""

import hashlib
import json
from pathlib import Path

import pytest

from ragagent.chunking import chunk_docs
from ragagent.config import load_config
from ragagent.corpus import load_docs
from ragagent.grading import chunk_is_relevant, normalize

ROOT = Path(__file__).resolve().parents[1]
QDIR = ROOT / "eval" / "questions"


def _rows(name):
    return [json.loads(line) for line in (QDIR / name).read_text(encoding="utf-8").splitlines() if line.strip()]


def test_checksums_match_frozen_file():
    for line in (QDIR / "FROZEN.sha256").read_text().splitlines():
        digest, name = line.split()
        name = name.lstrip("*")
        assert hashlib.sha256((QDIR / name).read_bytes()).hexdigest() == digest, f"{name} changed after freezing"


def test_split_sizes_and_unique_ids():
    sizes = {n: len(_rows(n)) for n in ["qa_dev.jsonl", "qa_test.jsonl", "tools_dev.jsonl", "tools_test.jsonl"]}
    assert sizes == {"qa_dev.jsonl": 20, "qa_test.jsonl": 40, "tools_dev.jsonl": 8, "tools_test.jsonl": 24}
    ids = [r["id"] for n in sizes for r in _rows(n)]
    assert len(ids) == len(set(ids))
    for n in sizes:
        assert {r["split"] for r in _rows(n)} == {n.split("_")[1].split(".")[0]}


@pytest.fixture(scope="module")
def corpus():
    cfg = load_config()
    docs = load_docs(cfg.repo_path(cfg["corpus"]["snapshot"]))
    c = cfg["chunking"]
    return {d.doc_id: d for d in docs}, chunk_docs(docs, c["max_words"], c["overlap_words"], c["min_words"])


@pytest.mark.parametrize("name", ["qa_dev.jsonl", "qa_test.jsonl"])
def test_evidence_is_reachable(corpus, name):
    docs, chunks = corpus
    for q in _rows(name):
        if q["type"] == "unanswerable":
            assert q["gold_docs"] == [] and q["answer_keywords"] == [["__ABSTAIN__"]]
            continue
        for g in q["gold_docs"]:
            text = normalize(" ".join(s.text for s in docs[g].sections))
            assert all(normalize(e) in text for e in q["evidence"]), q["id"]
        # at least one chunk under the default chunking contains all evidence strings
        assert any(chunk_is_relevant(c, q["gold_docs"], q["evidence"]) for c in chunks), q["id"]


def test_tool_tasks_reference_known_tools():
    for n in ["tools_dev.jsonl", "tools_test.jsonl"]:
        for t in _rows(n):
            assert t["expected_tool"] in {"search_docs", "calculator", "convert_units", "ros2_distro_info"}
            assert t["answer_keywords"] and all(t["answer_keywords"])
