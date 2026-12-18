"""README and results/summary.md must be generated from results/results.json, and results.json
must agree with the per-item files it was computed from."""

import json
import math
import re
from pathlib import Path

import pytest

from ragagent.grading import retrieval_metrics
from ragagent.report import extract_readme_block, render_block, render_summary

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


@pytest.fixture(scope="module")
def results():
    return json.loads((RES / "results.json").read_text(encoding="utf-8"))


def test_readme_block_matches_results(results):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert extract_readme_block(readme) == render_block(results)


def test_summary_matches_results(results):
    assert (RES / "summary.md").read_text(encoding="utf-8") == render_summary(results)


def test_retrieval_numbers_match_items(results):
    items = [json.loads(line) for line in (RES / "retrieval_test_items.jsonl").read_text().splitlines() if line]
    for name, s in results["retrieval"]["test"]["systems"].items():
        for mode in ("strict", "lenient"):
            ranks = [it[name][f"rank_{mode}"] for it in items]
            assert retrieval_metrics(ranks, (1, 3, 5, 10)) == s[mode]


def test_qa_numbers_match_items(results):
    items = json.loads((RES / "qa_test_items.json").read_text(encoding="utf-8"))
    for mode, s in results["qa"]["test"]["modes"].items():
        assert s["n"] == len(items[mode]) == 40
        assert s["n_correct"] == sum(it["correct"] for it in items[mode])


def test_tool_numbers_match_items(results):
    items = json.loads((RES / "tools_test_items.json").read_text(encoding="utf-8"))
    s = results["tools"]["test"]["summary"]
    assert s["n_tasks"] == len(items) == 24
    assert s["n_completed"] == sum(it["completed"] for it in items)
    assert s["n_tool_calls"] == sum(it["n_calls"] for it in items)
    assert s["right_args_rate"] == round(sum(it["right_args"] for it in items) / len(items), 4)


def test_hand_check_matches_labels(results):
    h = results["hand_check"]
    labels = [json.loads(line) for line in (ROOT / "eval" / "hand_labels.jsonl").read_text().splitlines() if line]
    assert h["n"] == len(labels)


def _wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def test_readme_prose_intervals_match_results(results):
    """The hand-written Wilson-interval paragraph must use the committed counts and correct bounds."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    qa = results["qa"]["test"]["modes"]
    tools = results["tools"]["test"]["summary"]
    ret = results["retrieval"]["test"]
    n_ret = ret["n_questions"]
    expected = {
        "RAG": (qa["rag"]["n_correct"], qa["rag"]["n"]),
        "agent": (qa["agent"]["n_correct"], qa["agent"]["n"]),
        "closed-book": (qa["closed_book"]["n_correct"], qa["closed_book"]["n"]),
        "tool tasks": (tools["n_completed"], tools["n_tasks"]),
        "hybrid recall@5": (round(ret["systems"]["hybrid"]["strict"]["recall@5"] * n_ret), n_ret),
        "BM25": (round(ret["systems"]["bm25"]["strict"]["recall@5"] * n_ret), n_ret),
        "dense": (round(ret["systems"]["dense"]["strict"]["recall@5"] * n_ret), n_ret),
    }
    para = readme[readme.index("95% Wilson intervals"):]
    para = para[:para.index("\n\n")]
    found = {}
    para = re.sub(r"\s+", " ", para)
    for label, k, n, lo, hi in re.findall(r"(RAG|agent|closed-book|tool tasks|hybrid recall@5|BM25|dense) "
                                          r"(\d+)/(\d+)(?: is|:) (\d+)-(\d+)%", para):
        found[label] = (int(k), int(n))
        wlo, whi = _wilson(int(k), int(n))
        assert abs(int(lo) - wlo) < 1 and abs(int(hi) - whi) < 1, (label, lo, hi, wlo, whi)
    assert found == expected


def test_readme_rescore_note_matches_files(results):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    v1 = json.loads((RES / "rubric_v1_test_scores.json").read_text(encoding="utf-8"))["qa_n_correct"]
    qa = results["qa"]["test"]["modes"]
    m = re.search(r"RAG (\d+) -> (\d+),\s+agent (\d+) -> (\d+)", readme)
    assert m is not None
    assert tuple(map(int, m.groups())) == (v1["rag"], qa["rag"]["n_correct"], v1["agent"], qa["agent"]["n_correct"])


def test_readme_rerun_note_matches_rerun_files(results):
    """The re-run at the current code must be committed and quoted correctly next to the frozen run."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    rerun = json.loads((RES / "rerun_head" / "results.json").read_text(encoding="utf-8"))
    frozen_items = json.loads((RES / "qa_test_items.json").read_text(encoding="utf-8"))
    rerun_items = json.loads((RES / "rerun_head" / "qa_test_items.json").read_text(encoding="utf-8"))
    for mode, rows in frozen_items.items():
        assert [r["answer"] for r in rows] == [r["answer"] for r in rerun_items[mode]]
    for name in ("bm25", "dense", "hybrid"):
        for mode in ("strict", "lenient"):
            assert rerun["retrieval"]["test"]["systems"][name][mode] == results["retrieval"]["test"]["systems"][name][mode]
    para = re.sub(r"\s+", " ", readme[readme.index("a re-run at the current code."):])
    m = re.search(r"re-run at commit (\w+).*?from (\d+)/(\d+) to (\d+)/(\d+) tasks", para)
    assert m is not None
    assert m.group(1) == rerun["meta"]["code_commit"]
    frozen, new = results["tools"]["test"]["summary"], rerun["tools"]["test"]["summary"]
    assert tuple(map(int, m.groups()[1:])) == (frozen["n_completed"], frozen["n_tasks"], new["n_completed"], new["n_tasks"])
    assert f"{rerun['performance']['bench']['decode_tokens_per_s_median']:.1f} tokens/s" in para
