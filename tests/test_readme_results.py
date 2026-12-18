"""README and results/summary.md must be generated from results/results.json, and results.json
must agree with the per-item files it was computed from."""

import json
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
