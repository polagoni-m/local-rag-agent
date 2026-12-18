import json

from ragagent.agent import Agent
from ragagent.evaluate import check_args, eval_qa, eval_retrieval, eval_tools
from ragagent.retrieval import BM25Index
from ragagent.tools import build_registry

from .conftest import make_chunk


def test_check_args_rules():
    spec = {"value": {"approx": 2.5}, "from_unit": {"unit": "m/s"}, "to_unit": {"unit": "km/h"}}
    assert check_args({"value": 2.5, "from_unit": "mps", "to_unit": "kph"}, spec)
    assert not check_args({"value": 25, "from_unit": "m/s", "to_unit": "km/h"}, spec)
    assert not check_args({"value": 2.5, "from_unit": "m/s"}, spec)
    assert not check_args({"value": 2.5, "from_unit": "parsec", "to_unit": "km/h"}, spec)
    assert check_args({"expression": "3*60/0.02"}, {"expression": {"evaluates_to": 9000}})
    assert not check_args({"expression": "import os"}, {"expression": {"evaluates_to": 9000}})
    assert check_args({"query": "QoS durability"}, {"query": {"contains_any": ["durab"]}})
    assert check_args({"anything": 1}, None)


def test_eval_retrieval_counts_strict_and_lenient():
    chunks = [make_chunk(0, "default domain id is 0", doc="A"), make_chunk(1, "default domain id is 0 copy", doc="B")]
    qs = [{"id": "q1", "type": "factoid", "question": "default domain id copy", "gold_docs": ["A"], "evidence": ["domain id is 0"]},
          {"id": "q2", "type": "unanswerable", "question": "x", "gold_docs": [], "evidence": []}]
    res = eval_retrieval(qs, {"bm25": BM25Index(chunks)}, ks=(1, 3))
    s = res["systems"]["bm25"]
    assert res["n_questions"] == 1
    assert s["strict"]["recall@1"] == 0.0 and s["strict"]["recall@3"] == 1.0
    assert s["lenient"]["recall@1"] == 1.0
    assert res["items"][0]["bm25"]["rank_strict"] == 2


def test_eval_tools_metrics(scripted):
    reg = build_registry(None, None)
    model = scripted([
        '<tool_call>{"name": "convert_units", "arguments": {"value": 2.5, "from_unit": "m/s", "to_unit": "km/h"}}</tool_call>',
        "That is 9 km/h.",
        "It is 9000.",  # answers without calling a tool
    ])
    tasks = [
        {"id": "t1", "question": "2.5 m/s in km/h", "expected_tool": "convert_units",
         "arg_check": {"value": {"approx": 2.5}}, "answer_keywords": [["9"]]},
        {"id": "t2", "question": "timer", "expected_tool": "calculator", "arg_check": None, "answer_keywords": [["9000"]]},
    ]
    out = eval_tools(tasks, Agent(model, reg, max_steps=3))
    s = out["result"]["summary"]
    assert s["n_tool_calls"] == 1 and s["valid_json_rate"] == 1.0
    assert s["right_tool_first_rate"] == 0.5 and s["right_args_rate"] == 0.5
    assert s["task_completion_rate"] == 1.0 and s["no_tool_call_tasks"] == 1
    assert len(out["traces"]) == 2 and json.dumps(out["traces"])


def test_eval_qa_modes(scripted):
    chunks = [make_chunk(0, "The default level is Info.")]
    qs = [{"id": "q", "type": "factoid", "question": "default logger level?", "answer_keywords": [["info"]]}]
    model = scripted(["Debug.", "It is Info [Doc/A#0]."])
    out = eval_qa(qs, model, BM25Index(chunks), None, k=1, max_tokens=50, modes=("closed_book", "rag"))
    modes = out["result"]["modes"]
    assert modes["closed_book"]["accuracy"] == 0.0 and modes["rag"]["accuracy"] == 1.0
    assert "Doc/A#0" in model.seen[1][0]["content"]  # retrieved passage is in the RAG prompt
