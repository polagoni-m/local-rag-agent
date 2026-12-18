import json

import pytest

from ragagent.agent import FINAL_NUDGE, Agent, parse_tool_calls, strip_tool_markup
from ragagent.tools import DistroTable, build_registry


def call(name, **args):
    return f'<tool_call>\n{json.dumps({"name": name, "arguments": args})}\n</tool_call>'


@pytest.fixture
def registry():
    rows = [{"distro": "Humble Hawksbill", "release_date": "May 23, 2022", "eol_date": "May 2027", "ros_boss": "X",
             "status": "released"}]
    return build_registry(lambda q, k: [{"id": "doc#1", "title": "T", "text": f"result for {q}"}], DistroTable(rows))


def test_parse_variants():
    assert parse_tool_calls("plain answer") == []
    [c] = parse_tool_calls(call("calculator", expression="1+1"))
    assert c.valid and c.name == "calculator" and c.arguments == {"expression": "1+1"}
    # missing closing tag, code fence, double-encoded arguments, 'parameters' key
    [c] = parse_tool_calls('<tool_call>```json\n{"name": "calculator", "arguments": "{\\"expression\\": \\"2\\"}"}```')
    assert c.json_ok and c.arguments == {"expression": "2"}
    [c] = parse_tool_calls('<tool_call>{"name": "x", "parameters": {"a": 1}}</tool_call>')
    assert c.arguments == {"a": 1}
    [bad] = parse_tool_calls("<tool_call>{name: calculator}</tool_call>")
    assert not bad.json_ok and not bad.valid
    two = parse_tool_calls(call("a") + "\n" + call("b"))
    assert [c.name for c in two] == ["a", "b"]
    assert strip_tool_markup("Answer. " + call("a")) == "Answer."


def test_agent_tool_then_answer(scripted, registry):
    model = scripted([call("ros2_distro_info", distro="humble", field="eol_date"), "Humble reaches EOL in May 2027."])
    res = Agent(model, registry, max_steps=3).run("When is Humble EOL?")
    assert res.stopped == "answer" and res.answer == "Humble reaches EOL in May 2027."
    assert len(res.steps) == 2
    [c] = res.tool_calls
    assert c["ok"] and c["name"] == "ros2_distro_info" and c["schema_error"] is None
    assert json.loads(c["result_text"])["result"]["eol_date"] == "May 2027"
    # the tool response was fed back to the model in a user turn
    last = model.seen[1][-1]
    assert last["role"] == "user" and "<tool_response>" in last["content"] and "May 2027" in last["content"]
    assert "ros2_distro_info" in model.seen[0][0]["content"]  # tool schemas in the system prompt


def test_agent_reports_invalid_calls_and_recovers(scripted, registry):
    model = scripted(["<tool_call>{oops</tool_call>",
                      call("convert_units", value="3", from_unit="m", to_unit="km"),
                      call("convert_units", value=3, from_unit="m", to_unit="km"),
                      "3 m is 0.003 km."])
    res = Agent(model, registry, max_steps=5).run("3 m in km?")
    calls = res.tool_calls
    assert [c["json_ok"] for c in calls] == [False, True, True]
    assert calls[1]["schema_error"] and not calls[1]["ok"]
    assert calls[2]["ok"] and json.loads(calls[2]["result_text"])["result"]["result"] == 0.003
    assert "not valid JSON" in model.seen[1][-1]["content"]
    assert res.answer == "3 m is 0.003 km."


def test_agent_step_limit_forces_final_answer(scripted, registry):
    model = scripted([call("search_docs", query="a")] * 3 + ["Final from context. " + call("search_docs", query="b")])
    res = Agent(model, registry, max_steps=3).run("loop forever")
    assert res.stopped == "max_steps"
    assert len(res.steps) == 4 and len(res.tool_calls) == 3
    assert model.seen[-1][-1]["content"] == FINAL_NUDGE
    assert res.answer == "Final from context."


def test_agent_tool_exception_is_contained(scripted):
    reg = build_registry(lambda q, k: 1 / 0, None)
    model = scripted([call("search_docs", query="qos"), "Search failed, the docs are unavailable."])
    res = Agent(model, reg, max_steps=2).run("q")
    [c] = res.tool_calls
    assert not c["ok"] and "ZeroDivisionError" in c["result_text"]
    assert '"name": "ros2_distro_info"' not in model.seen[0][0]["content"]  # tool not registered


def test_agent_rejects_bad_budget(scripted, registry):
    with pytest.raises(ValueError):
        Agent(scripted([]), registry, max_steps=0)
