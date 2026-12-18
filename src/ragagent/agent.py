"""Tool-calling agent loop with a step budget and structured traces.

Protocol (Hermes/Qwen style, which Qwen2.5-Instruct was trained on):
the model either answers in plain text, or emits one or more

    <tool_call>
    {"name": "<tool>", "arguments": {...}}
    </tool_call>

blocks. Each call is parsed as JSON, validated against the tool's JSON schema and
executed; results go back as <tool_response> blocks in a user turn. The loop stops at
the first turn without a tool call (the final answer) or after ``max_steps`` model
turns, in which case the model gets one last turn with tools disabled.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from .llm import ChatModel
from .tools import ToolRegistry

_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.DOTALL)

SYSTEM_PROMPT = """You are a careful assistant for ROS 2 (Jazzy) developers.
Rules:
1. For any question about ROS 2 concepts, commands, settings or APIs, you MUST call search_docs before answering, and answer only from the returned passages. Do not answer such questions from memory.
2. Use ros2_distro_info for distribution release dates, end-of-life dates and ROS Bosses; use calculator or convert_units for arithmetic and unit conversions. Never guess numbers or dates.
3. When a call needs the result of an earlier call (for example a date you have not looked up yet), make the first call and wait for its result before making the next one.
4. If the passages do not contain the answer, say that the documentation does not cover it.
5. Keep the final answer short (one to three sentences or one command). Cite passage ids like [doc#3] only for passages returned by search_docs.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{tools}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{{"name": <function-name>, "arguments": <args-json-object>}}
</tool_call>"""

FINAL_NUDGE = "Tool budget exhausted. Answer the original question now from the information above, without calling tools."


@dataclass
class ParsedCall:
    raw: str
    name: str | None = None
    arguments: Any = None
    json_ok: bool = False
    schema_error: str | None = None

    @property
    def valid(self) -> bool:
        return self.json_ok and self.schema_error is None


def parse_tool_calls(text: str) -> list[ParsedCall]:
    """Extract tool calls from model text. Tolerates a missing closing tag and code fences."""
    calls = []
    for m in _CALL_RE.finditer(text):
        raw = m.group(1).strip()
        body = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
        pc = ParsedCall(raw=raw)
        try:
            obj = json.loads(body)
        except json.JSONDecodeError:
            calls.append(pc)
            continue
        if isinstance(obj, dict) and isinstance(obj.get("name"), str):
            pc.json_ok = True
            pc.name = obj["name"]
            args = obj.get("arguments", obj.get("parameters", {}))
            if isinstance(args, str):  # some models double-encode arguments
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    pass
            pc.arguments = args
        calls.append(pc)
    return calls


def strip_tool_markup(text: str) -> str:
    return _CALL_RE.sub("", text).strip()


@dataclass
class Step:
    step: int
    model_text: str
    prompt_tokens: int
    completion_tokens: int
    seconds: float
    calls: list[dict] = field(default_factory=list)


@dataclass
class AgentResult:
    question: str
    answer: str | None
    steps: list[Step]
    stopped: str  # "answer" | "max_steps"
    seconds: float

    @property
    def tool_calls(self) -> list[dict]:
        return [c for s in self.steps for c in s.calls]

    def to_json(self) -> dict:
        d = asdict(self)
        d["n_steps"] = len(self.steps)
        return d


class Agent:
    def __init__(self, model: ChatModel, registry: ToolRegistry, max_steps: int = 5, max_tokens: int = 384):
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        self.model, self.registry = model, registry
        self.max_steps, self.max_tokens = max_steps, max_tokens

    def system_prompt(self) -> str:
        tools = "\n".join(json.dumps(s, ensure_ascii=False) for s in self.registry.schemas())
        return SYSTEM_PROMPT.format(tools=tools)

    def run(self, question: str) -> AgentResult:
        t0 = time.perf_counter()
        messages = [{"role": "system", "content": self.system_prompt()}, {"role": "user", "content": question}]
        steps: list[Step] = []
        for i in range(self.max_steps):
            res = self.model.chat(messages, max_tokens=self.max_tokens)
            step = Step(i + 1, res.text, res.prompt_tokens, res.completion_tokens, round(res.seconds, 4))
            steps.append(step)
            calls = parse_tool_calls(res.text)
            if not calls:
                return AgentResult(question, res.text.strip(), steps, "answer", time.perf_counter() - t0)
            messages.append({"role": "assistant", "content": res.text})
            responses = []
            for pc in calls:
                rec: dict = {"raw": pc.raw[:2000], "name": pc.name, "arguments": pc.arguments, "json_ok": pc.json_ok}
                if not pc.json_ok:
                    rec.update(schema_error="not a JSON object with a 'name' field", ok=False,
                               result_text=json.dumps({"ok": False, "error": "tool call is not valid JSON"}))
                else:
                    err = self.registry.validate(pc.name, pc.arguments)
                    rec["schema_error"] = err
                    tr = self.registry.call(pc.name, pc.arguments)
                    rec["ok"] = tr.ok
                    rec["result_text"] = tr.to_text()
                    if not tr.ok and err is None:
                        rec["tool_error"] = tr.error
                step.calls.append(rec)
                responses.append(f"<tool_response>\n{rec['result_text']}\n</tool_response>")
            messages.append({"role": "user", "content": "\n".join(responses)})
        # budget exhausted: one last turn, tool calls ignored
        messages.append({"role": "user", "content": FINAL_NUDGE})
        res = self.model.chat(messages, max_tokens=self.max_tokens)
        steps.append(Step(len(steps) + 1, res.text, res.prompt_tokens, res.completion_tokens, round(res.seconds, 4)))
        answer = strip_tool_markup(res.text) or None
        return AgentResult(question, answer, steps, "max_steps", time.perf_counter() - t0)
