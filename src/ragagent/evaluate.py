"""Evaluation runners. Each returns plain dicts that are written to results/*.json."""

from __future__ import annotations

import math
import statistics
import time
from collections import Counter, defaultdict
from collections.abc import Callable

from .agent import Agent, AgentResult
from .grading import first_relevant_rank, keyword_correct, retrieval_metrics
from .llm import ChatModel
from .pipeline import closed_book_answer, rag_answer
from .tools import canonical_unit, safe_eval

KS = (1, 3, 5, 10)


# --------------------------------------------------------------------------- retrieval

def eval_retrieval(questions: list[dict], retrievers: dict[str, object], ks=KS) -> dict:
    qs = [q for q in questions if q["type"] != "unanswerable"]
    out: dict = {"n_questions": len(qs), "systems": {}, "items": []}
    per_q: dict[str, dict] = {q["id"]: {"id": q["id"]} for q in qs}
    for name, r in retrievers.items():
        strict, lenient, lat = [], [], []
        for q in qs:
            t0 = time.perf_counter()
            hits = r.search(q["question"], max(ks))
            lat.append((time.perf_counter() - t0) * 1000)
            ranked = [h.chunk for h in hits]
            rs = first_relevant_rank(ranked, q["gold_docs"], q["evidence"], strict=True)
            rl = first_relevant_rank(ranked, q["gold_docs"], q["evidence"], strict=False)
            strict.append(rs)
            lenient.append(rl)
            per_q[q["id"]][name] = {"rank_strict": rs, "rank_lenient": rl, "top1": ranked[0].chunk_id if ranked else None}
        out["systems"][name] = {
            "strict": retrieval_metrics(strict, ks),
            "lenient": retrieval_metrics(lenient, ks),
            "latency_ms_median": round(statistics.median(lat), 2),
            "latency_ms_p95": round(_pct(lat, 95), 2),
        }
    out["items"] = list(per_q.values())
    return out


def _pct(xs: list[float], p: float) -> float:
    s = sorted(xs)
    if not s:
        return 0.0
    idx = min(len(s) - 1, max(0, math.ceil(p / 100 * len(s)) - 1))
    return s[idx]


# --------------------------------------------------------------------------- QA

def _qa_summary(items: list[dict]) -> dict:
    n = len(items)
    by_type: dict[str, list[bool]] = defaultdict(list)
    for it in items:
        by_type[it["type"]].append(it["correct"])
    ans = [it["correct"] for it in items if it["type"] != "unanswerable"]
    una = [it["correct"] for it in items if it["type"] == "unanswerable"]
    toks = [it["completion_tokens"] for it in items]
    secs = [it["seconds"] for it in items]
    return {
        "n": n,
        "accuracy": round(sum(it["correct"] for it in items) / n, 4) if n else 0.0,
        "n_correct": sum(it["correct"] for it in items),
        "answerable_accuracy": round(sum(ans) / len(ans), 4) if ans else None,
        "n_answerable": len(ans),
        "abstention_accuracy": round(sum(una) / len(una), 4) if una else None,
        "n_unanswerable": len(una),
        "by_type": {t: {"n": len(v), "correct": sum(v)} for t, v in sorted(by_type.items())},
        "median_seconds": round(statistics.median(secs), 3) if secs else None,
        "median_completion_tokens": statistics.median(toks) if toks else None,
    }


def eval_qa(questions: list[dict], model: ChatModel, retriever, agent: Agent | None, k: int, max_tokens: int,
            modes=("closed_book", "rag", "agent"), progress: Callable[[str], None] | None = None) -> dict:
    out: dict = {"modes": {}, "items": {}}
    traces: list[dict] = []
    for mode in modes:
        items = []
        for q in questions:
            rec = {"id": q["id"], "type": q["type"], "question": q["question"]}
            if mode == "closed_book":
                r = closed_book_answer(model, q["question"], max_tokens)
                rec.update(answer=r.text.strip(), prompt_tokens=r.prompt_tokens, completion_tokens=r.completion_tokens,
                           seconds=round(r.seconds, 3))
            elif mode == "rag":
                r, passages = rag_answer(model, retriever, q["question"], k, max_tokens)
                rec.update(answer=r.text.strip(), prompt_tokens=r.prompt_tokens, completion_tokens=r.completion_tokens,
                           seconds=round(r.seconds, 3), passages=[p["id"] for p in passages])
            elif mode == "agent":
                res: AgentResult = agent.run(q["question"])
                rec.update(answer=res.answer or "", prompt_tokens=sum(s.prompt_tokens for s in res.steps),
                           completion_tokens=sum(s.completion_tokens for s in res.steps), seconds=round(res.seconds, 3),
                           n_steps=len(res.steps), stopped=res.stopped,
                           tools_called=[c.get("name") for c in res.tool_calls])
                traces.append({"set": "qa", "id": q["id"], **res.to_json()})
            rec["correct"] = keyword_correct(rec["answer"], q["answer_keywords"])
            items.append(rec)
            if progress:
                progress(f"{mode} {q['id']} correct={rec['correct']}")
        out["modes"][mode] = _qa_summary(items)
        out["items"][mode] = items
    return {"result": out, "traces": traces}


# --------------------------------------------------------------------------- tool use

def check_args(arguments: dict, spec: dict | None) -> bool:
    """Apply a tools_*.jsonl ``arg_check`` spec to one call's arguments."""
    if spec is None:
        return True
    if not isinstance(arguments, dict):
        return False
    for key, rule in spec.items():
        if key not in arguments:
            return False
        v = arguments[key]
        try:
            if "approx" in rule:
                if not isinstance(v, (int, float)) or abs(v - rule["approx"]) > rule.get("tol", 1e-3) * max(1, abs(rule["approx"])):
                    return False
            if "unit" in rule and canonical_unit(str(v)) != canonical_unit(rule["unit"]):
                return False
            if "contains" in rule and rule["contains"].lower() not in str(v).lower():
                return False
            if "contains_any" in rule and not any(s.lower() in str(v).lower() for s in rule["contains_any"]):
                return False
            if "evaluates_to" in rule:
                val = safe_eval(str(v))
                if abs(val - rule["evaluates_to"]) > rule.get("tol", 1e-6) * max(1, abs(rule["evaluates_to"])):
                    return False
        except Exception:  # noqa: BLE001 - an argument that cannot be checked is a wrong argument
            return False
    return True


def eval_tools(tasks: list[dict], agent: Agent, progress: Callable[[str], None] | None = None) -> dict:
    items, traces = [], []
    for t in tasks:
        res = agent.run(t["question"])
        calls = res.tool_calls
        first = calls[0] if calls else None
        exp_calls = [c for c in calls if c.get("name") == t["expected_tool"] and c.get("json_ok")]
        rec = {
            "id": t["id"],
            "question": t["question"],
            "expected_tool": t["expected_tool"],
            "n_calls": len(calls),
            "n_json_ok": sum(1 for c in calls if c.get("json_ok")),
            "n_schema_ok": sum(1 for c in calls if c.get("json_ok") and not c.get("schema_error")),
            "n_exec_ok": sum(1 for c in calls if c.get("ok")),
            "first_tool": first.get("name") if first else None,
            "right_tool_first": bool(first and first.get("name") == t["expected_tool"]),
            "used_expected_tool": bool(exp_calls),
            "right_args": any(check_args(c.get("arguments"), t["arg_check"]) for c in exp_calls),
            "answer": res.answer or "",
            "completed": keyword_correct(res.answer, t["answer_keywords"]),
            "n_steps": len(res.steps),
            "stopped": res.stopped,
            "seconds": round(res.seconds, 3),
            "tools_called": [c.get("name") for c in calls],
        }
        items.append(rec)
        traces.append({"set": "tools", "id": t["id"], **res.to_json()})
        if progress:
            progress(f"tools {t['id']} completed={rec['completed']} calls={rec['tools_called']}")
    n = len(items)
    n_calls = sum(i["n_calls"] for i in items)
    summary = {
        "n_tasks": n,
        "n_tool_calls": n_calls,
        "valid_json_rate": round(sum(i["n_json_ok"] for i in items) / n_calls, 4) if n_calls else None,
        "schema_valid_rate": round(sum(i["n_schema_ok"] for i in items) / n_calls, 4) if n_calls else None,
        "executed_ok_rate": round(sum(i["n_exec_ok"] for i in items) / n_calls, 4) if n_calls else None,
        "right_tool_first_rate": round(sum(i["right_tool_first"] for i in items) / n, 4),
        "used_expected_tool_rate": round(sum(i["used_expected_tool"] for i in items) / n, 4),
        "right_args_rate": round(sum(i["right_args"] for i in items) / n, 4),
        "task_completion_rate": round(sum(i["completed"] for i in items) / n, 4),
        "n_completed": sum(i["completed"] for i in items),
        "no_tool_call_tasks": sum(1 for i in items if i["n_calls"] == 0),
        "max_steps_hit": sum(1 for i in items if i["stopped"] == "max_steps"),
        "mean_calls_per_task": round(n_calls / n, 3),
        "median_seconds": round(statistics.median(i["seconds"] for i in items), 3),
        "first_tool_counts": dict(Counter(i["first_tool"] or "none" for i in items)),
    }
    return {"result": {"summary": summary, "items": items}, "traces": traces}


# --------------------------------------------------------------------------- traces and re-scoring

def compact_trace(trace: dict) -> dict:
    """Shrink a trace for storage: search_docs results keep passage ids and titles only
    (the passage text is reproducible from the committed corpus snapshot)."""
    import json as _json

    for step in trace.get("steps", []):
        for c in step.get("calls", []):
            if c.get("name") == "search_docs" and c.get("ok"):
                try:
                    res = _json.loads(c["result_text"])["result"]
                    c["result_text"] = _json.dumps({"ok": True, "result_ids": [(p["id"], p["title"]) for p in res]},
                                                   ensure_ascii=False)
                except (KeyError, TypeError, ValueError):
                    pass
    return trace


def rescore_qa(items: dict[str, list[dict]], questions: list[dict]) -> dict:
    """Re-apply the answer rubric to stored answers (no model calls) and rebuild the summaries."""
    by_id = {q["id"]: q for q in questions}
    modes = {}
    for mode, rows in items.items():
        for r in rows:
            r["correct"] = keyword_correct(r["answer"], by_id[r["id"]]["answer_keywords"])
        modes[mode] = _qa_summary(rows)
    return modes


def rescore_tools(items: list[dict], tasks: list[dict]) -> int:
    by_id = {t["id"]: t for t in tasks}
    for r in items:
        r["completed"] = keyword_correct(r["answer"], by_id[r["id"]]["answer_keywords"])
    return sum(r["completed"] for r in items)


# --------------------------------------------------------------------------- throughput

def bench_generation(model, n_runs: int = 3, gen_tokens: int = 256) -> dict:
    """Decode and prompt-processing throughput of the chat model on this machine.

    decode: short prompt, ``gen_tokens`` new tokens (ignore EOS is not available through the
    chat API, so the prompt asks for a long list and the measured token count is used).
    prefill: ~1500-token prompt, 1 new token.
    """
    long_prompt = "Count upward from 1 in words, one number per line, and do not stop: "
    filler = " ".join(f"word{i}" for i in range(1200))
    dec, pre = [], []
    for _ in range(n_runs):
        r = model.chat([{"role": "user", "content": long_prompt}], max_tokens=gen_tokens)
        if r.completion_tokens:
            dec.append(r.completion_tokens / r.seconds)
        r2 = model.chat([{"role": "user", "content": filler + "\nReply with OK."}], max_tokens=1)
        pre.append(r2.prompt_tokens / r2.seconds)
    return {
        "decode_tokens_per_s_median": round(statistics.median(dec), 2) if dec else None,
        "prefill_tokens_per_s_median": round(statistics.median(pre), 1),
        "runs": n_runs,
        "gen_tokens_requested": gen_tokens,
    }
