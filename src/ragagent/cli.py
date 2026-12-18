"""Command-line interface: ``ragagent <command>``."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from .config import REPO_ROOT, load_config

RESULTS = REPO_ROOT / "results"
QUESTIONS = REPO_ROOT / "eval" / "questions"
HAND_LABELS = REPO_ROOT / "eval" / "hand_labels.jsonl"

MODEL_INFO = {
    "llm": {"name": "Qwen2.5-7B-Instruct, GGUF Q4_K_M (official Qwen/Qwen2.5-7B-Instruct-GGUF)",
            "license": "Apache-2.0", "revision": "bb5d59e06d9551d752d08b292a50eb208b07ab1f"},
    "embedding": {"name": "nomic-embed-text-v1.5, GGUF Q8_0 (nomic-ai/nomic-embed-text-v1.5-GGUF)",
                  "license": "Apache-2.0", "revision": "0188c9bf409793f810680a5a431e7b899c46104c"},
}


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _load_results() -> dict:
    p = RESULTS / "results.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


# --------------------------------------------------------------------------- builders

def _embedder(cfg):
    from .llm import LlamaEmbedder

    e = cfg["embedding"]
    return LlamaEmbedder(cfg.data_path(e["model_file"]), e["query_prefix"], e["doc_prefix"], e["n_ctx"],
                         e["n_gpu_layers"], e["batch_size"])


def _retrievers(cfg, with_dense: bool = True):
    from .pipeline import build_retrievers, embedding_matrix, load_chunks

    chunks = load_chunks(cfg)
    if not with_dense:
        return build_retrievers(cfg, chunks, None), {}
    emb = _embedder(cfg)
    matrix, info = embedding_matrix(cfg, chunks, emb)
    return build_retrievers(cfg, chunks, emb, matrix), info


def _chat(cfg):
    from .llm import LlamaChat

    m = cfg["llm"]
    return LlamaChat(cfg.data_path(m["model_file"]), m["n_ctx"], m["n_gpu_layers"], cfg["seed"], m["temperature"],
                     m["top_k"])


def _agent(cfg, model, retrievers):
    from .agent import Agent
    from .pipeline import load_distro_table, make_search_fn
    from .tools import build_registry

    reg = build_registry(make_search_fn(retrievers.get("hybrid")), load_distro_table(cfg))
    return Agent(model, reg, cfg["agent"]["max_steps"], cfg["llm"]["max_tokens"])


# --------------------------------------------------------------------------- commands

def cmd_fetch_corpus(cfg, args):
    from .corpus import build_snapshot, fetch_corpus

    c = cfg["corpus"]
    raw = cfg.data_path(c["raw_subdir"])
    fetch_corpus(raw, cfg.repo_path(c["manifest"]), c["include"], c["exclude"])
    docs = build_snapshot(raw, cfg.repo_path(c["manifest"]), cfg.repo_path(c["snapshot"]))
    print(f"{len(docs)} pages written to {c['snapshot']}")


def cmd_verify_corpus(cfg, args):
    from .corpus import verify_raw

    bad = verify_raw(cfg.data_path(cfg["corpus"]["raw_subdir"]), cfg.repo_path(cfg["corpus"]["manifest"]))
    print("all pages match the manifest" if not bad else f"{len(bad)} pages differ or are missing: {bad[:10]}")
    return 1 if bad else 0


def cmd_build_snapshot(cfg, args):
    from .corpus import build_snapshot

    c = cfg["corpus"]
    docs = build_snapshot(cfg.data_path(c["raw_subdir"]), cfg.repo_path(c["manifest"]), cfg.repo_path(c["snapshot"]))
    print(f"{len(docs)} pages")


def cmd_build_distros(cfg, args):
    from .corpus import load_docs
    from .pipeline import DISTRO_CSV
    from .tools import extract_distro_rows, write_distro_csv

    docs = {d.doc_id: d for d in load_docs(cfg.repo_path(cfg["corpus"]["snapshot"]))}
    rows = extract_distro_rows([s.text for s in docs["Releases"].sections])
    write_distro_csv(rows, cfg.repo_path(DISTRO_CSV))
    print(f"{len(rows)} distributions written to {DISTRO_CSV}")


def cmd_index(cfg, args):
    r, info = _retrievers(cfg)
    if info.get("chunks_per_second"):
        results = _load_results()
        results.setdefault("performance", {})["embedding"] = {"n_chunks": info["n_chunks"],
                                                              "chunks_per_second": info["chunks_per_second"],
                                                              "embed_seconds": info["embed_seconds"]}
        _write_json(RESULTS / "results.json", results)
    print(json.dumps(info, indent=1))


def cmd_search(cfg, args):
    r, _ = _retrievers(cfg, with_dense=args.retriever != "bm25")
    for h in r.get(args.retriever).search(args.query, args.k):
        print(f"{h.rank:2d} {h.score:.4f} {h.chunk.chunk_id}  [{h.chunk.header}]")
        print("   " + h.chunk.text[:200].replace("\n", " "))


def cmd_ask(cfg, args):
    from .pipeline import closed_book_answer, rag_answer

    r, _ = _retrievers(cfg)
    model = _chat(cfg)
    if args.mode == "agent":
        res = _agent(cfg, model, r).run(args.question)
        if args.trace:
            print(json.dumps(res.to_json(), indent=1, ensure_ascii=False))
        print(res.answer)
    elif args.mode == "rag":
        out, passages = rag_answer(model, r.get("hybrid"), args.question, cfg["agent"]["search_k"], cfg["llm"]["max_tokens"])
        print(out.text)
        print("sources:", ", ".join(p["id"] for p in passages))
    else:
        print(closed_book_answer(model, args.question, cfg["llm"]["max_tokens"]).text)


def _meta(cfg, retr, emb_info) -> dict:
    from .corpus import load_docs

    m = cfg["llm"]
    try:
        commit = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, check=False).stdout.strip()
    except OSError:
        commit = ""
    try:
        import llama_cpp

        llama_version = llama_cpp.__version__
    except ImportError:
        llama_version = None
    return {
        "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "code_commit": commit,
        "llm": {**MODEL_INFO["llm"], "file": Path(m["model_file"]).name + " (+ part 00002)"},
        "embedding": {**MODEL_INFO["embedding"], "file": Path(cfg["embedding"]["model_file"]).name},
        "corpus": {"pages": len(load_docs(cfg.repo_path(cfg["corpus"]["snapshot"]))), "chunks": len(retr.chunks),
                   "license": "ROS 2 docs (Jazzy), CC BY 4.0"},
        "chunking": dict(cfg["chunking"]),
        "retrieval": dict(cfg["retrieval"]),
        "decoding": {"temperature": m["temperature"], "top_k": m["top_k"], "seed": cfg["seed"], "max_tokens": m["max_tokens"]},
        "agent": dict(cfg["agent"]),
        "llama_cpp_python": llama_version,
        "python": platform.python_version(),
    }


def _gpu_name() -> str:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, check=False).stdout.strip()
        return out or "unknown"
    except OSError:
        return "unknown"


def cmd_eval(cfg, args):
    from .evaluate import bench_generation, compact_trace, eval_qa, eval_retrieval, eval_tools
    from .pipeline import read_jsonl

    parts = set(args.parts.split(","))
    split = args.split
    results = _load_results()
    retr, emb_info = _retrievers(cfg)
    results["meta" if split == "test" else "meta_dev"] = _meta(cfg, retr, emb_info)
    qa_qs = read_jsonl(QUESTIONS / f"qa_{split}.jsonl")
    if "retrieval" in parts:
        _log("retrieval eval")
        systems = {"bm25": retr.bm25, "dense": retr.dense, "hybrid": retr.hybrid}
        res = eval_retrieval(qa_qs, systems)
        results.setdefault("retrieval", {})[split] = {k: v for k, v in res.items() if k != "items"}
        _write_jsonl(RESULTS / f"retrieval_{split}_items.jsonl", res["items"])
    model = None
    if parts & {"qa", "tools", "bench"}:
        model = _chat(cfg)
        perf = results.setdefault("performance", {})
        perf["gpu"] = _gpu_name()
        perf["llm_load_seconds"] = round(model.load_seconds, 2)
        if emb_info.get("chunks_per_second"):
            perf["embedding"] = {"n_chunks": emb_info["n_chunks"], "chunks_per_second": emb_info["chunks_per_second"]}
    if "bench" in parts:
        _log("throughput bench")
        results["performance"]["bench"] = bench_generation(model)
    if "qa" in parts:
        agent = _agent(cfg, model, retr)
        out = eval_qa(qa_qs, model, retr.get("hybrid"), agent, cfg["agent"]["search_k"], cfg["llm"]["max_tokens"],
                      progress=_log)
        results.setdefault("qa", {})[split] = {"modes": out["result"]["modes"]}
        _write_json(RESULTS / f"qa_{split}_items.json", out["result"]["items"])
        _write_jsonl(RESULTS / "traces" / f"agent_qa_{split}.jsonl", [compact_trace(t) for t in out["traces"]])
    if "tools" in parts:
        agent = _agent(cfg, model, retr)
        tasks = read_jsonl(QUESTIONS / f"tools_{split}.jsonl")
        out = eval_tools(tasks, agent, progress=_log)
        results.setdefault("tools", {})[split] = {"summary": out["result"]["summary"]}
        _write_json(RESULTS / f"tools_{split}_items.json", out["result"]["items"])
        _write_jsonl(RESULTS / "traces" / f"agent_tools_{split}.jsonl", [compact_trace(t) for t in out["traces"]])
    _write_json(RESULTS / "results.json", results)
    print("wrote results/results.json")


def cmd_rescore(cfg, args):
    """Re-apply the current answer rubric to stored answers; no model is loaded."""
    from .evaluate import compact_trace, rescore_qa, rescore_tools
    from .pipeline import read_jsonl

    split = args.split
    results = _load_results()
    qa_path, tools_path = RESULTS / f"qa_{split}_items.json", RESULTS / f"tools_{split}_items.json"
    qa_items = json.loads(qa_path.read_text(encoding="utf-8"))
    before = {m: s["n_correct"] for m, s in results["qa"][split]["modes"].items()}
    results["qa"][split]["modes"] = rescore_qa(qa_items, read_jsonl(QUESTIONS / f"qa_{split}.jsonl"))
    _write_json(qa_path, qa_items)
    tool_items = json.loads(tools_path.read_text(encoding="utf-8"))
    summ = results["tools"][split]["summary"]
    before["tools"] = summ["n_completed"]
    summ["n_completed"] = rescore_tools(tool_items, read_jsonl(QUESTIONS / f"tools_{split}.jsonl"))
    summ["task_completion_rate"] = round(summ["n_completed"] / summ["n_tasks"], 4)
    _write_json(tools_path, tool_items)
    for name in (f"agent_qa_{split}.jsonl", f"agent_tools_{split}.jsonl"):
        p = RESULTS / "traces" / name
        if p.exists():
            _write_jsonl(p, [compact_trace(json.loads(line)) for line in p.read_text(encoding="utf-8").splitlines() if line])
    _write_json(RESULTS / "results.json", results)
    after = {m: s["n_correct"] for m, s in results["qa"][split]["modes"].items()} | {"tools": summ["n_completed"]}
    print(json.dumps({"before": before, "after": after}))


def cmd_tune(cfg, args):
    """Grid search of chunking and fusion settings on the dev split (retrieval recall@5, strict)."""
    from .evaluate import eval_retrieval
    from .pipeline import build_retrievers, embedding_matrix, load_chunks, read_jsonl

    qs = read_jsonl(QUESTIONS / "qa_dev.jsonl")
    emb = _embedder(cfg)
    rows = []
    for mw, ov in [(120, 30), (180, 40), (260, 60)]:
        cfg["chunking"]["max_words"], cfg["chunking"]["overlap_words"] = mw, ov
        chunks = load_chunks(cfg)
        matrix, _ = embedding_matrix(cfg, chunks, emb)
        for wb, wd in [(1.0, 1.0), (1.0, 0.5), (0.5, 1.0)]:
            cfg["retrieval"]["w_bm25"], cfg["retrieval"]["w_dense"] = wb, wd
            r = build_retrievers(cfg, chunks, emb, matrix)
            res = eval_retrieval(qs, {"bm25": r.bm25, "dense": r.dense, "hybrid": r.hybrid})
            row = {"max_words": mw, "overlap_words": ov, "w_bm25": wb, "w_dense": wd, "n_chunks": len(chunks)}
            for name, s in res["systems"].items():
                row[f"{name}_recall@5"] = s["strict"]["recall@5"]
                row[f"{name}_mrr@10"] = round(s["strict"]["mrr@10"], 4)
            rows.append(row)
            _log(json.dumps(row))
    _write_json(RESULTS / "tuning_dev.json", {"split": "dev", "metric": "strict recall@5 / MRR@10", "grid": rows})


def cmd_hand_sample(cfg, args):
    """Write a reproducible random sample of test answers for manual labelling."""
    items = json.loads((RESULTS / f"qa_{args.split}_items.json").read_text(encoding="utf-8"))
    pool = [(mode, it) for mode in ("rag", "agent") for it in items[mode]]
    rng = random.Random(args.seed)
    sample = rng.sample(pool, args.n)
    rows = [{"mode": m, "id": it["id"], "question": it["question"], "answer": it["answer"], "auto_correct": it["correct"]}
            for m, it in sample]
    _write_jsonl(RESULTS / "hand_check_sample.jsonl", rows)
    print(f"wrote {len(rows)} rows to results/hand_check_sample.jsonl")


def _hand_check(results: dict) -> dict | None:
    from .grading import cohens_kappa

    if not HAND_LABELS.exists() or not (RESULTS / "hand_check_sample.jsonl").exists():
        return None
    labels = {(r["mode"], r["id"]): r for r in map(json.loads, HAND_LABELS.read_text(encoding="utf-8").splitlines()) if r}
    sample = [json.loads(line) for line in (RESULTS / "hand_check_sample.jsonl").read_text(encoding="utf-8").splitlines() if line]
    auto, manual = [], []
    for s in sample:
        lab = labels.get((s["mode"], s["id"]))
        if lab is None:
            raise SystemExit(f"missing hand label for {s['mode']} {s['id']}")
        auto.append(bool(s["auto_correct"]))
        manual.append(bool(lab["manual_correct"]))
    n = len(auto)
    agree = sum(a == m for a, m in zip(auto, manual, strict=True))
    return {"n": n, "n_agree": agree, "agreement": round(agree / n, 4), "kappa": round(cohens_kappa(auto, manual), 4),
            "false_pos": sum(a and not m for a, m in zip(auto, manual, strict=True)),
            "false_neg": sum(m and not a for a, m in zip(auto, manual, strict=True)),
            "manual_accuracy": round(sum(manual) / n, 4), "rubric_accuracy": round(sum(auto) / n, 4)}


def cmd_report(cfg, args):
    from .report import render_block, render_summary, replace_readme_block

    results = _load_results()
    hc = _hand_check(results)
    if hc:
        results["hand_check"] = hc
        _write_json(RESULTS / "results.json", results)
    (RESULTS / "summary.md").write_text(render_summary(results), encoding="utf-8")
    readme = REPO_ROOT / "README.md"
    readme.write_text(replace_readme_block(readme.read_text(encoding="utf-8"), render_block(results)), encoding="utf-8")
    print("wrote results/summary.md and updated README.md")


def cmd_checksums(cfg, args):
    for p in sorted(QUESTIONS.glob("*.jsonl")):
        print(hashlib.sha256(p.read_bytes()).hexdigest(), p.name)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ragagent", description=__doc__)
    ap.add_argument("--config", default=None, help="TOML config (default: configs/default.toml)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch-corpus", help="download the docs pages and rebuild the snapshot")
    sub.add_parser("verify-corpus", help="compare local raw HTML with manifest checksums")
    sub.add_parser("build-snapshot", help="re-parse local raw HTML into the snapshot")
    sub.add_parser("build-distros", help="extract data/ros2_distros.csv from the snapshot")
    sub.add_parser("index", help="embed the chunks and cache the matrix")
    s = sub.add_parser("search", help="query a retriever")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=5)
    s.add_argument("--retriever", choices=["bm25", "dense", "hybrid"], default="hybrid")
    a = sub.add_parser("ask", help="answer a question")
    a.add_argument("question")
    a.add_argument("--mode", choices=["agent", "rag", "closed_book"], default="agent")
    a.add_argument("--trace", action="store_true")
    e = sub.add_parser("eval", help="run evaluations and write results/results.json")
    e.add_argument("--split", choices=["dev", "test"], default="test")
    e.add_argument("--parts", default="retrieval,bench,qa,tools")
    sub.add_parser("tune", help="dev-split retrieval grid search")
    rs = sub.add_parser("rescore", help="re-apply the answer rubric to stored answers (no model)")
    rs.add_argument("--split", choices=["dev", "test"], default="test")
    h = sub.add_parser("hand-sample", help="sample answers for manual grading")
    h.add_argument("--split", default="test")
    h.add_argument("-n", type=int, default=30)
    h.add_argument("--seed", type=int, default=0)
    sub.add_parser("report", help="render results/summary.md and the README results block")
    sub.add_parser("checksums", help="print question-set checksums")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    fn = {"fetch-corpus": cmd_fetch_corpus, "verify-corpus": cmd_verify_corpus, "build-snapshot": cmd_build_snapshot,
          "build-distros": cmd_build_distros, "index": cmd_index, "search": cmd_search, "ask": cmd_ask,
          "eval": cmd_eval, "tune": cmd_tune, "rescore": cmd_rescore, "hand-sample": cmd_hand_sample, "report": cmd_report,
          "checksums": cmd_checksums}[args.cmd]
    return fn(cfg, args) or 0


if __name__ == "__main__":
    raise SystemExit(main())
