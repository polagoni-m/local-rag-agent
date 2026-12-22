# Design notes

## What it does

`ragagent` answers questions about the ROS 2 Jazzy documentation with a locally run LLM (Qwen2.5-7B-Instruct, 4-bit
GGUF, through llama-cpp-python). It compares three ways of answering on the same frozen question sets: closed-book,
single-shot retrieval-augmented generation (RAG), and a tool-calling agent with four JSON-schema tools. Retrieval is
BM25, dense embeddings (nomic-embed-text-v1.5) or a reciprocal-rank-fusion hybrid of both. All data is real public
documentation (164 pages, CC BY 4.0, snapshot committed); the question sets were written by the author and frozen
before any system run. The throughput numbers were measured on the machine named in
[`results/results.json`](../results/results.json) (NVIDIA GeForce RTX 4050 Laptop GPU, 6141 MiB).

## How it works

```mermaid
flowchart TD
    A[docs.ros.org Jazzy pages] -->|corpus.py: fetch, SHA-256, HTML to sections| B[data/corpus snapshot<br/>164 pages]
    B -->|chunking.py: 180-word windows, 40 overlap| C[2,098 chunks]
    C --> D[BM25Index<br/>retrieval.py]
    C -->|llm.py: nomic-embed on CPU| E[DenseIndex<br/>retrieval.py]
    D --> F[HybridRetriever<br/>weighted RRF]
    E --> F
    Q[question] --> CB[closed-book<br/>pipeline.py]
    Q --> RAG[single-shot RAG<br/>pipeline.py: top-4 passages]
    Q --> AG[Agent loop<br/>agent.py]
    F --> RAG
    AG -->|tool_call JSON| T[ToolRegistry<br/>tools.py: jsonschema validate]
    T --> S[search_docs]
    T --> K[calculator]
    T --> U[convert_units]
    T --> R[ros2_distro_info]
    S --> F
    CB --> L[Qwen2.5-7B Q4_K_M<br/>llm.py, GPU]
    RAG --> L
    AG --> L
    L --> G[grading.py<br/>recall@k, MRR, keyword rubric]
    G --> EV[evaluate.py / cli.py eval]
    EV --> RES[results/*.json]
    RES -->|report.py| MD[results/summary.md + README tables]
```

Stages:

1. **Corpus.** [`src/ragagent/corpus.py`](../src/ragagent/corpus.py) fetches the configured pages
   ([`configs/default.toml`](../configs/default.toml), `[corpus]` include/exclude patterns), records a SHA-256 per page
   in [`data/corpus/manifest.json`](../data/corpus/manifest.json) and converts HTML into heading-delimited sections.
2. **Chunking.** [`src/ragagent/chunking.py`](../src/ragagent/chunking.py) splits each section into overlapping word
   windows that never cross a section boundary, and prefixes each chunk with a `page > section` header.
3. **Retrieval.** [`src/ragagent/retrieval.py`](../src/ragagent/retrieval.py): `BM25Index`, `DenseIndex` (exact
   cosine over normalised embeddings), and `HybridRetriever` / `rrf_fuse`. The embedding matrix is built and cached by
   [`src/ragagent/pipeline.py`](../src/ragagent/pipeline.py).
4. **Answering.** [`src/ragagent/pipeline.py`](../src/ragagent/pipeline.py) has `closed_book_answer` and `rag_answer`;
   [`src/ragagent/agent.py`](../src/ragagent/agent.py) runs the `<tool_call>` loop (`Agent.run`) with a step budget
   and one final answer turn; [`src/ragagent/tools.py`](../src/ragagent/tools.py) holds the tools, their JSON schemas
   and the validating registry. Model wrappers are in [`src/ragagent/llm.py`](../src/ragagent/llm.py).
5. **Grading and evaluation.** [`src/ragagent/grading.py`](../src/ragagent/grading.py) implements evidence-based
   relevance, recall@k/MRR and the keyword rubric; [`src/ragagent/evaluate.py`](../src/ragagent/evaluate.py) runs the
   retrieval, QA, tool-use and throughput evaluations; [`src/ragagent/cli.py`](../src/ragagent/cli.py) wires them to
   `ragagent eval`, `ragagent tune` and `ragagent rescore`.
6. **Report.** [`src/ragagent/report.py`](../src/ragagent/report.py) renders `results/summary.md` and the README
   block; [`tests/test_readme_results.py`](../tests/test_readme_results.py) fails if the README drifts from
   `results/results.json`.

## Key equations

**Okapi BM25** with a positive idf ([`retrieval.py`](../src/ragagent/retrieval.py), `BM25Index.__init__` and
`BM25Index.scores`). $f_{t,d}$ is the count of term $t$ in chunk $d$, $|d|$ the chunk length in tokens,
$\overline{|d|}$ the mean length, $N$ the number of chunks, $n_t$ the number of chunks containing $t$; $k_1 = 1.2$,
$b = 0.75$ from the config:

$$\mathrm{idf}(t) = \ln\left(1 + \frac{N - n_t + 0.5}{n_t + 0.5}\right), \qquad
s_{BM25}(q,d) = \sum_{t \in q} \mathrm{idf}(t)\,\frac{f_{t,d}\,(k_1 + 1)}{f_{t,d} + k_1\left(1 - b + b\,\frac{|d|}{\overline{|d|}}\right)}$$

**Dense cosine score** (`DenseIndex.scores`, `_normalise`), with $e(\cdot)$ the embedding of the prefixed text
(`search_query: ` / `search_document: `):

$$s_{dense}(q,d) = \frac{e(q)^\top e(d)}{\lVert e(q)\rVert\,\lVert e(d)\rVert}$$

**Weighted reciprocal rank fusion** (`rrf_fuse`), over the top `fusion_depth` = 50 candidates of each retriever $r$,
$\mathrm{rank}_r(d)$ starting at 1, $k_{rrf} = 60$, weights $w_r$ from the config:

$$s_{RRF}(d) = \sum_{r} \frac{w_r}{k_{rrf} + \mathrm{rank}_r(d)}$$

**Chunk windows** (`window_words`): with $M$ = `max_words` and $O$ = `overlap_words`, window $j$ starts at word
$j(M - O)$; a final window adding fewer than `min_words` new words is merged into the previous one.

**Recall@k and MRR@10** (`grading.py`, `retrieval_metrics`), with $\rho_i$ the rank of the first relevant chunk for
question $i$ (relevant = from the gold page and containing every evidence string, `chunk_is_relevant`), over $n$
questions:

$$\mathrm{recall@}k = \frac{1}{n}\sum_{i} \mathbf{1}[\rho_i \le k], \qquad
\mathrm{MRR@10} = \frac{1}{n}\sum_{i} \frac{\mathbf{1}[\rho_i \le 10]}{\rho_i}$$

**Keyword rubric** (`keyword_correct`, `contains_term`): an answer $a$ is correct if every keyword group $G_j$ has at
least one alternative $g$ that occurs in the normalised answer on token boundaries; unanswerable questions instead
require a match of one of the abstention patterns (`is_abstention`):

$$\mathrm{correct}(a) = \bigwedge_{j} \bigvee_{g \in G_j} \mathrm{contains}(a, g)$$

**95 % Wilson score interval** for a count $k$ of $n$, $\hat p = k/n$, $z = 1.96$
([`tests/test_readme_results.py`](../tests/test_readme_results.py), `_wilson`, which checks the interval prose in the
README against the committed counts):

$$\frac{\hat p + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat p(1-\hat p)}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}$$

**Tool-argument check** (`evaluate.py`, `check_args`): a numeric argument $v$ with expected value $v^\*$ and tolerance
$\tau$ (default $10^{-3}$) passes if $|v - v^\*| \le \tau \max(1, |v^\*|)$.

## Design choices

- **Hybrid RRF rather than a single retriever**, because BM25 and dense miss different test questions (BM25 misses
  t18/t22/t24/t31 in its top 5, dense misses t15/t18/t19/t29/t31), and rank fusion needs no score calibration between
  the two. Equal weights and 180/40 windows were picked on the dev split only (`ragagent tune`,
  [`results/tuning_dev.json`](../results/tuning_dev.json)): every grid point reached the same dev recall@5, and this
  setting had the highest hybrid MRR@10 (0.8889).
- **Section-aware chunks with a `page > section` header** rather than fixed windows over whole pages, because the
  heading often holds the key term that the body only implies, and a chunk never mixes two sections.
- **Exact dense search** (a matrix-vector product) rather than an approximate index, because 2,098 chunks is small.
- **Embedding model on the CPU** (`n_gpu_layers = 0` for the embedder), to leave the 6 GB GPU for the 7B model; the
  cost is ~125 ms per dense query.
- **Qwen2.5-7B Q4_K_M rather than Qwen2.5-3B**, because the 3B model is not under Apache-2.0; the 7B Q4_K_M file fits
  the GPU with an 8k context.
- **Prompt-and-parse tool protocol with `jsonschema` validation before every call** rather than grammar-constrained
  decoding; invalid JSON or schema errors are returned to the model as tool errors and counted.
- **Deterministic keyword rubric rather than an LLM judge**, so scores are reproducible and re-scorable from stored
  answers (`ragagent rescore`); its known false negatives are listed in the README instead of being patched after the
  test run.
- **Frozen questions with checksums** ([`eval/questions/FROZEN.sha256`](../eval/questions/FROZEN.sha256), enforced by
  [`tests/test_frozen_questions.py`](../tests/test_frozen_questions.py)) and a dev/test split, so tuning cannot see the
  test questions.

## Limits and assumptions

- Small, self-written evaluation sets: 36 answerable retrieval questions, 40 QA questions (4 unanswerable), 24 tool
  tasks. Differences between the three retrievers are within the 95 % Wilson intervals given in the README; only the
  closed-book vs RAG gap is clearly outside them.
- Many questions reuse the documentation's wording, which favours BM25.
- The keyword rubric has known false negatives (t40, k13) and some loose keyword groups; no LLM judge was used.
- One model, one quantisation, one test run at temperature 0 / top-k 1 / seed 0. llama.cpp GPU kernels are not
  guaranteed bit-identical across GPUs or builds.
- No reranker; no grammar-constrained decoding.
- One corpus snapshot (2026-12-18); the live pages change.
- Throughput numbers are for one laptop GPU and are not a comparison across GPUs or machines.
- A tool fix (distro-name normalisation) was made after the test run; the reported 21/24 tool tasks is the
  pre-fix result, and the post-fix re-run is reported separately.

## Where the numbers come from

All README tables are rendered by `ragagent report` ([`report.py`](../src/ragagent/report.py)) from
[`results/results.json`](../results/results.json), which `ragagent eval --split test`
([`cli.py`](../src/ragagent/cli.py), `cmd_eval`) writes.

| Headline result | Producing code | Output file |
|---|---|---|
| Hybrid strict recall@5 91.7 %, recall@10 97.2 %, MRR@10 0.760 (BM25 88.9 %, dense 86.1 % recall@5) | `evaluate.eval_retrieval` via `ragagent eval` | [`results/results.json`](../results/results.json), per question [`results/retrieval_test_items.jsonl`](../results/retrieval_test_items.jsonl) |
| Answer accuracy: closed-book 11/40, RAG 38/40, agent 35/40 | `evaluate.eval_qa`, re-scored with `ragagent rescore` | [`results/results.json`](../results/results.json), [`results/qa_test_items.json`](../results/qa_test_items.json) |
| Pre-fix rubric scores (RAG 37, agent 34), kept for reference | scored at commit 41b4358 before the rubric fix; `ragagent rescore` then re-applied the fixed rubric | [`results/rubric_v1_test_scores.json`](../results/rubric_v1_test_scores.json) |
| Tool use: 100 % valid JSON and schema-valid calls, 21/24 tasks completed | `evaluate.eval_tools` | [`results/results.json`](../results/results.json), [`results/tools_test_items.json`](../results/tools_test_items.json) |
| Agent traces (every turn and tool call) | `Agent.run`, `evaluate.compact_trace` | [`results/traces/`](../results/traces/) |
| Decode 38.6 tokens/s, prompt processing 1884 tokens/s, load 1.2 s, embedding 79.7 chunks/s, RTX 4050 Laptop GPU | `evaluate.bench_generation`, `cli._gpu_name` | [`results/results.json`](../results/results.json) (`performance`) |
| Chunking and fusion grid on the dev split | `ragagent tune` (`cli.cmd_tune`) | [`results/tuning_dev.json`](../results/tuning_dev.json) |
| Agent prompt v1 vs v2 on the dev split (v2 used for the test run) | `ragagent eval --split dev` | [`results/dev_runs/`](../results/dev_runs/) |
| Re-run at a later commit: 22/24 tool tasks, decode 38.86 tokens/s | `ragagent eval --split test` | [`results/rerun_head/results.json`](../results/rerun_head/results.json) |
| 95 % Wilson intervals (e.g. RAG 38/40: 83-99 %) | README text, checked by `_wilson` in [`tests/test_readme_results.py`](../tests/test_readme_results.py) | [`README.md`](../README.md) |
