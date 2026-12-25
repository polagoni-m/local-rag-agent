# local-rag-agent

![Replay of logged agent tool calls and answers](docs/media/demo.gif)

*Replay of logged agent runs: the local model's JSON tool calls (unit conversion, distro table, calculator, document search), the tool responses and the final answers (formatted from committed `results/traces/agent_tools_test.jsonl` and `agent_qa_test.jsonl`; no model was run for this clip)*

A retrieval-augmented, tool-calling LLM agent that runs entirely on a laptop GPU, with a
frozen evaluation set and the failures reported next to the successes.

* **Model:** Qwen2.5-7B-Instruct (Apache-2.0), 4-bit GGUF, run with llama.cpp through
  llama-cpp-python on an RTX 4050 Laptop GPU (6 GB). No API keys, no paid services.
* **Corpus:** 164 pages of the ROS 2 Jazzy documentation (CC BY 4.0), 2,098 chunks.
* **Retrieval:** BM25, dense embeddings (nomic-embed-text-v1.5, Apache-2.0) and a hybrid of
  both by reciprocal rank fusion, compared on the same questions.
* **Agent:** four tools with JSON schemas (`search_docs`, `calculator`, `convert_units`,
  `ros2_distro_info`), schema validation before every call, a step limit, and a JSON trace
  of every model turn and tool call.
* **Evaluation:** retrieval recall@k, answer accuracy (closed-book vs single-shot RAG vs
  agent), tool-call success, and throughput on this machine. All numbers below are generated
  from `results/results.json`; a unit test fails if this README drifts from that file.

## Architecture

```
            question
               |
               v
   +-----------------------+        <tool_call>{"name": ..., "arguments": {...}}</tool_call>
   |  Agent loop (max 5    |  ---->  parse JSON -> validate with jsonschema -> run tool
   |  tool turns + 1 final)|  <----  <tool_response>{"ok": ..., "result": ...}</tool_response>
   +-----------------------+
     |  Qwen2.5-7B-Instruct Q4_K_M (llama.cpp, all layers on GPU, greedy decoding)
     |
     +-- search_docs ------> hybrid retriever = RRF( BM25 , dense cosine )
     |                          |                  |
     |                          |   nomic-embed-text-v1.5 (CPU) over 2,098 chunks
     |                          +-- chunks: heading-delimited sections, 180-word windows, 40 overlap
     +-- calculator -------> AST-whitelisted arithmetic + days_between()
     +-- convert_units ----> table-driven unit conversion (8 dimensions)
     +-- ros2_distro_info -> table extracted from the docs' "List of Distributions"
```

Code map (`src/ragagent/`):

| module | role |
|---|---|
| `corpus.py` | fetch docs pages by script, record SHA-256 per page, HTML -> heading-delimited text |
| `chunking.py` | section-aware word windows with overlap; each chunk carries a `page > section` header |
| `retrieval.py` | BM25 (Okapi), dense cosine index, weighted reciprocal rank fusion |
| `tools.py` | tool implementations, JSON schemas, registry with schema validation |
| `agent.py` | Hermes/Qwen-style `<tool_call>` protocol, parsing, loop with step budget, traces |
| `llm.py` | llama-cpp-python wrappers (chat + embeddings), loaded lazily |
| `grading.py` | evidence-based relevance, recall@k/MRR, keyword answer rubric |
| `evaluate.py`, `report.py`, `cli.py` | evaluation runners, Markdown rendering, `ragagent` CLI |

## Models and data

| item | source (public, no login) | revision / file | licence |
|---|---|---|---|
| LLM | [Qwen/Qwen2.5-7B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF) | `bb5d59e06d9551d752d08b292a50eb208b07ab1f`, `qwen2.5-7b-instruct-q4_k_m-0000{1,2}-of-00002.gguf` (4.4 GiB) | Apache-2.0 |
| Embeddings | [nomic-ai/nomic-embed-text-v1.5-GGUF](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF) | `0188c9bf409793f810680a5a431e7b899c46104c`, `nomic-embed-text-v1.5.Q8_0.gguf` (146 MB) | Apache-2.0 |
| Corpus | [ROS 2 documentation, Jazzy](https://docs.ros.org/en/jazzy/) (repo `ros2/ros2_documentation`, branch `jazzy`) | 164 pages fetched 2026-12-18, SHA-256 per page in `data/corpus/manifest.json` | CC BY 4.0 |

SHA-256 checksums of the model files are in `scripts/download_models.sh`. Qwen2.5-7B was
chosen over Qwen2.5-3B because the 3B model ships under Qwen's own research licence
(listed as `other` on Hugging Face), not Apache-2.0; the Q4_K_M 7B file fits in 6 GB of
VRAM with an 8k context. The parsed corpus
snapshot (330 KB gzipped) is committed with attribution in `data/corpus/README.md`; raw
HTML and models stay outside the repository.

## Setup (WSL2 / Linux, no sudo)

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"                     # enough for the unit tests and BM25 search

# Local inference: llama-cpp-python built with CUDA. If the CUDA toolkit lacks cuBLAS,
# the pip wheel nvidia-cublas (matching the toolkit's major version) provides it;
# llm.py preloads it from site-packages at runtime. If CMake then reports that the target
# CUDA::cublas was not found, also pass -DCUDA_cublas_LIBRARY=<wheel>/lib/libcublas.so and
# -DCUDA_cublasLt_LIBRARY=<wheel>/lib/libcublasLt.so in CMAKE_ARGS and put <wheel>/include
# on CPATH, where <wheel> is the nvidia/cu13 folder in site-packages.
CMAKE_ARGS="-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=89" pip install "llama-cpp-python==0.3.38"

bash scripts/download_models.sh             # ~4.6 GB into ~/data/rag/models
ragagent index                              # embed the 2,098 chunks once (cached)
```

## Usage

```bash
ragagent search "how do I record a bag" --retriever hybrid
ragagent ask "When does ROS 2 Humble reach end of life, and how many days is that after its release?" --trace
ragagent ask "Which QoS setting gives latched topics?" --mode rag
ragagent eval --split test                  # retrieval, throughput, QA (3 modes), tool use
ragagent report                             # render results/summary.md and the README tables
pytest -q                                   # no model needed
```

## Evaluation method

The question sets in `eval/questions/` were written before any system run and are frozen
(checksums in `FROZEN.sha256`, enforced by a test). Tuning used only the dev split; the test
split was run once with the settings committed before that run.

* **Retrieval** (36 answerable test questions). Each question names its gold page and a short
  verbatim evidence string. A retrieved chunk is relevant (strict) if it is from the gold page
  and contains the evidence; lenient drops the page condition. Recall@k is the share of
  questions with a relevant chunk in the top k; MRR@10 averages 1/rank of the first one.
* **Answer accuracy** (40 test questions: 36 answerable, 4 about things not in the corpus).
  Rubric: every keyword group must appear in the answer on token boundaries; for the 4
  unanswerable questions the answer must say the documentation does not cover it. Three
  modes share the same model and decoding: closed-book (no retrieval), single-shot RAG
  (hybrid top-4 passages in the prompt) and the agent.
* **Tool use** (24 test tasks). Per tool call: valid JSON, schema-valid, executed without a
  tool error. Per task: right tool on the first call, right arguments on some call of the
  expected tool (numeric tolerance, unit aliases, or the expression evaluating to the right
  value), and task completed (final answer passes the keyword rubric).
* **Determinism.** temperature 0, top-k 1, seed 0. llama.cpp on GPU is not guaranteed to be
  bit-identical across builds or GPUs, so a rerun elsewhere may differ slightly.

## Results

<!-- RESULTS:START (generated by `ragagent report`; do not edit by hand) -->

**Retrieval, test split (36 answerable questions; strict = gold page + evidence string)**

| retriever | recall@1 | recall@3 | recall@5 | recall@10 | MRR@10 | lenient recall@5 | median latency |
|---|---|---|---|---|---|---|---|
| bm25 | 66.7% | 83.3% | 88.9% | 94.4% | 0.760 | 88.9% | 1.0 ms |
| dense | 58.3% | 80.6% | 86.1% | 94.4% | 0.711 | 88.9% | 127.9 ms |
| hybrid | 63.9% | 88.9% | 91.7% | 97.2% | 0.760 | 94.4% | 123.6 ms |

**Answer accuracy, test split (40 questions: 36 answerable, 4 unanswerable; keyword rubric)**

| mode | overall | answerable | abstained correctly | median latency | median output tokens |
|---|---|---|---|---|---|
| closed_book | 11/40 (27.5%) | 11/36 | 0/4 | 0.60 s | 22.5 |
| rag | 38/40 (95.0%) | 34/36 | 4/4 | 1.03 s | 24 |
| agent | 35/40 (87.5%) | 33/36 | 2/4 | 2.94 s | 90.5 |

**Tool use, test split (24 tasks, 26 tool calls)**

| metric | value |
|---|---|
| valid JSON tool calls | 100.0% |
| schema-valid tool calls | 100.0% |
| calls executed without tool error | 96.2% |
| right tool on first call | 91.7% |
| right arguments (expected tool) | 91.7% |
| task completed (final answer correct) | 21/24 (87.5%) |
| tasks answered without any tool call | 0 |
| tasks that hit the step limit | 0 |

**Throughput on this machine**

| measurement | value |
|---|---|
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU, 6141 MiB |
| model load time (warm, GGUF files in the OS page cache) | 1.2 s |
| decode speed (median of 3) | 38.6 tokens/s |
| prompt processing (median of 3) | 1884 tokens/s |
| corpus embedding (CPU, 2098 chunks) | 79.7 chunks/s |
| retrieval latency | per-query median in the retrieval table; dense and hybrid include embedding the query on the CPU |

<!-- RESULTS:END -->

95% Wilson intervals, because the sets are small: RAG 38/40 is 83-99%, agent 35/40 is
74-95%, closed-book 11/40 is 16-43%, tool tasks 21/24 is 69-96%, hybrid recall@5 33/36 is
78-97% (BM25 32/36: 75-96%; dense 31/36: 71-94%). The retrieval differences between the
three retrievers are within these intervals; the gap between closed-book and RAG is not.

**Rubric fix after the test run.** The first scoring of the test answers used a token-boundary
rule that also required a boundary after punctuation, so the frozen keyword `__node:=` could
never match `--remap __node:=my_turtle`. The rule was fixed (commit "Fix rubric boundary
check...") and the stored answers re-scored without re-running the model: RAG 37 -> 38,
agent 34 -> 35 (question t19 in both). Pre-fix scores: `results/rubric_v1_test_scores.json`.

## Failure analysis

Every miss on the test split, from `results/*_test_items.json` and the traces:

**Retrieval (hybrid, strict, outside the top 5: 3 of 36).**
* t31 "When does Humble reach end of life?" No retriever finds the answer in the top 10. The
  date is one row of the distribution table on the `Releases` page; the query matches the
  Humble release-notes page instead, which never states the EOL date.
* t18 "Which command shows how many publishers and subscribers a topic has?" The passage with
  `ros2 topic info` is ranked 6 (hybrid) and not in BM25's top 10: the question's words
  ("how many publishers") do not occur in the passage, which only shows the command's output.
* t15 (`ros2 pkg create --build-type ament_python`): rank 9 under the strict rule, rank 3
  under the lenient rule; the same command appears verbatim on other tutorial pages.
* BM25 and dense fail on different questions (BM25 misses t18/t22/t24/t31 in its top 5, dense
  misses t15/t18/t19/t29/t31), which is why fusion helps recall@3 to recall@10.

**Single-shot RAG (2 of 36 answerable wrong).** Both are the retrieval misses above (t18,
t31). In both cases the model said the documentation does not cover it rather than inventing
an answer.

**Agent (5 of 40 wrong).**
* t01: answered "the documentation does not cover" without calling `search_docs`, despite the
  system-prompt rule (a prompt-following failure).
* t22: searched, got the Humble release note about `static_transform_publisher`, and
  recommended that tool; the right one (`tf2_echo`) was not in its passages.
* t32: chose `ros2_distro_info` instead of searching the release-schedule page, and computed
  "4 years" from the table (the docs say 4 years and 11 months).
* t39 (false premise "Priority Boost QoS policy"): searched, found nothing, but still described
  "Priority Boost" as an executor feature, a hallucination.
* t40 ("Orbital Otter" release date): the agent answered "is not recognized", which a person
  would accept as an abstention, but the rubric's abstention phrases do not include it. This
  is a grader false negative; the frozen rubric was not changed after seeing it.
* The agent beat single-shot RAG on t31 by using the distribution table and on t18 by naming
  `ros2 topic info`, but lost on t01, t22, t32 and t39, and on t40 under the rubric. On documentation questions, one retrieval pass with the full question
  was more reliable than letting the model write its own (shorter) search queries.

**Closed-book (29 of 40 wrong).** Without retrieval the same model got 11 right, mostly
common CLI commands. It accepted the false premise of all 4 unanswerable questions, for
example giving a release date for the non-existent "Orbital Otter" and describing a
non-existent `ros2 topic rewind` command.

**Tool use (3 of 24 tasks wrong; 2 more used a different tool than expected).**
* k18: the model passed `"kilted_kaiju"`; the lookup did not normalise underscores and returned
  an error that listed "Kilted Kaiju" among the known names, and the model then said Kilted
  Kaiju was not a known distribution. (Name normalisation was added after the test run,
  see below; it is not reflected in the numbers.)
* k20: `search_docs` returned a Kilted release note about the new `-i` option first, and the
  model copied its placeholder: `ros2 bag play -i subset [storage_id]`.
* k13: the answer "1073.74 MB" is correct, but the frozen keyword `1073.7` does not match
  `1073.74` under the whole-number rule; another grader false negative, left as is.
* k02, k03: the model used `calculator` instead of `convert_units` (counted against "right tool
  on first call"); both answers were correct.

**Rubric false negatives.** The failure review above found two correct answers that the
keyword rubric marked wrong (t40, k13). So the rubric slightly under-counts correct answers;
it did not clearly over-count in any case reviewed (the borderline cases are described
under Limitations).

**Changes made after the test run, and a re-run at the current code.** `ros2_distro_info` now
accepts `kilted_kaiju`, `Kilted-Kaiju`, etc. The tables above are the frozen test run (code
41b4358, answers re-scored with the rubric fix). The whole test evaluation was later re-run at
commit f7458d5, which includes the name fix, with a separately built llama-cpp-python on the
same laptop (`results/rerun_head/`). The embedding matrix, all retrieval ranks and all 120 QA
answers were byte-identical to the frozen run. Tool use went from 21/24 to 22/24 tasks
completed, because k18 now gets the Kilted Kaiju row; decode was 38.9 tokens/s. The fix was
made after seeing k18 fail on the test split, so 21/24 stays the reported number.

## Limitations

* Small, self-written evaluation sets (36 retrieval, 40 QA, 24 tool tasks) with wide
  intervals. The questions were written by the same person who built the system, and many
  reuse the documentation's wording, which favours BM25.
* Keyword rubric with known false negatives (above); no LLM-as-judge was used. Three borderline
  cases: the agent's t18 answer says the documentation gives no specific command and then
  names the right one, `ros2 topic info` (counted as correct), the agent's t38 answer says `ros2 topic rewind` is not documented but then
  guesses what it might do (counted as a correct abstention), and a closed-book t23 answer
  gives the identity quaternion as (1, 0, 0, 0), right in w-first order but not in ROS's
  x, y, z, w order (counted wrong). Some keyword groups are loose; t07 accepts the word "no".
* One model, one quantisation, one run. Greedy decoding with a fixed seed is repeatable on this
  machine, but llama.cpp GPU kernels are not guaranteed bit-identical across GPUs or builds.
* No reranker (a cross-encoder was optional and was not built).
* Each tool result reaches the model as at most 4,000 characters of JSON, so the last passage of a
  long search can be cut. In the reported run this applied to 14 of 39 tool calls on the QA set and
  1 of 26 on the tool tasks.
* Dense and hybrid latency (~125 ms per query) is dominated by embedding the query on the CPU;
  the embedding model was kept off the 6 GB GPU to leave room for the 7B model.
* The corpus is one snapshot of the Jazzy docs (2026-12-18); live pages change.
* The agent is a plain prompt-and-parse loop without grammar-constrained decoding; all 26 test
  tool calls happened to be valid JSON, but nothing enforces it.

## Docs

- [Design notes](docs/DESIGN_NOTES.md): pipeline, key equations, design choices and where each result comes from.

## Licence

Code: MIT, see `LICENSE`. Corpus text: ROS 2 documentation, Open Robotics and contributors,
CC BY 4.0, converted to plain text (see `data/corpus/README.md`). Models are downloaded at
run time and are not redistributed here.
