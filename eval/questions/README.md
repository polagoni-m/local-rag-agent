# Frozen evaluation sets

These files were written before any retrieval or model run, and are frozen.
`FROZEN.sha256` holds their checksums and `tests/test_frozen_questions.py` fails if
any file changes. Tuning (chunk size, fusion weights, prompts) is done on the `dev`
files only; the `test` files are used once per reported run.

## `qa_dev.jsonl` (20) / `qa_test.jsonl` (40)

| field | meaning |
|---|---|
| `type` | `factoid`, `command`, `reasoning` or `unanswerable` |
| `gold_docs` | page(s) of the corpus that answer the question |
| `evidence` | short verbatim string(s) from the gold page that a relevant chunk must contain |
| `answer_keywords` | list of groups; each group is a list of accepted alternatives |

* **Retrieval relevance (strict):** a retrieved chunk is relevant if it comes from one of
  `gold_docs` and contains every `evidence` string (case-insensitive, whitespace and
  quote characters normalised). **Lenient** drops the page condition (the evidence
  string may also appear on other pages). Unanswerable questions are excluded from
  retrieval metrics.
* **Answer correctness:** an answer is correct if every keyword group has at least one
  alternative present in the normalised answer, matched on token boundaries (so `0`
  does not match inside `101`). For `unanswerable` questions the group `__ABSTAIN__`
  means the answer must say the information is not in the documentation (see
  `ABSTAIN_PATTERNS` in `src/ragagent/grading.py`).

## `tools_dev.jsonl` (8) / `tools_test.jsonl` (24)

| field | meaning |
|---|---|
| `expected_tool` | the tool a correct solution has to call |
| `arg_check` | per-argument check for at least one call of `expected_tool` (`approx`, `unit`, `contains`, `contains_any`, `evaluates_to`), or `null` when any arguments are acceptable |
| `answer_keywords` | final-answer rubric, same rule as above |
