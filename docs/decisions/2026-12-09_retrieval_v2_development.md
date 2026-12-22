# Decision: retrieval v2, developed on the pilot split only

Recorded 2026-12-09 22:01 JST, before any part of retrieval v2 was
implemented or run. At that time no query plan, MedCPT encoding, v2 retrieval
or relevance judgment existed.

## Supervisor's feedback

Date and occasion: not recorded. The supervisor's own words were not recorded
either. The author's summary of the feedback (verbatim):

```text
我老师觉得如果只有bm25的话检索出来的内容也并没有很精准，想要更精准一些的内容数据，这样的话后续构建opm的元素也更加准确
```

English translation: my supervisor felt that with BM25 alone, the retrieved
content is not very precise, and wanted more precise content data, so that the
OPM elements built afterwards are also more accurate.

## Background (the author's brief, verbatim)

```text
- 实验 2 只换 E_q：C1–C3 和 judge 的 prompt、schema、模型设置都和 thesis-test-v1 完全相同。这样 BM25 与 v2 之间的差别只来自检索。
- 我们的事后审计显示，瓶颈主要在查询：用整道题去查，找不到支持各个推理步骤的段落；换成聚焦的短查询就能找到。所以 v2 先做查询规划，再做混合检索和重排。
```

## Timing

Retrieval v2 was decided after the author had seen the results of
`thesis-test-v1` on the 28 test questions. The decision is therefore not blind
to the test results.

When this was decided, the following were already known:
- all results of `thesis-test-v1` on the 28 test questions;
- the judge's agreement with the author's manual evaluation, and the DeepSeek
  cross-check;
- the post hoc diagnostics (`2026-12-03_posthoc_diagnostics.md`), including
  item 1, the source audit with focused BM25 queries.

What does not depend on any test output:
- development, parameter selection and every check use only the 20 pilot
  questions;
- the candidates and the selection rule below are fixed before any v2
  retrieval or relevance judgment exists, and they use retrieval metrics only.

## Scope: the pilot only

- Questions: `data/versions/thesis-v0.2/inputs/pilot_questions.jsonl`
  (20 questions, sha256 `9278e0de…`). Only `id`, `question` and `options` are
  read.
- No model call, query planning or retrieval is run on any evaluation
  question: neither on the 28 test questions of `thesis-v0.2` nor on any
  question added to the evaluation set later (`thesis-v0.3`).
- The corpus `medqa-textbooks-en-v1` (85,073 passages) is encoded as a whole;
  this involves no question.
- No git tag is created.

## Retrieval v2

### 1. Query planning

- Model and settings as C1–C3: `gpt-6.2-sol`, reasoning effort medium,
  max output tokens 16,000, no sampling parameters, strict structured output.
  Prompts in `prompts/retrieval_query_plan/`, schema
  `schemas/retrieval_query_plan.json`.
- Input: `id`, `question` and `options` only.
- Output:
  - `tested_concept`: one sentence, at most 200 characters;
  - `queries`: 2–4 short queries, each at most 30 English words, for
    retrieving textbook passages that explain the tested concept and the
    related mechanisms.
- The prompt instructs:
  - do not decide which option is correct;
  - describe the tested concept, the key findings of the case, and the
    mechanisms that need to be explained;
  - never write one option into a query as the answer; if options are
    mentioned, all of them are treated equally;
  - no patient-specific values in the queries.
- One call per question. The plans are written once to
  `experiments/retrieval_plans/<run_id>/`, with the prompt and schema hashes,
  the token counts and the cost. Every variant uses the same plans.
- The original query (the stem and the four option texts, as for the BM25
  `E_q`) is kept as the *original* channel.

### 2. MedCPT encoding

- Models: `ncbi/MedCPT-Article-Encoder`, `ncbi/MedCPT-Query-Encoder` and
  `ncbi/MedCPT-Cross-Encoder`, each pinned to a recorded Hugging Face revision
  (commit hash).
- Passages: the Article Encoder with the input [textbook name, passage text],
  max_length 512, the [CLS] vector, fp32, eval mode. MPS if available,
  otherwise CPU.
- Queries: the Query Encoder with max_length 64 (MedCPT's setting), for the
  planned queries only. The original query is too long and uses BM25 only.
- The vectors stay in a local, gitignored directory next to `passages.jsonl`.
  Only a manifest is committed: model revisions, device, batch size, passage
  count, vector dimension, sha256 of the vector and passage files, time.
- A trial on 200 passages estimates the time of the full run before the full
  run starts.

### 3. Hybrid retrieval and reranking

For each question:
- **Channels.** The original query: BM25 only. Each planned query: BM25 and
  MedCPT (inner product). BM25 is `src/evidence/bm25.py` with the parameters
  and tokenizer of the existing `E_q` (k1 = 1.5, b = 0.75).
- **Fusion.** The top k_c of every channel, fused with RRF:
  score = Σ 1 / (60 + rank), rank from 1. Ties are broken by corpus position.
- **Reranking.** The MedCPT Cross-Encoder scores every fused candidate (the
  union of the channels' top k_c). An over-long pair is truncated on the
  passage side only. The 10 highest reranker scores form `E_q` (v2); ties go to
  the higher RRF score, then to corpus position.
- **Reranker scoring.**
  - *max*: a passage's score is its highest score over the planned queries;
  - *concept*: the score for `tested_concept` alone.
- **Score cache.** Cross-Encoder scores are cached by (sha256 of the query
  text, passage id), so that the variants do not compute the same score twice.
  The cache holds one model revision and setting; it is kept in a local,
  gitignored directory and never committed.
- **Output.** The format of the BM25 retrieval (passage ids and scores only),
  plus every channel's ranks, in
  `experiments/retrieval/medqa-textbooks-en-v1__hybrid-v2-<variant>_k10/`, with
  the configuration, the model revisions, the vector sha256 and the run id of
  the query plans.
- **Reproducibility.** The same inputs give exactly the same id sequence; a
  test checks this with a fake encoder and a fake cross-encoder.

## Retrieval quality on the pilot

### Relevance judge

- Model and settings as the frozen judge: `gpt-6.2-astra`, reasoning effort
  medium, max output tokens 16,000, no sampling parameters, strict structured
  output. New prompt and schema (`prompts/retrieval_relevance_judge/`); the
  frozen judge's files are not changed.
- Input: the question and the options (no answer) and one passage.
- Labels:
  - `mechanism`: states a fact or mechanism needed to answer the question or
    to explain its key findings;
  - `topical`: on the topic, but does not state what is needed;
  - `irrelevant`: not relevant.
- Reason: at most 200 characters.
- One call per (question id, passage id), over the union of the top 10 of all
  13 retrievals (12 variants and BM25). The order is shuffled with seed
  20261209.
- An invalid output is not retried and counts as `irrelevant`. Invalid outputs
  are reported.

### Metrics (`scripts/score_retrieval.py`)

Computed per question, then averaged over the 20 questions:
- **mechanism@10**: mechanism passages in the top 10, divided by 10;
- **P@10**: mechanism or topical passages in the top 10, divided by 10;
- **nDCG@10**: gains 2 / 1 / 0 for mechanism / topical / irrelevant;
  DCG = Σ_{r=1..10} gain_r / log2(r + 1). The ideal DCG uses the 10 highest
  gains among all judged passages of the question (all 13 retrievals);
  nDCG = 0 when the ideal DCG is 0;
- **questions with at least one mechanism passage** in the top 10.

Question-level bootstrap as in `scripts/stats_test.py`: 10,000 replicates,
seed 20261129, 95% percentile intervals, for each retrieval and for each
variant's paired difference from BM25.

### Manual check

- 60 judged pairs, drawn with seed 20261209. The sheet does not show the
  judge's label.
- The sheet contains textbook text, so it is written to a local directory
  outside the repository and not committed. The committed key holds the seed,
  the pairs and the input hashes.
- After the author has labelled it: raw agreement and Cohen's kappa
  (unweighted) between the author and the judge.

## Candidates and selection rule

- **Candidates:** k_c ∈ {30, 50, 100} × original channel {kept, dropped} ×
  reranker scoring {max, concept}: 12 variants. Baseline: BM25, the existing
  `E_q` (`experiments/retrieval/medqa-textbooks-en-v1__bm25_k10`).
- **Rule:**
  1. the highest mean mechanism@10 on the pilot;
  2. if tied, the higher mean nDCG@10;
  3. if still tied, the smaller k_c;
  4. if still tied, the first in the order: original channel kept before
     dropped, then *max* before *concept*.
- Only these retrieval metrics count. No downstream result (C1–C3 outputs,
  accuracy, judge results) is used.
- **Order of work:** query planning (20 calls) → 13 retrievals → relevance
  judge (the deduplicated top-10 pairs of all 13) → scores → selected variant.

## Experiment 2: only E_q changes

- C1–C3 and the judge keep the prompts, schemas, configs and model settings of
  `thesis-test-v1`, byte for byte (`configs/FROZEN.json`,
  `scripts/freeze_config.py --check`). The agent, LLM client and judge code
  does not change.
- **Choosing E_q in a run.** The retrieval directory is not set in any config:
  `scripts/run_condition.py` reads it from `src/experiment/inputs.py`
  (`RETRIEVAL_DIR`, the BM25 `E_q`). The runner gets a command-line option
  `--retrieval-dir`, whose default is that directory. The run manifest already
  records the retrieval path and its sha256. No prompt, schema or config hash
  changes.
  - With `--retrieval-dir`, the runner refuses to start, before any call,
    unless (a) the corpus sha256 recorded in the directory's retrieval
    manifest matches the current corpus manifest and passage file, and
    (b) every question of the split has a non-empty retrieval record.
  - Without the option, the runner behaves exactly as before; a test checks
    this.
  - `scripts/rerun_verifier.py` is not changed.
- **Pipeline check** (not evidence): with the selected v2 `E_q`, C1, C2 and C3
  run once each on the pilot, to confirm that the outputs are valid and the
  cost is normal. The judge is not run, and the outputs are not used for any
  choice.
- **Freeze preparation:** `configs/FROZEN_v2.json` with the v1 hashes
  (identical to `FROZEN.json`), the prompt and schema hashes of the query
  planning and the relevance judge, the v2 retrieval configuration and model
  revisions, and the sha256 of the vector and passage files. No tag.

## Cost caps (pilot, OpenAI)

- Query planning: 1 USD. Relevance judge: 15 USD. Pipeline check: 6 USD.
- Before each call, a reservation at the model's prices must fit under the
  cap, as in the existing runners.
- Before every API run, the number of calls and the estimated cost are
  reported to the author. Nothing is called before the author confirms.

## Records

- No textbook text, no vector derived from it, and no file containing passage
  text is committed; only ids, scores, manifests and sha256.
- API keys are read only from environment variables. Raw outputs are written
  once.

## Further decisions

Every further development decision is appended to this record with its time,
and committed before the step that depends on it is run.

### 2026-12-09 22:14 JST: step 1, query planning

Recorded before any query-planning call.

- Files (sha256):
  - `prompts/retrieval_query_plan/system.md` `b2e8a7b4d65134ef69d3002b84092bd714d824ffcbbe2cc3e2b1f73b3bf396f9`
  - `prompts/retrieval_query_plan/user.md` `a02d544b2b235ad799c0734b7c40d501bd5697c8d748f90aa397881cbc190bbd`
  - `schemas/retrieval_query_plan.json` `908d0fc7f2f57fdd90d9f3c0e8e96ed4d60dcb0c5b0dd770dacc5a56e9700150`
  - `configs/retrieval_query_plan.json` `be2e00ada6659bfee62cefbc09840d7ffe5aa1bb26747f4d3081ebe07e62b0f9`
    (`gpt-6.2-sol`, reasoning effort medium, 16,000 max output tokens,
    at most 30 words per query)
  - code: `src/evidence/query_plan.py`, `scripts/plan_retrieval_queries.py`.
- The schema limits `tested_concept` to 200 characters and `queries` to two
  to four strings. The word limit is checked locally, not in the schema.
- A plan is valid if the call completed, its output is JSON that matches the
  schema, the tested concept is not blank and every query has 1 to 30 words
  (whitespace-separated). Invalid plans are neither retried nor repaired, and
  their number is reported.
- A question without a valid plan (invalid content, or an API failure that
  `--resume` could not fill) keeps its BM25 top 10, the v1 `E_q`, in every v2
  variant.
- Diagnostic only, without effect on validity: for each query, the options
  whose whole text it contains (case-insensitive, at word boundaries). A plan
  *singles out* an option if one of its queries contains the text of at least
  one option but not of all four. Paraphrases are not detected. The count is
  reported with the plans.
- One run: 20 calls, one per pilot question. Before each call, 10,000 input
  plus 16,000 output tokens at 2 / 10 USD per million (0.18 USD) must fit
  under the 1 USD cap minus the cost of all calls of the run so far. The
  largest planning prompt is 3,789 bytes, well below 10,000 tokens. A call
  that fails after the client's single retry on a network or rate-limit error
  is planned again with `--resume` at the same commit; a plan with invalid
  content is never planned again.
- Outputs: `experiments/retrieval_plans/<run_id>/` (manifest, one record per
  call, one plan per question, `complete.json`). They contain no textbook
  text and are committed.

### 2026-12-09 22:20 JST: step 1, the run in two parts

Recorded before any query-planning call.

- The author confirmed the run (cap 1 USD) and the four decisions of the
  previous entry. The author also asked that one question be planned first,
  to confirm that the API accepts the schema (including `minItems` and
  `maxItems`), and the other 19 only after that.
- `--limit N` now plans only the first N questions. The run (`question_ids`
  in its manifest) still covers all 20 pilot questions, and `--resume` plans
  the others in the same run, at the same commit. Each question is planned
  once, and the 1 USD cap covers both parts.
- Part 1: `--limit 1`. Part 2 (`--resume`, 19 calls) starts only if that call
  completed, which shows that the API accepted the schema. Otherwise nothing
  more is sent and the outcome is reported to the author; a schema change
  would be recorded here first.
- An API failure in part 2 does not stop the run; its question is planned
  with a further `--resume`.
- After the run, step 2 does not start. The author first sees:
  - the tested concept and the queries of all 20 questions;
  - the number of valid plans;
  - the number of questions that keep the v1 `E_q`;
  - the number of plans that single out an option;
  - the cost.

  The author then decides whether to continue or to revise the prompt on
  the pilot.
- If the prompt is revised, the revision is recorded here before it is
  made. All 20 pilot questions are then planned again with the final version,
  in a new run. Retrieval v2 uses the plans of that final run; earlier runs
  stay in the repository as development records.

### 2026-12-09 22:32 JST: step 1, prompt revision; design trade-off; a diagnostic analysis for experiment 2

Recorded before the prompt is changed.

**Review of the first run** (`20261209T132102Z_plan_pilot_aa62d74`, reviewed
by the author):
- all 20 plans are valid;
- the verbatim diagnostic flags 2 plans (#13, #16), in both cases because the
  option texts are worded differently; both queries name all four options;
- by meaning, one query covers only 2 of the 4 options: #5
  (`mq_b4c1b4472d00`), query 2;
- 5 tested concepts begin with "The question tests" or "This question tests".

**Prompt revision.** Only `prompts/retrieval_query_plan/system.md` changes;
the user prompt, the schema and the config stay as they are. Exactly two
sentences change:
1. Item 1 of "Return" becomes: "`tested_concept`: the medical concept the
   question tests, in one sentence of at most 200 characters. State the
   concept itself; do not begin with phrases such as "The question tests" or
   "This question tests"."
2. The second rule becomes: "Never write one option into a query as the
   answer. An option counts as mentioned when a query uses its wording, a
   synonym or a more specific concept that falls under it (for example, one
   particular disease for an option that names a class of diseases). If the
   queries mention one option in this sense, they must mention all four in
   the same way."

Revised `system.md`: sha256
`b5e5f43603ae8a7cc7a354a52957dcd2038cf47ff5aa25d921bf33f577d387b4` (was
`b2e8a7b4…`).

**Rerun.**
- All 20 pilot questions are planned again with the revised prompt, in one
  new run: cap 1 USD; the reservation and the validity rule are unchanged.
- The first run is kept as a superseded development record. A file
  `superseded.json` is added to its directory and names the new run; no
  existing file changes.
- Retrieval v2 uses the plans of the new run, unless a further revision is
  recorded here.
- Reported to the author after the rerun:
  - the number of valid plans;
  - the number of tested concepts that begin with "The question" or "This
    question" (case-insensitive; the target is 0);
  - the number of plans that single out an option (verbatim diagnostic),
    with a check by meaning;
  - the new plans of #5 and #13;
  - the cost.
- If none of these shows a problem, step 2 starts.

**Design trade-off (deliberately not changed).**
- The planned queries describe the key findings of the case and the
  mechanisms that explain them. They can therefore point the retrieval
  toward one option without naming it. In the first run, for example:
  - #12, query 3 ("venous stasis, postoperative hypercoagulability");
  - #16, query 3 ("myocardial viability");
  - #9, query 3 ("ventricular preload").
- This is intended: the gain in precision comes from it.
- The consequence: v2 evidence reflects the planner's understanding of the
  case. If that understanding is wrong, the retrieval can find "support"
  for a wrong hypothesis. The thesis reports this as a limitation of
  experiment 2.

**Pre-registered diagnostic analysis for experiment 2.**
- The support metrics of experiment 2 are reported separately for the
  correctly and the incorrectly answered questions, by the method of item 3
  of the post hoc diagnostics (`docs/decisions/2026-12-03_posthoc_diagnostics.md`).
- Metrics, per condition:
  - per unit, the label shares and the strict supported-element rate, as
    computed by `scripts/score_judge.py`;
  - the support-path grounding of item 3: paths all / partly / not grounded,
    path relations, and of these the relations with grounding none.
- Correctness comes only from `scripts/score_run.py`, called in-process.
- Only aggregate numbers for the two groups are output. No answer letter and
  no per-question correctness appear.
- Purpose: to show whether v2 evidence also appears to support wrong
  answers (the trade-off above). It is a diagnostic, not a test of a
  hypothesis.

### 2026-12-09 22:42 JST: step 2, MedCPT encoding (implementation and trial)

Recorded before the trial.

**Outcome of the step-1 review.** The rerun
`20261209T133313Z_plan_pilot_7b9081a` showed no problem:
- 20 valid plans;
- no tested concept begins with "The/This question";
- the verbatim diagnostic flags #1 and #13, but each flagged query names all
  four options, in other wording;
- by meaning, no query mentions only some of the options;
- cost 0.0655 USD (step 1 in total: 0.1220 USD).

So step 2 starts, as recorded at 22:32 JST.

**Environment.**
- A separate virtual environment, `.venv-retrieval` (Python 3.11.3,
  gitignored), installed from `requirements-retrieval.txt`: the test
  requirements plus torch 2.15.0, transformers 5.27.0, tokenizers 0.23.3,
  huggingface_hub 2.6.0, safetensors 0.8.0 and numpy 2.4.6.
- CI and the environment of the v1 experiments do not install it. The tests
  use fake encoders; `src/evidence/medcpt.py` imports torch only when a real
  model is loaded.

**Models.** Pinned in `configs/retrieval_v2_medcpt.json` to Hugging Face
commit hashes (each last changed on 2023-12-03):
- `ncbi/MedCPT-Article-Encoder` `d05a736da4bb84ee4057b7f7999485be6ed85465`
- `ncbi/MedCPT-Query-Encoder` `d83a36cc6b8e3a5c5e9d9d6ba156808c1643dcbc`
- `ncbi/MedCPT-Cross-Encoder` `71caf65d4927987813984f54c284405a13fcca49`

The weights go to the local Hugging Face cache, outside the repository, with
telemetry off.

**Encoding** (`scripts/encode_corpus_medcpt.py`):
- Input per passage: the text pair [`book` field as stored, passage text].
- Truncation: `longest_first` at 512 tokens. Passages have at most 200
  words, so truncation is rare.
- Vector: the [CLS] vector of the last hidden state, fp32, eval mode, no
  gradients.
- Device: MPS if available, otherwise CPU.
- Batches of 32, in corpus order (no sorting by length).

**Outputs.**
- Vectors: `data/corpus/medqa-textbooks-en-v1/medcpt/<run_id>/`, with
  `article_vectors.f32` (float32, little-endian, row-major, no header) and
  `ids.json`. Gitignored and never committed.
- Manifest: `experiments/medcpt_encodings/<run_id>/manifest.json`,
  committed. It contains no text and no vectors: the model revision and
  library versions, the device, the batch size, the passage count, the
  dimension, the sha256 of the vector, id and passage files, and the times.

**Trial** (`--trial 200`):
- 200 passages drawn with `random.Random(20261209).sample` over the corpus
  positions, encoded in corpus order.
- Estimate for the full run: the model load time plus 85,073 passages at
  the steady rate (every batch but the first). The model is downloaded
  before the trial, so the load time does not include the download.
- Device check on MPS: the first batch is also encoded on the CPU. The
  largest absolute difference and the lowest cosine similarity are
  recorded.

**Reproducibility.** Encoding again on MPS may not reproduce the vector bytes
exactly. The sha256 in the manifest identifies the vectors that are used.

The full encoding (`--all`) starts only after the author has seen the trial
and confirmed it.

### 2026-12-09 22:53 JST: step 2, the full encoding (completion and checks)

Recorded before the full run.

**Trial result and confirmation.**
- The trial `20261209T134339Z_medcpt-article_trial200_9c5fd39`:
  - steady rate 31.2 passages/s;
  - estimate for all 85,073 passages: 45.5 min;
  - MPS against the CPU: largest difference 3.8e-06, lowest cosine 1.0.
- The author confirmed the full run, on two conditions:
  1. the result may not look complete before it is;
  2. the vectors are checked after the run.

**Atomic completion.**
- The run writes into `data/corpus/medqa-textbooks-en-v1/medcpt/<run_id>.incomplete/`.
  - It starts with `run.json`, which says that the directory is not a result.
  - `article_vectors.f32` and `ids.json` follow.
- Only after encoding and every check below have passed:
  - `complete.json` is written (vector and id sha256, rows);
  - the directory is renamed to `<run_id>/` in one `os.rename`, in the same
    parent directory;
  - the committed manifest `experiments/medcpt_encodings/<run_id>/manifest.json`
    is written after the rename.
- If the run is interrupted, only the `.incomplete` directory is left, without
  `complete.json` and without a manifest. Such a directory is never used.
- There is no resume: a new run starts from the beginning under a new run id.
- If a check fails:
  - `verification_failed.json` goes into the `.incomplete` directory;
  - the script exits with status 1;
  - there is no rename and no manifest.

**Checks** (`evidence.medcpt.verify_vectors`):
- The number of rows equals the number of passages: 85,073.
- No value is NaN or infinite. The range of the row L2 norms is recorded.
- `ids.json` equals the ids of `passages.jsonl` in file order.
  - The file is read again from disk for this check, independently of the
    list that was encoded.
  - The ids are unique.
- The manifest records:
  - the sha256 of the id list (ids joined by `\n` in row order, UTF-8);
  - the sha256 of `ids.json`.
- 20 rows are encoded again:
  - drawn with `random.Random(20261209).sample` over the rows;
  - their inputs come from the fresh read;
  - the model is loaded again, on the same device.
  - Pass: every value is finite, and the lowest cosine similarity to the
    stored rows is at least 0.999.
  - The lowest cosine and the largest absolute difference are reported.

**Running.**
- In the background from a clean working tree, under `caffeinate -is`, so the
  machine does not sleep. The machine is on mains power and the lid stays
  open.
- While it runs, the code and tests of step 3 are written:
  - hybrid retrieval, RRF, cross-encoder reranking, the score cache;
  - tests with fake encoders only.
- Not during the run: no change to the encoding code, and no retrieval.
- After the run, only the manifest is committed, and work stops until the
  author has seen the times and the check results.

### 2026-12-09 23:12 JST: step 3, hybrid retrieval and reranking (implementation)

Recorded before any v2 retrieval. Written while the corpus was being encoded;
nothing here uses the vectors.

**Code.**
- `src/evidence/hybrid.py`: channels, fusion, reranking, score cache, input
  checks.
- `src/evidence/rerank.py`: the Cross-Encoder.
- `scripts/retrieve_evidence_v2.py`.
- `configs/retrieval_v2_hybrid.json`.
- Tests with fake models only: `tests/test_retrieve_evidence_v2.py`.

**One run, all 12 variants.**
- The channels of each question are computed once. Each channel keeps its
  top 100, the largest k_c, and a variant uses the first k_c of them.
- Variant names: `kc<k_c>-<orig|noorig>-<max|concept>`.
- Output directories:
  `experiments/retrieval/medqa-textbooks-en-v1__hybrid-v2-<name>_k10/`.

**Channels.**
- Original query: the stem and the option texts A–D, as built by
  `scripts/retrieve_evidence.py`.
  - BM25 over the passage text, with the tokenizer and parameters of the v1
    `E_q`.
  - Before any model is loaded, the run checks that this channel's top 10
    equals the v1 `E_q` of every pilot question: ids, ranks and scores. If it
    does not, the run stops.
- Planned queries:
  - BM25 as above;
  - MedCPT: the Query Encoder (max_length 64, [CLS], fp32, MPS) against the
    Article Encoder vectors of step 2. The score is the inner product,
    computed as `math.fsum` of the products of the float32 values: each
    product is exact, and the sum is correctly rounded.
- Ties within a channel go to the lower corpus position.

**Fusion.**
- RRF as recorded, summed exactly with fractions, so equal sums are equal.
- Ties go to the lower corpus position. This matters only when the reranker
  scores tie as well.

**Reranking.**
- Pair: [query text, `<book>. <passage text>`]. This is the passage in the
  form given to the Article Encoder ([book, text]), written as one string, as
  MedCPT writes an article: title, then abstract.
- `only_second` truncation at 512 tokens. The score is the logit of the
  single output; fp32, eval mode, no gradients, MPS.
- Pairs scored, for each question with a valid plan:
  - passages: the union of all its channels' top 100, the original channel
    included;
  - texts: each planned query, and then the tested concept.

  This covers every variant; a variant uses only its own candidates.
- Order: question, then query (tested concept last), then corpus position.
  Batches of 32. Each (query text, passage) pair is scored once.

**Score cache.**
- The file `data/corpus/medqa-textbooks-en-v1/medcpt/cross_scores/<16 hex>.jsonl`
  is gitignored.
- Its first line is the setting:
  - the model provenance (revision, device, library versions);
  - the passage format;
  - the batch size;
  - the corpus sha256.
- Every further line is one score, appended and never changed.
- A file made with another setting is not used.
- An interrupted run keeps the scores already written, and the next run
  scores only the rest.

**Outputs.**
- `pilot.jsonl`, per question:
  - the v1 fields: rank, passage id, and score (the reranker score, to 6
    decimals);
  - the RRF score;
  - the rank in every used channel, within its k_c;
  - the number of candidates;
  - the source: `hybrid-v2`, or `bm25-v1-fallback` with the reason.
- `manifest.json`:
  - the variant, the method, and the config files with their sha256;
  - the plan run: id, sha256 of its manifest and plan files, fallback
    questions;
  - the vector manifest, with the sha256 of the manifest, the vectors and the
    ids;
  - both model provenances;
  - the v1 `E_q` (sha256) and the result of the original-channel check;
  - the cache counts: pairs needed, taken from the cache, and scored;
  - the number of planned queries over 64 tokens and of pairs over 512
    tokens, i.e. truncated;
  - the times, git and the code sha256.
- The 12 directories are written as `<name>.incomplete` and renamed when all
  12 are complete. The run refuses to start if any of them exists.

**Inputs, checked before any model is loaded.**
- Plans come only from a planning run that:
  - has `complete.json` and no `superseded.json`;
  - planned the pilot split, with the same question ids and the same
    question-file sha256.

  A question without a plan file, or with an invalid plan, keeps the v1
  `E_q`.
- Vectors come only through the committed manifest of an encoding of the
  whole corpus that passed its checks. Moreover:
  - the Article Encoder revision equals the configuration's;
  - the vector directory is not `.incomplete` and has `complete.json`;
  - the sha256 of `ids.json` and of the vector file are checked again;
  - the ids equal the corpus order.

**Models.** The Query Encoder and the Cross-Encoder are not in the local
Hugging Face cache yet. They are downloaded at the pinned revisions, with
telemetry off, before the first run.

**Running.**
- The step-3 run starts only after the author has seen the result of the full
  encoding and confirmed it.
- It makes no API call.
- Expected time:
  - the BM25 index and the channels: a few minutes;
  - the Cross-Encoder: about 20,000–70,000 pairs, depending on the overlap
    of the channels. At the Article Encoder's rate (31 per second) that is
    10–40 minutes.

### 2026-12-10 13:30 JST: step 3, copies of identical passages; the run

Recorded before any v2 retrieval.

**Full encoding.** The run `20261209T135712Z_medcpt-article_all_a96a1d8`
passed every check. The author has seen the result and confirmed it.

**Confirmed by the author.**
- The three implementation points of the 23:12 JST entry:
  - the Cross-Encoder's passage side `<book>. <passage text>`;
  - the run stops unless the original channel's top 10 equals the v1 `E_q`;
  - one run computes all 12 variants, and the (query text, passage) scores
    are cached.
- The Query Encoder and the Cross-Encoder may be downloaded at the pinned
  revisions, with telemetry off.

**Copies of identical passages.** In the corpus, 24 groups of passages have
the same book and the same text. 27 passages are a later copy of an earlier
one. They were found when the vectors were checked. The author's rule:
- v2 keeps one passage per content when it picks the final top 10. Passages
  with the same book and the same text count as one passage.
  - Walking down the reranked list, a passage whose content is already in
    the list is skipped. The list is filled from further down.
  - Of the copies, the one with the lowest corpus position is kept.
- Not affected:
  - the ranking within each channel: a copy keeps its own rank there, and
    RRF uses those ranks;
  - the check of the original channel's top 10 against the v1 `E_q`.
- Reported: for each of the 12 variants, the number of copies skipped on
  the pilot.
- v1 does not change. Only the copies in its `E_q` are counted (see below).

**Implementation.** The rule relies on these details.
- **Reranker scores.** The Cross-Encoder scores each (query text, content)
  pair once, under the passage id of the first copy (the lowest corpus
  position). The other copies take that score, so copies have equal reranker
  scores by construction.
  - Scored separately, copies could get slightly different scores: on MPS
    the padding of a batch can change the rounding. The order of the copies
    would then depend on rounding.
- **Channel scores.** Copies also have equal channel scores.
  - BM25 reads the same text.
  - Their vectors are identical. This is checked again before any model is
    loaded, and the run stops if a copy's vector differs from that of its
    first copy.
- **Why the first copy is kept.** Ties go to the lower corpus position in
  every channel. So whenever a channel's top k_c holds a later copy, it also
  holds the first copy, at a better rank. The first copy therefore has the
  higher RRF score, and in the reranked list it comes before its other
  copies. The run stops with an error if this ever fails.
- **Too few distinct passages.** The run stops if a question has fewer than
  10 distinct passages among its candidates.
- **Questions without a valid plan.** The same rule applies to their BM25
  ranking: the original channel, whose top 10 is the v1 `E_q`. Without a copy
  in that top 10, the result is exactly the v1 `E_q`.
  - This replaces "keeps its BM25 top 10, the v1 `E_q`" in the 22:14 JST
    entry.
  - It does not affect the pilot, where all 20 plans are valid.
- **Outputs.**
  - Each record lists its skipped copies (`skipped_duplicates`): the passage
    id of the copy skipped and of the copy kept.
  - Each manifest counts the copies skipped and the questions with at least
    one.

**Copies in the v1 `E_q`** (`scripts/count_duplicate_passages.py`).
- **Inputs.**
  - The v1 `E_q` records `pilot.jsonl` (20 questions) and `test.jsonl`
    (28 questions) in
    `experiments/retrieval/medqa-textbooks-en-v1__bm25_k10`. Only the
    passage ids and ranks are read.
  - The passage file.
  - No question file and no answer is read.
- **Counted per split.**
  - The passages in a question's top 10 whose content equals that of a
    passage ranked higher in the same top 10. These are the passages the
    rule above would skip.
  - The number of questions with at least one such passage.
- **Output.** Only these counts, with the sha256 of the inputs, in
  `experiments/retrieval_checks/v1_bm25_k10_duplicates.json`. It contains
  no question id and no passage id.

**The run.**
- **Models.**
  - The two models are downloaded at the pinned revisions, with telemetry
    off.
  - Both are then loaded once offline (`HF_HUB_OFFLINE=1`), to check the
    download. The Cross-Encoder scores one made-up pair; no corpus text and
    no question is used.
- **One run.**
  - `scripts/retrieve_evidence_v2.py` runs from a clean working tree, with:
    - the final plans `20261209T133313Z_plan_pilot_7b9081a`;
    - the vectors of `20261209T135712Z_medcpt-article_all_a96a1d8`.
  - It runs in the background, under `caffeinate -is`, with
    `HF_HUB_OFFLINE=1`. The machine is on mains power and the lid stays open.
  - It makes no API call.
- **After the run.**
  - The 12 output directories (ids and scores only) are committed.
  - Reported to the author:
    - the time;
    - the copies skipped in each variant;
    - the copies in the v1 `E_q`;
    - the result of the original-channel check;
    - for each variant, the mean number of passage ids its top 10 shares
      with the v1 `E_q`, over the 20 questions.
- **Before step 4.** Work then stops. The author is told the number of
  relevance-judge calls (the distinct (question, passage) pairs in the top 10
  of all 13 retrievals) and the cost estimate. Nothing is called before the
  author confirms.

### 2026-12-10 16:05 JST: step 4, the relevance judge with supported options; secondary metrics; MedCPT weight files

Recorded before any step-4 code is written and before any relevance-judge
call.

**Step 3.** The author has seen the result of the run (`84151ef`) and
confirmed it.

**The author's decisions.**
1. The relevance judge still sees no answer. Besides `label` and `reason` it
   returns `supports_options`: the letters of the options that the passage
   directly supports or explains. The list may be empty or hold several
   letters. The prompt says clearly that the judge goes only by what the
   passage states, not by its own medical knowledge.
2. `scripts/score_retrieval.py` reads the pilot reference answers from
   `evaluator_only/`, only when scoring, and outputs only aggregate numbers.
   It adds two secondary metrics, with the same bootstrap:
   - correct-option evidence@10: the passages whose `supports_options`
     contains the correct option;
   - distractor evidence@10: the passages whose `supports_options` is not
     empty but does not contain the correct option.
3. The selection rule does not change: mechanism@10, then the recorded tie
   rules. The new metrics are a diagnostic only and do not enter the
   selection.
4. The fallback keeps the copy rule of the 13:30 JST entry.
5. The three MedCPT models are loaded with `use_safetensors=False`, from the
   pinned `pytorch_model.bin` only. Every formal run sets `HF_HUB_OFFLINE=1`.

**Judge input and output.** Model, settings, labels, pairs, order and
invalid outputs as recorded under "Relevance judge". In addition:
- Files: `prompts/retrieval_relevance_judge/system.md` and `user.md`,
  `schemas/retrieval_relevance_judge.json`,
  `configs/retrieval_relevance_judge.json` (the frozen judge's model,
  settings and prices; seed 20261209). Their sha256 are recorded before the
  run.
- Input:
  - the question stem;
  - the options, one per line (`A. <text>`), as C1–C3 receive them;
  - the passage as C1–C3 receive it: `[<passage id>]`, then the text. The id
    names the textbook.
  - Nothing about the retrievals that returned the passage.
- Output (strict structured output):
  - `label`: `mechanism`, `topical` or `irrelevant`;
  - `supports_options`: at most 4 letters, each A–D; may be empty;
  - `reason`: at most 200 characters.
- The prompt says:
  - judge only what the passage states. The judge's own medical knowledge is
    not evidence. The question and the options show what is relevant; the
    facts must come from the passage;
  - list an option only if the passage itself states a fact that supports it
    as the answer, or explains it with respect to what the question asks. A
    mention of the option is not enough;
  - leave an option out if connecting it to the passage needs a medical fact
    that neither the passage nor the question states.
- `supports_options` is read as a set: the order carries no meaning and a
  repeated letter counts once. The schema does not forbid a repeat; the
  number of outputs with one is reported.
- A judgment is valid if the call completed and the output is JSON that
  matches the schema. An invalid output is not retried. It counts as
  `irrelevant`, with no option.

**Records of the judge run.**
- Committed, in `experiments/retrieval_relevance/<run_id>/`:
  - `manifest.json`: the configuration, the prompt and schema hashes, the
    sha256 of the question file, the passage file and the 13 retrieval
    files, git, the cap;
  - `pairs.json`: the pairs in the order of the calls;
  - `judgments/<nnnn>.json`, one per call: the ids, the validity and the kind
    of an invalid output, the label, `supports_options`, the tokens, the
    cost, and the sha256 of the rendered prompts and of the local record;
  - `complete.json`: counts and cost.
- Not committed: the reason and the error messages, since they can quote the
  passage. Each call's full record, with the raw output, is written once to
  the gitignored `data/corpus/medqa-textbooks-en-v1/relevance_judge/<run_id>/`.
- An API failure (after the client's single retry) leaves the pair without a
  judgment. `--resume` fills it at the same commit, as in step 1. No pair is
  judged twice.

**Secondary metrics.**
- Per question, over the top 10. Both are counts (0–10), not divided by 10:
  - correct-option evidence@10;
  - distractor evidence@10.
- Averaged over the 20 questions, with the bootstrap recorded above, on the
  same replicates as the other metrics: intervals for each retrieval and for
  each variant's paired difference from BM25.
- They do not depend on the label. An invalid output lists no option.
- The answers are read only through `score_run.load_gold`, for the pilot
  split only, and kept in memory. The output holds only means, intervals and
  paired differences: no answer letter and no per-question value of these
  two metrics.

**Scoring.**
- `scripts/score_retrieval.py` refuses to score unless:
  - every pair in the top 10 of the 13 retrievals has a judgment;
  - the retrieval files have the sha256 recorded in the judge manifest.
- Ties are exact. mechanism@10 is compared as a fraction. nDCG@10 is compared
  as computed: the same code, in the same order, gives the same value for
  the same labels.
- Output: `experiments/retrieval_scores/<judge run_id>/scores.json`, with
  aggregate numbers only.

**MedCPT weight files.**
- What the pinned revisions hold (the Hub's file list, read today; nothing
  downloaded):
  - Article Encoder and Query Encoder: `pytorch_model.bin` and
    `model.safetensors`;
  - Cross-Encoder: `pytorch_model.bin` only.
- So steps 2 and 3 loaded the `model.safetensors` of the Article and Query
  Encoders: transformers prefers that file, and the local cache holds no
  `.bin` of these two. They loaded the Cross-Encoder's `pytorch_model.bin`.
- From now on, all three loaders:
  - pass `use_safetensors=False`;
  - refuse to load unless `HF_HUB_OFFLINE=1` is set. Offline, transformers
    5.27 starts no format conversion and asks the Hub nothing.
- The manifests record both settings. The Cross-Encoder's score cache is
  keyed by its setting, which now includes them, so a later run starts a new
  cache file.
- **Check before the switch.** No API call and no corpus text.
  - Download the `pytorch_model.bin` of the Article and Query Encoders at the
    pinned revisions, with telemetry off. Its sha256 must equal the Hub's LFS
    sha256.
  - Compare each `.bin` with the `model.safetensors` of the same revision:
    tensor names, shapes, dtypes and values, exactly.
  - Load each model both ways, offline, and compare the state dicts exactly.
  - Commit the result as `experiments/retrieval_checks/medcpt_weight_files.json`
    (sha256 and outcomes only).
  - If any tensor differs, the step-2 vectors and the step-3 query vectors
    came from weights other than the `.bin`. The author then decides before
    anything else runs with these models.
- The step-2 vectors and the step-3 outputs are not recomputed.

**Before the judge run.** The author sees the full prompt, the schema and a
cost estimate from the actual prompt lengths. Nothing is called before the
author confirms. The entry for the run then records the file hashes, the
number of calls and the cap.

### 2026-12-10 16:25 JST: step 4, supported options as the answer only; the run; step 5

Recorded before any relevance-judge call.

**The author's decisions.**
1. `supports_options` lists only the options that what the passage states
   supports as the answer. The other half of the 16:05 JST rule, "or explains
   it with respect to what the question asks", is dropped.
   - The author's reason: a passage that shows why a distractor does not fit
     is useful evidence for ruling it out. It should not count as distractor
     evidence.
   - A passage that supports several options as candidate answers may still
     list several letters.
2. Confirmed as recorded at 16:05 JST:
   - the reason stays local;
   - the two secondary metrics are counts (0–10);
   - `supports_options` is read as a set, and the number of outputs with a
     repeated letter is reported.
3. The run goes in two parts (below), with a cap of 15 USD in all.
4. After the run, step 5 follows without a further confirmation: the scores
   and the selection by the recorded rule. The sheet of 60 pairs for the
   manual check is made at the same time.
5. Work then stops before step 6, the pipeline check of C1–C3 on the pilot.

**Prompt and schema.** Changes from the version the author saw:
- `system.md`, opening sentence: "which options the passage directly
  supports or explains" becomes "which options the passage supports as the
  answer".
- `system.md`, item 2 of "Return", now reads: "`supports_options`: the
  letters of the options that the passage supports as the answer. An option
  counts only if what the passage states supports that option as the answer
  to the question. A mere mention of the option is not enough, and a passage
  that shows why an option does not fit does not support it. Leave an option
  out if connecting it to the passage needs a medical fact that neither the
  passage nor the question states. The list may be empty, and it may contain
  several letters if the passage supports several options as candidate
  answers."
  - The clause on a passage that shows why an option does not fit states the
    author's reason in the prompt.
- Schema: the description of `supports_options` becomes "The letters of the
  options that the passage supports as the answer; empty if none."
- `user.md` and the configuration do not change.
- Files (sha256):
  - `prompts/retrieval_relevance_judge/system.md` `c39bceb2bdfead0787782bfbaefc512d42494c6ed14bce1102701070f220e358`
  - `prompts/retrieval_relevance_judge/user.md` `e3e898e2959c3563781f93024368f069d711d32ccef4131a503ff4abf67584f0`
  - `schemas/retrieval_relevance_judge.json` `3df02407fc1a033507b9fa3a40c50264af7ad0648558cdc27ce43c770ad0e0df`
  - `configs/retrieval_relevance_judge.json` `ac019ef0ddab6a7532036f471b1d58385d84d6dbb4737a708938f4805efac578`

**MedCPT weight files: the result of the check.** In
`experiments/retrieval_checks/medcpt_weight_files.json`, run offline at
`f0bdd94`:
- Article and Query Encoders:
  - the pinned `pytorch_model.bin` and `model.safetensors` match the Hub's
    LFS sha256;
  - their 199 tensors agree in name, dtype, shape and value;
  - loaded with `use_safetensors` False and True, the state dicts are
    identical.
- Cross-Encoder: the pinned `pytorch_model.bin` matches its sha256 and loads
  with `use_safetensors=False`.
- So `use_safetensors=False` changes no weight that steps 2 and 3 used. The
  step-2 vectors and the step-3 outputs stand.
- Every formal run sets `HF_HUB_OFFLINE=1`. The three model loaders and the
  two MedCPT scripts refuse to start without it.

**The run.** `scripts/judge_retrieval_relevance.py`, from a clean working
tree at the commit of this entry, with `OPENAI_API_KEY` from the environment,
under `caffeinate -is`.
- Part 1, `--limit 10 --max-cost-usd 15`: the first 10 pairs of the shuffled
  order.
- Part 2, `--resume <run> --max-cost-usd 15`: the other 583 pairs, at the
  same commit. It starts only if:
  - all 10 calls of part 1 returned a valid output; and
  - the cost of part 1, divided by 10 and multiplied by 593, is at most
    12 USD.

  Otherwise nothing more is sent, and the outcome is reported to the author.
- The cap of 15 USD covers both parts, with a reservation of 0.72 USD before
  each call.
- An API failure in part 2 is filled by a further `--resume` at the same
  commit.

**Step 5, after the run.**
- The judge outputs, without reasons, are committed.
- `scripts/score_retrieval.py` scores the 13 retrievals and selects the
  variant by the recorded rule. Its output is committed.
- The manual check (`scripts/make_relevance_check_sheet.py`):
  - 60 pairs, drawn with `random.Random(20261209).sample` from all judged
    pairs sorted by (question id, passage id). The rows keep the order in
    which they were drawn.
  - Each row has the question stem, the options and the passage as the judge
    saw it. It also has empty columns for the label and for
    `supports_options`, and a notes column.
  - A definitions sheet copies, verbatim, the prompt's rule paragraph ("Judge
    only what the passage states. …") and items 1 and 2 of its "Return".
  - The sheet shows no judge label, reason, `supports_options`, retrieval or
    answer.
  - The sheet contains textbook text, so it goes to a local directory outside
    the repository, next to it:
    `../opm-medical-qa-thesis-local/retrieval_relevance_check/`.
  - Committed: the key in `experiments/manual_eval_keys/`, with the seed, the
    60 pairs, the judge run with its hashes and the sheet's sha256.
  - The agreement measure for `supports_options` is recorded before the
    author's labels are compared with the judge's.
- Work then stops before step 6. The author is told:
  - the cost and the number of invalid outputs;
  - the metric table of the 13 retrievals with the bootstrap intervals;
  - the selected variant;
  - where the sheet is.

### 2026-12-10 17:40 JST: step 5 confirmed; agreement measures of the manual check; limitations

Recorded before the author labels the sheet of the manual check, so before
any label of the author exists, and before step 6 is prepared.

**The author's decisions.**
1. The step-5 result stands: `kc30-noorig-concept` is the selected variant,
   chosen by the recorded rule.
2. The agreement measures of the manual check are fixed now, before the
   author starts labelling (below).
3. Three limitations are recorded (below).
4. Step 6 is prepared. The number of calls and the estimated cost are
   reported to the author, and nothing is called before the author confirms.

The author's words for items 2 and 3 (verbatim):

```text
1. 人工抽查的一致性标准，请在我开始标注之前写进决策记录：
   - label：三分类的原始一致率和 Cohen's κ；mechanism 对其他的二分类，也报告一次。
   - supports_options：(a) 60 对中字母集合完全相同的比例；(b) 拆成 240 个是非判断，报告 2×2 表、原始一致率和 Cohen's κ，同时报告两边各标了多少个"支持"。
   - 如果两边合计标为"支持"的判断少于 10 个，就写明对这个诊断的验证依据不足，只作为探索性结果。
2. 在决策记录里补三条局限：(a) 选中变体在 mechanism@10 上与 kc30-orig-max 打平，nDCG 只高 0.0007，是按规则机械选出的；(b) k_c = 30 位于网格边界，不扩展网格；(c) pilot 同时用于选参和报告，选中变体在 pilot 上的指标偏乐观，held-out 的检索质量以实验 2 在评测题上的相关性评估为准。
```

**Agreement measures of the manual check.** They compare the author's labels
in the sheet `relevance_check_20261210T072842Z_relevance_pilot_9e36ec8.xlsx`
with the judge's outputs for the same 60 pairs in
`experiments/retrieval_relevance/20261210T072842Z_relevance_pilot_9e36ec8/`.
The rows are matched through the committed key.
- `label`:
  - three classes (mechanism, topical, irrelevant): the raw agreement (the
    share of the 60 pairs with the same label) and Cohen's kappa, unweighted;
  - two classes, mechanism against topical or irrelevant: the raw agreement
    and Cohen's kappa;
  - with the 3 × 3 and 2 × 2 tables of counts.
- `supports_options`:
  - (a) the share of the 60 pairs in which the author's and the judge's sets
    of letters are identical. Two empty sets are identical.
  - (b) each pair is split into four yes/no judgments, one per option A–D:
    "the passage supports this option as the answer". This gives 240
    judgments. Reported: the 2 × 2 table, the raw agreement, Cohen's kappa,
    and the number of "yes" judgments of the author and of the judge, each.
  - If the "yes" judgments of both sides number fewer than 10 together (the
    author's count plus the judge's count, so a judgment that both mark "yes"
    counts twice), the record and the thesis state that the manual check
    gives too little ground to validate this diagnostic. The agreement on
    `supports_options`, and the two secondary metrics built on it
    (correct-option and distractor evidence@10), are then reported as
    exploratory only.
- Reading the sheet:
  - every row must have one of the three labels;
  - `supports_options` is read as a set: the letters A–D, separated by commas
    or spaces, case ignored. An empty cell is the empty set.
  - Any other content stops the comparison, and the author is asked about the
    cell. Only the author changes a cell.
- Cohen's kappa is reported as undefined when the expected agreement is 1
  (both sides use one category throughout).
- The notes column is not compared.
- The comparison script, and which of its outputs are committed, are recorded
  before it is run.

**Limitations.** For the thesis:
- (a) The selected variant ties `kc30-orig-max` on mechanism@10 (129/200
  each), and its nDCG@10 is higher by only 0.0007 (0.8485 against 0.8478). It
  was chosen mechanically by the recorded rule. The pilot does not show that
  it retrieves better than `kc30-orig-max`.
- (b) k_c = 30 is the smallest value of the grid, so the selected variant lies
  on the boundary of the grid. With *concept* scoring, mechanism@10 rose as
  k_c fell: at k_c = 100, 50 and 30 it was 0.545, 0.605 and 0.630 with the
  original channel kept, and 0.540, 0.615 and 0.645 with it dropped. With
  *max* scoring it stayed between 0.630 and 0.645. The grid is not extended.
- (c) The pilot is used both to select the variant and to report its
  retrieval quality, so the selected variant's metrics on the pilot are
  optimistic. The retrieval quality on held-out questions is taken from the
  relevance evaluation of experiment 2 on the evaluation questions.

### 2026-12-10 17:50 JST: step 6, the pipeline check: `--retrieval-dir`, the plan and the estimate

Recorded before any call of step 6. Nothing is called before the author
confirms the number of calls and the estimated cost.

**`--retrieval-dir` in `scripts/run_condition.py`.** Implemented as recorded
on 2026-12-09 under "Experiment 2: only E_q changes":
- Without the option, E_q is the v1 BM25 retrieval and the run is as before:
  the manifest has the same keys and the same retrieval entry. A test checks
  this.
- With `--retrieval-dir DIR`, E_q comes from `DIR/<split>.jsonl`. The runner
  refuses before it creates the client, so before any call, unless:
  - `DIR/manifest.json` and `DIR/<split>.jsonl` exist;
  - the `corpus_passages_sha256` in `DIR/manifest.json` equals both the
    sha256 of the current passage file and the `passages_sha256` of the
    current corpus manifest;
  - a `corpus_manifest_sha256` in `DIR/manifest.json`, if present, equals the
    sha256 of the current corpus manifest;
  - every question of the split, not only the first `--limit`, has a
    non-empty retrieval record.
- The run manifest records the path and sha256 of the retrieval file and of
  its manifest, as before. No key is added.
- `--resume` refuses if the run used another retrieval file.
- Tests: `tests/test_runner_retrieval_dir.py`, 11 tests. With the runner
  before this change, 10 of them fail, and the one that checks the run
  without the option passes.
- No prompt, schema, config or agent code changes.
  `scripts/freeze_config.py --check`: all hashes match.
- `scripts/rerun_verifier.py` is not changed. It reads the v1 E_q, so it
  applies only to runs made without `--retrieval-dir`. Step 6 does not use
  it.
- The selected directory,
  `experiments/retrieval/medqa-textbooks-en-v1__hybrid-v2-kc30-noorig-concept_k10`,
  passes the checks for the pilot: 20 records of 10 passages each.

**The run.** C1, C2 and C3, once each, on the 20 pilot questions:
- `scripts/run_condition.py --condition <C> --split pilot --retrieval-dir <the selected directory> --max-cost-usd <the rest of the cap>`,
  with the frozen `configs/c1.json`, `c2.json` and `c3.json`;
- from a clean working tree at the commit of the entry that records the
  author's confirmation, with `OPENAI_API_KEY` from the environment, under
  `caffeinate -is`.
- Order: C1, then C2, then C3.
- Cap: 6 USD for the three runs together. Each run gets `--max-cost-usd`
  equal to 6 minus the recorded cost of the runs before it.
  - Before each question the runner reserves 0.24 USD for C1 and C2, and
    1.68 USD for C3: 7 calls of 40,000 input and 16,000 output tokens, at
    2 and 10 USD per million.
  - So the cap can stop C3 early only once C3 has spent more than about
    3.5 USD (6 − 0.79 for C1 and C2 − 1.68). The estimate below is 2.77 USD
    for all of C3.
- The next run starts only if the run before it:
  - has a prediction for all 20 questions and no invalid output; and
  - cost at most 1.5 times its estimate below.

  Otherwise nothing more is sent, and the author is told.
- An API failure is filled by `--resume` at the same commit, with the same
  `--retrieval-dir`, under the same cap. An invalid output is not retried.
- If the cap stops C3, the questions not started are reported, and nothing
  more is sent.
- Neither the judge nor `scripts/score_run.py` is run, and no answer is read.
  The outputs are used for no choice.

**Where the outputs go: for the author to decide.**
- The runner writes the raw outputs: `calls/` with `raw_text`, and
  `predictions/` with the answers, explanations and graphs.
- The v1 runs in `experiments/runs/` were committed with them.
- The schemas cite passages by id and quote only the question, but free text
  can still repeat a passage's wording.

Proposed:
- `--runs-dir ../opm-medical-qa-thesis-local/pipeline_check_runs/`, outside
  the repository;
- committed, in `experiments/retrieval_pipeline_check/<run_id>/`:
  - the run's `manifest.json` and `complete.json`, byte for byte (ids,
    configuration, hashes, counts, cost);
  - `files.sha256`, with the sha256 of every file of the run.

The alternative is the v1 layout: everything in `experiments/runs/<run_id>/`,
committed.

**Estimate.** Based on the pilot runs with the frozen prompts and the BM25
E_q:
- The runs: C1 `20261128T150205Z_C1_pilot_97b571a`, C2
  `20261128T145539Z_C2_pilot_97b571a`, C3 `20261129T075234Z_C3_pilot_9a3e258`.
- Their C1 and C2 prompts were rendered again exactly: 20 of 20 hashes match
  for each.
- Costs are counted as the runner counts them: 2 and 10 USD per million input
  and output tokens, with cached input not discounted.

Passage length:
- The v2 passage block is on average 332 characters longer than the BM25
  block: 12,026 against 11,695 characters, from 2,100 shorter to 2,511 longer
  per question.
- At 3.711 characters per token, the input of each call grows by about 90
  tokens on average. This rate was fitted on the old C1 and C2 calls, with one
  intercept per condition.

With the old runs' numbers of calls and output tokens:

| run | calls | cost (USD) | old run (USD) | time of the old run |
|---|---|---|---|---|
| C1 | 20 | 0.21 | 0.21 | 2 min |
| C2 | 20 | 0.58 | 0.58 | 6 min |
| C3 | 108 (60–140 possible) | 2.77 | 2.75 | 29 min |
| total | 148 | 3.56 | 3.53 | 37 min |

- Upper bound for C3: 7 calls for every question (140), each at the largest
  input and output tokens of its role in the old run. That is 5.01 USD,
  5.80 USD in all.
- The cap of 6 USD holds in any case.

**After the run.** Work stops before step 7. The author is told:
- for each run: the calls, the cost, the input and output tokens, the valid,
  invalid and abstaining predictions, and the API failures;
- for C3: the calls per question and the stop reasons;
- the total cost against the cap.

### 2026-12-10 18:00 JST: step 6 confirmed; outputs outside the repository; the threshold for `supports_options` counts the union

Recorded before any call of step 6, and before the author labels the sheet.

**The author's decisions (verbatim).**

```text
三点都确认：
1. 第 6 步按你的估算和运行方式进行：C1 → C2 → C3，总上限 6 美元，停下的条件照你写的。
2. 输出放在仓库外的 ../opm-medical-qa-thesis-local/pipeline_check_runs/，只提交 manifest.json、complete.json 和 sha256 清单。（实验 2 正式运行时的提交方式以后再定。）
3. "两边合计少于 10 个"改为按并集计算：至少一边标了"支持"的判断数少于 10 个时，写明验证依据不足。请在记录里改正这一点。你对读表规则和 label 计数表的解释都同意。
先把这些写进记录并 commit，然后开始调用。跑完告诉我：每次运行的有效输出数、实际费用和用时，以及和 BM25 时的 pilot 运行相比有没有异常。之后停在第 7 步（冻结准备）之前。
```

**1. Step 6 runs as planned at 17:50 JST.**
- C1, then C2, then C3, with a cap of 6 USD for the three together and the
  stop rules recorded there.
- "At most 1.5 times its estimate" means at most 0.315 USD for C1 and at most
  0.87 USD for C2.

**2. Where the outputs go.**
- Every run uses `--runs-dir ../opm-medical-qa-thesis-local/pipeline_check_runs`,
  outside the repository.
- For each run, only these are committed, in
  `experiments/retrieval_pipeline_check/<run_id>/`:
  - its `manifest.json` and `complete.json`, copied byte for byte;
  - `files.sha256`: one line per file of the run directory,
    `<sha256>  <path relative to the run directory>`, sorted by path (the
    format of `shasum -a 256`).
- Everything else stays local, including `resumes/` and `api_failures/` if
  there are any. The list covers them.
- How the formal runs of experiment 2 are committed is decided later.

**3. The threshold for `supports_options` counts the union.**
- This replaces the 17:40 JST rule, which added the author's and the judge's
  "yes" judgments together.
- New rule: if fewer than 10 of the 240 judgments are marked "yes" by at
  least one side, the record and the thesis state that the manual check gives
  too little ground to validate this diagnostic. The agreement on
  `supports_options`, and the two secondary metrics built on it, are then
  reported as exploratory only.
- The reading rules of the sheet and the tables of counts for `label` stand
  as recorded at 17:40 JST.

**What is compared with the BM25 pilot runs.**
- These quantities are fixed before the runs. They are reported side by side
  with the BM25 runs named in the 17:50 JST estimate.
- No threshold is set, and nothing is chosen from them.
- For each run:
  - the predictions, and the valid, invalid and abstaining outputs;
  - the API failures, and the responses whose status is not `completed`;
  - the calls;
  - the input, output and reasoning tokens (mean and largest);
  - the cost and the wall time.
- C1: cited passage ids that are not in the question's E_q.
- C2: the outputs that pass all validator checks
  (`extra.validation.all_passed`), the failures per check, and
  `support_path_valid`.
- C3: the calls per question, the stop reasons, the repair rounds used, and
  whether the final round passes all validator checks.

### 2026-12-10 18:55 JST: step 6, the outcome of the pipeline check

Recorded after the three runs. No decision.

**The runs.**
- Made at `e51e666`, with
  `--retrieval-dir experiments/retrieval/medqa-textbooks-en-v1__hybrid-v2-kc30-noorig-concept_k10`.
- Written to `../opm-medical-qa-thesis-local/pipeline_check_runs/`.
- Committed in `experiments/retrieval_pipeline_check/<run_id>/`: the
  `manifest.json`, the `complete.json` and the `files.sha256` of each run. The
  lists were checked against the local files.

| run | valid outputs | calls | cost (USD) | estimate (USD) | wall time |
|---|---|---|---|---|---|
| C1 `20261210T090047Z_C1_pilot_e51e666` | 20 of 20 | 20 | 0.2080 | 0.21 | 2.4 min |
| C2 `20261210T090327Z_C2_pilot_e51e666` | 20 of 20 | 20 | 0.5552 | 0.58 | 8.1 min |
| C3 `20261210T091144Z_C3_pilot_e51e666` | 20 of 20 | 112 | 2.9060 | 2.77 | 41.0 min |
| total | 60 of 60 | 152 | 3.6692 | 3.56 | 51.5 min |

**The stop rules.**
- C1 and C2 each had 20 predictions and no invalid output.
- Their costs stayed under the limits of 0.315 and 0.87 USD.
- So each next run started.
- There was no API failure and no `--resume`, and the cap did not stop C3.

**Against the BM25 pilot runs.** These are the quantities fixed at
18:00 JST.
- In both: no invalid or abstaining output, no API failure, and every
  response `completed`.
- C1: 60 cited ids against 35. Neither run cites an id outside the
  question's E_q.
- C2:
  - all validator checks passed in 20 of 20 outputs, against 18 of 20 (BM25:
    two `state_ownership` failures);
  - `support_path_valid` in 20 of 20 in both.
  - Added at 19:05 JST, at the author's request: the 18 of 20 of the BM25
    run is the verdict of the `state_ownership` check as it was at that time.
    The current validators give 20 of 20 (thesis Table 6.1), so this
    difference does not come from retrieval v2. The BM25 run was made at
    `97b571a`, before the rule was relaxed in `c1a1353`. Re-run offline on
    the stored outputs, the current validators pass all checks in 20 of 20
    outputs of each run.
- C3:
  - 112 calls against 108;
  - questions with 3, 5 and 7 calls: 2, 10 and 8, against 3, 10 and 7;
  - the same stop reasons: no progress 14, accepted 3, budget exhausted 3;
  - repair rounds used 0, 1 and 2: 2, 10 and 8 questions, against 3, 10 and
    7;
  - the final round passed all validator checks in 20 of 20 in both.
- Tokens, C1 / C2 / C3:
  - input mean 3,540 / 6,213 / 6,444, against 3,673 / 6,346 / 6,448;
  - output mean 332 / 1,533 / 1,306, against 304 / 1,609 / 1,257.
- Wall time: 1.3 to 1.5 times longer. The tokens were similar, but the API
  was slower:
  - the mean latency per call was 7.1, 24.3 and 22.0 s, against 4.7, 19.3
    and 15.8 s;
  - the median output tokens per second were 47, 65 and 62, against 65, 83
    and 78.

**On the estimate.**
- The total cost was 3% above the estimate, because C3 made 4 more calls and
  wrote longer outputs.
- The input of C1 and C2 was 133 tokens shorter on average, where the
  estimate assumed about 90 tokens longer. The v2 passages have more
  characters but fewer tokens.

**Use of the outputs.**
- The outputs were used for no choice.
- Neither the judge nor `scripts/score_run.py` was run, and no answer was
  read.

Work stops before step 7, the freeze preparation.

### 2026-12-10 19:05 JST: step 7, freeze preparation: `FROZEN_v2.json`; the order up to the tag

Recorded before `configs/FROZEN_v2.json` is written. No tag is created.

**The author's words (verbatim).**

```text
第 6 步结果确认。请在 18:55 的记录里补一句：BM25 时 C2 的 18/20，是当时旧版 state_ownership 校验器的判定；按现在的校验器重算是 20/20（论文表 6.1），所以这一项的差别不是检索 v2 造成的。

可以开始第 7 步，但只做冻结准备，不打 tag：
1. 生成 configs/FROZEN_v2.json，用 --check 确认其中 v1 部分（C1–C3 和 judge 的 prompt、schema、config）的 hash 与 FROZEN.json 完全一致。
2. 在记录里写明打 tag 的顺序：v0.3 冻结 → 实验 1 扩展 → eval-ext-v0.3 和 retrieval-v2 都合并进 main → 在 FROZEN_v2 中补上 v0.3 输入文件的 hash → 打 tag thesis-test-v2 → 运行实验 2。在这之前，不在任何评测题上做查询规划、检索或运行。
3. 论文的修改清单不用列，我已经另外写好了补丁。补丁文件在 [填写本地路径，例如 ~/Downloads/论文更新补丁_2026-12-10.md]，请只读、不要提交，对照决策记录和打分结果，核对其中关于检索 v2 和评测集扩充的事实与数字，有出入的地方列出来。
做完后 commit、push，然后停下来汇报。
```

The sentence for the 18:55 JST entry is added there, marked with its time.

**`configs/FROZEN_v2.json`.**
- It is written once, by `scripts/freeze_config_v2.py --write`.
- `scripts/freeze_config_v2.py --check` recomputes everything and exits 1 on
  any difference.
- `scripts/freeze_config.py` and `configs/FROZEN.json` do not change.

Its parts:
- `v1`: the content of `configs/FROZEN.json`, unchanged. It covers:
  - C1–C3 and the judge: prompts, schemas, configs and model settings;
  - key findings v1, the BM25 retrieval, the v0.2 question inputs and the
    corpus manifest.

  `--write` refuses unless every hash in it matches the current files.
  `--check` confirms that `v1` equals `FROZEN.json` and that its hashes match
  the current files. It reports the prompt, schema and config files of C1–C3
  and the judge on a line of their own.
- `v1_code`: the code of the agents, the LLM client, the validators and the
  judge must not differ from the tag `thesis-test-v1`.
  - Paths: `src/agents`, `src/llm`, `src/evidence_graph`, `src/judge`,
    `scripts/run_judge.py` and `scripts/score_judge.py`.
  - `--check` fails on any difference from the tag, and on any untracked file
    in these paths.
  - This checks the commitment of 2026-12-09 that this code does not change.
- `retrieval_v2`, with the sha256 of every file:
  - query planning: `prompts/retrieval_query_plan/`,
    `schemas/retrieval_query_plan.json` and `configs/retrieval_query_plan.json`,
    with the model settings;
  - relevance judge: `prompts/retrieval_relevance_judge/`,
    `schemas/retrieval_relevance_judge.json` and
    `configs/retrieval_relevance_judge.json`, with the model settings;
  - retrieval configuration:
    - `configs/retrieval_v2_hybrid.json` and `configs/retrieval_v2_medcpt.json`;
    - the selected variant `kc30-noorig-concept`: k_c 30, original channel
      dropped, *concept* scoring, RRF k 60, top 10, BM25 k1 1.5 and b 0.75;
  - the selection: the step-5 `scores.json`, its rule and the judge run it
    scored;
  - the pilot E_q of the selected variant (`manifest.json` and `pilot.jsonl`),
    used in step 6;
  - models:
    - the three MedCPT repositories and revisions;
    - the weights `pytorch_model.bin`, loaded with `use_safetensors=False` and
      `HF_HUB_OFFLINE=1`;
    - the weight check `experiments/retrieval_checks/medcpt_weight_files.json`;
  - the vector file and its encoding manifest, and the passage file. The two
    data files are local and are not committed; `--check` reads them where
    they lie.
  - code: `scripts/plan_retrieval_queries.py`, `scripts/retrieve_evidence_v2.py`,
    `scripts/judge_retrieval_relevance.py`, `scripts/score_retrieval.py`,
    `scripts/run_condition.py`, and `src/evidence/` (`bm25`, `corpus`,
    `hybrid`, `medcpt`, `query_plan`, `relevance`, `rerank`).
    - `FROZEN.json` records no code. These hashes are added because the code
      of retrieval v2 is new since `thesis-test-v1`.
    - The pilot retrieval was made at `20b57d9`. Since then, `f315fb8`
      (step 4) changed `scripts/retrieve_evidence_v2.py`,
      `src/evidence/medcpt.py` and `src/evidence/rerank.py`: they now check
      `HF_HUB_OFFLINE` and load the weights with `use_safetensors=False`.
      These changes load the same weights (16:25 JST entry).
    - `bm25`, `corpus` and `hybrid` are unchanged since the pilot retrieval.
    - The hashes here are those of the current files.
- `evaluation_inputs_v0_3`: pending.
  - The hashes of the v0.3 input files are added before the tag (below).
  - `--check` reports this part as pending, not as a difference.
- `planned_tag`: `thesis-test-v2`. No tag exists yet.

**The order up to the tag.** The author's decision, quoted above:
1. v0.3 is frozen.
2. Experiment 1 is extended.
3. `eval-ext-v0.3` and `retrieval-v2` are both merged into `main`.
4. The hashes of the v0.3 input files are added to `FROZEN_v2.json`.
5. The tag `thesis-test-v2` is created.
6. Experiment 2 is run.

Rules up to the tag:
- Until then, no query planning, retrieval or run is made on any evaluation
  question.
- `--check` must pass before the tag.
- If a recorded file changes before then (for example in a merge), the check
  shows it. The file is hashed again only after an entry in this record.

**The author's patch of the thesis.**
- The patch is read only and is not committed.
- Its facts and numbers on retrieval v2 and on the expanded evaluation set are
  checked against the decision records and the committed scores.
- The differences are reported to the author.
- No list of thesis changes is written here, because the author wrote the
  patch.

### 2026-12-10 22:15 JST: step 7, a reproduction check of the selected variant; finding the patch

Recorded before the reproduction run.

**The author's words (verbatim).**

```text
两处超出计划的做法都确认（v1_code 检查，以及记录检索 v2 的 12 个代码文件哈希）。另外请补一个复现检查，先写进记录再做：用现在冻结的代码、关闭 cross-encoder 打分缓存，离线把选中变体 kc30-noorig-concept 在 pilot 上重跑一遍，确认 20 题的段落 ID 顺序与第 3 步的输出完全一致，分数在 6 位小数内一致。如果不一致，停下来告诉我，不要改冻结文件。

论文补丁：我已经把文件「论文更新补丁_2026-12-10.md」下载到电脑上了。请用 mdfind -name "论文更新补丁" 找到它（找不到就在我的主目录下用 find 搜索），只读、不提交。对照本分支的决策记录和 scores.json 核对检索 v2 的事实和数字，再对照 opm-medical-qa-thesis-evalext 里的决策记录核对评测集扩充的部分，不读答案文件。有出入的地方列出来：写明补丁的第几项、原句是什么、记录里是怎么写的。
做完后 commit 复现检查的结果并 push，然后停下来汇报。
```

The two additions of 19:05 JST are confirmed: the `v1_code` check, and the
hashes of the 12 code files of retrieval v2.

**The reproduction check.**
- Code and data:
  - the frozen code at the commit of this entry; before the run,
    `scripts/freeze_config_v2.py --check` passes;
  - the same query plans, vectors and device (MPS) as step 3.
- No frozen file is changed.
- The command, with `HF_HUB_OFFLINE=1` and under `caffeinate -is`:

  ```text
  .venv-retrieval/bin/python scripts/retrieve_evidence_v2.py
      --plans-run experiments/retrieval_plans/20261209T133313Z_plan_pilot_7b9081a
      --vectors-manifest experiments/medcpt_encodings/20261209T135712Z_medcpt-article_all_a96a1d8/manifest.json
      --output-root ../opm-medical-qa-thesis-local/reproduction_check/outputs
      --cache-dir ../opm-medical-qa-thesis-local/reproduction_check/cross_scores
  ```
- The score cache:
  - The script has no switch that turns the cache off, and the frozen code is
    not changed.
  - The run therefore uses a new, empty cache directory. No score from an
    earlier run is read, and every needed pair is scored in this run.
  - Step 3 also started from an empty cache: its manifests report
    `pairs_from_cache` 0.
- The script writes all 12 variants; it cannot write one alone. The outputs
  stay outside the repository.
- About 32 minutes are expected (step 3: 1,940 s).

**What is compared.** The selected variant against the step-3 output
`experiments/retrieval/medqa-textbooks-en-v1__hybrid-v2-kc30-noorig-concept_k10/pilot.jsonl`,
for each of the 20 questions. The check passes only if:
- the passage ids of E_q are identical, in the same order; and
- every reranker score (`score`) differs by at most 1e-6, that is, agrees to
  6 decimal places.

Also reported, but not part of the pass:
- the RRF scores, the channel ranks and the candidate counts;
- the same comparison for the other 11 variants.

**After the check.**
- If the selected variant does not pass, work stops and the author is told.
  No frozen file is changed.
- Committed: `experiments/retrieval_checks/reproduction_kc30-noorig-concept_pilot.json`. It holds:
  - the comparison: counts and largest differences, no text;
  - the re-run's run id, commit and settings;
  - the sha256 of the re-run's files.

**The patch.**
- It is found with `mdfind -name "论文更新补丁"`. If that finds nothing,
  `find` searches the home directory.
- It is read only and not committed.
- Retrieval v2 is checked against this record and `scores.json`.
- The expanded evaluation set is checked against the decision records in
  `../opm-medical-qa-thesis-evalext` (branch `eval-ext-v0.3`). No answer file
  is read.
- Each difference is reported with the item of the patch, its sentence, and
  what the record says.

### 2026-12-10 22:48 JST: step 7, the outcome of the reproduction check; the patch is not found

**Outcome: passed.** Committed:
`experiments/retrieval_checks/reproduction_kc30-noorig-concept_pilot.json`.
- The selected variant kc30-noorig-concept, all 20 questions:
  - the passage ids of E_q are identical, in the same order;
  - every reranker score equals the score of step 3. The largest difference
    is 0 at 6 decimal places; the criterion allowed 1e-6.
  - Also identical in all 20 questions: the RRF scores, the channel ranks, the
    candidate counts and the skipped duplicates.
- The other 11 variants are identical in the same respects, in all 20
  questions each.
- The raw Cross-Encoder scores:
  - all 41,726 pairs of the re-run are in the step-3 cache, and all 41,726
    scores are equal;
  - the settings of the two caches differ only in three provenance fields
    added at step 4: `model.hf_hub_offline`, `model.use_safetensors` and
    `model.weights_file`;
  - so the new cache file has another name: `9d8acea6dacc3802.jsonl`, not
    `455d33492e7f8b33.jsonl`.

**The run.**
- Run id `20261210T131209Z_hybrid-v2_pilot_8670f3e`: commit 8670f3e, clean
  tree, `HF_HUB_OFFLINE=1`, MPS.
- The score cache was a new, empty directory: `pairs_from_cache` 0,
  `pairs_scored` 41,726.
- Wall clock 2,005 s (step 3: 1,940 s). Cross-Encoder 1,879 s (step 3:
  1,821 s).
- The outputs stay in `../opm-medical-qa-thesis-local/reproduction_check/`.
  The committed result holds the sha256 of their files.

**The frozen code.**
- `scripts/freeze_config_v2.py --check` passed twice:
  - at 22:08 JST, when `FROZEN_v2.json` was written;
  - at 22:18 JST, during the run (at e3e1dc4).
- It was not run again between the commit of the plan and the start of the
  run. In that interval only this record changed (8670f3e), and
  `FROZEN_v2.json` names the record but does not hash it.
- The six code files that the run's manifest lists have the hashes of
  `retrieval_v2.code` in `FROZEN_v2.json`.
- No frozen file was changed. `--check` passes after the check as well.

**How the comparison was made.**
- `scripts/compare_retrieval_runs.py` and its tests were committed (e3e1dc4)
  while the run was going, before the comparison.
- Only the selected variant decides; everything else is reported.
- The result was written once, at e3e1dc4 with a clean tree.

**A time in the plan entry.** The plan entry above is headed 22:15 JST. It was
committed at 22:12:02 JST (8670f3e), seven seconds before the run started at
22:12:09 JST. The record therefore came before the run, as required, but the
time in its heading is three minutes late. The heading is left as written.

**The patch is not found.**
- `mdfind -name` finds nothing for "论文更新补丁", "论文更新", "更新补丁",
  "补丁" or "2026-12-10.md". Spotlight is working: it finds a known file in
  `~/Downloads`.
- Spotlight lists no `.md` file created since 2026-12-09 outside the
  repositories.
- `find` finds no name containing 补丁 or 论文更新 in the home directory, in
  `~/Library` (including iCloud Drive, `Containers` and `Group Containers`), or
  in the Trash.
- `~/Downloads` and `~/Desktop` hold no file newer than 2 December.
- Nothing in the patch is checked yet. The author is asked where the file is.

### 2026-12-22 16:24 JST: the manual check of the relevance judge: the labels are complete; the comparison script

Recorded before the author's labels are compared with the judge's.

**The labels.**
- The author has labelled all 60 rows. Date of completion: 2026-12-22, the
  day on which the sheet was last saved (16:07 JST).
- The sheet's sha256 is now
  `201191d221291b67d8fce820acae5e6d07586bde3eae882319ed7d94a8f6cc7b`. The key
  holds the sha256 of the blank original,
  `d43fa729626520c45c33c2adbba06ae3ace365ed726d1f3bb7f141d6db8bcb75`.
- How the author labelled (verbatim):

  ```text
  我独立标注，借助 DeepL 翻译阅读英文，标签由我自己判断。
  ```

  In English: the author labelled independently and read the English text with
  the help of DeepL translations. The labels are the author's own judgment.

**The check of the sheet** (`--check-only` of the script below): passed. The
sheet was only read.
- It has 60 rows, with the row ids and the order of the key.
- The question, the options and the passage of every row are those of the
  key's pair. This was checked without the question file and the passage file:
  rendered into the judge's user prompt, the three cells of a row give the
  sha256 recorded in the judgment of that pair.
- Every row has one of the three labels. Every `supports_options` cell can be
  read by the rules of 2026-12-10 17:40 JST.
- Only this has been seen of the answers so far:
  - 6 of the author's 60 `supports_options` cells are not empty;
  - in none of the three kappa comparisons does the author or the judge use a
    single category throughout.

**The comparison script.**
- `scripts/compare_relevance_check.py`, sha256
  `e0fb659a4283831c00b487be2d6bcdbf6aef6ca0ef245970c90f00f67d3bc28c`. Its
  tests use invented data: `tests/test_compare_relevance_check.py`.
- It applies the measures and the reading rules of 17:40 JST and the threshold
  of 18:00 JST (2026-12-10). No rule is changed.
- It reads the sheet, the committed key, the committed judge run and the
  judge's user prompt. It makes no API call and reads no reference answer.
- Kappa:
  - The author's request words one test as "一方全用同一个类别时 κ 报告为未定义":
    undefined when one side uses a single category throughout.
  - The rule of 17:40 JST is narrower: undefined only when the expected
    agreement is 1, that is, when both sides use the same category throughout.
  - The script keeps the recorded rule, because the author asks for no change
    of the rules. If only one side uses a single category, the formula gives
    0, and the script adds a note. Both cases are tested.
  - The difference does not matter here, since neither side uses a single
    category.
- The author also asks for the direction of the disagreements: which side
  gives the higher label, and which side lists more letters. The script
  reports it as a description, not as a measure of agreement.

**The run.** From a clean working tree at the commit of this entry:

  ```text
  python3 scripts/compare_relevance_check.py
      experiments/retrieval_relevance/20261210T072842Z_relevance_pilot_9e36ec8
      --sheet-sha256 201191d221291b67d8fce820acae5e6d07586bde3eae882319ed7d94a8f6cc7b
  ```

**What is committed**, in
`experiments/retrieval_relevance_check/20261210T072842Z_relevance_pilot_9e36ec8/`:
- `agreement.json` and `agreement.md`: the aggregate results. The `.md` also
  lists the rows in which the two sides differ.
- `pairs.json`: the 60 pairs one by one, with the row, the question id, the
  passage id, and the label and `supports_options` of the author and of the
  judge.
- None of them holds a question stem, an option text, a passage, a reason of
  the judge or a note. The notes column is neither compared nor committed. The
  sheet stays outside the repository.

This work is on the branch `relevance-check`, which is not merged into `main`.

### 2026-12-22 16:25 JST: the outcome of the manual check; too little ground to validate `supports_options`

Run once at c9e18f28, with a clean working tree, as recorded in the entry
above. The results are in
`experiments/retrieval_relevance_check/20261210T072842Z_relevance_pilot_9e36ec8/`.

| judgment | n | raw agreement | Cohen's κ |
|---|---:|---:|---:|
| `label`, three classes | 60 | 78.3% (47/60) | 0.671 |
| `label`, mechanism against the other two | 60 | 85.0% (51/60) | 0.682 |
| `supports_options`, identical sets | 60 | 96.7% (58/60) | – |
| `supports_options`, one yes/no judgment per option | 240 | 99.2% (238/240) | 0.853 |

- In 52 of the 58 pairs with identical sets, both sets are empty.
- "Yes" judgments: the author 6, the judge 8, both 6, at least one side 8.
- **Threshold (2026-12-10 18:00 JST):** 8 judgments are "yes" on at least one
  side, fewer than 10. **The manual check gives too little ground to validate
  this diagnostic.** The agreement on `supports_options`, and the two secondary
  metrics built on it (correct-option and distractor evidence@10), are reported
  as exploratory only.
- Direction of the disagreements (a description):
  - `label`: the judge gives the higher label in all 13 pairs that differ. In 9
    it says mechanism and the author topical; in 4 it says topical and the
    author irrelevant.
  - `supports_options`: in both pairs that differ, the judge lists one letter
    and the author none.
- Every number was computed a second time with separate code, from the sheet's
  XML and the judge's own fields; the results are the same.

No committed result, frozen file or tag was changed, and no API was called.

## Commitments

- No evaluation question is used for query planning, retrieval, judging or
  selection.
- The variant is chosen by the rule above, from the pilot retrieval metrics
  only.
- The prompts, schemas and configs of C1–C3 and the judge do not change.

Added 2026-12-21 JST: experiment 2, which plans, retrieves and judges on the
evaluation questions after the tag `thesis-test-v2` (order of the 2026-12-10
19:05 JST entry), is recorded in `docs/decisions/2026-12-21_experiment2.md`.
