# Test phase (held-out split, 28 questions)

The configuration was frozen on 2026-12-01 and tagged `thesis-test-v1`
(`configs/FROZEN.json`; `python3 scripts/freeze_config.py --check` verifies the
hashes). No prompt, schema or config of C1, C2 or C3 changed after its last
pilot run; `FROZEN.json` lists the last commit that changed each file.

## Reproduce the archived report offline

From the repository root, install `requirements-dev.txt` with Python 3.11.
Run `python3 -m pytest -q tests/test_frozen_replay.py` to verify the frozen
file hashes, recompute the 10,000 bootstrap samples and compare all seven
outputs with the archive. The test uses the committed predictions and judge
records. It needs neither API credentials nor the local textbook passages.

To keep a fresh copy for inspection, run the following commands in Bash or Zsh.

```bash
out="$(mktemp -d)" &&
python3 scripts/stats_test.py \
  --run C1=experiments/runs/20261201T081217Z_C1_test_8cce9b9 \
  --run C2=experiments/runs/20261201T081545Z_C2_test_8cce9b9 \
  --run C3=experiments/runs/20261201T082650Z_C3_test_8cce9b9 \
  --judge experiments/judge/20261201T092437Z_judge_test_0d2cdce \
  --out-dir "$out" &&
diff -u experiments/scores/test_v1/report.md "$out/report.md"
```

The scorer checks the system runs against the judge's recorded run IDs,
manifest hashes and views. It rejects mismatched question samples and missing
judge calls. Use `scripts/score_judge.py` to inspect a partial run. A
successful comparison prints no diff. These
commands reproduce the [primary report](../experiments/scores/test_v1/report.md).
The manual agreement analysis, second judge and post hoc analyses have their
own inputs, described in Sections 5–7.

## 1. System runs (`scripts/run_condition.py`)

- C1, C2 and C3 run once each on the test split with `--i-confirm-config-frozen`,
  from a clean tree with HEAD exactly at the tag. `--max-cost-usd` is required.
  The total cap was $10: C1 $2.00, C2 $2.50, and C3 the remainder after C1 and
  C2.
- Cost cap: before each question, the runner checks a reservation of the
  maximum number of calls per question (C1/C2: 1; C3: 1 + 2 × (budget + 1) = 7)
  × (40,000 input tokens + the maximum output tokens) at the model's prices.
- API errors: if a call still fails after the retry policy, no prediction is
  written for that question and the failure is recorded in
  `api_failures/<qid>__<attempt>.json`. `--resume RUN_DIR` runs only the
  questions without a prediction, at the same commit and with the same
  configuration and prompt hashes. It adds files only (`resumes/<nn>.json`);
  completed questions are never re-run.
- C4 = C3 round 0, scored offline (`score_run.py --round 0`).

## 2. Manual evaluation sheet (`scripts/make_manual_eval_sheet.py`)

Generated after the system runs and before any test judge result.
- A seeded sample of 10 of the 28 test questions.
- Sheet "support": every item of these questions, in any of C1, C2, C3 or C4,
  that cites passages of its E_q, deduplicated by the judge's input key.
  Columns: stem, options, item, the cited passages' text, label, notes.
- Sheet "question": 30 items with grounding "question", drawn with the same
  seed. Columns: stem, quoted span, item, label, notes.
- Sheet "definitions": the label definitions copied from the frozen judge
  prompts.
- The rows are shuffled with the seed. The sheet contains no condition names,
  run ids, judge labels or reasons, or reference answers.
- The sheet contains textbook text, so it is written only to the gitignored
  `experiments/manual_eval/`. The committed key
  `experiments/manual_eval_keys/test_v1.json` holds the seed, the question
  ids, and, per row, the judge input hash and the occurrences.

## 3. Judge (`scripts/run_judge.py`)

The frozen judge (`docs/judge.md`) and key findings v1 judge C1, C2, C4 and C3
(fewest), with all four judgments. The test split requires
`--i-confirm-judge-frozen`, a clean tree, and judge files identical to the
tag.

## 4. Scoring and statistics (`scripts/stats_test.py`)

- Reference answers are read only by `scripts/score_run.py`. On the test split
  its output never contains a reference answer or a per-question correctness
  flag (`redact_answers`); only aggregate counts are kept.
- Accuracy: exact McNemar tests (C1 vs C2, C2 vs C4, C4 vs C3).
- Ratio metrics: a question-level bootstrap (10,000 replicates, seed
  20261129), with 95% percentile intervals for each condition and for the
  paired differences.
- All statistics are exploratory: 28 questions, no correction for multiple
  comparisons.

## 5. Manual evaluation vs judge (`scripts/manual_agreement.py`)

- The author labelled the blind sheet. The annotated copy
  (`experiments/manual_eval/test_v1_manual_eval_annotated.xlsx`, not committed)
  is checked against the blank original, whose sha256 is in the key: it must be
  identical except for the label and notes columns.
- Each row is matched to the judge's label through its judge input hash.
- Reported: raw agreement, Cohen's kappa (unweighted) and the confusion matrix
  for support (three classes and supported vs other) and for restatement,
  for all rows and without the five rows discussed with the AI assistant
  before labelling (S001, S007, S022, S024, S032). Every disagreement is
  listed with the item text, both labels and the judge's reason.
- Annotation: the labels were decided by the author. An AI assistant explained
  English passages and drafted English notes; the five rows above were
  discussed with it before their labels were decided.
- Committed: `experiments/scores/test_v1/manual_agreement.{json,md}`, which
  contain no passage text and no rater notes.

## 6. Judge cross-check with DeepSeek (post hoc)

Decision record: `docs/decisions/2026-12-02_judge_crosscheck_deepseek.md`
(committed before the run). This checks whether the judge's labels depend on
the vendor; no frozen configuration or result changes.

- `scripts/run_judge_crosscheck.py` sends the 166 manual-evaluation rows to
  `deepseek-v4-pro` (`configs/judge_crosscheck_deepseek.json`).
  - The inputs are the frozen judge's, re-rendered and checked against their
    input sha256.
  - The prompts are the frozen prompts plus one appended format paragraph,
    whose sha256 is pinned in the config.
  - The request uses JSON mode, the API's default thinking mode, and no
    sampling parameters.
  - Outputs are validated locally against the frozen schema.
  - The output goes to `experiments/judge_crosscheck/<run_id>/`, written once,
    without textbook text.
- `scripts/score_judge_crosscheck.py` compares DeepSeek with the author and
  with gpt-6.2-astra, both on all rows and without the five discussed rows.
  It reports a three-way comparison, a leniency count, and every DeepSeek–author
  disagreement. The output is
  `experiments/scores/test_v1/judge_crosscheck_deepseek.{json,md}`.

Run `20261202T130821Z_crosscheck_deepseek-v4-pro_86749a9` (22:08–22:12 JST
on 2026-12-02, off-peak):
- 166 calls, with no API error and no retry. Every call returned the model
  name `deepseek-v4-pro` and had thinking on.
- Two outputs were invalid, both because the reason was longer than the
  schema's 200 characters (S039, S058). As pre-registered, they are excluded
  and were not retried.
- Cost from the token counts:
  - $0.1719 at DeepSeek's USD off-peak prices ($0.3439 at peak prices);
  - about ¥1.17 at the CNY off-peak prices (¥0.15 / ¥4.5 / ¥13.5 per 1M
    cache-hit / cache-miss / output tokens).
- The account is billed in CNY. When the balance was read 60 s after the last
  call, it had fallen by ¥0.67. The gap from the token-based amount is
  probably a delay before all usage was booked; this has not been verified.

**Not run (amendment 2).** Gemini's first call, the output-mode probe at
22:36 JST, was refused with HTTP 402 because the project's prepaid credits
were depleted. The author cancelled the Gemini judge for budget reasons, so no
Gemini judgment exists. The cross-check consists of DeepSeek only. The code and
config below are kept, and the config is marked `"status": "not_run"`.

Second judge as planned (amendment 1 of the decision record, written after the
DeepSeek results and before any Gemini call): `gemini-3.8-flash` through the official
`google-genai` SDK (`configs/judge_crosscheck_gemini.json`).
- It receives the same prompt text and the same 166 inputs as DeepSeek.
- Thinking level is medium, and no sampling parameters are sent.
- Output uses the frozen schema as `response_json_schema` if a probe without
  any evaluation item accepts it, and plain JSON mode otherwise. Outputs are
  always validated locally.
- Requests are paced, and the SDK's own retries are off.
- If HTTP 429 persists after the retry, the run stops. A resume
  (`--resume RUN_DIR`) then calls only the rows without model output.

`scripts/score_judge_panel.py` (kept, not run because Gemini was not run) compares the three
judges (gpt-6.2-astra,
DeepSeek, Gemini). It reports each judge vs the author, every pair of judges,
the majority label (the ordinal median) vs the author, and leniency on the
author's partially/not rows. It also reports, for each cross-check judge, a
three-way comparison and its disagreements with the author. The output is
`experiments/scores/test_v1/judge_panel.{json,md}`.

## 7. Post hoc diagnostics (`scripts/posthoc_diagnostics.py`)

The decision record (`docs/decisions/2026-12-03_posthoc_diagnostics.md`) was
committed before the run. Only the stored test outputs and the frozen judge
are used. All results are in `experiments/scores/test_v1/`.

- Item 0, no API (`posthoc_0_numbers`): support-path grounding, repair
  counts and literal matching.
- Item 1, frozen support judge (`posthoc_1_source_audit`): the evidence
  sources of the 55 unsourced C4 path relations, judged against `E_q` and
  then against a targeted BM25 query.
- Item 2, frozen path judge with the answer label masked
  (`posthoc_2_masked_path`).
- Item 3, no API (`posthoc_3_by_correctness`): item 0(a) split by
  correctness. Answers are read only by `score_run.py`. The output holds
  aggregates only, plus the author's two-question exception.

Run `20261202T233847Z_posthoc_test_8a5ed4a`: 156 judge calls, 0 invalid,
3.02 USD.
