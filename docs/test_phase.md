# Test phase (held-out split, 28 questions)

The configuration was frozen on 2026-12-01 and tagged `thesis-test-v1`
(`configs/FROZEN.json`; `python3 scripts/freeze_config.py --check` verifies the
hashes). No prompt, schema or config of C1, C2 or C3 changed after its last
pilot run; `FROZEN.json` lists the last commit that changed each file.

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
