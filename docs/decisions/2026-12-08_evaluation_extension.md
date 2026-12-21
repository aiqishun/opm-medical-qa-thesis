# Decision: extend the evaluation set from the source-training reserve

Recorded 2026-12-08 17:31 JST. At that time the reserve candidates had not been
regenerated, ranked or read. No LLM had drafted any label for them, and no model
had been run on them.

## Decision

The supervisor decided on 2026-12-08, in the morning (JST). The exact time was
not recorded. The author gave the key points of the decision as follows
(verbatim):

```text
- 老师决定：按 thesis-v0.2 的协议，从 456 道 training 储备题中扩充评测集。28 道原题的结果照原样作为实验 1 报告。新题用 thesis-test-v1 的冻结配置运行，只算自动指标，不做人工评估。
- 审查按随机顺序分批进行，每批 100 题，至少审完前 200 题，之后按时间决定是否继续。
- 本地审查工作目录在仓库外：/Users/qishun/projects/thesis-review-v0.3/（下文称 work-dir）。起草包、LLM 草稿和裁决表都放在这里，不进仓库，因为 LLM 草稿里可能有提到答案的文字。所有脚本用 --work-dir 参数指定它。
```

In summary:
- The evaluation set is extended with questions from the 456 source-training
  reserve candidates of `thesis-v0.1`. They are reviewed under the
  `thesis-v0.2` protocol.
- The results on the 28 original test questions are reported unchanged as
  Experiment 1.
- The new questions are run with the frozen configuration `thesis-test-v1`.
  They are scored with automatic metrics only; there is no manual evaluation.
- The extended set will be frozen as a new dataset version, `thesis-v0.3`.
  `thesis-v0.1` and `thesis-v0.2` do not change.

## Timing

The record of 2026-12-01 (`2026-12-01_evaluation_set_size.md`) said that the
supervisor would decide at that week's progress report, and that the decision
would not be based on the test results. The decision was actually made on
2026-12-08. By then the author had already seen the results on the 28 test
questions. The decision was therefore not made blind to the test results.

The following do not depend on any system output:
- which reserve questions are reviewed, and in which order (fixed by the seed
  below);
- where the review stops (only at a batch boundary, decided before any model
  is run on the new questions);
- whether a question is included (judged from the question and options only).

## Reserve candidates

- The candidates are regenerated with the `thesis-v0.1` screening, unchanged:
  - the same raw file (sha256 `1b404642b2698fc8cd6618bad6c94281441909e51f13c44c27802e111b895d0f`);
  - the same question-only screening terms;
  - the same exclusions: stems in the inherited candidate lists, stems in the
    earlier graph annotations, and option variants of those stems.
- Screening reads the question stem only, as in `thesis-v0.1`. The candidate
  files hold `id`, `question` and `options`. No answer field (`answer`,
  `answer_idx`, explanation) is read.
- Checks:
  - the source-training partition must give 456 candidates, as in the
    `thesis-v0.1` manifest;
  - the source-test partition must give exactly the 51 `thesis-v0.1` candidate
    ids.

  If either check fails, the work stops; the rules are not adjusted to match.
- Reference answers are read only by the freeze script, when `thesis-v0.3` is
  frozen. They are written only to `evaluator_only/`.

## Review order

- The 456 candidates are sorted by SHA-256 of (seed, id) with seed `20261208`.
  This is the same construction as the pilot selection (seed 42): the code is
  `choose_pilot` in `scripts/build_thesis_dataset.py`, reused unchanged. It
  sorts by the SHA-256 of the compact JSON array `[seed, id]`.
- Batches follow this order: batches 1–4 have 100 questions each, batch 5 has
  56.
- The review order and the stopping rule cannot be changed after this record
  is committed.

## Stopping rule

- At least the first 200 questions (batches 1 and 2) are reviewed.
- After that, review continues in batches of 100 and can stop only at a batch
  boundary.
- The stopping point must be decided before any model is run on the new
  questions. It is recorded as a paragraph appended to this record.

## Drafting and adjudication

- ChatGPT, Gemini and Claude each draft labels independently under the final
  rules: `data/review/thesis-v0.2/scope_rules.md`, sha256
  `842b840449fcf6102270d666afd28e254961648b2eb112766de0da31e87cca60`.
- All three receive the same drafting package. It contains:
  - the rules verbatim;
  - the field definitions;
  - the question and options of each candidate.

  It contains no answer.
- The author adjudicates every question. The rules stay frozen.
- A new boundary case is treated as unclear and excluded, and the reason is
  recorded. In `reserve_decisions.csv` it is written as:
  - `include_for_evaluation = no`;
  - `exclusion_reason = unresolved_boundary_case`;
  - `rule_applied = Other boundary cases`;
  - a reason that states what is unresolved;
  - `is_cardiology` = `yes` or `no`, the author's best judgment.

  No final field holds `unclear`.
- If a new rule is truly necessary, an amendment is first appended to this
  record. The questions already reviewed are then checked again under the new
  rule.
- A reserve question listed in `thesis-v0.2`
  `quarantine/never_evaluate_ids.json` is excluded automatically
  (`near_duplicate_across_source_splits`) and is not sent for review.

## Automatic flags

- **Exhibit flag.** The `thesis-v0.1` pattern, with "picture" and the plural
  "Figures" added. Case-insensitive:
  `\b(?:figure|figures|image|photograph|diagram|radiograph|picture)\b|\bshown (?:above|below)\b`.
  The flag only prompts manual inspection. It does not exclude anything by
  itself.
- **Near duplicates.** The `thesis-v0.1` thresholds: length ratio ≥ 0.85, word-set
  Jaccard ≥ 0.90, character sequence similarity ≥ 0.92. Pairs with an
  identical stem are handled by the stem id. The comparison covers:
  - all pairs of reserve candidates;
  - each reserve candidate against the 51 test candidates, the 20 pilot
    questions, the 167-question development pool and the 935 inherited
    candidates.

  A flag prompts review; it does not exclude by itself.

## Reporting

Results on the new questions are reported:
- separately;
- combined with the 28 original questions;
- by source partition.

## Cost cap

The cost cap will be set in an appended paragraph before the Experiment 1
extension is run.

## Addendum 2026-12-20: how batches 1 and 2 were adjudicated

The author did not fill in the English adjudication sheets of batches 1 and 2
directly. The scope rules, the review order and the stopping rule are unchanged.

- **Review sheet.** The author worked in a Chinese-language sheet prepared with
  ChatGPT. ChatGPT also translated the question stems, the options and the
  summaries of the three LLM drafts. The sheet contains no reference answer.
- **Decisions.** The author made every final decision (see Revisions).
- **Reasons.** The author wrote the reasons in Chinese, except the seven revised
  reasons described under Revisions. The wording of 128 reasons was polished
  with Gemini 4 Neon in Google Antigravity: all 100 in batch 2 and the 28 in
  batch 1 listed below.
- **Transfer.** Claude Code copied the decisions unchanged into
  `adjudication_b01.xlsx` and `adjudication_b02.xlsx` and translated the
  reasons into English. A log in the work directory lists the Chinese and
  English values of every question.
- **Reworded reasons.** For ranks 56, 143, 161 and 175, a literal translation
  would have pointed to an option. Claude Code proposed a neutral wording and
  the author approved it. The decisions did not change.
- **Revisions.** Eight batch 1 records were revised on 2026-12-20, after a first
  import that was never committed:
  - Ranks 5, 17 and 62: Claude (claude.ai, web chat) compared the decisions with
    `scope_rules.md` and pointed out an inconsistency with the text of the
    rules. The author confirmed each question and changed it from included to
    excluded (`out_of_scope`). Claude drafted the new reasons. For rank 17,
    `rule_applied` also changed from Pulmonary embolism to Congenital heart
    disease in syndromes.
  - Rank 80: `rule_applied` changed from Other boundary cases to Core rule, also
    after Claude (claude.ai) pointed out an inconsistency. The decision did not
    change.
  - Ranks 3, 9, 34 and 84: only the reason changed. Claude (claude.ai) drafted it
    and the author accepted it.

  Before these revisions, Claude Code had listed ranks 5, 17 and 62 among the
  questions on which the author differed from three unanimous drafts. Claude Code
  entered the revisions in both sheets on the author's instruction. The final
  decisions are the author's.

The use of ChatGPT, Gemini and Claude (claude.ai) is recorded as reported by the
author. ChatGPT, Gemini and Claude also drafted the labels (see Drafting and
adjudication). The `labeling_note` column of `reserve_decisions.csv` states how
the reasons of each batch were written and marks the eight revised records.

Batch 1 reasons polished with Gemini (review rank, id):

```text
 13  mq_3e7b4440a61bc0b91fdb6983fcceb7665e2a7eb4bb186c79940c1dd4efbf182c
 18  mq_56b60659286250c99ed0ae90d7981479789fb63a0d6ecf7002772f4e6413462c
 19  mq_5cff98183131fe5a8d59c68ace3ab5ae49d82c04be09e6e06251ca369d92a660
 24  mq_49eacfd51e4ed39920b30e4b0f88ed62bce0c1593f5b273486a6a7e6244fb9bf
 25  mq_ff3e3335db54eeb129481ca0d6a1803003d005dfcc818a2b3684d30f6746152a
 42  mq_250f9b8a12d23e111ec16af1f009d4a381cf09ea36ea35c5d9216aed29d07015
 45  mq_05480296339b49d73d6594ecf58da1e099b4f418e51923e020b8149365b3f20b
 53  mq_c149d99d178103e08ac085480539c58cad04bea37f5cd21c4003f0253f22f38f
 54  mq_84a1c64893b44d4e1f816f73574cb0f2fc4eae3e5c783df7665a61f0a65c2e73
 55  mq_9accf41ab9132af5d2d170c6289df14b77e91c238c0398668bc25e9d463ba859
 56  mq_cb5a2bf6ed3b4b8629a1ccb35cb042ce63ac424425956cafc2d96b01b7344a33
 61  mq_53438784a7af34707c43475b3d94b6e55a113cd6f86fcb38bec6269fd46b3877
 64  mq_87a1901196578ac5c6b8b2aa317e75f87283119ee81a22fd86c0e3670a3b1f17
 66  mq_d085db45498e667a1052ed0e9f8ce3ae2278450a447740b46bc4b81b097c6e2c
 67  mq_c1a8aba26f4515d22db83784dba45b552ce7c2118e7f5ce41f80b7996093add4
 72  mq_26c5a9d0d54a7a74a49bc513e34b631771ebc5f7aa029a673fc654d404c64860
 77  mq_4a6d669aeca2f0b6576dcb2dcca3411d1baf29a31332ba72660833ad482e90bb
 85  mq_52457a2dab8d8b107dc3a4bcdbb86772c6fde6992272cf50cddb81b93ccd9575
 88  mq_0d0daa92fb833fe4bca5684149908a4e96c8e7855809495fe689ebcb94c2b02f
 89  mq_434a82587786fe04cd0a5f70899fa72651c8cd3e7f69892191aec3c1c01ba4a8
 90  mq_c76bba0d01a752198edba3ee217bff120b6d3fdf29acf5fc1c458ab92d2802ec
 91  mq_27f80f6c84368201733ce7af6c48c0db66cada9163cffe1ecdf1ba4f113bfbbb
 92  mq_2bc0b8698b792d7234e0fe5e222a3eba105d9bf1a132c316ce03afab0aee4fbc
 93  mq_f7f6b966fe08eccc5e6b2eb36c694adc83c2a00f376415ccc1dc6333fb81dbdc
 94  mq_de94227aec212f89f5a044cf57cbdcc66ee4e729773fe63d5bb0f77345b607eb
 97  mq_ab0f24b2206ca4a6d6815ffe44832f6c6db8914d98c27095ba52fa4b01df0c4a
 98  mq_81b9217d42176d2e12374550abd1da95f82cf40cb995cc7aaf6eedbafc9b022e
 99  mq_2df8cfa8493dc70c50feb3178acd71831af141e8d172173bab27a5d2a4d808a7
```

## Stopping point (2026-12-20)

The author decided on 2026-12-20 to stop the review after batch 2. Recorded
2026-12-20 JST in `data/review/thesis-v0.3/stopping_point.json`.

- Completed batches: 1 and 2 (200 of the 456 candidates).
- Cumulative number included: 95. Excluded: 105 (74 out of scope,
  21 essential missing exhibit, 6 unresolved boundary case, 3 source
  quality, 1 near duplicate).
- Batches 3–5 are not reviewed and are not used.
- No model had been run on the new questions when this was decided.

## Leakage check (2026-12-20)

After the freeze, the first 120 normalized characters of the 95 extension stems
were searched in the evidence corpus with the method of the original retrieval
run: 0 of 95 were found. Method, controls and limitation are recorded in
`data/review/thesis-v0.3/leakage_check.json`.

## Cost caps and planned tag for the Experiment 1 extension (2026-12-20)

Recorded 2026-12-20 JST, before any model run on the 95 extension questions.

**Cost caps** (author's decision, US dollars, given as `--max-cost-usd`). The
author set one hard cap per run. They were checked with the reservation rule of
each script, using the token usage of the 28-question runs, the actual prompts
of the 95 questions and the finding counts of key findings v1.1:

| run | cap | reserved before | expected cost | 99th percentile of 4,000 simulated runs | cap needed at that cost, incl. reservation |
|---|---:|---|---:|---:|---:|
| C1 | 2.50 | each question: 0.24 | 1.00 | 1.01 | 1.25 |
| C2 | 5.00 | each question: 0.24 | 2.78 | 2.84 | 3.08 |
| C3 | 25.00 | each question: 1.68 | 13.67 | 14.51 | 16.19 |
| judge | 60.00 | each call: at most 0.71 | 39.90 | 42.75 | 43.46 |

No simulated run stopped at its cap. The expected total is about $57; the caps
add up to $92.50. The simulation assumes that outputs are about as long as on
the 28 questions. Before its first call, `run_judge.py` prints a deliberately high
estimate (400 output tokens per call; about 42 were used on the 28 questions).
For the extension it will be about $118, above the cap, so the judge run needs
`--confirm-cost`, as the 28-question run did. The $60 cap still applies.

**Planned tag.** `thesis-test-v1.1`, to be set after the author's confirmation on
the commit that adds this section. That commit cannot contain its own hash; its
parent is `4e6b79ad4de58818ba7ec2cba5988c54bb144c0f`, and it changes only this
file. `python scripts/freeze_config.py --check` at the parent commit:
`FROZEN.json: all hashes match`.

**Same frozen system for both sets.** The 28 original questions were run under
`thesis-test-v1` (`8cce9b99d6044022bdb6100977d601702426e5b2`); the 95 extension
questions will be run under `thesis-test-v1.1`.

- Identical in both (compared with `git diff`): all files in `prompts/` and
  `schemas/`; `configs/c1.json`, `c2.json`, `c3.json`, `judge.json` and
  `FROZEN.json`; the code of the agents, the model client, the graph validators
  and the judge (`src/agents`, `src/llm`, `src/evidence_graph`, `src/judge`);
  `scripts/score_judge.py`; and key findings v1.
- Different: `scripts/run_condition.py`, `scripts/run_judge.py`,
  `scripts/score_run.py`, `src/experiment/inputs.py` and
  `src/experiment/records.py`. These changes add the split `test_ext` with its
  data paths and safeguards, and stricter checks of the inputs. The extension
  has its own questions, its own retrieval file (same corpus and parameters) and
  key findings v1.1 (v1 unchanged plus the 95 new questions), pinned in the new
  `configs/judge_ext.json`. Two configs of the judge cross-check of 2026-12-02
  were also added; these runs do not use them.
- Check of the changed code: all 216 recorded calls of C1, C2 and C3 on the 28
  questions were replayed offline with the code of the parent commit. Every
  rendered prompt, the request parameters and all predictions were identical. The
  1,596 judge inputs were rebuilt and all hashes were identical.

## Sending again the judge calls that failed with HTTP 503 (2026-12-21)

Recorded 2026-12-21 JST, before these calls are sent. No score of the extension
has been computed and no reference answer has been read. The author approved
the fill on 2026-12-21 and decided the cap, the retry rule and the model check
below.

**Reason.** The judge run
`experiments/judge/20261220T161738Z_judge_test_ext_30fd6c4b` made all 5,333
planned calls and cost $39.3938 of its $60 cap. 5,322 calls returned a valid
judgment, all from the model `gpt-6.2-astra`. 11 calls failed with HTTP 503
(`server_is_overloaded`) and cost nothing. The frozen client retries a call
once after a network or rate-limit error, but not after a server error, so
these 11 inputs have no judgment. Left as they are, scoring would count their
support items as unsupported (`judge_invalid`) and leave their coverage pairs
out of the coverage rates. The 28-question judge run had no failed call.

**Scope.** Only these 11 inputs: 7 coverage and 4 support tasks in 10
questions. They stand for 14 judged occurrences (C1 2, C2 3, C4 3, C3 6; 9
coverage pairs, 3 sentences, 1 graph element, 1 relation). Their failed call
records in that run's `calls/` are `0018_coverage_e1c74d3c9fff`,
`0092_coverage_5ae49542db61`, `0542_coverage_99e56cb87260`,
`1152_support_8f638ef0867e`, `1394_coverage_7a71ad03837d`,
`1498_support_6f34a0a9dbcc`, `2536_coverage_73da7d3b9f19`,
`3281_support_533938bf9897`, `3366_support_cbf2f9afbb79`,
`3861_coverage_8a741228d5df` and `4906_coverage_63bf8bbc1ef1`. No other input
is sent again: none of the 5,322 with a judgment, and nothing of C1, C2 or C3.

**Method.** A new script, `scripts/fill_judge_failures.py`, with offline tests
in `tests/test_fill_judge_failures.py`. It does not change `run_judge.py`, the
model client or any frozen file. It sends the inputs through the frozen judge
code with the frozen prompts, schemas and config (`gpt-6.2-astra`, reasoning
effort medium, at most 16,000 output tokens).

- Checks before any call: a clean working tree; judge code, prompts, schemas,
  configs and key findings v1 and v1.1 unchanged since the run's commit
  `30fd6c4b` and since `thesis-test-v1.1` (`git diff`); `configs/judge_ext.json`
  as recorded in the run; the judged runs' manifests unchanged. The script
  rebuilds `items.json` from the judged runs, questions, passages and key
  findings and requires it to be identical. Each input sent again must have its
  recorded input sha256, request parameters, prompt files and schema. A dry run
  on 2026-12-21 (no API call) passed these checks.
- Records: each call is added to the run's `calls/` as a new file, numbered
  after call 5333, with the failed call's file name and the attempt number. A
  summary is written to `fills/01.json`. Existing files are not changed; the
  11 failed records stay. `score_judge.py` keeps the last record per input in
  file-name order, so a successful new record takes the place of the failed one
  in scoring.
- Retries (author's decision): after a 503, the same input is sent again at
  most three more times, after waits of 30, 60 and 120 seconds. An input that
  still fails stays a failure (`judge_invalid` in scoring), and the number left
  is reported.
- Model check (author's decision): every response must name `gpt-6.2-astra`,
  the model of the 5,322 valid records. A response that names another model is
  kept in `fills/01_model_mismatch/`, not in `calls/`, and the fill stops for
  the author's decision. The fill also stops after any API error other than
  503.

**Cap.** $2 for this fill (author's decision), given as `--max-cost-usd`.
Calls are sent one at a time. Before each call, the reservation rule of
`run_judge.py` (at most $0.70 for these inputs) must fit under the cap. The
expected cost is about $0.09, from the mean cost of coverage and support calls
in this run ($0.0069 and $0.0101). With the run's $39.39, the judge stays within
its $60 cap.

**Afterwards.** The outcome is added below and committed with the new records.
The statistics (`stats_test.py`, `stats_combined.py`) are run only after the
author's confirmation.

**Outcome** (added after the fill). The fill ran on 2026-12-21 from 04:26:13 to
04:26:41 UTC, at commit `28348428beb50d66ca76aa016022975c80402a06` with a clean
working tree. That commit added this section up to "Afterwards"; its sha256 is
recorded in `fills/01.json`. All 11 inputs were judged on the first send. No 503
or other API error occurred, so no retry was needed. All 11 responses name
`gpt-6.2-astra`, completed, and are valid against their schemas. The 11 calls
cost $0.0889 of the $2 cap; the judge run now costs $39.4827 in total, within
its $60 cap. New files: `calls/5334_…` to `calls/5344_…` and `fills/01.json`.
No existing file was changed, and the 11 failed records remain. In scoring, all
5,333 judge inputs now have a valid judgment from `gpt-6.2-astra`, and no API
failure remains. No score or statistic has been computed yet.

## Statistics of the extension (2026-12-21)

Recorded 2026-12-21 JST, after the statistics were computed and committed. The
author approved them on 2026-12-21, after the outcome of the fill above was
reported, and then approved the added sections of the combined report. This
section records how the statistics were produced; it does not interpret them.
No API call was made for them.

**95 extension questions.** `scripts/stats_test.py` with C1, C2 and C3 from
`experiments/runs/20261220T140134Z_{C1,C2,C3}_test_ext_b3fc9c12`, the judge run
`experiments/judge/20261220T161738Z_judge_test_ext_30fd6c4b` (including the 11
filled calls), 10,000 question-level bootstrap replicates and seed 20261129, as
for the 28 questions. Output: `experiments/scores/test_ext_v1/` (`report.md`,
`stats.json`, `judge_score.json`, `score_C1.json` to `score_C4.json`), in the
format of `experiments/scores/test_v1/`.

**All 123 questions.** `scripts/stats_combined.py` with the committed outputs
of both splits (`test_v1` under `thesis-test-v1`, `test_ext_v1` under
`thesis-test-v1.1`), 10,000 replicates and seed 20261129. Output:
`experiments/scores/combined_v1/` (`report_combined.md`,
`stats_combined.json`). The report gives the estimates by split and the McNemar
tests, bootstrap intervals and paired differences over the 123 questions,
resampled together (not stratified by split). Its answers-and-outputs, C3
repair, judge and cost sections add up the counts of the two splits' committed
outputs and are drawn by the same code as `report.md`. Before combining, the
script recomputes each split's score files, judge scores and bootstrap counts
from the runs and refuses to continue if a committed file differs.

**Reference answers.** They were read only by the scoring code
(`scripts/score_run.py`), when the statistics were computed. Claude Code did
not open them. The written score files keep, per question, only the system's
own answer letter (`answers_redacted: true`), as for the 28 questions. The
reports contain aggregate results only and no question identifiers.

**Checks.**

- Experiment 1 unchanged: `stats_test.py`, run again on the 28 questions with
  the arguments recorded in `experiments/scores/test_v1/stats.json`, reproduced
  the seven files it writes there byte for byte (Python 3.11.3).
  `tests/test_frozen_replay.py` passed. No file in `experiments/scores/test_v1/`
  was changed.
- A test checks that combining either split on its own reproduces that
  split's committed `report.md` byte for byte (28 and 95 questions).
- Full test suite: 651 tests passed. `python scripts/freeze_config.py --check`:
  `FROZEN.json: all hashes match`.

**Commits** on `eval-ext-v0.3`, pushed; CI passed on both:

- `b0490dd37a62a52aee8fb6aac1d75eb46e8dd5ad`: statistics of the 95 questions
  and of all 123.
- `f5d390f37b158cfc23774100960cfb2c76f303d3`: the combined report's
  answers-and-outputs, C3 repair, judge and cost sections. It changes
  `scripts/stats_combined.py` and its tests. Only these sections, the
  introduction and the added counts (`pooled_counts` in `stats_combined.json`)
  changed; every other number is as in `b0490dd3`. `stats_test.py` was not
  changed.

**Cost of the extension runs** (US dollars; system runs estimated from token
usage, as in the reports), against the caps set on 2026-12-20:

| run | cost | cap |
|---|---:|---:|
| C1 | 0.9780 | 2.50 |
| C2 | 2.6772 | 5.00 |
| C3 (C4 is part of it: 5.9367) | 13.6941 | 25.00 |
| judge, including the fill ($0.0889 of its $2 cap) | 39.4827 | 60.00 |
| total | 56.8320 | 92.50 |

With the 28 original questions included, the 123 questions cost $73.8511 in
total (judge $51.3326).
