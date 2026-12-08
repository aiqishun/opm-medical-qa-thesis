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
