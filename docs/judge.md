# LLM judge (Chapter 5 evaluation) — pilot implementation

The judge evaluates the explanations and graphs of the conditions. It is
independent of the system: it uses a different model (`gpt-6.2-astra`), its
own prompts (`prompts/judge/<task>/`) and its own strict schemas
(`schemas/judge_<task>.schema.json`). Its settings match the system's: the
Responses API, strict structured output, reasoning effort medium, no sampling
parameters, at most one retry and only after network or rate-limit errors,
and write-once records. Prices are in `configs/judge.json`: $8 input, $0.40
cached input and $40 output per 1M tokens, from
https://developers.openai.com/api/docs/pricing, checked 2026-11-29.

## Tasks (one independent call per judgment)

| Task | Judged items | Input | Output |
| --- | --- | --- | --- |
| support | every item with grounding *passages*: explanation sentences, graph elements, relations | the item, the cited passages' text, question and options (context only) | supported / partially_supported / not_supported + reason (≤ 200 chars) |
| restatement | every item with grounding *question* | the whole stem, the item, and its quoted span (for locating only) | correct / incorrect + reason |
| path | every support path (one per graph) | the path as a chain of sentences, question, options (not the system's answer) | best-supported option (A–D or none) + reason |
| coverage | every (output, key finding) pair | the key finding (phrase + quote), the explanation sentences and the graph as text | covered / not_covered + reason |
| key_findings | every question stem, once | stem and options only, no answer | the key findings (see below) |

Rendering (`src/judge/render.py`) is deterministic:
- an element is "Object: …", "Process: …" or "State … of the object …";
- a relation is "source —type→ target" plus a plain-language reading per
  relation type (e.g. output_state: "The process X puts O into the state S");
- a support path is "Start: …", numbered relation readings, then "End (the
  final element of the path): …".

Grounding *none* items are not sent and count as unsupported by definition. A
*passages* item that cites nothing, or a passage outside E_q, is not sent and
counts as not_supported.

## Blinding, deduplication, order

- The judge input contains only the question, the options, the item content and
  the cited passage text. It never contains a condition label, a run id, a
  reasoning trace or a reference answer. The judge code never reads
  `evaluator_only/`; this is checked by tests.
- All items of all judged runs are collected first. Occurrences with an
  identical judge input (sha256 of task, system prompt and user prompt) share
  one call. For example, the C3 and C4 items that did not change are judged
  once.
- The unique tasks are sorted by hash and shuffled with a fixed seed
  (`shuffle_seed` in the config), so the order is reproducible and does not
  depend on run order or labels.
- `--sample-questions N --sample-seed S` restricts a run to a seeded sample of
  pilot questions. The seed and the ids are recorded in the manifest.

## Key findings (finding coverage)

The key findings are extracted once per question by the judge model from the
stem and options only (`scripts/judge_key_findings.py`, reading `inputs/`
only), for the 20 pilot and the 28 evaluation questions. The author reviews the
drafts and freezes the approved version before it is used. Extraction rules
(in the prompt):

- each finding contains exactly one clinical observation: one symptom, one
  sign, one test result, or one item of history;
- a group of normal results reported together in the same sentence may form one
  finding (e.g. "complete blood count, liver function tests and coagulation
  studies are normal");
- negative or normal results are included only if they help to distinguish
  the options;
- at most 10 findings per question for automatic extraction (checked);
- each quote must occur verbatim in the stem (checked after normalization).

Drafts: `data/judge/key_findings/<UTC time>_draft_<commit>/`, each with
`review.md`. The first draft, `20261129T092814Z_draft_345fd14`, predates the
one-observation rule and is kept for reference.

The author reviewed and froze the second draft (`20261129T140727Z_draft_70ccba4`)
as `data/judge/key_findings/v1/` on 2026-11-30.

人工审核规则：删除描述题目设定、假设或检查是否完成的条目；体位动作和已给予的治疗保留；补充被上限挤掉、可能有助于区分选项的发现。

`scripts/freeze_key_findings.py` checks the 10-item cap on the automatic draft
before applying edits. Reviewed manual additions may take the final count above
10 (`mq_1f491476` has 12 in v1). Surviving IDs stay fixed, additions follow the
highest original ID, and each new quote must appear literally in the stem.
`manual_edits.json` records the edits and their reasons. `manifest.json` records
the SHA-256 hashes of the frozen data, audit log, source draft and question files.

## Metrics (`scripts/score_judge.py`)

These are reported per condition, separately for explanation sentences, graph
elements and relations:
- the shares of supported, partially_supported, not_supported,
  question_correct, question_incorrect, none and judge_invalid;
- **supported-element rate (strict)** = (supported + question_correct) / all
  items. partially_supported counts as unsupported (author's decision,
  2026-11-29);
- a **lenient rate**, which also counts partially_supported, reported as a
  sensitivity check only;
- a question item is question_correct only if its quote is verbatim in the
  stem and the judge labels the restatement correct.

Further metrics:
- restatement accuracy;
- path consistency: the share of judged paths whose best-supported option
  (judged without seeing the system's answer) is the system's answer; paths
  whose best option is another option or "none" are counted separately;
- key-finding coverage: covered pairs / all pairs;
- judge cost: the total, and the cost attributed to each condition;
- `--examples N` draws up to N distinct random examples per observed label for
  manual checking. The IDs on path and coverage examples are the citations in
  the path and the evaluated output, respectively.

## Revision of the judge prompts after the pilot trial (2026-12-01)

The first pilot trial (`experiments/judge/20261130T025501Z_judge_pilot_d8dc235`,
10 sampled pilot questions, prompts of commit `d8dc235`) showed three problems.
The author decided on one revision of the judge in the pilot phase; after it is
re-run and confirmed, the judge is frozen and not changed again.

1. **restatement.** Input: the whole stem plus the quoted span. The span is
   only used to locate the relevant part of the stem.
   - Labels: *correct* means everything the item says is stated in the stem or
     follows directly from it. Rewording, summarizing, and naming a value in
     general terms are allowed. *incorrect* means the item adds content the
     stem does not state (a diagnosis, cause, mechanism, severity or time
     course), or contradicts the stem.
   - The reason must not assess whether the span covers the whole item.
   - Why: before, the judge saw only the span. Many first explanation
     sentences restate several findings but quote only one of them, and were
     labelled incorrect although every statement was in the stem. The C1
     restatement accuracy of 23% (n = 13) mostly measured span length, not
     faithfulness.
   - The scorer still requires the quote to be verbatim in the stem for
     question_correct (the deterministic `question_quotes` check).
2. **support.** One sentence was added after the label definitions: "Details
   that the item takes from the question, such as the patient's values,
   grades, durations or sides, are not required of the passages; judge whether
   the passages support the general fact or mechanism that the item
   expresses."
   - Why: some of the 18 partially_supported judgments rested only on patient
     details that the passages do not repeat (e.g. "does not specify that the
     enlargement is moderate"; "the only specified grade is 3+ …, not 2+").
3. **path.** The system's answer is no longer shown to the judge. The judge sees
   only the path, the question and the options, and returns the option the path
   most supports (A–D or none) with a reason. Agreement with the system's
   answer is computed by the scorer.
   - Why: with the selected option in the input, all 30 paths (21 distinct
     judgments) were judged to support it. The judgment should not be anchored on the answer.
   - For the same reason, the path rendering now ends with "End (the final
     element of the path): …" instead of naming the selected option.
4. **Negative control** (new, `scripts/run_judge_control.py`). From the support
   items of the first trial, 30 are drawn with a fixed seed. Their cited
   passages are replaced by as many passages from the E_q of another pilot
   question (seeded; passages in the item's own E_q are excluded), and the
   support judgment is run again with the revised prompt. A judge that reads
   the passages should label almost all of them not_supported.
   - Why: the first trial had no not_supported judgment at all, so it was
     unclear whether the support task can say no.
   - Control runs are written to `experiments/judge_controls/`, separate from
     the judge runs, and are scored as a label distribution.

The re-run covers restatement, support and path on the same 10 questions
(coverage unchanged and not re-run), plus the control, with a $5 cap in total.

## Runs

`scripts/run_judge.py` prints the task counts and a cost estimate first. It
refuses to start if the estimate exceeds the cap (`--max-cost-usd`, default
from the config), unless `--confirm-cost` is given. During the run it stops
before any call whose reserved cost would exceed the cap. The cap includes
all in-flight reservations when using `--workers`. Records are written
once to `experiments/judge/<run_id>/`:
- `manifest.json`: judged runs and views, prompt and schema hashes, seed,
  sample, key-findings file and its sha256, estimate;
- `items.json`: every occurrence with its task hash, without passage text;
- `calls/`: one record per call (input hash, raw output, tokens, cost,
  latency);
- `complete.json`.

Pilot only: runs on the test split are refused.
