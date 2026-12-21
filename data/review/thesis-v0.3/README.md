# Reserve review for thesis-v0.3

This directory holds the review of the 456 source-training reserve candidates.
The review extends the evaluation set. The decision record
[`docs/decisions/2026-12-08_evaluation_extension.md`](../../../docs/decisions/2026-12-08_evaluation_extension.md)
governs the protocol. In summary:

- The candidates come from the `thesis-v0.1` question-only screening, repeated
  unchanged. The regeneration checks pass: 456 training candidates, and the
  test partition gives exactly the 51 `thesis-v0.1` ids.
- The review order is fixed by seed 20261208. Batches 1–4 have 100 questions
  each, batch 5 has 56.
- Batches 1–2 must be reviewed. After that, the review may stop only at a
  batch boundary. The stopping point is decided before any model is run on the
  new questions.
- ChatGPT, Gemini and Claude draft labels from the same package under the
  frozen scope rules (`data/review/thesis-v0.2/scope_rules.md`, sha256
  `842b8404…`). The author decides every question.
- No answer field is read before the freeze (`scripts/freeze_thesis_v03.py`).

## Files here (committed)

| File | Content | Written by |
| --- | --- | --- |
| `reserve_candidates.jsonl` | `id`, `question`, `options`, `review_rank`, `review_batch` | `scripts/build_reserve_candidates.py` |
| `manifest.json` | script and source sha256, fields read, terms, seed, batch sizes, counts, checks, scope-rule sha256 | same |
| `reserve_flags.csv` | per candidate: exhibit flag and matched words, screening terms, same-stem ids, near duplicates with their similarities, quarantine | `scripts/flag_reserve_candidates.py` |
| `near_duplicate_pairs.csv` | the flagged pairs side by side, with questions and options and no answers | same |
| `flags_manifest.json` | patterns, thresholds, comparison sets, counts, and the re-check of the 51 test candidates | same |
| `reserve_decisions.csv` | the author's decisions, appended one batch at a time | `reserve_review.py import-decisions` |
| `draft_agreement.json` | agreement counts among the three LLM drafts, with no draft text | `reserve_review.py agreement` |
| `stopping_point.json` | the stopping point | `reserve_review.py record-stop` |
| `leakage_check.json` | check that no included question stem occurs verbatim in the evidence corpus (after the freeze) | recorded 2026-12-20 with the functions of `scripts/retrieve_evidence.py` |

To check that the committed files reproduce:

```bash
python3 scripts/build_reserve_candidates.py --raw-source /path/to/medqa_full.jsonl --check
python3 scripts/flag_reserve_candidates.py --check
```

## Work directory (never committed)

`/Users/qishun/projects/thesis-review-v0.3/`. Pass it as `--work-dir`; below it
is `$W`. LLM drafts may mention answers, so nothing in this directory is copied
into the repository. The tool refuses a work directory inside the repository.

```text
$W/packages/bNN_a.md, bNN_b.md          drafting packages; the same file goes to all three LLMs
$W/drafts/chatgpt/bNN_a.csv, bNN_b.csv  each LLM's CSV, saved by the author
$W/drafts/gemini/bNN_a.csv, bNN_b.csv
$W/drafts/claude/bNN_a.csv, bNN_b.csv
$W/adjudication_bNN.xlsx                the adjudication sheet that the author fills in
$W/imported/                            machine records: validated drafts, blank-sheet digests
```

`NN` is the two-digit batch number. Part `a` holds the first half of the batch
in review order and part `b` the second half (50 + 50; batch 5 is 28 + 28).
Quarantined items are not sent, so batch 3 part `b` has 49 questions.

## One batch, step by step

Commands run from the repository root (or the `eval-ext-v0.3` worktree), with
`W=/Users/qishun/projects/thesis-review-v0.3`.

1. **Packages.**
   ```bash
   python3 scripts/reserve_review.py make-drafting-packages --batch N --work-dir "$W"
   ```
2. **Drafting (author).** Paste each whole package into a new chat in
   ChatGPT, Gemini and Claude. Save the content of the reply's CSV block as
   UTF-8 text in `$W/drafts/<model>/bNN_<part>.csv`. A surrounding code fence
   or a BOM is tolerated.
3. **Validate the drafts.**
   ```bash
   python3 scripts/reserve_review.py import-drafts --batch N --work-dir "$W"
   ```
   - The command checks: the id set equals the package; the values are
     allowed; `rule_applied` names scope-rule sections; `reason` has at most
     200 characters.
   - It warns when a reason repeats 4 or more consecutive words of an option,
     because such a reason may reveal the answer.
   - It lists problems by id and field and never edits a file. Fix the files
     and run it again.
   - When all six files pass, it prints the batch's agreement counts.
4. **Sheet.**
   ```bash
   python3 scripts/reserve_review.py make-adjudication-sheet --batch N --work-dir "$W"
   ```
   - Each row of `adjudication_bNN.xlsx` shows, in review order:
     - the question and its options;
     - the automatic flags;
     - the three drafts side by side;
     - `agreement` (`yes` when all three drafts agree on `is_cardiology`,
       `include_for_evaluation` and `exclusion_reason`; filter on it) and
       `differs_on`.
   - The five yellow columns are blank: `is_cardiology`,
     `include_for_evaluation`, `exclusion_reason`, `rule_applied`,
     `reason_and_evidence`.
   - Rows of quarantined items are marked AUTO and pre-filled.
   - Sheets `fields` and `scope_rules` hold the conventions and the rules.
   - The command refuses to overwrite an existing sheet.
5. **Adjudicate (author).** Fill in the yellow columns.
   - Do not edit the other columns.
   - Do not insert, delete or sort rows. Filtering is fine, and so are extra
     columns to the right.
6. **Import the decisions.**
   ```bash
   python3 scripts/reserve_review.py import-decisions --batch N --work-dir "$W"   # --review-date YYYY-MM-DD, default today (JST)
   python3 scripts/reserve_review.py agreement --work-dir "$W"
   python3 scripts/reserve_review.py status
   ```
   - `import-decisions` checks every row and appends the batch to
     `reserve_decisions.csv` only if there is no problem.
   - It sets `reviewer` = SHUN QI and adds `labeling_note`, `review_rank` and
     `review_batch`.
   - Batches are imported in order, and an imported batch is never
     overwritten.
   - Then commit `reserve_decisions.csv` and `draft_agreement.json`.

## Final columns

- `is_cardiology`, `include_for_evaluation`: `yes` or `no`. No final field may
  be `unclear`.
- `exclusion_reason`: empty when included. Otherwise one of:
  - `out_of_scope` (requires `is_cardiology` = `no`);
  - `essential_missing_exhibit`;
  - `near_duplicate`: the same item as another reserve candidate;
  - `near_duplicate_across_source_splits`: the same item as a source-test
    question;
  - `source_quality`;
  - `unresolved_boundary_case`: a new boundary case that the frozen rules do
    not settle. It is excluded, `rule_applied` includes Other boundary cases,
    `is_cardiology` holds your best judgment, and the reason says what is
    unresolved (decision record).
- `rule_applied`: one or more sections separated by `; `. Each section may be
  followed by `: detail`, for example `Core: incidental murmur` or
  `Cardiovascular pharmacology: drug selection; Other boundary cases: exhibit described`.
  - Short forms are accepted: Core, Pharmacology, Calculation, Vascular,
    Neurological injury, Congenital, Other.
  - `thesis-v0.2` once wrote a detail after `;` ("Core; hemodynamic
    mechanism"). Here a detail goes after `:`.
- `reason_and_evidence`: the tested concept and the evidence for the
  decision. It must not state the answer or repeat 4 or more consecutive
  words of an option.
- AUTO rows (`is_cardiology` = `not_assessed`, excluded as
  `near_duplicate_across_source_splits`) keep their pre-filled values.

## Stopping and freezing

After batch 2 or a later batch, if the author decides to stop:

```bash
python3 scripts/reserve_review.py record-stop --after-batch N --decided-at "YYYY-MM-DD HH:MM JST"
```

This checks the stopping rule (at least batches 1–2; exactly batches 1–N
imported) and writes `stopping_point.json`. Then append the stopping point to
the decision record (date, completed batches, cumulative number included) and
commit.

The freeze comes after the stopping point and before any model is run on the
new questions:

```bash
python3 scripts/freeze_thesis_v03.py --raw-source /path/to/medqa_full.jsonl --frozen-on YYYY-MM-DD
```

The freeze writes `data/versions/thesis-v0.3`. It uses only batches 1–N and
refuses to run on any incomplete batch, unclear or invalid decision, or
checksum mismatch.

## Automatic flags (flags_manifest.json)

- **Exhibit pattern.** 42 of 456 candidates are flagged. The `thesis-v0.1`
  pattern alone flags 37; all 5 new flags come from "picture". By batch:
  9 / 13 / 7 / 9 / 4.
- **Near duplicates.** 2 pairs:
  - ranks 112 and 121, both in batch 2, are a pair within the reserve;
  - rank 292 (batch 3) is the source-training variant of the source-test
    candidate quarantined in `thesis-v0.2`.

  No candidate shares an identical stem with any compared question.
- **Quarantine.** Rank 292 is excluded automatically and not sent for review.
- **Re-check of the 51 test candidates (reported only; `thesis-v0.2` is
  unchanged).** The new pattern flags 11 candidates instead of 9. The two new
  ones are `mq_0bbe56b9…` ("picture") and `mq_feaf429a…` ("figures").

## Progress

On 2026-12-08, 0 of 5 batches are complete and the packages for batches 1 and
2 are in the work directory. `python3 scripts/reserve_review.py status` gives
the current state.
