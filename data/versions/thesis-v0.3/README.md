# Thesis dataset — thesis-v0.3

Status: **evaluation set frozen on 2026-12-20**. Parent version: `thesis-v0.2`.

| Item | Count |
| --- | ---: |
| Original test questions (thesis-v0.2, source test partition) | 28 |
| Extension questions (reserve, source training partition) | 95 |
| All test questions | 123 |
| Reserve candidates | 456 |
| Review batches completed (stopping point: after batch 2) | 2 |
| Reserve candidates reviewed | 200 |
| Reserve candidates in scope | 120 |
| Reserve excluded: essential missing exhibit | 21 |
| Reserve excluded: near duplicate | 1 |
| Reserve excluded: out of scope | 74 |
| Reserve excluded: source quality | 3 |
| Reserve excluded: unresolved boundary case | 6 |
| Never-evaluate ids | 3 |

## Files

- `inputs/test_questions.jsonl`: the 28 thesis-v0.2 questions, byte-identical. Results on them are reported unchanged as Experiment 1.
- `inputs/test_ext_questions.jsonl`: the extension questions, in review order. Each record has only `id`, `question`, `options`.
- `inputs/test_all_questions.jsonl`: the 28 questions followed by the extension questions.
- `evaluator_only/test_answers.jsonl`, `test_ext_answers.jsonl`, `test_all_answers.jsonl`: reference answers and each question's source partition (`original_split`). For scoring only. Never pass to an agent or index for retrieval.
- `inputs/pilot_questions.jsonl`, `inputs/reviewed_train_questions.jsonl` and their `evaluator_only/` references: unchanged development files.
- `review/`: the scope rules (identical to thesis-v0.2), every reserve decision with its reason, the LLM draft agreement counts and the stopping point.
- `quarantine/never_evaluate_ids.json`: records that must not enter any evaluation set (thesis-v0.2 list plus reserve near duplicates).

## Rules of use

1. Run the extension questions with the frozen configuration `thesis-test-v1`; score them with automatic metrics only.
2. Report the extension questions separately, combined with the 28 original questions, and by source partition.
3. Report every test item, including abstentions and invalid outputs.
4. Do not change this version. Any later change to the evaluation set creates a new version.
