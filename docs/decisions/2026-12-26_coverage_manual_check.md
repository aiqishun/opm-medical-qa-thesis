# Decision: a manual check of the coverage judgments (60 pairs, post hoc)

Recorded 2026-12-26 15:46 JST on the branch `coverage-check`, before any pair is
drawn and before any label of the author exists. All results of both
experiments were already known, including the coverage of every condition. The
check is post hoc.

## Why

- The judge's support and restatement labels were compared with 166 labels of
  the author (`experiments/scores/test_v1/manual_agreement.md`), and the labels
  of the relevance judge with 60. The coverage labels have never been compared
  with a human's.
- The thesis reports that the graph and the roles raise coverage: C2 − C1 is
  +4.7 points with BM25 and +4.0 with retrieval v2, C4 − C2 is +4.7 and +5.7
  (`experiments/scores/combined_v1/`, `experiments/scores/exp2_v2_combined/`).

## The author's decision (verbatim)

Claude Code proposed:

```text
要不要我准备一张 60 条的覆盖率人工核对表？我会先在决策记录里写明抽样和计算规则，提交到新分支，不合并到 main；再从已存的输出里抽样生成 Excel，不调用 API，表格不进仓库。
```

The author answered:

```text
需要
```

Claude Code filled in the details below. The author can change them until the
labelling starts; a change is recorded here.

## The sample

- **Population:** every coverage judgment of the outputs of C1, C2 and C3 on the
  evaluation questions, with BM25 and with retrieval v2. 122 of the 123
  questions have key findings, 950 in total, so there are 950 pairs (output,
  key finding) in each of the six strata (retrieval × condition) and 5,700 in
  total. No two have the same judge input, and all have a valid judgment.
- **C4** is not sampled on its own. It is C3 before repair; its judge input is
  identical to that of C3 in 453 of the 950 pairs with BM25 and in 474 with v2.
- **Size:** 10 pairs from each stratum, so 60 pairs, 20 per condition and 30 per
  retrieval. The strata have the same size, so every pair is equally likely to
  be drawn and the counts over the 60 pairs need no weights.
- **Draw:** one `random.Random(20261226)`. For each stratum, in the order BM25
  C1, C2, C3, v2 C1, C2, C3, `sample` draws 10 of its pairs, sorted by
  (question id, finding id). `shuffle` then orders all 60. The sample is drawn
  once and kept, whatever it contains.
- **Judge runs:**
  - BM25: `20261201T092437Z_judge_test_0d2cdce`,
    `20261220T161738Z_judge_test_ext_30fd6c4b`;
  - v2: `20261221T191438Z_judge_test_e22481e3`,
    `20261221T192122Z_judge_test_ext_e22481e3`.

## The sheet

`scripts/make_coverage_check_sheet.py` makes it, without any API call.

- Each pair is one block that shows what the judge saw: the key finding with its
  quote from the stem, and the explanation (the sentences and, if there is one,
  the graph as text). The texts are rendered again from the stored outputs. A
  pair is used only if they give the sha256 of the judge input on record.
- The author fills in one cell per pair, `covered` or `not_covered`. A notes
  cell is optional.
- The label definitions are copied verbatim from the judge's prompt. Instructions
  in Chinese and an invented example show how to fill in the sheet. They add no
  rule: where the definitions leave a case open, the author decides.
- The sheet does not show the condition, the retrieval, the question id, or the
  judge's label or reason.
- It stays outside the repository, in
  `../opm-medical-qa-thesis-local/coverage_check/`. The key is committed:
  `experiments/manual_eval_keys/coverage_check_v1.json`, with the seed, the 60
  pairs and their input hashes, the judge runs and the sheet's sha256. It holds
  no label.
- The judge's labels of the 60 pairs are neither read nor reported until the
  author has finished.

## What is computed

- Over the 60 pairs: the 2 × 2 table (author, judge), the raw agreement and
  Cohen's κ, unweighted. κ is reported as undefined when the expected agreement
  is 1.
- The direction of the disagreements: the pairs that only the judge calls
  covered, and the pairs that only the author calls covered.
- For C1, C2 and C3 separately (20 pairs each): the 2 × 2 table and the raw
  agreement, as a description. No κ and no test.
- Reading the sheet: every pair must have one of the two labels, and every other
  cell except the notes must be unchanged. Anything else stops the comparison,
  and the author is asked. Only the author changes a cell. The notes are neither
  compared nor committed.
- The comparison script, and which of its outputs are committed, are recorded
  before it is run.

## What the check can and cannot show

- It checks the judge's label of single pairs. It is not a new estimate of
  coverage, and it changes no committed result, whatever its outcome.
- It cannot show that the judge errs equally often in the three conditions. With
  20 pairs per condition, one pair is 5 points, about as much as the differences
  in coverage between the conditions.
- There is one rater, the author, who knows the aggregate results and reviewed
  the key findings. An output without a graph can be recognised as C1. The judge
  saw the same text.

## Rules that stay in force

No API is called. No frozen file, committed result or tag changes. The branch is
not merged into `main` without the author's approval.

## Progress

### 2026-12-26 15:47 JST: the 60 pairs are drawn; the sheet waits for the author

- Drawn once, at a5dcf483, with a clean working tree. The 60 pairs come from 49
  questions and hold 59 different key findings: one finding occurs with two
  different outputs.
- The sheet is `coverage_check_v1.xlsx` in the directory named above, sha256 of
  the blank original
  `6f1d343daea50dcc853b1cae5dbab26329e2b6d4f93f8e8149fbcfcaf736f36a`. The
  explanations have 13,833 words in total.
- Checked with separate code: the draw is reproduced from the four judge runs;
  all 60 blocks give the recorded judge input; every label and notes cell is
  empty; the sheet holds no question id, judge run or retrieval.
- No label of the judge has been read for these pairs.
