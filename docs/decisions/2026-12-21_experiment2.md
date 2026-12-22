# Decision: experiment 2, retrieval v2 against BM25 on the 123 evaluation questions

Recorded 2026-12-21 JST on the branch `exp2-integration`, before the tag
`thesis-test-v2`. At this time no query plan, v2 retrieval, relevance judgment
or run exists for any evaluation question (`test`, `test_ext`).

The development of retrieval v2 and the order up to the tag are recorded in
`docs/decisions/2026-12-09_retrieval_v2_development.md` (entry of 2026-12-10
19:05 JST). The evaluation set and Experiment 1 on it are recorded in
`docs/decisions/2026-12-08_evaluation_extension.md`.

## The author's decisions (verbatim)

```text
必须遵守（全部沿用）：
- C1–C3 和 judge 的 prompt、schema、config、模型设置一律不改；freeze_config.py --check 始终通过；28 题和 95 题已冻结的结果仍要逐字节重现。
- data/versions/ 下已有的版本不改；已提交的运行、judge、检索和相关性判断结果不改、不重跑。
- 打 tag thesis-test-v2 之前，不在任何评测题（test、test_ext）上做查询规划、检索、相关性判断或运行。
- 不提交教科书原文、由原文算出的向量，以及含原文的文件。API key 只从环境变量 OPENAI_API_KEY 读取。
- 评测分区的输出里不出现参考答案和逐题对错；参考答案只由打分脚本在进程内读取。

1. 比较方式：同一条件下，检索 v2 与 BM25 按题配对比较。BM25 一侧直接用实验 1 已有的结果（28 题来自 thesis-test-v1，95 题来自 thesis-test-v1.1），不重跑。v2 一侧在 tag thesis-test-v2 上运行 C1、C2、C3（C4 = C3 第 0 轮），只换 E_q（kc30-noorig-concept），其他与实验 1 完全相同；judge 也与实验 1 相同（28 题用 judge.json 和 key findings v1，95 题用 judge_ext.json 和 v1.1）。
2. 主要比较（只有这一个）：C3 的关系严格支持率，v2 − BM25，123 题，按题配对 bootstrap（10,000 次，种子 20261129），95% 百分位区间。支持率的算法与实验 1 的统计脚本相同。
3. 次要指标（全部是探索性的，不做多重比较校正）：C2 和 C4 的同一指标；句子和元素的严格支持率；宽松支持率；关系里依据为 none 的比例；关键发现覆盖率；准确率（精确 McNemar 检验）；结构有效率；答案–图一致性；支持路径的依据情况（按事后诊断第 3 项的方法）；费用。
4. 检索质量：用冻结的相关性 judge，对每道评测题的 BM25 top-10 和 v2 top-10 的并集打标签，规则与 pilot 相同（按题和段落 id 去重、用种子打乱顺序、无效输出不重试并计为 irrelevant）。报告 mechanism@10、P@10、nDCG@10（理想 DCG 用这两路检索的全部已判段落）、至少有一个 mechanism 段落的题数，以及 v2 − BM25 的配对 bootstrap 区间。correct-option evidence@10 和 distractor evidence@10 作为诊断报告；它们是否只算探索性结果，按 60 对人工抽查已定的规则决定。
5. 12-09 22:32 条目里预先登记的诊断照做：答对的题和答错的题分开报告支持指标。
6. 描述性统计：每题 BM25 与 v2 的 top-10 共有几个段落；没有有效查询规划、退回 BM25 的题数；查询规划里"点出某个选项"的计数。
7. 所有结果按三种口径报告：123 题合并、28 题（test 分区）、95 题（training 分区）。只输出聚合结果。
8. 提交方式：运行结果和 judge 结果与实验 1 相同（experiments/runs/ 下的运行目录等）。查询规划照 pilot 的方式提交。检索结果只提交段落 id 和分数；retrieve_evidence_v2.py 会同时写出 12 个变体，评测题上只使用和提交 kc30-noorig-concept，其余 11 个留在仓库外、不读取。相关性 judge 的结果只提交 id、label 和 supports_options，不提交 reason（与 pilot 相同）。
9. 费用上限（OpenAI）：查询规划 $2；相关性 judge $30；C1 $3、C2 $7、C3 $30（两个分区合计）；judge $75。每一步调用前先核对当前价格，报告调用次数和费用估计。
10. 局限：BM25 一侧在 12-01 和 12-20 运行，v2 一侧在之后运行，无法完全排除服务端模型的变化；运行时核对返回的模型 id 与实验 1 相同，不同就停下。v2 的查询反映了规划模型对病例的理解，可能为错误的假设找到"支持"（12-09 记录的设计取舍），第 5 项的诊断就是为此而做的。
```

## The decisions in English

**Rules carried over.**
- The prompts, schemas, configs and model settings of C1–C3 and the judge do
  not change. `scripts/freeze_config.py --check` passes at all times. The frozen
  results of the 28 and of the 95 questions are still reproduced byte for byte.
- No version under `data/versions/` changes. No committed run, judge,
  retrieval or relevance-judge result changes or is run again.
- Until the tag `thesis-test-v2`, no query planning, retrieval, relevance
  judgment or run is made on any evaluation question (`test`, `test_ext`).
- No textbook text, no vector computed from it and no file containing it is
  committed. The API key is read only from the environment variable
  `OPENAI_API_KEY`.
- No output of an evaluation split shows a reference answer or a per-question
  correctness. Only the scoring scripts read the reference answers, in process.

**1. The comparison.** Within each condition, retrieval v2 is compared with
BM25, paired by question.
- BM25 side: the existing results of Experiment 1, not run again: the 28
  questions from `thesis-test-v1`, the 95 from `thesis-test-v1.1`.
- v2 side: C1, C2 and C3 (C4 = C3 round 0) are run at the tag
  `thesis-test-v2`. Only E_q changes, to `kc30-noorig-concept`; everything
  else is as in Experiment 1.
- The judge is also as in Experiment 1: `configs/judge.json` with key findings
  v1 for the 28 questions, `configs/judge_ext.json` with key findings v1.1 for
  the 95.

**2. Primary comparison (the only one).** The strict supported-element rate of
the relations of C3, v2 − BM25, over the 123 questions: a question-level paired
bootstrap (10,000 replicates, seed 20261129), 95% percentile interval. The rate
is computed as by the statistics script of Experiment 1
(`scripts/stats_test.py`).

**3. Secondary metrics.** All exploratory, with no correction for multiple
comparisons:
- the same metric for C2 and C4;
- the strict supported-element rates of sentences and of elements;
- the lenient supported-element rates;
- the share of relations with grounding `none`;
- key-finding coverage;
- accuracy, with exact McNemar tests;
- structural validity;
- answer–graph consistency;
- the grounding of the support path, by the method of item 3 of the post hoc
  diagnostics;
- cost.

**4. Retrieval quality.**
- The frozen relevance judge labels, for each evaluation question, the union
  of the BM25 top 10 and the v2 top 10. The rules are those of the pilot:
  pairs deduplicated by question id and passage id, the order shuffled with
  the seed, an invalid output not retried and counted as `irrelevant`.
- Reported, with the paired bootstrap interval of v2 − BM25:
  - mechanism@10;
  - P@10;
  - nDCG@10, the ideal DCG taken from all judged passages of the two
    retrievals;
  - the number of questions with at least one mechanism passage.
- Correct-option evidence@10 and distractor evidence@10 are reported as
  diagnostics. Whether they count as exploratory only is decided by the rule
  already recorded for the manual check of 60 pairs (2026-12-10 17:40 and
  18:00 JST).

**5. Pre-registered diagnostic.** The diagnostic pre-registered on 2026-12-09
at 22:32 JST is made: the support metrics are reported separately for the
correctly and the incorrectly answered questions.

**6. Descriptive statistics.**
- Per question, the number of passages that the BM25 top 10 and the v2 top 10
  share.
- The number of questions without a valid query plan, which fall back to
  BM25.
- The number of query plans that single out an option.

**7. Three views.** Every result is reported for:
- the 123 questions together;
- the 28 questions (`test`, from the source test partition);
- the 95 questions (`test_ext`, from the source training partition).

Only aggregate results are output.

**8. Records.**
- Runs and judge results: committed as in Experiment 1, for example the run
  directories under `experiments/runs/`.
- Query plans: committed as on the pilot.
- Retrievals: only passage ids and scores are committed.
  `scripts/retrieve_evidence_v2.py` writes the 12 variants at once. On the
  evaluation questions, only `kc30-noorig-concept` is used and committed. The
  other 11 stay outside the repository and are not read.
- Relevance judge: only ids, `label` and `supports_options` are committed,
  not the reason (as on the pilot).

**9. Cost caps (OpenAI, US dollars).**

| step | cap |
|---|---:|
| query planning | 2 |
| relevance judge | 30 |
| C1 | 3 |
| C2 | 7 |
| C3 | 30 |
| judge | 75 |

The caps of C1, C2 and C3 cover both splits together. Before each step, the
current prices are checked, and the number of calls and the cost estimate are
reported.

**10. Limitations.**
- The BM25 side ran on 2026-12-01 and 2026-12-20, the v2 side runs later. A
  change of the model on the server cannot be fully excluded.
  - At run time, the model id returned by the API is checked against
    Experiment 1. If it differs, the run stops.
- The v2 queries reflect the planning model's understanding of the case. They
  can find "support" for a wrong hypothesis: the design trade-off recorded on
  2026-12-09. The diagnostic of item 5 is made for this reason.

## The BM25 side

From the committed statistics of Experiment 1. Nothing here is run again.

| split | questions | tag | C1, C2, C3 runs | judge run |
|---|---:|---|---|---|
| `test` | 28 | `thesis-test-v1` | `20261201T081217Z_C1_test_8cce9b9`, `20261201T081545Z_C2_test_8cce9b9`, `20261201T082650Z_C3_test_8cce9b9` | `20261201T092437Z_judge_test_0d2cdce` |
| `test_ext` | 95 | `thesis-test-v1.1` | `20261220T140134Z_{C1,C2,C3}_test_ext_b3fc9c12` | `20261220T161738Z_judge_test_ext_30fd6c4b` |

- E_q: `experiments/retrieval/medqa-textbooks-en-v1__bm25_k10/test.jsonl` and
  `experiments/retrieval/medqa-textbooks-en-v1__bm25_k10__thesis-v0.3/test_ext.jsonl`.
- Returned model ids in Experiment 1 (`model_returned` of the call records):
  - C1–C3: `gpt-6.2-sol` in all 965 calls;
  - judge: `gpt-6.2-astra` in all 6,929 calls with a response. The 11 calls
    that failed with HTTP 503 returned none; they were filled on 2026-12-21.
- On the pilot, the final query planning returned `gpt-6.2-sol` (20 calls) and
  the relevance judge `gpt-6.2-astra` (593 calls).

## Proposed implementation (not decided by the author)

Claude Code proposes the following for points the decisions above leave open.
They are written into the code of step 2 so that it can be tested. None is
used on an evaluation question before the author has confirmed it, and each
can still be changed before the tag.

1. **Pooling.** The 123 questions are resampled together, not stratified by
   split, as in `scripts/stats_combined.py`. A rate is the sum of the
   numerators over the sum of the denominators of the resampled questions.
   The paired difference v2 − BM25 is the difference of the two rates on the
   same resampled questions.
2. **Relevance judge.** One run per split (`test`, then `test_ext`). The seed
   is that of `configs/retrieval_relevance_judge.json` (20261209), as on the
   pilot. The cap of 30 USD covers both runs.
3. **Caps across the two splits.** Each run gets `--max-cost-usd` equal to its
   step's cap minus the recorded cost of the same step on the other split.
4. **Retrieval outputs.** `retrieve_evidence_v2.py` writes the 12 variants of
   a split to a directory outside the repository. The directory of
   `kc30-noorig-concept` is then copied byte for byte into the repository, as
   `experiments/retrieval/medqa-textbooks-en-v1__hybrid-v2-kc30-noorig-concept_k10__<split>/`
   (`manifest.json` and `<split>.jsonl`). The v2 runs take E_q from there with
   `--retrieval-dir`.
5. **Model check (decision 10).** A wrapper script calls the frozen runners
   with a client that compares each response's model with the expected one:
   `gpt-6.2-sol` for query planning and C1–C3, `gpt-6.2-astra` for the
   relevance judge and the judge. No frozen file changes.
   - A response with another model is kept in the call record but marked as an
     API failure, so no plan, prediction or judgment is made from it.
   - After that, no further request is sent. The wrapper exits with status 4.
6. **Support-path grounding** (decision 3 and the diagnostic of decision 5).
   Computed for C2, C4 and C3. Item 3 of the post hoc diagnostics covered C4
   and C3 only.
7. **The diagnostic of decision 5.** Reported for both sides, BM25 and v2, so
   that the two can be compared.
8. **Structural validity and the share of relations with grounding `none`.**
   Treated like the other rates: per-question counts, the bootstrap, and the
   paired difference v2 − BM25.

## Status of the manual check of 60 pairs

The rule for correct-option and distractor evidence@10 (decision 4) depends on
the author's labels of the sheet
`relevance_check_20261210T072842Z_relevance_pilot_9e36ec8.xlsx`, outside the
repository. On 2026-12-21 its file time is still that of its creation
(2026-12-10 17:05 JST), and no comparison exists. So the rule cannot be
applied yet.

## Further entries

Every further decision on experiment 2 is appended here with its time and
committed before the step that depends on it is run.

### 2026-12-21 20:20 JST: step 3, the parts of FROZEN_v2.json recomputed before the tag

Recorded before `configs/FROZEN_v2.json` is changed.

**Why.** After the merge (step 0), `scripts/freeze_config_v2.py --check`
reports three differences, and the part `evaluation_inputs_v0_3` was left
pending on 2026-12-10 (19:05 JST entry of the retrieval v2 record) until the
merge. The three differences:
1. `v1_code`: `scripts/run_judge.py` differs from `thesis-test-v1`. It comes
   from 4e6b79ad ("Judge and statistics support for the extension split",
   branch eval-ext-v0.3), which is in `thesis-test-v1.1`. No effect on the
   pilot.
2. `retrieval_v2.code`: `scripts/score_retrieval.py`. The merge b56a0dfd
   replaced `score_run.DATASET_DIR`, which 6f31ecac (eval-ext-v0.3) removed,
   by `data.dataset_dir("pilot")`, the same directory; step 2 (b5aadbe3) then
   added the evaluation splits.
3. `retrieval_v2.code`: `scripts/run_condition.py`, from ab5f1202 (main; also
   in eval-ext-v0.3 and `thesis-test-v1.1`), 6f31ecac (eval-ext-v0.3, in
   `thesis-test-v1.1`) and the merge resolution b56a0dfd.

Step 2 (b5aadbe3) also changed `scripts/plan_retrieval_queries.py`,
`scripts/retrieve_evidence_v2.py`, `scripts/judge_retrieval_relevance.py`,
`src/evidence/hybrid.py` and `src/evidence/relevance.py`, which are in the
same code list.

**Recomputed: three parts, nothing else.** `v1` (the content of
`configs/FROZEN.json`) and every other part of `retrieval_v2` stay as written
on 2026-12-10; `prepared_date` stays 2026-12-10 and `tag` stays empty.
`configs/FROZEN.json` and `scripts/freeze_config.py` are not changed.
1. `evaluation_inputs_v0_3`: from pending to frozen, with the sha256 of
   - the input files of thesis-v0.3: `data/versions/thesis-v0.3/inputs/`
     `pilot_questions.jsonl`, `reviewed_train_questions.jsonl`,
     `test_all_questions.jsonl`, `test_ext_questions.jsonl`,
     `test_questions.jsonl`;
   - key findings v1.1: `data/judge/key_findings/v1.1/key_findings.json`,
     `manifest.json` and `manual_edits.json` (the same three files as key
     findings v1 in `FROZEN.json`);
   - `configs/judge_ext.json`;
   - the two E_q of the BM25 side:
     `experiments/retrieval/medqa-textbooks-en-v1__bm25_k10/manifest.json` and
     `test.jsonl`;
     `experiments/retrieval/medqa-textbooks-en-v1__bm25_k10__thesis-v0.3/manifest.json`
     and `test_ext.jsonl`.

   `--check` also reports a file added to or removed from
   `data/versions/thesis-v0.3/inputs/`. Nothing under `evaluator_only/` is
   hashed or read.
2. `v1_code`: the comparison tag changes from `thesis-test-v1` to
   `thesis-test-v1.1`.
   - The author's condition holds: `git diff thesis-test-v1.1 HEAD` over the
     six paths of `v1_code` is empty and there is no untracked file in them,
     so `src/agents`, `src/llm`, `src/evidence_graph` and `src/judge` have no
     change beyond `thesis-test-v1.1`. The only difference from
     `thesis-test-v1` is the change below, which is in `thesis-test-v1.1`.
   - The changes between the two tags in these paths
     (`git diff thesis-test-v1 thesis-test-v1.1`): only
     `scripts/run_judge.py`, in one commit, 4e6b79ad, 29 lines added and 12
     removed:
     - the extension split `test_ext` is accepted, with the safeguards of
       `test` (`--i-confirm-judge-frozen`, clean tree, frozen judge config,
       frozen key findings, judge files equal to the latest tag);
     - for `test_ext`, the judge config must be the one whose sha256
       `configs/judge_ext.json` pins, the key findings must be v1.1 (also
       pinned there), and `--max-cost-usd` is required;
     - for `test_ext`, `data/judge/key_findings/v1.1` is added to the paths
       that must equal the latest tag (`EXT_FROZEN_PATHS`);
     - the manifest of a `test_ext` run has the field `extension_config`;
       other runs do not;
     - the error messages name the split. For `test` the checks are those of
       before; for the pilot nothing changes.
   - `src/agents`, `src/llm`, `src/evidence_graph`, `src/judge` and
     `scripts/score_judge.py`: no change between the two tags.
3. `retrieval_v2.code`: the sha256 of the 12 files of the list are computed
   again. Seven change: `scripts/run_condition.py`,
   `scripts/score_retrieval.py`, `scripts/plan_retrieval_queries.py`,
   `scripts/retrieve_evidence_v2.py`, `scripts/judge_retrieval_relevance.py`,
   `src/evidence/hybrid.py`, `src/evidence/relevance.py`. Five stay:
   `src/evidence/bm25.py`, `corpus.py`, `medcpt.py`, `query_plan.py`,
   `rerank.py`.
   - Added to the list (proposed; my reading of "the files changed in step
     2", which includes the files step 2 created): `src/experiment/guards.py`,
     `scripts/copy_selected_retrieval.py`, `scripts/run_with_model_check.py`
     and `scripts/stats_exp2.py`. Frozen, the safeguards, the copy, the model
     check and the statistics of experiment 2 cannot change after the tag
     without `--check` showing it. The author may decide otherwise.

**Condition.** The update is made only after the pilot reproduction check of
step 2 has passed with the criterion of 2026-12-10 22:15 JST (passage ids and
their order identical, scores within 1e-6).

**How.** A new mode of `scripts/freeze_config_v2.py`, `--update-before-tag
--date 2026-12-21`:
- runs once: only while `evaluation_inputs_v0_3` is pending;
- for `v1_code`, refuses unless the paths do not differ from
  `thesis-test-v1.1` and every path that differs from `thesis-test-v1` is
  among those changed between the two tags;
- recomputes the three parts above, then runs the whole check on the result
  and writes nothing if any difference remains;
- appends to a list `updates` the date, this entry and the values it replaced
  (the previous tag of `v1_code` and the previous hashes of the code files),
  so the file still shows what was frozen on 2026-12-10.

Afterwards `scripts/freeze_config.py --check` and
`scripts/freeze_config_v2.py --check` must both pass. The result is committed
and pushed to exp2-integration. Nothing is merged into main and no tag is set.

### 2026-12-21 20:35 JST: the author's confirmation before the tag

**The author's words (verbatim).**

```text
第 4 步的汇报确认。打 tag 之前，先在 docs/decisions/2026-12-21_experiment2.md 末尾加一条（写明时间），记下作者的确认，commit，push：
- "Proposed implementation (not decided by the author)" 的 8 条全部确认。
- 第 3 步把 src/experiment/guards.py、scripts/copy_selected_retrieval.py、scripts/run_with_model_check.py、scripts/stats_exp2.py 加进 FROZEN_v2 的代码清单：确认。

然后：
1. 把 exp2-integration 合并进 main（只做快进），push。在 main 上用 Python 3.11 跑全部测试和两个 --check。
2. 都通过后，打 tag thesis-test-v2 并 push。任何一项不通过就停下，不打 tag。
3. 在 tag 上按你的计划依次运行：查询规划 → v2 检索 → 相关性 judge → C1、C2、C3 → judge → 打分和统计。所有调用 API 的步骤都通过 run_with_model_check.py 运行。上限和停止条件按决策记录和你的计划。503 之类的 API 失败用相同输入补跑。
4. 汇报：每一步的有效输出数、无效输出数、API 失败数、实际费用和用时；查询规划的无效数、退回 BM25 的题数和"点出选项"的计数；主要比较的结果；次要指标、检索指标、诊断和描述性统计，三种口径都要。只报告聚合结果，不列逐题对错。
```

**Confirmed.**
- The eight points of "Proposed implementation (not decided by the author)"
  are the author's decisions.
- The four files added to `retrieval_v2.code` in step 3 (20:20 JST entry):
  `src/experiment/guards.py`, `scripts/copy_selected_retrieval.py`,
  `scripts/run_with_model_check.py`, `scripts/stats_exp2.py`.

**State at the time of the confirmation.** The step 4 report had not yet been
sent in full: the pilot reproduction check of step 2 was still running, and
`configs/FROZEN_v2.json` had not been updated. Both are done before the tag
and recorded below, followed by the run plan. If either does not pass, work
stops before the tag.

### 2026-12-21 20:40 JST: step 2, the pilot reproduction check after the code changes: passed

The heading of the entry before this one says 20:35 JST; it was committed at
20:31 JST (94e81c35). The heading is left as written.

**The run.** As on 2026-12-10 (22:15 JST entry), offline, with the code of
step 2:
- run id `20261221T110455Z_hybrid-v2_pilot_0ec0ecaa`: commit 0ec0ecaa (the
  last code commit of step 2's retrieval changes), clean tree,
  `HF_HUB_OFFLINE=1`, MPS, under `caffeinate -is`;
- the query plans `20261209T133313Z_plan_pilot_7b9081a` and the vectors
  `20261209T135712Z_medcpt-article_all_a96a1d8`, as in step 3 of retrieval v2;
- a new, empty score cache: `pairs_from_cache` 0, `pairs_scored` 41,726;
- wall clock 2,025 s (Cross-Encoder 1,904 s); step 3 of retrieval v2: 1,940 s.
- The outputs (all 12 variants) and the cache stay in
  `../opm-medical-qa-thesis-local/reproduction_check_exp2/`.

**Outcome: passed.** Committed:
`experiments/retrieval_checks/reproduction_kc30-noorig-concept_pilot_exp2.json`
(written by `scripts/compare_retrieval_runs.py` at 94e81c35, clean tree).
- kc30-noorig-concept, all 20 questions: the passage ids of E_q identical, in
  the same order; the largest score difference 0 at 6 decimal places (the
  criterion allowed 1e-6). The RRF scores, channel ranks, candidate counts and
  skipped duplicates are identical as well.
- The other 11 variants: identical in the same respects, 20 questions each.
- Raw Cross-Encoder scores: all 41,726 pairs are in the step-3 cache of
  retrieval v2 (`455d33492e7f8b33.jsonl`, in the main checkout) and all are
  equal. The cache settings differ only in the provenance fields added at
  step 4 of retrieval v2, as on 2026-12-10.

So the pilot results of retrieval v2 are unchanged by the code of step 2, and
the update of `FROZEN_v2.json` (20:20 JST entry) can be made.

### 2026-12-21 20:50 JST: the run plan (before the tag)

Recorded before the tag `thesis-test-v2`. The author asked for the steps in
this order, at the tag, every API step through `scripts/run_with_model_check.py`,
with the caps and stop conditions of this record and of this plan, and API
failures such as 503 sent again with the same inputs (20:35 JST entry).

**Environment.** Python 3.11.3 and openai 2.34.0, as in Experiment 1; the
retrieval in `.venv-retrieval` on MPS with `HF_HUB_OFFLINE=1`; the API key
only from `OPENAI_API_KEY`. Before each API step the current prices of the
model on https://developers.openai.com/api/docs/pricing (standard tier) are
compared with the configured prices; if they differ, work stops.

**Order.** Within each split: query planning → retrieval v2 → copy of
kc30-noorig-concept → relevance judge → C1, C2, C3; `test` before
`test_ext`. To save time, the retrieval of `test_ext` (MPS, no API) runs while
the API steps of `test` run. No step of `test_ext` starts before its own
inputs exist, and every capped run of `test_ext` starts after the run of
`test` of the same step has finished (proposal 3). All these steps run at the
tag with a clean tree; their outputs lie under `experiments/` (not a code
directory) and are committed after the last of them. Then the judge, a
commit, the scoring and statistics, a commit.

| step | calls (estimate) | cost estimate (USD) | cap (USD) | time (estimate) |
|---|---:|---:|---|---|
| query planning (gpt-6.2-sol) | 28 + 95 | 0.40 (pilot: 0.0033 per call) | test 2; test_ext 2 − test | 3 + 9 min |
| retrieval v2 (no API) | 0 (about 58,000 + 198,000 Cross-Encoder pairs) | 0 | — | 47 min + 2.7 h |
| relevance judge (gpt-6.2-astra) | about 540 + 1,830 (union of the two top 10s; pilot overlap 0.7 per question) | about 25 (pilot: 0.0107 per call; 22–26 for an overlap of 0–3) | test 30; test_ext 30 − test | 30 min + 1.7 h (one call at a time) |
| C1 (gpt-6.2-sol) | 123 | 1.3 | test 3; test_ext 3 − test | 4 + 7 min |
| C2 | 123 | 3.4 | test 7; test_ext 7 − test | 11 + 29 min |
| C3 | about 830 | 17.8 | test 30; test_ext 30 − test | 56 min + 2.3 h |
| judge (gpt-6.2-astra, 12 workers) | about 6,900 | about 51 (Experiment 1: 51.24) | test 75; test_ext 75 − test | 10 + 20 min |

Total estimate about 98 USD (caps 147 USD); about 6.5 h. C1, C2 and C3 of a
split run at the same time, as in Experiment 1.

**Commands** (`run_with_model_check.py` stands before every API script):
- `plan_retrieval_queries.py --split S --i-confirm-config-frozen --max-cost-usd X`
- `retrieve_evidence_v2.py --split S --i-confirm-config-frozen --plans-run <the planning run>
  --vectors-manifest experiments/medcpt_encodings/20261209T135712Z_medcpt-article_all_a96a1d8/manifest.json
  --output-root ../opm-medical-qa-thesis-local/exp2_retrieval/S` (the 12 variants stay there)
- `copy_selected_retrieval.py --split S --from ../opm-medical-qa-thesis-local/exp2_retrieval/S`
- `judge_retrieval_relevance.py --split S --i-confirm-config-frozen --max-cost-usd X`
  (the reasons stay in the local `relevance_judge/` next to the passage file)
- `run_condition.py --condition C --split S --i-confirm-config-frozen --max-cost-usd X
  --retrieval-dir experiments/retrieval/medqa-textbooks-en-v1__hybrid-v2-kc30-noorig-concept_k10__S`
- `run_judge.py --run C1=… --run C2=… --run C4=<C3 run>:round0 --run C3=<C3 run>:fewest
  --key-findings <v1 for test, v1.1 for test_ext> --config configs/judge.json
  --i-confirm-judge-frozen --confirm-cost --workers 12 --max-cost-usd X`, as in
  Experiment 1 (`--confirm-cost` because the script's deliberately high
  estimate exceeds the cap, as it did in Experiment 1)
- scoring: `stats_test.py` for the v2 runs of each split
  (`experiments/scores/exp2_v2_test`, `exp2_v2_test_ext`), `score_retrieval.py`
  for both relevance runs, then `stats_exp2.py` into `experiments/scores/exp2_v1`.

**Stop conditions.**
- A response names another model: the wrapper sends nothing more and exits
  with 4; work stops for the author.
- An API failure (for example 503): the run goes on to its end; the failed
  questions or pairs are then sent again with the same inputs, in the same
  run and under the same cap: `--resume` of the planning, relevance and
  condition runs (before anything is committed, so still at the tag), and for
  the judge `scripts/fill_judge_failures.py` with the rules of the Experiment 1
  fill (its own model check: the model of the run's valid records). What still
  fails after that stops the work.
- Any other API error, a refusal of a script, an exit code other than 0, or a
  run that stops at its cap: work stops for the author.
- The retrieval fails or the copy is refused: work stops.
- Invalid outputs are results and are not sent again: an invalid plan keeps
  BM25, an invalid relevance output counts as irrelevant, an invalid system or
  judge output is scored as in Experiment 1.

### 2026-12-22 04:44 JST: Experiment 2 at thesis-test-v2: runs, judge and scoring done

Carried out as the author asked (20:35 JST entry) and as planned (run plan
entry).

**Before the tag.** `exp2-integration` fast-forwarded into `main` on the
remote (origin/main 29678426..37ce6e18). On 37ce6e18 with Python 3.11.3 the
full test suite passed (882 passed, 1 skipped; the 77 tests that need torch
passed in `.venv-retrieval`), and `freeze_config.py --check` and
`freeze_config_v2.py --check` passed. Then the annotated tag `thesis-test-v2`
on 37ce6e18, pushed.

**Runs at the tag** (HEAD exactly at `thesis-test-v2`, no change to tracked
files, no untracked file in a code directory; every API step through
`scripts/run_with_model_check.py`). Times in UTC, 2026-12-21.

| step | split | run | valid | invalid | API failures | cost (USD) | cap (USD) | time |
|---|---|---|---:|---:|---:|---:|---:|---|
| query planning | test | `20261221T114137Z_plan_test_37ce6e18` | 28 | 0 | 0 | 0.0853 | 2 | 11:41:37–11:43:22 |
| query planning | test_ext | `20261221T114409Z_plan_test_ext_37ce6e18` | 95 | 0 | 0 | 0.2905 | 1.9147 | 11:44:09–11:49:59 |
| retrieval v2 | test | 12 variants (local), kc30-noorig-concept copied | — | — | — | 0 | — | 11:43:37–12:36:07 |
| retrieval v2 | test_ext | 12 variants (local), kc30-noorig-concept copied | — | — | — | 0 | — | 12:36:22–15:07:28 |
| relevance judge | test | `20261221T123656Z_relevance_test_37ce6e18` | 535 | 0 | 0 | 5.6460 | 30 | 12:36:56–13:00:46 |
| relevance judge | test_ext | `20261221T150752Z_relevance_test_ext_37ce6e18` | 1840 | 0 | 0 | 19.1926 | 24.354 | 15:07:52–16:31:04 |
| C1 | test | `20261221T130117Z_C1_test_37ce6e18` | 28 | 0 | 0 | 0.2927 | 3 | 13:01:17–13:03:39 |
| C2 | test | `20261221T130117Z_C2_test_37ce6e18` | 28 | 0 | 0 | 0.8095 | 7 | 13:01:17–13:10:57 |
| C3 (156 calls) | test | `20261221T130117Z_C3_test_37ce6e18` | 28 | 0 | 0 | 4.0684 | 30 | 13:01:17–13:48:42 |
| C1 | test_ext | `20261221T163148Z_C1_test_ext_37ce6e18` | 95 | 0 | 0 | 0.9759 | 2.7072 | 16:31:48–16:39:21 |
| C2 | test_ext | `20261221T163148Z_C2_test_ext_37ce6e18` | 95 | 0 | 0 | 2.7155 | 6.1904 | 16:31:48–17:02:56 |
| C3 (553 calls) | test_ext | `20261221T163148Z_C3_test_ext_37ce6e18` | 95 (1 abstention) | 0 | 0 | 14.0394 | 25.9316 | 16:31:48–19:13:38 |

The retrieval scored 61,794 (test) and 185,773 (test_ext) Cross-Encoder pairs
in 52.5 and 151.1 minutes; both exited with 0, and both copies were accepted.
The caps of `test_ext` are the step cap minus the actual cost of `test`
(proposal 3), from the exact costs of the call records, rounded down to the
4th decimal. Before each API step the prices on
https://developers.openai.com/api/docs/pricing (standard, short context) were
unchanged: gpt-6.2-sol 2.00 / 0.10 / 10.00 and gpt-6.2-astra 8.00 / 0.40 /
40.00 USD per million input / cached input / output tokens.

No stop condition occurred: every response named the expected model
(gpt-6.2-sol for planning and C1–C3, gpt-6.2-astra for the relevance judge),
no API failure (so no `--resume`), no refusal, no cap stop, every exit code 0.
The outputs of these steps were committed after the last of them (e22481e3).

**Judge** at e22481e3 (judge files unchanged since the tag), as in Experiment
1: C1, C2, C4 = C3 round 0, C3 = C3 fewest; 12 workers; `--confirm-cost`.

| split | run | calls | invalid | API failures | cost (USD) | cap (USD) | time (UTC) |
|---|---|---:|---:|---:|---:|---:|---|
| test (key findings v1) | `20261221T191438Z_judge_test_e22481e3` | 1792 | 0 | 0 | 13.9693 | 75 | 19:14:38–19:20:44 |
| test_ext (key findings v1.1, `configs/judge_ext.json`) | `20261221T192122Z_judge_test_ext_e22481e3` | 6236 | 0 | 0 | 48.9989 | 61.0306 | 19:21:22–19:42:18 |

Every response named gpt-6.2-astra; nothing to fill
(`scripts/fill_judge_failures.py` not run). Committed in 8388e725.

**Scoring** (this commit): `stats_test.py` for the v2 runs
(`experiments/scores/exp2_v2_test`, `exp2_v2_test_ext`), `score_retrieval.py`
for both relevance runs (`experiments/retrieval_scores/<run>/scores.json`),
and `stats_exp2.py` (10,000 replicates, seed 20261129) into
`experiments/scores/exp2_v1` (`stats_exp2.json`, `report_exp2.md`).

Primary comparison (decision 2): C3, strict supported-element rate of the
graph relations, 123 questions: BM25 27.7%, v2 52.3%, v2 − BM25 +24.6 pp
[95% interval +18.7, +30.4]. The secondary metrics, retrieval metrics,
diagnostic and descriptive statistics, in the three views, are in
`report_exp2.md`; they are exploratory.

Cost of Experiment 2: 111.0839 USD (C1–C3 22.9014, judge 62.9682, query
planning 0.3758, relevance judge 24.8385).

The console logs of these runs stay local
(`../opm-medical-qa-thesis-local/exp2_logs/`, `exp2_retrieval/*.log`).

**Heading times.** The heading of the run plan entry says 20:50 JST; it was
committed at 20:40 JST (37ce6e18). Like the 20:35 heading (committed at 20:31,
noted in the 20:40 entry), it is left as written.

### 2026-12-22 16:26 JST: decision 4: the manual check of 60 pairs; correct-option and distractor evidence@10 are exploratory only

This settles the open point of "Status of the manual check of 60 pairs" above.
The author has labelled the sheet, and the labels have been compared with the
relevance judge's by the rules of 2026-12-10 17:40 and 18:00 JST, which did not
change. How the sheet was labelled and checked, and the outcome, are in
`docs/decisions/2026-12-09_retrieval_v2_development.md` (two entries of
2026-12-22).

**The result** (60 pairs of the pilot;
`experiments/retrieval_relevance_check/20261210T072842Z_relevance_pilot_9e36ec8/`).
The judge of Experiment 2 is the same: the prompts, the schema and the
configuration of its two relevance runs have the same sha256.

| judgment | n | raw agreement | Cohen's κ |
|---|---:|---:|---:|
| `label`, three classes | 60 | 78.3% (47/60) | 0.671 |
| `label`, mechanism against the other two | 60 | 85.0% (51/60) | 0.682 |
| `supports_options`, identical sets | 60 | 96.7% (58/60) | – |
| `supports_options`, one yes/no judgment per option | 240 | 99.2% (238/240) | 0.853 |

- "Yes" judgments on `supports_options`: the author 6, the judge 8, at least
  one side 8.
- In all 13 pairs whose `label` differs, the judge gives the higher label:
  mechanism where the author says topical (9), topical where the author says
  irrelevant (4).

**The threshold.** 8 judgments are "yes" on at least one side, fewer than 10.
The manual check therefore gives too little ground to validate
`supports_options`.

**What this means for decision 4.**
- Correct-option evidence@10 and distractor evidence@10 are exploratory only,
  in all three views (123, 28 and 95 questions). The thesis states that the
  manual check gives too little ground to validate them.
- Their values in `experiments/scores/exp2_v1/` and
  `experiments/retrieval_scores/` stand. No committed result changes. The
  report calls the two metrics diagnostics; this entry adds their status.
- The rule covers only `supports_options`. mechanism@10, P@10, nDCG@10 and the
  number of questions with a mechanism passage are built on `label`. No
  threshold was set for `label`, so its agreement is only reported, and the
  status of these metrics does not change.

### 2026-12-22 16:57 JST: the conditions on the v2 side over all 123 questions: a post hoc, exploratory summary

Recorded before the summary is computed.

**Status.** The author's words:

```text
这是事后补充的探索性汇总，只用实验 1 合并时的方法把两个分区已提交的结果合起来，不是事先登记的比较。
```

- This is an exploratory summary, added after the fact. It was not registered
  in advance: the decisions above compare v2 with BM25 within each condition,
  not the conditions with each other.
- The author asked for it on 2026-12-22, for the thesis. The results of both
  splits were known by then: `experiments/scores/exp2_v2_test/report.md` and
  `experiments/scores/exp2_v2_test_ext/report.md` (committed in b3736344) hold
  the same comparisons for each split.
- It only combines the committed results of the two splits, with the method
  that combined them in Experiment 1. Nothing is run or judged again, and no
  API is called.
- No correction for multiple comparisons is made. The primary comparison
  (decision 2) does not change.

**What it gives.** On the v2 side, over the 123 questions:
- the paired differences C2 − C1, C4 − C2 and C3 − C4;
- the exact McNemar tests of the same three pairs;
- the C3 repair.

**Method.** `scripts/stats_combined.py` with its default settings, as in
Experiment 1 (`docs/decisions/2026-12-08_evaluation_extension.md`, "All 123
questions"):
- 10,000 question-level bootstrap replicates, seed 20261129. The 123 questions
  are resampled together, not stratified by split.
- No script is changed. `stats_combined.py`, `stats_test.py`, `score_run.py`
  and `score_judge.py` are the same as at the combination of Experiment 1
  (f5d390f3) and at the tag `thesis-test-v2`.
- Before combining, the script recomputes each split's score files, judge
  scores and bootstrap counts from the runs, and stops if a committed file
  differs. Only its scoring code reads the reference answers, in process. The
  output is aggregate.

  ```text
  python3 scripts/stats_combined.py
      --test-stats experiments/scores/exp2_v2_test
      --ext-stats experiments/scores/exp2_v2_test_ext
      --out-dir experiments/scores/exp2_v2_combined
  ```

**Output.** `experiments/scores/exp2_v2_combined/` (`report_combined.md` and
`stats_combined.json`), on the branch `exp2-combined`, which is not merged into
`main`.
