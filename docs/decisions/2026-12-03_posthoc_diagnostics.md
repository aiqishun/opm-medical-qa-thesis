# Decision: post hoc diagnostic analyses of the test outputs

Recorded 2026-12-03 08:31 JST, before any of these analyses was run. When it
was decided, the following were already known:
- all test results;
- the judge's agreement with the author;
- the DeepSeek cross-check.

The analyses are exploratory and post hoc. They use only the stored test
outputs and the frozen judge. No system is run again and no system
configuration changes.

## The author's brief (verbatim)

```text
做以下事后诊断分析。全部只用已存储的测试输出和冻结的 judge，不改任何系统配置，不重跑系统。先按本说明在 docs/decisions/ 写决定记录（含下面的全部定义、费用上限、「不根据结果修改 prompt、不重跑」），测试通过后 commit 并 push，然后再运行。费用上限合计 10 美元（OpenAI），开跑前先估算并告诉我，超过 8 美元先停下来问我。

0. 让论文里已有的事后数字可以从仓库复现（不调用 API）
   写一个脚本，从已存储的输出和 judge 标签计算并写入结果文件：
   (a) 支持路径的依据分类：对 C4（C3 第 0 轮）和 C3（选中轮次）的每张图，取 support_path 上的关系（同一条关系只计一次），用 judge 的严格标签（supported，或 question 类的 correct 算有据）判断每条关系。每题归为「全部有据 / 部分有据 / 全无」。预期 C4 为 2/14/12，C3 为 2/15/11；C4 路径上共 94 条关系，其中 grounding=none 的 55 条。
   (b) 修复的绝对数：C4 和 C3 的验证器问题总数（预期 76 和 47）、严格有据的关系数（预期 60 和 65）、grounding=none 的关系数（预期 128 和 153）。
   (c) 字面对照：对 C2、C4、C3 的 84 张图，把答案元素的标签和四个选项分别分词（小写，只保留字母和数字，去掉常见英文停用词），用「两者共有的词数 ÷ 选项的词数」给每个选项打分；分数最高且唯一、且大于 0 的选项作为预测，统计预测等于系统答案的图数（预期 76/84）。
   如果和预期数字不一致，把差异告诉我，不要改定义。

1. 无出处关系的证据来源审计（调用冻结的 support judge，模型 gpt-6.2-astra）
   对象：上面 (a) 里 C4 支持路径上 grounding=none 的关系（预期 55 条）。
   (a) 检索结果里是否已有：把该题 E_q 的全部 10 段作为引用段落，用冻结的 support judge 判断这条关系（关系的渲染方式与冻结 judge 完全相同）。判为 supported 或 partially_supported 的，记为「E_q 中已有但未引用」（两种标签分开计数）。
   (b) 定向检索能否找到：其余关系，用关系的自然语言读法（与 judge 输入中的「Reading」完全相同，不含题干）作为查询，在同一个语料库上用同样的 BM25 参数（k1=1.5，b=0.75）检索前 10 段，记录与 E_q 的重叠段数；再用冻结的 support judge 判断。supported 或 partially_supported 的，记为「定向检索可找到」（两种标签分开计数）。
   (c) 仍未找到的，记为「语料中未找到（按此查询）」。
   报告：三类各多少条，按关系类型分别统计；每一类用固定种子随机列 5 条（关系文字、段落 id、judge 的标签和理由，不含原文）。

2. 遮蔽答案标签的路径对照（调用冻结的 path judge）
   对 84 张图（C2、C4、C3 选中轮次）重跑冻结的 path judge，唯一的改动是：渲染输入时，把答案元素的标签替换为「[answer element]」。报告 judge 选中系统答案、选了其他选项、选 none 的图数，按条件分开，并和未遮蔽时的 84/84 对比。

3. 按对错拆分（只由打分脚本读取参考答案，输出只出现汇总数字，不出现答案字母，也不列出每题的对错）
   - C4 和 C3 的支持路径依据分类（全部 / 部分 / 全无），分别在答对和答错的题目中各多少；
   - 两类题目中，支持路径上 grounding=none 的关系各多少条。
   ★ 作者决定的唯一例外（测试阶段已结束、配置已冻结，第7章案例分析需要）：报告 mq_28dfd090 和 mq_b9a2286e 这两道题在 C2、C4、C3 下各自是否答对（只写对或错，不写答案字母）。

全部完成后，commit 脚本、决定记录和不含原文的结果，push main，把第 0～3 项的结果汇报给我。
```

## Implementation details fixed before running

These details are fixed before anything runs. Where the brief leaves a detail
open, the choice below applies.

### General

- **Script:** `scripts/posthoc_diagnostics.py`, with the subcommands
  `numbers` (item 0), `estimate`, `judge` (items 1 and 2) and `split`
  (item 3).
- **Inputs:** the runs that the frozen test judge run
  `20261201T092437Z_judge_test_0d2cdce` records as judged:
  - C2: `20261201T081545Z_C2_test_8cce9b9`, final output;
  - C4: `20261201T082650Z_C3_test_8cce9b9`, round 0;
  - C3: the same C3 run, the selected round (fewest findings).

  The judge labels come from that judge run. The questions come from
  `inputs/` only.
- **Judge:** the frozen judge (`configs/judge.json`; prompt and schema
  hashes are checked on load), unchanged.
- **Random draws:** fixed seed 20261129.
- **Missing graphs:** a graph that does not exist (no valid output) would be
  reported separately. All 84 outputs of the test runs are valid.

### Item 0

- **(a) Path relations.** Take the relation ids at the odd positions 1, 3, …
  of `support_path`, as in the judge's path rendering. Each relation is
  counted once per path.
  - A relation is grounded if its strict class in the frozen judge run is
    `supported` or `question_correct`. This is `score_judge.item_class`: a
    question item counts only if its quote is verbatim and the judge labels
    it correct.
  - Each question is classed as all grounded, partly grounded or none
    grounded. A path without any relation would be reported as a separate
    class.
- **(b) Findings, strictly grounded relations, none relations.**
  - Findings: `n_findings` (validator and Verification Agent findings, the
    count used by the selection rule) of round 0 for C4, and of the selected
    round for C3 (`select_final_round`), summed over the 28 questions.
  - Strictly grounded relations: all relations in the graphs whose strict
    class is `supported` or `question_correct`.
  - None relations: all relations in the graphs with grounding `none`.
- **(c) Literal matching.**
  - Tokens: maximal runs of `[a-z0-9]` in the lower-cased text.
  - Stop words: the thesis's fixed stop-word list of the retrieval
    (`src/evidence/bm25.py`, `STOPWORDS`).
  - Words are compared as sets. Score = shared words ÷ words of the option;
    an option with no word left scores 0.
  - Prediction: the option with the unique highest score, if that score is
    above 0.
  - Only the label of the answer element (`answer_element_id`) is used. For a
    state, this is the state label without its owner.
- **Discrepancies** with the expected numbers are reported. They are not
  resolved by changing a definition.

### Item 1

- **Objects:** the relations from 0(a) on the C4 paths with grounding `none`.
- **Judge input:** the question stem, the options, the item and the passages,
  formatted as by the frozen judge. Passages are formatted as `[id]` + newline
  + text, separated by blank lines.
  - The item is `GraphText.relation_item`. It is checked to be identical to
    the item text in the frozen judge run.
- **(a)** The cited passages are all 10 passages of `E_q`, in rank order.
- **(b)** Applies to the objects that (a) did not label `supported` or
  `partially_supported`.
  - Query: the item's "Reading" line (`GraphText.relation_reading`, without
    the stem), tokenized with the retrieval's tokenizer.
  - Retrieval: BM25 from `src/evidence/bm25.py`, with k1 = 1.5, b = 0.75,
    top 10 and ties broken by corpus position. The file's sha256 is checked
    against the retrieval manifest.
  - Corpus: the same corpus (`passages.jsonl`), with its sha256 checked.
  - The overlap with `E_q` is recorded. The 10 retrieved passages, in rank
    order, are the cited passages.
  - If the query retrieves fewer than 10 passages, those are cited. If it
    retrieves none, the relation is not found, and no call is made.
- **(c)** The rest.
- **Invalid output:** an invalid judge output counts as not found at that
  step and is reported.
- **Duplicates:** identical judge inputs are judged once, as in the frozen
  judge run.
- **Reported:**
  - counts per class, with `supported` and `partially_supported` counted
    separately;
  - the same counts by relation type;
  - 5 random examples per class (all of them if there are fewer): relation
    text, passage ids, label and reason.

### Item 2

- **Graphs:** the 84 graphs (C2 final, C4 round 0, C3 selected round).
- **Masking.** In a copy of the graph, the label of the answer element
  (`answer_element_id`) is replaced by `[answer element]`. The path is then
  rendered with the frozen judge's code.
  - As a result, every mention of the answer element in the path text is
    masked: the End line and any relation reading.
  - The owner label of a state is not changed. The question and the options
    are unchanged.
  - The unmasked rendering of every graph is checked to reproduce the frozen
    judge's own path input hash.
- **Duplicates:** identical masked inputs are judged once, as in the frozen
  judge run.
- **Reported per condition:** best option = system answer, another option, or
  none; compared with the unmasked frozen-judge result.

### Item 3

- **Correctness:** taken from `scripts/score_run.py`, called in-process the
  same way as `scripts/stats_test.py` (C2 final, C4 round 0, C3 selected
  round). Only `score_run.py` reads the reference answers.
- **Output:** aggregate counts for the correctly and the incorrectly answered
  questions only. No answer letter and no per-question correctness appear,
  with one exception, the author's: correct or incorrect for the questions
  `mq_28dfd090…` and `mq_b9a2286e…` under C2, C4 and C3.
- **Note on the exception:** the systems' answers are stored in the
  committed run outputs. For a condition that answered one of these two
  questions correctly, the reference answer can therefore be inferred from
  the run outputs.

### Records

- **API calls:** written once to `experiments/posthoc/<run_id>/`:
  - `manifest.json`: frozen judge provenance, the objects, and BM25 and
    corpus provenance;
  - `calls/`: the frozen judge's call records;
  - `retrieval.json`: the queries, the top-10 ids and scores, and the
    overlap;
  - `complete.json`.
- **Results:**
  `experiments/scores/test_v1/posthoc_{0_numbers,1_source_audit,2_masked_path,3_by_correctness}.{json,md}`.
- **No passage text in any committed file:**
  - the judge's call records contain no prompt;
  - in a judge output, any run of 12 or more words from a cited passage is
    replaced by a marker.

## Cost

- **Cap:** 10 USD (OpenAI) for items 1 and 2 together. Before each call, a
  reservation at the frozen judge's prices must fit under the cap, as in
  `scripts/run_judge.py`.
- **Estimate:** computed before any API call and reported to the author.
  - Output tokens are taken from the frozen judge's test run.
  - For item 1(b), the worst case is assumed: every object.
- **Stop rule:** if the estimate exceeds 8 USD, the script stops and the
  author decides.

## Commitments

「不根据结果修改 prompt、不重跑。」

The results will not lead to any change in the prompts, the judge, the
definitions above or the parameters, and no analysis will be run again.
