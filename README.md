# OPM Medical QA — Master's Thesis

An English-language master's thesis project on evidence-grounded cardiology question answering with OPM-guided agents and a human-reviewed OPCloud modeling workflow.

**Working thesis title:** *An OPM-Guided Multi-Agent Framework for Evidence-Grounded Cardiology Question Answering*.

**[Held-out results](experiments/scores/test_v1/report.md)** · [Test protocol](docs/test_phase.md) · [Offline reproduction](#11-offline-reproduction-and-baseline-demo) · **[Thesis PDF · 17 December 2026](paper/thesis-draft-2026-12-17.pdf)** · [LaTeX source](paper/README.md)

Repository: [aiqishun/opm-medical-qa-thesis](https://github.com/aiqishun/opm-medical-qa-thesis). Source project: [opm-medical-qa](https://github.com/aiqishun/opm-medical-qa).

## 1. Current implementation

Status as of 17 December 2026, branch `main`.

| Component | Current status |
| --- | --- |
| Independent thesis repository and preserved original project | Established; baseline tag `thesis-start-2026-11-11` |
| Rule-based topic matching, predefined answers/graphs, JSON/Mermaid export | Implemented in the inherited code |
| Tests | 539 tests as of 17 December (287 at initialization), including offline reproduction of the held-out report. [GitHub Actions](https://github.com/aiqishun/opm-medical-qa-thesis/actions/workflows/tests.yml?query=branch%3Amain) |
| Existing MedQA task, schemas, labels, and evaluation tools | Included; its inherited data limitations remain documented |
| Development data and evaluation set | `thesis-v0.1`: 20 pilot questions and 51 test candidates. `thesis-v0.2`: 28 of the candidates frozen as the evaluation set on 28 November 2026 ([review decisions](data/versions/thesis-v0.2/README.md)) |
| Evidence, reasoning, and verification agents | Implemented as condition C3 (`src/agents/c3.py`) with a deterministic controller and at most two repair rounds; single-call baselines C1 and C2 in `src/agents/`. Developed on the pilot only; configuration frozen as tag `thesis-test-v1` on 1 December 2026 |
| Evidence-linked graph contract | Implemented: output schemas in `schemas/`, deterministic validators in `src/evidence_graph/`, per-question Mermaid export in `scripts/render_graph.py` |
| OPCloud modeling | [Chapter 4, Section 4.7](paper/chapters/ch4_method.tex) documents manual construction and comparison with OPL. The study used no native file import. |
| Experiments on the evaluation set | Complete: C1, C2 and C3 run once each with the frozen configuration; C4 is round 0 of C3. [Results and uncertainty](experiments/scores/test_v1/report.md) |
| Evaluation of explanations | Complete: frozen LLM judge on the test split, the author's manual evaluation and its agreement with the judge, an exploratory cross-check with a second judge (DeepSeek; Gemini not run), and pre-registered post hoc diagnostics |
| OPCloud figures | Five [JPEGs](paper/figures/) in Chapters 2, 4 and 7, including the before-and-after pair for Case 2 |
| Manuscript | [79-page draft](paper/thesis-draft-2026-12-17.pdf) with an abstract, eight chapters and references. The cover fields and acknowledgments remain unfinished. |

[Chapter 6](paper/chapters/ch6_results.tex) reports the pilot and the 28-question evaluation separately. [Chapter 7](paper/chapters/ch7_discussion.tex) examines three cases, and [Chapter 8](paper/chapters/ch8_conclusion.tex) discusses the conclusions and future work. The [test protocol](docs/test_phase.md) links the analysis to the [frozen configuration](configs/FROZEN.json).

Two follow-up studies are on separate branches. [Retrieval v2](https://github.com/aiqishun/opm-medical-qa-thesis/blob/retrieval-v2/docs/decisions/2026-12-09_retrieval_v2_development.md) reproduced the selected retrieval method on the pilot. The [evaluation extension](https://github.com/aiqishun/opm-medical-qa-thesis/blob/eval-ext-v0.3/data/review/thesis-v0.3/README.md) has a candidate review queue. The results on this page use the original 28 questions and BM25 retrieval.

## 2. Research question and intended contribution

**Research question.** With a fixed model and the same evidence, how do OPM construction and targeted verification affect explanation support, answer–graph consistency, answer accuracy and cost?

The inherited reasoner selects a topic and returns its stored answer and graph. The thesis system constructs a graph for each question, links its elements to evidence and directs repairs to specific findings. The conditions share a model and a passage set, but use different numbers of model calls.

Medical multi-agent collaboration and graph-assisted reasoning already have substantial related work. Start with [MedAgents](https://aclanthology.org/2024.findings-acl.33/), [MedRAG/MIRAGE](https://aclanthology.org/2024.findings-acl.372/), [KACR](https://aclanthology.org/2025.emnlp-main.687/), and [GraphDx](https://aclanthology.org/2026.findings-acl.1092/). Define the contribution against these methods rather than treating agent count as novelty. Distinguish evidence support and consistency from stronger claims about internal reasoning, as discussed in the [faithful-explanation survey](https://aclanthology.org/2024.cl-2.6/).

## 3. End-to-end workflow

```mermaid
flowchart TD
    Q[Question and options] --> B[Fixed BM25 top 10 passages]
    B --> E[Evidence Agent runs once in round 0]
    E --> R[Reasoning Agent proposes an answer and a typed graph]
    R --> V[Deterministic validators and Verification Agent]
    V --> D{Controller}
    D -->|Repair with the same passages, at most twice| R
    D -->|Stop| RAW[Save all rounds and select the final output]
    RAW --> MET[Score stored outputs and compare conditions]
    RAW --> GRAPH[Export Mermaid diagrams]
    RAW -.-> PACK[Manual OPCloud modeling of selected cases]
    PACK -.-> PAPER[Thesis figures and case studies]
    MET --> PAPER
```

This diagram follows [condition C3](docs/conditions/C3.md). All three agents see the same ten passages. The controller stops on acceptance, lack of progress, an exhausted budget or certain invalid outputs. It prefers rounds with valid verification and selects the valid output with the fewest findings, breaking ties in favor of the earlier round.

Dashed arrows mark the manual illustration workflow. Scores use the stored machine outputs. The OPCloud figures illustrate selected cases.

## 4. Agent responsibilities and interfaces

| Role | Inputs and tools | Required outputs |
| --- | --- | --- |
| Evidence Agent | Question, options and ten fixed passages | Tested concept, quoted findings, recommended passage IDs with notes and evidence gaps |
| OPM Reasoning Agent | Question and allowed evidence | Selected option, concise explanation, objects/processes/states, typed relations, evidence references |
| Verification Agent | Candidate answer/graph, evidence, validation tools | Schema/structure findings, unsupported claims, case-applicability issues, answer–graph conflicts, localized repair requests |
| Deterministic controller | Agent state and budgets | Execution order, at most two repair rounds, stop reason, actual call/token/latency records |

C1–C3 use `gpt-6.2-sol`. A separate judge, `gpt-6.2-astra`, evaluates the stored outputs with [task-specific prompts](prompts/judge/). A validator pass or a verifier's approval alone cannot establish medical correctness.

The word “Agent” in the software architecture does not automatically determine the corresponding formal OPM link type. Model each participant's role using the chosen OPM semantics during review.

## 5. Graph contract and OPCloud modeling package

The inherited [JSON exporter](src/graph/exporter.py) represents states as labels. The [C2 and C3 graph format](docs/conditions/C2.md) includes typed relations, state owners, an answer element, a support path and grounding for each item. The [validators](src/evidence_graph/) check structure and references. The [Mermaid renderer](scripts/render_graph.py) produces diagrams for review. Native OPCloud import remains unverified.

For each selected case, the planned exporter will assemble:

```text
<case_id>/
  graph.raw.json          # Immutable machine output
  answer.raw.json         # Original selected option and explanation
  evidence.jsonl          # Source references and evidence spans
  verification.json      # Checks, repair attempts, unresolved issues
  elements.csv           # Proposed elements, stable IDs, state ownership
  relations.csv          # Proposed typed relations and evidence references
  candidate_opl.txt      # Human-reviewable OPL draft, not assumed importable
  modeling_steps.md      # Ordered construction and review instructions
  figure_metadata.json   # Run/commit IDs, hashes, figure ID, review status
```

These files and their exporter are planned deliverables, not currently available commands. Existing raw JSON must remain unchanged when the handoff package is created.

## 6. OPCloud workflow used in the thesis

The author built the diagrams manually in OPCloud. For selected cases, the author checked the generated OPL against the stored elements and relations, including their types and directions. The images in Chapter 7 come from exported model reports. The quantitative comparison uses the raw outputs throughout.

The [original integration plan](https://github.com/aiqishun/opm-medical-qa-thesis/blob/3dfd8af3fd2fc7c73b07eeeafb55a243dee9d5f5/README.md#6-semi-automated-opcloud-integration) describes possible future import and export routes. Native import and automatic model creation remain unverified.

## 7. System and case diagrams

[Figure 4.1](paper/figures/architecture.jpg) shows the processing stages and the repair loop. [Figure 7.1](paper/figures/case1_r0.jpg) illustrates an evidence gap in Case 1. Figure 7.2 compares [round 0](paper/figures/case2_r0.jpg) with [selected round 2](paper/figures/case2_r2.jpg) for Case 2. The [discussion](paper/chapters/ch7_discussion.tex) explains why adding relations did not necessarily improve grounding.

## 8. Data and experiment protocol

The [data audit](docs/DATA_AUDIT.md) found 12 repeated questions across the inherited dev/test splits and two conflicting cardiology labels. The [first preparation](data/versions/thesis-v0.1/README.md) traced 1,481 source occurrences to 935 distinct cases, separated model inputs from evaluator references and produced a 20-question development pilot and 51 test candidates. The [review](data/versions/thesis-v0.2/README.md) retained 28 candidates for evaluation. System development used the pilot. The model's prior exposure to public questions is unknown.

The [held-out report](experiments/scores/test_v1/report.md) compares the following conditions. Costs are estimates from system tokens, excluding the independent judge.

| Condition | Correct | Model calls | Cost (USD) |
| --- | ---: | ---: | ---: |
| C1 · Single agent, text explanation | 24/28 | 28 | 0.2972 |
| [C2](docs/conditions/C2.md) · Single agent, explanation and graph | 22/28 | 28 | 0.8225 |
| C4 · C3 before repair, scored from round 0 | 25/28 | 84 | 1.8265 |
| [C3](docs/conditions/C3.md) · Three agents with bounded repair | 25/28 | 160 | 4.0495 |

C3 includes the calls and cost shown for C4. Repair changed no selected answers. The strict support rate for graph elements fell from 68.8% to 65.0% after repair. The paired difference was −3.8 percentage points (95% bootstrap interval −6.8 to −1.1). The comparisons are exploratory given the sample size and multiple tests.

The [test protocol](docs/test_phase.md) describes the frozen judge, the [author's blind item review](experiments/scores/test_v1/manual_agreement.md), the [DeepSeek cross-check](experiments/scores/test_v1/judge_crosscheck_deepseek.md) and the [post hoc diagnostics](docs/decisions/2026-12-03_posthoc_diagnostics.md). The manual review measured agreement on sampled items. No independent clinical panel reviewed the graphs.

## 9. Original fourteen-day execution plan

This schedule records the plan made on 11 November 2026 in Tokyo. Section 1 tracks actual progress beyond the original 25 November target.

| Day / date (JST) | Main work | Deliverable / checkpoint |
| --- | --- | --- |
| Planning — 11 Nov | Agree scope; inspect existing code; prepare this README | Current plan and open integration questions |
| 1 — 12 Nov | Confirm supervisor format, model budget, OPCloud URL/access; start data audit | Written protocol, account capability notes, English thesis outline |
| 2 — 13 Nov | Resolve or quarantine conflicts; freeze pilot data; test neutral OPCloud model and round trip | Versioned data manifest and a verified OPCloud route; guided route if import unresolved |
| 3 — 14 Nov | Implement single-agent evidence baseline and contracts | Reproducible command, complete raw records and traces |
| 4 — 15 Nov | Add three roles, controller, validators, bounded repair | End-to-end development pilot; record failures |
| 5 — 16 Nov | Fix pilot defects; choose final sample size from data/review/budget constraints | Frozen model, prompts, corpus, evaluation protocol and configurations |
| 6 — 17 Nov | Run primary comparisons | Raw predictions, costs, missing/error records |
| 7 — 18 Nov | Complete main runs and affordable ablation/repeats | Experiment matrix and preliminary tables |
| 8 — 19 Nov | Independent review, paired comparisons, uncertainty/error analysis | Final result tables and case-selection record |
| 9 — 20 Nov | Build/review system OPDs and selected case OPDs in OPCloud | Editable models, exported images, OPL and change logs |
| 10 — 21 Nov | Complete English Methods and Experimental Setup | Chapters matching actual implementation |
| 11 — 22 Nov | Complete Results, Error Analysis and Discussion | Evidence-based interpretation, including negative results |
| 12 — 23 Nov | Complete Introduction, Related Work, Abstract and Conclusion | Complete English manuscript v1; early chapters should already be drafted |
| 13 — 24 Nov | Supervisor/self-review; check citations, figures, reproducibility and inherited/new-work boundaries | Revised manuscript and final figure manifest |
| 14 — 25 Nov | Address final issues; render and inspect the required thesis format; archive | Complete English manuscript and traceable experiment/model package |

Write and maintain references daily from Day 1. Do not postpone all writing until experiments finish. If native OPCloud automation is unresolved on Day 2, use guided construction; if experimentation expands, cut optional models/ablations before sacrificing reproducibility or inventing results. Report an inconclusive or negative finding honestly.

## 10. Figures in the December draft

| Figure | Description | Source |
| --- | --- | --- |
| 2.1 | Minimal OPM example | [OPCloud diagram](paper/figures/opm_example.jpg) and OPL in [Chapter 2](paper/chapters/ch2_related_work.tex) |
| 3.1 | Development pilot and evaluation pool | TikZ in [Chapter 3](paper/chapters/ch3_problem_and_data.tex) |
| 4.1 | System architecture | [OPCloud diagram](paper/figures/architecture.jpg) |
| 7.1 | Case 1 | [Round 0](paper/figures/case1_r0.jpg) |
| 7.2 | Case 2 | [Round 0](paper/figures/case2_r0.jpg) and [round 2](paper/figures/case2_r2.jpg) |

## 11. Offline reproduction and baseline demo

Use Python 3.11 from the repository root. After installing the dependencies, these checks need no API key, textbook download or OPCloud account.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

For just the frozen-file checks and the 28-question analysis, run `python -m pytest -q tests/test_frozen_replay.py`. It recomputes the report and six JSON files in a temporary directory and compares them byte for byte with the archive. See the [reproduction commands](docs/test_phase.md#reproduce-the-archived-report-offline) to keep a separate copy.

To inspect the archived C3 graphs and try the inherited baseline locally, run

```bash
python scripts/render_graph.py experiments/runs/20261201T082650Z_C3_test_8cce9b9
python scripts/run_qa.py --question "What causes myocardial infarction?"
python scripts/run_qa.py --question "What causes myocardial infarction?" --export-graph outputs/graphs/baseline_demo.json
python run_inference.py --dry-run
```

The renderer writes Markdown to `outputs/graphs/<run_id>/`. The QA demo uses the inherited topic knowledge base. The last command checks the inherited 100-question inference mapping without calling a model.

## 12. Repository map and implementation backlog

| Path | Purpose |
| --- | --- |
| `src/`, `scripts/`, `tests/` | Baselines, agents, validators, evaluators and tests |
| `data/`, `annotations/` | Knowledge/sample data, contracts and inherited annotation material |
| `medqa_opm_task/` | Existing task, evaluator references and historical traces; observe its participant/evaluator separation |
| `experiments/`, `outputs/` | Versioned runs and scores in `experiments/`, local graph exports in `outputs/` |
| `paper/` | English thesis source and figures |
| `models/opcloud/` | Proposed location for reviewed editable models and associated review records |
| `references/conference/` | Inherited papers/reports; exact correspondence to the final published version still needs checking |
| `docs/` | Origin, data audit, methods, test protocol and decisions |

### Remaining manuscript checks

- [ ] Fill in the Japanese title, author, supervisor and other required cover fields.
- [ ] Write the acknowledgments and check references marked for review in [ref.bib](paper/ref.bib).
- [ ] Check the final page numbering, cross-references, tables and figures in the submission build.

Keep the local environment, textbook text, derived vectors, full retrieval judge calls and manual evaluation spreadsheets outside version control. Share the manifests, passage IDs and aggregate scores needed to verify the analysis.

## 13. Thesis structure and provenance

1. Introduction
2. Background and Related Work
3. Problem Definition and Data Protocol
4. Proposed OPM Representation and Agent Method
5. Experimental Setup
6. Results and Ablations
7. Error Analysis, Discussion and Limitations
8. Conclusion

Clearly identify inherited methods and results, then state which components and experiments were added for the thesis. Cite the published conference paper once its final bibliographic record and experimental version are established. A polished diagram does not establish answer correctness or full OPM conformance.

Supporting records: [project origin](docs/PROJECT_ORIGIN.md), [data audit](docs/DATA_AUDIT.md), [initial migration checklist](docs/THESIS_PLAN.md), [initialization validation](docs/MIGRATION_VALIDATION.md), and [inherited conference materials](references/conference/README.md).

This repository is a research prototype. MedQA notices are in `medqa_opm_task/reference/`; no separate task/software license has been assigned. Research outputs are not clinical diagnosis or treatment recommendations.
