# Experiment 2: retrieval v2 against BM25, paired by question

123 questions = 28 (test) + 95 (test_ext). BM25: the runs and judge runs of Experiment 1 (`thesis-test-v1` / `thesis-test-v1.1`); v2: the runs and judge runs with E_q kc30-noorig-concept (`thesis-test-v2` / `thesis-test-v2`). Within each split both sides used the same settings, prompts, schemas, judge and key findings (checked); only E_q differs. C4 = C3 round 0; C3 = fewest-findings selection.

The primary comparison is the only one (docs/decisions/2026-12-21_experiment2.md, decision 2). Everything else is **exploratory**: no correction for multiple comparisons. Question-level paired bootstrap (10,000 replicates, seed 20261129; each view resampled on its own questions): estimate [95% percentile interval]. Reference answers and per-question results do not appear in this report.

## Primary comparison

C3, strict supported-element rate of the graph relations, v2 − BM25.

| view | BM25 | v2 | v2 − BM25 |
|---|---:|---:|---:|
| combined (123 questions) **(primary)** | 27.7% [23.0%, 32.5%] | 52.3% [47.6%, 56.8%] | +24.6 pp [+18.7, +30.4] |
| test (28 questions) | 28.4% [20.1%, 37.0%] | 50.0% [40.9%, 59.0%] | +21.6 pp [+10.5, +33.2] |
| test_ext (95 questions) | 27.4% [22.0%, 33.2%] | 53.0% [47.7%, 58.3%] | +25.6 pp [+18.7, +32.3] |

## Secondary metrics (exploratory)

### combined (123 questions)

| metric | condition | BM25 | v2 | v2 − BM25 |
|---|---|---:|---:|---:|
| relation_strict | C2 | 28.7% [23.8%, 33.6%] | 50.9% [45.9%, 55.8%] | +22.3 pp [+16.2, +28.2] |
| relation_strict | C4 | 27.7% [22.9%, 32.6%] | 51.9% [47.2%, 56.5%] | +24.2 pp [+18.5, +29.7] |
| relation_strict | C3 | 27.7% [23.0%, 32.5%] | 52.3% [47.6%, 56.8%] | +24.6 pp [+18.7, +30.4] |
| sentence_strict | C1 | 60.3% [56.7%, 64.0%] | 71.3% [67.6%, 74.9%] | +11.0 pp [+6.6, +15.2] |
| sentence_strict | C2 | 57.1% [53.6%, 60.7%] | 67.6% [63.7%, 71.4%] | +10.4 pp [+6.4, +14.4] |
| sentence_strict | C4 | 60.4% [57.1%, 63.8%] | 70.1% [66.8%, 73.2%] | +9.7 pp [+5.6, +13.7] |
| sentence_strict | C3 | 61.0% [57.8%, 64.3%] | 70.1% [66.9%, 73.2%] | +9.1 pp [+5.1, +12.9] |
| element_strict | C2 | 64.9% [61.1%, 68.5%] | 80.9% [77.9%, 83.9%] | +16.1 pp [+12.3, +19.9] |
| element_strict | C4 | 65.0% [61.2%, 68.6%] | 81.4% [78.2%, 84.4%] | +16.4 pp [+12.5, +20.4] |
| element_strict | C3 | 63.4% [59.7%, 67.2%] | 80.8% [77.6%, 83.9%] | +17.4 pp [+13.5, +21.2] |
| sentence_lenient | C1 | 61.5% [57.8%, 65.2%] | 75.9% [72.3%, 79.4%] | +14.4 pp [+9.9, +18.9] |
| sentence_lenient | C2 | 59.1% [55.5%, 62.8%] | 70.8% [67.0%, 74.5%] | +11.7 pp [+7.4, +15.9] |
| sentence_lenient | C4 | 61.2% [57.9%, 64.5%] | 71.7% [68.7%, 74.7%] | +10.5 pp [+6.7, +14.1] |
| sentence_lenient | C3 | 61.7% [58.5%, 65.0%] | 71.4% [68.4%, 74.3%] | +9.7 pp [+6.0, +13.3] |
| element_lenient | C2 | 65.5% [61.6%, 69.3%] | 81.9% [79.0%, 84.7%] | +16.4 pp [+12.6, +20.4] |
| element_lenient | C4 | 65.5% [61.7%, 69.2%] | 81.9% [78.8%, 84.8%] | +16.4 pp [+12.4, +20.4] |
| element_lenient | C3 | 64.1% [60.3%, 67.8%] | 81.6% [78.6%, 84.5%] | +17.5 pp [+13.7, +21.4] |
| relation_lenient | C2 | 35.5% [30.0%, 41.0%] | 62.1% [57.1%, 67.0%] | +26.7 pp [+19.9, +33.2] |
| relation_lenient | C4 | 34.2% [29.0%, 39.6%] | 62.5% [57.7%, 67.0%] | +28.3 pp [+22.2, +34.1] |
| relation_lenient | C3 | 33.4% [28.5%, 38.7%] | 61.4% [56.8%, 65.8%] | +28.0 pp [+21.9, +33.9] |
| relation_grounding_none | C2 | 63.8% [58.2%, 69.3%] | 36.6% [31.7%, 41.7%] | -27.2 pp [-33.9, -20.2] |
| relation_grounding_none | C4 | 64.9% [59.5%, 70.1%] | 36.6% [32.1%, 41.2%] | -28.3 pp [-34.1, -22.3] |
| relation_grounding_none | C3 | 65.8% [60.6%, 70.8%] | 37.5% [33.1%, 42.0%] | -28.3 pp [-34.3, -22.3] |
| coverage | C1 | 54.7% [51.3%, 58.3%] | 52.7% [49.4%, 56.2%] | -2.0 pp [-4.4, +0.4] |
| coverage | C2 | 59.5% [56.2%, 62.8%] | 56.7% [53.6%, 59.8%] | -2.7 pp [-5.2, -0.4] |
| coverage | C4 | 64.2% [60.8%, 67.7%] | 62.4% [59.3%, 65.7%] | -1.8 pp [-4.1, +0.5] |
| coverage | C3 | 64.5% [61.1%, 68.0%] | 62.7% [59.6%, 66.0%] | -1.8 pp [-4.1, +0.5] |
| accuracy | C1 | 94.3% [90.2%, 97.6%] | 95.9% [91.9%, 99.2%] | +1.6 pp [+0.0, +4.1] |
| accuracy | C2 | 91.9% [87.0%, 96.7%] | 94.3% [90.2%, 98.4%] | +2.4 pp [+0.0, +5.7] |
| accuracy | C4 | 95.1% [91.1%, 98.4%] | 92.7% [87.8%, 96.7%] | -2.4 pp [-5.7, +0.0] |
| accuracy | C3 | 95.1% [91.1%, 98.4%] | 92.7% [87.8%, 96.7%] | -2.4 pp [-5.7, +0.0] |
| structural_validity | C2 | 99.2% [97.6%, 100.0%] | 100.0% [100.0%, 100.0%] | +0.8 pp [+0.0, +2.4] |
| structural_validity | C4 | 94.3% [90.2%, 98.4%] | 99.2% [97.6%, 100.0%] | +4.9 pp [+0.8, +9.8] |
| structural_validity | C3 | 97.6% [94.3%, 100.0%] | 99.2% [97.6%, 100.0%] | +1.6 pp [-1.6, +4.9] |
| answer_graph_consistency | C2 | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] | +0.0 pp [+0.0, +0.0] |
| answer_graph_consistency | C4 | 99.2% [97.6%, 100.0%] | 100.0% [100.0%, 100.0%] | +0.8 pp [+0.0, +2.4] |
| answer_graph_consistency | C3 | 99.2% [97.6%, 100.0%] | 100.0% [100.0%, 100.0%] | +0.8 pp [+0.0, +2.4] |

### test (28 questions)

| metric | condition | BM25 | v2 | v2 − BM25 |
|---|---|---:|---:|---:|
| relation_strict | C2 | 34.2% [23.3%, 45.9%] | 46.2% [36.5%, 55.7%] | +12.0 pp [-0.0, +23.9] |
| relation_strict | C4 | 30.2% [21.0%, 39.9%] | 50.8% [41.2%, 60.6%] | +20.7 pp [+10.2, +31.4] |
| relation_strict | C3 | 28.4% [20.1%, 37.0%] | 50.0% [40.9%, 59.0%] | +21.6 pp [+10.5, +33.2] |
| sentence_strict | C1 | 59.0% [50.9%, 67.2%] | 73.0% [64.8%, 80.8%] | +13.9 pp [+4.4, +23.2] |
| sentence_strict | C2 | 57.1% [50.0%, 64.7%] | 64.2% [56.3%, 72.0%] | +7.0 pp [+0.6, +13.7] |
| sentence_strict | C4 | 57.6% [51.0%, 64.5%] | 67.6% [60.1%, 74.8%] | +9.9 pp [+0.7, +19.2] |
| sentence_strict | C3 | 58.2% [51.7%, 64.8%] | 68.0% [60.8%, 75.0%] | +9.8 pp [+1.4, +17.9] |
| element_strict | C2 | 68.7% [60.7%, 76.8%] | 80.1% [73.6%, 86.1%] | +11.5 pp [+4.3, +18.8] |
| element_strict | C4 | 68.8% [61.1%, 76.2%] | 82.5% [75.4%, 89.0%] | +13.7 pp [+5.6, +22.0] |
| element_strict | C3 | 65.0% [57.5%, 72.1%] | 82.5% [75.7%, 88.8%] | +17.6 pp [+9.9, +25.9] |
| sentence_lenient | C1 | 60.7% [52.8%, 68.6%] | 77.0% [68.9%, 85.0%] | +16.4 pp [+7.4, +25.0] |
| sentence_lenient | C2 | 60.2% [52.6%, 67.9%] | 67.2% [59.1%, 75.0%] | +7.0 pp [-1.1, +15.4] |
| sentence_lenient | C4 | 59.7% [52.5%, 66.7%] | 71.0% [65.2%, 76.8%] | +11.3 pp [+4.2, +18.6] |
| sentence_lenient | C3 | 59.6% [52.7%, 66.2%] | 70.7% [64.9%, 76.6%] | +11.2 pp [+4.4, +18.1] |
| element_lenient | C2 | 69.0% [60.9%, 77.2%] | 80.5% [74.0%, 86.5%] | +11.5 pp [+4.1, +18.9] |
| element_lenient | C4 | 69.1% [61.3%, 76.6%] | 82.9% [75.9%, 89.3%] | +13.8 pp [+5.6, +22.1] |
| element_lenient | C3 | 65.3% [57.8%, 72.5%] | 83.5% [76.8%, 89.7%] | +18.2 pp [+10.3, +26.8] |
| relation_lenient | C2 | 38.3% [27.4%, 49.7%] | 57.5% [46.9%, 67.4%] | +19.2 pp [+7.1, +31.2] |
| relation_lenient | C4 | 35.2% [24.6%, 46.1%] | 62.6% [53.1%, 71.7%] | +27.4 pp [+16.0, +39.1] |
| relation_lenient | C3 | 33.2% [23.8%, 43.0%] | 62.0% [53.6%, 70.2%] | +28.8 pp [+17.3, +40.7] |
| relation_grounding_none | C2 | 60.1% [48.4%, 71.6%] | 40.9% [31.0%, 51.6%] | -19.2 pp [-32.1, -6.1] |
| relation_grounding_none | C4 | 64.3% [53.4%, 74.9%] | 36.4% [27.0%, 46.1%] | -28.0 pp [-39.4, -16.8] |
| relation_grounding_none | C3 | 66.8% [57.0%, 76.2%] | 37.0% [28.6%, 45.6%] | -29.8 pp [-41.6, -18.4] |
| coverage | C1 | 62.0% [54.7%, 69.3%] | 60.2% [52.6%, 67.8%] | -1.9 pp [-6.2, +2.3] |
| coverage | C2 | 67.1% [60.6%, 73.9%] | 63.4% [58.0%, 69.2%] | -3.7 pp [-7.9, +0.0] |
| coverage | C4 | 71.8% [65.1%, 78.8%] | 66.2% [60.0%, 73.1%] | -5.6 pp [-10.4, -0.9] |
| coverage | C3 | 71.8% [65.1%, 78.8%] | 66.7% [60.2%, 73.8%] | -5.1 pp [-10.0, -0.5] |
| accuracy | C1 | 85.7% [71.4%, 96.4%] | 92.9% [82.1%, 100.0%] | +7.1 pp [+0.0, +17.9] |
| accuracy | C2 | 78.6% [64.3%, 92.9%] | 85.7% [71.4%, 96.4%] | +7.1 pp [+0.0, +17.9] |
| accuracy | C4 | 89.3% [78.5%, 100.0%] | 82.1% [67.9%, 96.4%] | -7.1 pp [-17.9, +0.0] |
| accuracy | C3 | 89.3% [78.5%, 100.0%] | 85.7% [71.4%, 96.4%] | -3.6 pp [-10.7, +0.0] |
| structural_validity | C2 | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] | +0.0 pp [+0.0, +0.0] |
| structural_validity | C4 | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] | +0.0 pp [+0.0, +0.0] |
| structural_validity | C3 | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] | +0.0 pp [+0.0, +0.0] |
| answer_graph_consistency | C2 | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] | +0.0 pp [+0.0, +0.0] |
| answer_graph_consistency | C4 | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] | +0.0 pp [+0.0, +0.0] |
| answer_graph_consistency | C3 | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] | +0.0 pp [+0.0, +0.0] |

### test_ext (95 questions)

| metric | condition | BM25 | v2 | v2 − BM25 |
|---|---|---:|---:|---:|
| relation_strict | C2 | 26.9% [21.7%, 32.3%] | 52.4% [46.7%, 58.0%] | +25.4 pp [+18.8, +32.1] |
| relation_strict | C4 | 26.9% [21.6%, 32.6%] | 52.2% [46.9%, 57.6%] | +25.3 pp [+18.7, +31.9] |
| relation_strict | C3 | 27.4% [22.0%, 33.2%] | 53.0% [47.7%, 58.3%] | +25.6 pp [+18.7, +32.3] |
| sentence_strict | C1 | 60.7% [56.7%, 64.7%] | 70.8% [66.8%, 74.7%] | +10.1 pp [+5.3, +14.9] |
| sentence_strict | C2 | 57.1% [53.1%, 61.2%] | 68.6% [64.1%, 73.1%] | +11.5 pp [+6.7, +16.4] |
| sentence_strict | C4 | 61.2% [57.4%, 65.1%] | 70.8% [67.3%, 74.4%] | +9.6 pp [+5.1, +14.1] |
| sentence_strict | C3 | 61.9% [58.1%, 65.7%] | 70.7% [67.1%, 74.3%] | +8.8 pp [+4.3, +13.3] |
| element_strict | C2 | 63.7% [59.6%, 68.0%] | 81.1% [77.8%, 84.4%] | +17.4 pp [+13.1, +21.9] |
| element_strict | C4 | 63.8% [59.5%, 68.1%] | 81.0% [77.6%, 84.4%] | +17.2 pp [+12.8, +21.7] |
| element_strict | C3 | 63.0% [58.6%, 67.3%] | 80.3% [76.8%, 83.7%] | +17.3 pp [+12.9, +21.7] |
| sentence_lenient | C1 | 61.7% [57.6%, 65.8%] | 75.6% [71.7%, 79.5%] | +13.8 pp [+8.8, +19.0] |
| sentence_lenient | C2 | 58.8% [54.7%, 62.9%] | 71.9% [67.7%, 76.1%] | +13.1 pp [+8.4, +17.9] |
| sentence_lenient | C4 | 61.7% [58.0%, 65.4%] | 71.9% [68.4%, 75.3%] | +10.2 pp [+6.0, +14.5] |
| sentence_lenient | C3 | 62.3% [58.7%, 66.0%] | 71.5% [68.1%, 74.9%] | +9.2 pp [+5.0, +13.5] |
| element_lenient | C2 | 64.5% [60.2%, 68.8%] | 82.3% [79.1%, 85.5%] | +17.9 pp [+13.4, +22.5] |
| element_lenient | C4 | 64.4% [60.0%, 68.7%] | 81.6% [78.3%, 84.8%] | +17.2 pp [+12.6, +21.7] |
| element_lenient | C3 | 63.7% [59.3%, 68.1%] | 81.0% [77.7%, 84.2%] | +17.3 pp [+12.9, +21.6] |
| relation_lenient | C2 | 34.6% [28.4%, 40.9%] | 63.5% [57.8%, 69.2%] | +28.9 pp [+21.2, +36.8] |
| relation_lenient | C4 | 33.9% [27.9%, 40.1%] | 62.4% [57.1%, 67.7%] | +28.5 pp [+21.6, +35.5] |
| relation_lenient | C3 | 33.5% [27.8%, 39.6%] | 61.2% [55.9%, 66.5%] | +27.7 pp [+20.8, +34.6] |
| relation_grounding_none | C2 | 64.9% [58.7%, 71.0%] | 35.3% [29.8%, 41.0%] | -29.6 pp [-37.4, -21.8] |
| relation_grounding_none | C4 | 65.0% [58.9%, 71.0%] | 36.6% [31.5%, 41.7%] | -28.4 pp [-35.3, -21.5] |
| relation_grounding_none | C3 | 65.5% [59.4%, 71.3%] | 37.6% [32.5%, 42.8%] | -27.9 pp [-34.8, -21.0] |
| coverage | C1 | 52.6% [48.8%, 56.4%] | 50.5% [46.8%, 54.2%] | -2.0 pp [-4.9, +0.8] |
| coverage | C2 | 57.2% [53.6%, 60.9%] | 54.8% [51.2%, 58.3%] | -2.5 pp [-5.4, +0.4] |
| coverage | C4 | 62.0% [58.2%, 65.8%] | 61.3% [57.6%, 65.0%] | -0.7 pp [-3.3, +2.0] |
| coverage | C3 | 62.4% [58.7%, 66.1%] | 61.6% [57.9%, 65.2%] | -0.8 pp [-3.4, +1.7] |
| accuracy | C1 | 96.8% [92.6%, 100.0%] | 96.8% [92.6%, 100.0%] | +0.0 pp [+0.0, +0.0] |
| accuracy | C2 | 95.8% [91.6%, 98.9%] | 96.8% [92.6%, 100.0%] | +1.1 pp [+0.0, +3.2] |
| accuracy | C4 | 96.8% [92.6%, 100.0%] | 95.8% [91.6%, 98.9%] | -1.1 pp [-3.2, +0.0] |
| accuracy | C3 | 96.8% [92.6%, 100.0%] | 94.7% [89.5%, 98.9%] | -2.1 pp [-5.3, +0.0] |
| structural_validity | C2 | 98.9% [96.8%, 100.0%] | 100.0% [100.0%, 100.0%] | +1.1 pp [+0.0, +3.2] |
| structural_validity | C4 | 92.6% [87.4%, 96.8%] | 98.9% [96.8%, 100.0%] | +6.3 pp [+1.1, +12.6] |
| structural_validity | C3 | 96.8% [92.6%, 100.0%] | 98.9% [96.8%, 100.0%] | +2.1 pp [-2.1, +6.3] |
| answer_graph_consistency | C2 | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] | +0.0 pp [+0.0, +0.0] |
| answer_graph_consistency | C4 | 98.9% [96.8%, 100.0%] | 100.0% [100.0%, 100.0%] | +1.1 pp [+0.0, +3.2] |
| answer_graph_consistency | C3 | 98.9% [96.8%, 100.0%] | 100.0% [100.0%, 100.0%] | +1.1 pp [+0.0, +3.2] |

Definitions:

- `relation_strict`: graph relations: (supported + question_correct) / judged items (scripts/stats_test.py)
- `sentence_strict`: explanation sentences: (supported + question_correct) / judged items
- `element_strict`: graph elements: (supported + question_correct) / judged items
- `sentence_lenient`: explanation sentences: (supported + partially_supported + question_correct) / judged items
- `element_lenient`: graph elements: (supported + partially_supported + question_correct) / judged items
- `relation_lenient`: graph relations: (supported + partially_supported + question_correct) / judged items
- `relation_grounding_none`: graph relations whose grounding is none / all relations of the scored graphs (scripts/score_run.py, graph.relation_grounding)
- `coverage`: key-finding coverage: covered / valid coverage judgments
- `accuracy`: correct answers / questions (scripts/score_run.py)
- `structural_validity`: graphs that pass all validator checks / validated graphs (scripts/score_run.py: graph.all_checks_passed / graph.validated)
- `answer_graph_consistency`: judged support paths whose best-supported option (judged without the system's answer) is the system's answer / judged paths (the judge's path consistency, docs/judge.md)

## Accuracy: exact McNemar tests (BM25 against v2)

| view | condition | both correct | only BM25 | only v2 | both wrong | p (exact, two-sided) |
|---|---|---:|---:|---:|---:|---:|
| combined (123 questions) | C1 | 116 | 0 | 2 | 5 | 0.500 |
| combined (123 questions) | C2 | 113 | 0 | 3 | 7 | 0.250 |
| combined (123 questions) | C4 | 114 | 3 | 0 | 6 | 0.250 |
| combined (123 questions) | C3 | 114 | 3 | 0 | 6 | 0.250 |
| test (28 questions) | C1 | 24 | 0 | 2 | 2 | 0.500 |
| test (28 questions) | C2 | 22 | 0 | 2 | 4 | 0.500 |
| test (28 questions) | C4 | 23 | 2 | 0 | 3 | 0.500 |
| test (28 questions) | C3 | 24 | 1 | 0 | 3 | 1.000 |
| test_ext (95 questions) | C1 | 92 | 0 | 0 | 3 | 1.000 |
| test_ext (95 questions) | C2 | 91 | 0 | 1 | 3 | 1.000 |
| test_ext (95 questions) | C4 | 91 | 1 | 0 | 3 | 1.000 |
| test_ext (95 questions) | C3 | 90 | 2 | 0 | 3 | 0.500 |

## Support-path grounding (method of post hoc item 3)

Path relations strictly grounded: all / partly / none. Counts.

| view | condition | side | all / partly / none | path relations | of which grounding none |
|---|---|---|---|---:|---:|
| combined (123 questions) | C2 | BM25 | 13 / 47 / 63 | 393 | 255 |
| combined (123 questions) | C2 | v2 | 25 / 70 / 27 (+1 no relations) | 408 | 152 |
| combined (123 questions) | C4 | BM25 | 10 / 46 / 67 | 396 | 254 |
| combined (123 questions) | C4 | v2 | 27 / 67 / 29 | 396 | 155 |
| combined (123 questions) | C3 | BM25 | 11 / 53 / 59 | 418 | 269 |
| combined (123 questions) | C3 | v2 | 29 / 67 / 26 (+1 no relations) | 411 | 166 |
| test (28 questions) | C2 | BM25 | 6 / 10 / 12 | 91 | 53 |
| test (28 questions) | C2 | v2 | 6 / 16 / 5 (+1 no relations) | 93 | 33 |
| test (28 questions) | C4 | BM25 | 2 / 14 / 12 | 94 | 55 |
| test (28 questions) | C4 | v2 | 8 / 16 / 4 | 90 | 28 |
| test (28 questions) | C3 | BM25 | 2 / 15 / 11 | 106 | 68 |
| test (28 questions) | C3 | v2 | 7 / 16 / 5 | 97 | 32 |
| test_ext (95 questions) | C2 | BM25 | 7 / 37 / 51 | 302 | 202 |
| test_ext (95 questions) | C2 | v2 | 19 / 54 / 22 | 315 | 119 |
| test_ext (95 questions) | C4 | BM25 | 8 / 32 / 55 | 302 | 199 |
| test_ext (95 questions) | C4 | v2 | 19 / 51 / 25 | 306 | 127 |
| test_ext (95 questions) | C3 | BM25 | 9 / 38 / 48 | 312 | 201 |
| test_ext (95 questions) | C3 | v2 | 22 / 51 / 21 (+1 no relations) | 314 | 134 |

## Retrieval quality (relevance judge)

Union of the BM25 top 10 and the v2 top 10 of every question, labelled by the frozen relevance judge. Correct-option and distractor evidence@10 are diagnostics (decision 4).

| view | metric | BM25 | v2 | v2 − BM25 |
|---|---|---:|---:|---:|
| combined (123 questions) | mechanism_at_10 | 0.298 [0.260, 0.337] | 0.615 [0.575, 0.655] | +0.317 [+0.266, +0.367] |
| combined (123 questions) | precision_at_10 | 0.686 [0.634, 0.737] | 0.985 [0.974, 0.994] | +0.299 [+0.250, +0.350] |
| combined (123 questions) | ndcg_at_10 | 0.538 [0.493, 0.580] | 0.877 [0.862, 0.892] | +0.339 [+0.290, +0.391] |
| combined (123 questions) | any_mechanism | 0.854 [0.789, 0.911] | 1.000 [1.000, 1.000] | +0.146 [+0.089, +0.211] |
| combined (123 questions) | correct_option_evidence_at_10 (diagnostic) | 0.602 [0.423, 0.797] | 1.455 [1.179, 1.740] | +0.854 [+0.593, +1.122] |
| combined (123 questions) | distractor_evidence_at_10 (diagnostic) | 0.130 [0.049, 0.228] | 0.228 [0.130, 0.350] | +0.098 [-0.008, +0.211] |
| combined (123 questions) | questions with a mechanism passage | 105 | 123 | +18 |
| test (28 questions) | mechanism_at_10 | 0.289 [0.221, 0.361] | 0.629 [0.543, 0.714] | +0.339 [+0.243, +0.439] |
| test (28 questions) | precision_at_10 | 0.661 [0.557, 0.768] | 0.986 [0.961, 1.000] | +0.325 [+0.221, +0.429] |
| test (28 questions) | ndcg_at_10 | 0.520 [0.428, 0.609] | 0.878 [0.847, 0.907] | +0.358 [+0.257, +0.461] |
| test (28 questions) | any_mechanism | 0.857 [0.714, 0.964] | 1.000 [1.000, 1.000] | +0.143 [+0.036, +0.286] |
| test (28 questions) | correct_option_evidence_at_10 (diagnostic) | 0.714 [0.321, 1.179] | 1.679 [1.143, 2.250] | +0.964 [+0.393, +1.571] |
| test (28 questions) | distractor_evidence_at_10 (diagnostic) | 0.321 [0.106, 0.607] | 0.214 [0.071, 0.429] | -0.107 [-0.321, +0.071] |
| test (28 questions) | questions with a mechanism passage | 24 | 28 | +4 |
| test_ext (95 questions) | mechanism_at_10 | 0.301 [0.256, 0.347] | 0.612 [0.567, 0.656] | +0.311 [+0.253, +0.369] |
| test_ext (95 questions) | precision_at_10 | 0.694 [0.633, 0.753] | 0.985 [0.973, 0.995] | +0.292 [+0.235, +0.351] |
| test_ext (95 questions) | ndcg_at_10 | 0.543 [0.492, 0.593] | 0.877 [0.860, 0.893] | +0.334 [+0.276, +0.393] |
| test_ext (95 questions) | any_mechanism | 0.853 [0.779, 0.916] | 1.000 [1.000, 1.000] | +0.147 [+0.084, +0.221] |
| test_ext (95 questions) | correct_option_evidence_at_10 (diagnostic) | 0.568 [0.379, 0.789] | 1.389 [1.084, 1.716] | +0.821 [+0.537, +1.126] |
| test_ext (95 questions) | distractor_evidence_at_10 (diagnostic) | 0.074 [0.011, 0.168] | 0.232 [0.116, 0.379] | +0.158 [+0.032, +0.295] |
| test_ext (95 questions) | questions with a mechanism passage | 81 | 95 | +14 |

| split | relevance run | pairs judged | invalid outputs (counted as irrelevant) |
|---|---|---:|---:|
| test | `20261221T123656Z_relevance_test_37ce6e18` | 535 | 0 |
| test_ext | `20261221T150752Z_relevance_test_ext_37ce6e18` | 1840 | 0 |

## Diagnostic: correctly and incorrectly answered questions (pre-registered 2026-12-09 22:32)

Groups by the correctness of each side's own condition. Strict rate = (supported + question_correct) / items.

| view | side | condition | group | questions | sentences: strict (items) | elements: strict (items) | relations: strict (items) | path: all / partly / none | path relations | of which none |
|---|---|---|---|---:|---|---|---|---|---:|---:|
| combined (123 questions) | BM25 | C1 | correct | 116 | 60.5% (483) | — | — | — | — | — |
| combined (123 questions) | BM25 | C1 | incorrect | 7 | 58.1% (31) | — | — | — | — | — |
| combined (123 questions) | BM25 | C2 | correct | 113 | 57.9% (513) | 65.0% (1127) | 28.9% (743) | 13 / 42 / 58 | 363 | 236 |
| combined (123 questions) | BM25 | C2 | incorrect | 10 | 48.9% (47) | 63.6% (88) | 25.4% (63) | 0 / 5 / 5 | 30 | 19 |
| combined (123 questions) | BM25 | C4 | correct | 117 | 60.9% (586) | 64.9% (1240) | 27.6% (802) | 10 / 43 / 64 | 376 | 243 |
| combined (123 questions) | BM25 | C4 | incorrect | 6 | 50.0% (30) | 65.6% (61) | 30.2% (43) | 0 / 3 / 3 | 20 | 11 |
| combined (123 questions) | BM25 | C3 | correct | 117 | 61.4% (591) | 63.6% (1317) | 27.6% (879) | 11 / 50 / 56 | 393 | 252 |
| combined (123 questions) | BM25 | C3 | incorrect | 6 | 53.3% (30) | 60.0% (75) | 28.1% (57) | 0 / 3 / 3 | 25 | 17 |
| combined (123 questions) | v2 | C1 | correct | 118 | 71.6% (496) | — | — | — | — | — |
| combined (123 questions) | v2 | C1 | incorrect | 5 | 65.2% (23) | — | — | — | — | — |
| combined (123 questions) | v2 | C2 | correct | 116 | 67.9% (526) | 81.5% (1144) | 51.9% (752) | 25 / 65 / 25 (+1 no relations) | 380 | 139 |
| combined (123 questions) | v2 | C2 | incorrect | 7 | 62.9% (35) | 72.2% (72) | 37.3% (51) | 0 / 5 / 2 | 28 | 13 |
| combined (123 questions) | v2 | C4 | correct | 114 | 70.5% (576) | 81.9% (1163) | 52.2% (757) | 26 / 63 / 25 | 366 | 139 |
| combined (123 questions) | v2 | C4 | incorrect | 9 | 65.3% (49) | 74.7% (83) | 48.3% (58) | 1 / 4 / 4 | 30 | 16 |
| combined (123 questions) | v2 | C3 | correct | 114 | 70.3% (582) | 81.1% (1246) | 52.3% (832) | 28 / 64 / 22 | 382 | 151 |
| combined (123 questions) | v2 | C3 | incorrect | 9 | 68.0% (50) | 77.1% (83) | 52.5% (59) | 1 / 3 / 4 (+1 no relations) | 29 | 15 |
| test (28 questions) | BM25 | C1 | correct | 24 | 59.0% (105) | — | — | — | — | — |
| test (28 questions) | BM25 | C1 | incorrect | 4 | 58.8% (17) | — | — | — | — | — |
| test (28 questions) | BM25 | C2 | correct | 22 | 58.1% (105) | 68.5% (232) | 36.1% (158) | 6 / 7 / 9 | 74 | 43 |
| test (28 questions) | BM25 | C2 | incorrect | 6 | 53.6% (28) | 69.4% (49) | 25.7% (35) | 0 / 3 / 3 | 17 | 10 |
| test (28 questions) | BM25 | C4 | correct | 25 | 58.6% (128) | 67.9% (271) | 29.0% (176) | 2 / 12 / 11 | 82 | 49 |
| test (28 questions) | BM25 | C4 | incorrect | 3 | 50.0% (16) | 76.7% (30) | 39.1% (23) | 0 / 2 / 1 | 12 | 6 |
| test (28 questions) | BM25 | C3 | correct | 25 | 58.5% (130) | 65.2% (287) | 27.6% (192) | 2 / 13 / 10 | 89 | 56 |
| test (28 questions) | BM25 | C3 | incorrect | 3 | 56.2% (16) | 63.6% (44) | 32.4% (37) | 0 / 2 / 1 | 17 | 12 |
| test (28 questions) | v2 | C1 | correct | 26 | 73.5% (113) | — | — | — | — | — |
| test (28 questions) | v2 | C1 | incorrect | 2 | 66.7% (9) | — | — | — | — | — |
| test (28 questions) | v2 | C2 | correct | 24 | 64.0% (114) | 80.8% (234) | 49.1% (159) | 6 / 14 / 3 (+1 no relations) | 79 | 24 |
| test (28 questions) | v2 | C2 | incorrect | 4 | 65.0% (20) | 76.3% (38) | 29.6% (27) | 0 / 2 / 2 | 14 | 9 |
| test (28 questions) | v2 | C4 | correct | 23 | 67.8% (118) | 83.6% (238) | 51.0% (153) | 8 / 13 / 2 | 73 | 19 |
| test (28 questions) | v2 | C4 | incorrect | 5 | 66.7% (27) | 77.1% (48) | 50.0% (34) | 0 / 3 / 2 | 17 | 9 |
| test (28 questions) | v2 | C3 | correct | 24 | 68.0% (125) | 83.4% (271) | 50.6% (180) | 7 / 14 / 3 | 81 | 24 |
| test (28 questions) | v2 | C3 | incorrect | 4 | 68.2% (22) | 76.3% (38) | 46.4% (28) | 0 / 2 / 2 | 16 | 8 |
| test_ext (95 questions) | BM25 | C1 | correct | 92 | 60.8% (378) | — | — | — | — | — |
| test_ext (95 questions) | BM25 | C1 | incorrect | 3 | 57.1% (14) | — | — | — | — | — |
| test_ext (95 questions) | BM25 | C2 | correct | 91 | 57.8% (408) | 64.0% (895) | 27.0% (585) | 7 / 35 / 49 | 289 | 193 |
| test_ext (95 questions) | BM25 | C2 | incorrect | 4 | 42.1% (19) | 56.4% (39) | 25.0% (28) | 0 / 2 / 2 | 13 | 9 |
| test_ext (95 questions) | BM25 | C4 | correct | 92 | 61.6% (458) | 64.1% (969) | 27.2% (626) | 8 / 31 / 53 | 294 | 194 |
| test_ext (95 questions) | BM25 | C4 | incorrect | 3 | 50.0% (14) | 54.8% (31) | 20.0% (20) | 0 / 1 / 2 | 8 | 5 |
| test_ext (95 questions) | BM25 | C3 | correct | 92 | 62.3% (461) | 63.2% (1030) | 27.7% (687) | 9 / 37 / 46 | 304 | 196 |
| test_ext (95 questions) | BM25 | C3 | incorrect | 3 | 50.0% (14) | 54.8% (31) | 20.0% (20) | 0 / 1 / 2 | 8 | 5 |
| test_ext (95 questions) | v2 | C1 | correct | 92 | 71.0% (383) | — | — | — | — | — |
| test_ext (95 questions) | v2 | C1 | incorrect | 3 | 64.3% (14) | — | — | — | — | — |
| test_ext (95 questions) | v2 | C2 | correct | 92 | 68.9% (412) | 81.6% (910) | 52.6% (593) | 19 / 51 / 22 | 301 | 115 |
| test_ext (95 questions) | v2 | C2 | incorrect | 3 | 60.0% (15) | 67.6% (34) | 45.8% (24) | 0 / 3 / 0 | 14 | 4 |
| test_ext (95 questions) | v2 | C4 | correct | 91 | 71.2% (458) | 81.4% (925) | 52.5% (604) | 18 / 50 / 23 | 293 | 120 |
| test_ext (95 questions) | v2 | C4 | incorrect | 4 | 63.6% (22) | 71.4% (35) | 45.8% (24) | 1 / 1 / 2 | 13 | 7 |
| test_ext (95 questions) | v2 | C3 | correct | 90 | 70.9% (457) | 80.4% (975) | 52.8% (652) | 21 / 50 / 19 | 301 | 127 |
| test_ext (95 questions) | v2 | C3 | incorrect | 5 | 67.9% (28) | 77.8% (45) | 58.1% (31) | 1 / 1 / 2 (+1 no relations) | 13 | 7 |

Label shares per unit:

| view | side | condition | group | unit | items | supported | partially_supported | not_supported | question_correct | question_incorrect | none | judge_invalid |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| combined (123 questions) | BM25 | C1 | correct | sentence | 483 | 30.2% | 1.0% | 0.0% | 30.2% | 0.8% | 37.7% | 0.0% |
| combined (123 questions) | BM25 | C1 | incorrect | sentence | 31 | 25.8% | 3.2% | 0.0% | 32.3% | 0.0% | 38.7% | 0.0% |
| combined (123 questions) | BM25 | C2 | correct | sentence | 513 | 29.2% | 1.8% | 0.0% | 28.7% | 0.6% | 39.8% | 0.0% |
| combined (123 questions) | BM25 | C2 | correct | element | 1127 | 23.2% | 0.7% | 0.0% | 41.8% | 0.6% | 33.7% | 0.0% |
| combined (123 questions) | BM25 | C2 | correct | relation | 743 | 27.3% | 6.9% | 0.1% | 1.6% | 0.3% | 63.8% | 0.0% |
| combined (123 questions) | BM25 | C2 | incorrect | sentence | 47 | 21.3% | 4.3% | 0.0% | 27.7% | 0.0% | 46.8% | 0.0% |
| combined (123 questions) | BM25 | C2 | incorrect | element | 88 | 21.6% | 0.0% | 0.0% | 42.0% | 0.0% | 36.4% | 0.0% |
| combined (123 questions) | BM25 | C2 | incorrect | relation | 63 | 22.2% | 6.3% | 4.8% | 3.2% | 0.0% | 63.5% | 0.0% |
| combined (123 questions) | BM25 | C4 | correct | sentence | 586 | 28.8% | 0.7% | 0.0% | 32.1% | 0.7% | 37.7% | 0.0% |
| combined (123 questions) | BM25 | C4 | correct | element | 1240 | 23.5% | 0.6% | 0.0% | 41.4% | 0.6% | 34.0% | 0.0% |
| combined (123 questions) | BM25 | C4 | correct | relation | 802 | 26.1% | 6.7% | 0.4% | 1.5% | 0.4% | 65.0% | 0.0% |
| combined (123 questions) | BM25 | C4 | incorrect | sentence | 30 | 23.3% | 3.3% | 0.0% | 26.7% | 0.0% | 46.7% | 0.0% |
| combined (123 questions) | BM25 | C4 | incorrect | element | 61 | 24.6% | 0.0% | 0.0% | 41.0% | 0.0% | 34.4% | 0.0% |
| combined (123 questions) | BM25 | C4 | incorrect | relation | 43 | 27.9% | 2.3% | 4.7% | 2.3% | 0.0% | 62.8% | 0.0% |
| combined (123 questions) | BM25 | C3 | correct | sentence | 591 | 29.3% | 0.7% | 0.0% | 32.1% | 0.3% | 37.6% | 0.0% |
| combined (123 questions) | BM25 | C3 | correct | element | 1317 | 23.5% | 0.7% | 0.0% | 40.2% | 0.4% | 35.3% | 0.0% |
| combined (123 questions) | BM25 | C3 | correct | relation | 879 | 25.6% | 6.0% | 0.2% | 2.0% | 0.5% | 65.6% | 0.0% |
| combined (123 questions) | BM25 | C3 | incorrect | sentence | 30 | 26.7% | 0.0% | 0.0% | 26.7% | 0.0% | 46.7% | 0.0% |
| combined (123 questions) | BM25 | C3 | incorrect | element | 75 | 25.3% | 0.0% | 0.0% | 34.7% | 0.0% | 40.0% | 0.0% |
| combined (123 questions) | BM25 | C3 | incorrect | relation | 57 | 24.6% | 1.8% | 1.8% | 3.5% | 0.0% | 68.4% | 0.0% |
| combined (123 questions) | v2 | C1 | correct | sentence | 496 | 43.1% | 4.8% | 0.0% | 28.4% | 0.6% | 23.0% | 0.0% |
| combined (123 questions) | v2 | C1 | incorrect | sentence | 23 | 39.1% | 0.0% | 0.0% | 26.1% | 0.0% | 34.8% | 0.0% |
| combined (123 questions) | v2 | C2 | correct | sentence | 526 | 39.5% | 3.4% | 0.0% | 28.3% | 1.3% | 27.4% | 0.0% |
| combined (123 questions) | v2 | C2 | correct | element | 1144 | 39.2% | 1.0% | 0.0% | 42.2% | 0.5% | 17.0% | 0.0% |
| combined (123 questions) | v2 | C2 | correct | relation | 752 | 50.7% | 11.0% | 0.8% | 1.2% | 0.4% | 35.9% | 0.0% |
| combined (123 questions) | v2 | C2 | incorrect | sentence | 35 | 40.0% | 0.0% | 0.0% | 22.9% | 0.0% | 37.1% | 0.0% |
| combined (123 questions) | v2 | C2 | incorrect | element | 72 | 31.9% | 1.4% | 0.0% | 40.3% | 1.4% | 25.0% | 0.0% |
| combined (123 questions) | v2 | C2 | incorrect | relation | 51 | 31.4% | 13.7% | 0.0% | 5.9% | 2.0% | 47.1% | 0.0% |
| combined (123 questions) | v2 | C4 | correct | sentence | 576 | 39.8% | 1.6% | 0.0% | 30.7% | 0.2% | 27.8% | 0.0% |
| combined (123 questions) | v2 | C4 | correct | element | 1163 | 39.3% | 0.5% | 0.0% | 42.6% | 0.5% | 17.1% | 0.0% |
| combined (123 questions) | v2 | C4 | correct | relation | 757 | 50.3% | 11.1% | 0.3% | 1.8% | 0.4% | 36.1% | 0.0% |
| combined (123 questions) | v2 | C4 | incorrect | sentence | 49 | 38.8% | 2.0% | 0.0% | 26.5% | 0.0% | 32.7% | 0.0% |
| combined (123 questions) | v2 | C4 | incorrect | element | 83 | 32.5% | 0.0% | 0.0% | 42.2% | 0.0% | 25.3% | 0.0% |
| combined (123 questions) | v2 | C4 | incorrect | relation | 58 | 46.6% | 3.4% | 3.4% | 1.7% | 1.7% | 43.1% | 0.0% |
| combined (123 questions) | v2 | C3 | correct | sentence | 582 | 39.7% | 1.4% | 0.0% | 30.6% | 0.2% | 28.2% | 0.0% |
| combined (123 questions) | v2 | C3 | correct | element | 1246 | 39.6% | 0.7% | 0.0% | 41.5% | 0.4% | 17.8% | 0.0% |
| combined (123 questions) | v2 | C3 | correct | relation | 832 | 49.6% | 9.4% | 0.2% | 2.6% | 0.6% | 37.5% | 0.0% |
| combined (123 questions) | v2 | C3 | incorrect | sentence | 50 | 42.0% | 0.0% | 0.0% | 26.0% | 0.0% | 32.0% | 0.0% |
| combined (123 questions) | v2 | C3 | incorrect | element | 83 | 38.6% | 1.2% | 0.0% | 38.6% | 0.0% | 21.7% | 0.0% |
| combined (123 questions) | v2 | C3 | incorrect | relation | 59 | 50.8% | 5.1% | 3.4% | 1.7% | 1.7% | 37.3% | 0.0% |
| test (28 questions) | BM25 | C1 | correct | sentence | 105 | 29.5% | 1.0% | 0.0% | 29.5% | 0.0% | 40.0% | 0.0% |
| test (28 questions) | BM25 | C1 | incorrect | sentence | 17 | 23.5% | 5.9% | 0.0% | 35.3% | 0.0% | 35.3% | 0.0% |
| test (28 questions) | BM25 | C2 | correct | sentence | 105 | 26.7% | 1.9% | 0.0% | 31.4% | 0.0% | 40.0% | 0.0% |
| test (28 questions) | BM25 | C2 | correct | element | 232 | 24.1% | 0.4% | 0.0% | 44.4% | 0.4% | 30.6% | 0.0% |
| test (28 questions) | BM25 | C2 | correct | relation | 158 | 31.0% | 3.8% | 0.0% | 5.1% | 0.0% | 60.1% | 0.0% |
| test (28 questions) | BM25 | C2 | incorrect | sentence | 28 | 21.4% | 7.1% | 0.0% | 32.1% | 0.0% | 39.3% | 0.0% |
| test (28 questions) | BM25 | C2 | incorrect | element | 49 | 26.5% | 0.0% | 0.0% | 42.9% | 0.0% | 30.6% | 0.0% |
| test (28 questions) | BM25 | C2 | incorrect | relation | 35 | 22.9% | 5.7% | 8.6% | 2.9% | 0.0% | 60.0% | 0.0% |
| test (28 questions) | BM25 | C4 | correct | sentence | 128 | 26.6% | 1.6% | 0.0% | 32.0% | 0.0% | 39.8% | 0.0% |
| test (28 questions) | BM25 | C4 | correct | element | 271 | 22.1% | 0.4% | 0.0% | 45.8% | 0.0% | 31.7% | 0.0% |
| test (28 questions) | BM25 | C4 | correct | relation | 176 | 25.0% | 5.1% | 0.0% | 4.0% | 0.0% | 65.9% | 0.0% |
| test (28 questions) | BM25 | C4 | incorrect | sentence | 16 | 18.8% | 6.2% | 0.0% | 31.2% | 0.0% | 43.8% | 0.0% |
| test (28 questions) | BM25 | C4 | incorrect | element | 30 | 33.3% | 0.0% | 0.0% | 43.3% | 0.0% | 23.3% | 0.0% |
| test (28 questions) | BM25 | C4 | incorrect | relation | 23 | 39.1% | 4.3% | 4.3% | 0.0% | 0.0% | 52.2% | 0.0% |
| test (28 questions) | BM25 | C3 | correct | sentence | 130 | 26.9% | 1.5% | 0.0% | 31.5% | 0.0% | 40.0% | 0.0% |
| test (28 questions) | BM25 | C3 | correct | element | 287 | 20.9% | 0.3% | 0.0% | 44.3% | 0.0% | 34.5% | 0.0% |
| test (28 questions) | BM25 | C3 | correct | relation | 192 | 23.4% | 5.2% | 0.0% | 4.2% | 0.0% | 67.2% | 0.0% |
| test (28 questions) | BM25 | C3 | incorrect | sentence | 16 | 25.0% | 0.0% | 0.0% | 31.2% | 0.0% | 43.8% | 0.0% |
| test (28 questions) | BM25 | C3 | incorrect | element | 44 | 31.8% | 0.0% | 0.0% | 31.8% | 0.0% | 36.4% | 0.0% |
| test (28 questions) | BM25 | C3 | incorrect | relation | 37 | 29.7% | 2.7% | 0.0% | 2.7% | 0.0% | 64.9% | 0.0% |
| test (28 questions) | v2 | C1 | correct | sentence | 113 | 44.2% | 4.4% | 0.0% | 29.2% | 0.0% | 22.1% | 0.0% |
| test (28 questions) | v2 | C1 | incorrect | sentence | 9 | 33.3% | 0.0% | 0.0% | 33.3% | 0.0% | 33.3% | 0.0% |
| test (28 questions) | v2 | C2 | correct | sentence | 114 | 36.0% | 3.5% | 0.0% | 28.1% | 0.9% | 31.6% | 0.0% |
| test (28 questions) | v2 | C2 | correct | element | 234 | 38.5% | 0.4% | 0.0% | 42.3% | 0.9% | 17.9% | 0.0% |
| test (28 questions) | v2 | C2 | correct | relation | 159 | 46.5% | 11.3% | 1.3% | 2.5% | 0.0% | 38.4% | 0.0% |
| test (28 questions) | v2 | C2 | incorrect | sentence | 20 | 40.0% | 0.0% | 0.0% | 25.0% | 0.0% | 35.0% | 0.0% |
| test (28 questions) | v2 | C2 | incorrect | element | 38 | 31.6% | 0.0% | 0.0% | 44.7% | 0.0% | 23.7% | 0.0% |
| test (28 questions) | v2 | C2 | incorrect | relation | 27 | 22.2% | 11.1% | 0.0% | 7.4% | 3.7% | 55.6% | 0.0% |
| test (28 questions) | v2 | C4 | correct | sentence | 118 | 39.0% | 3.4% | 0.0% | 28.8% | 0.0% | 28.8% | 0.0% |
| test (28 questions) | v2 | C4 | correct | element | 238 | 40.3% | 0.4% | 0.0% | 43.3% | 0.0% | 16.0% | 0.0% |
| test (28 questions) | v2 | C4 | correct | relation | 153 | 47.7% | 13.7% | 0.7% | 3.3% | 0.0% | 34.6% | 0.0% |
| test (28 questions) | v2 | C4 | incorrect | sentence | 27 | 37.0% | 3.7% | 0.0% | 29.6% | 0.0% | 29.6% | 0.0% |
| test (28 questions) | v2 | C4 | incorrect | element | 48 | 31.2% | 0.0% | 0.0% | 45.8% | 0.0% | 22.9% | 0.0% |
| test (28 questions) | v2 | C4 | incorrect | relation | 34 | 50.0% | 2.9% | 2.9% | 0.0% | 0.0% | 44.1% | 0.0% |
| test (28 questions) | v2 | C3 | correct | sentence | 125 | 39.2% | 3.2% | 0.0% | 28.8% | 0.0% | 28.8% | 0.0% |
| test (28 questions) | v2 | C3 | correct | element | 271 | 41.7% | 1.1% | 0.0% | 41.7% | 0.0% | 15.5% | 0.0% |
| test (28 questions) | v2 | C3 | correct | relation | 180 | 47.2% | 13.3% | 0.6% | 3.3% | 0.0% | 35.6% | 0.0% |
| test (28 questions) | v2 | C3 | incorrect | sentence | 22 | 36.4% | 0.0% | 0.0% | 31.8% | 0.0% | 31.8% | 0.0% |
| test (28 questions) | v2 | C3 | incorrect | element | 38 | 31.6% | 0.0% | 0.0% | 44.7% | 0.0% | 23.7% | 0.0% |
| test (28 questions) | v2 | C3 | incorrect | relation | 28 | 46.4% | 3.6% | 3.6% | 0.0% | 0.0% | 46.4% | 0.0% |
| test_ext (95 questions) | BM25 | C1 | correct | sentence | 378 | 30.4% | 1.1% | 0.0% | 30.4% | 1.1% | 37.0% | 0.0% |
| test_ext (95 questions) | BM25 | C1 | incorrect | sentence | 14 | 28.6% | 0.0% | 0.0% | 28.6% | 0.0% | 42.9% | 0.0% |
| test_ext (95 questions) | BM25 | C2 | correct | sentence | 408 | 29.9% | 1.7% | 0.0% | 27.9% | 0.7% | 39.7% | 0.0% |
| test_ext (95 questions) | BM25 | C2 | correct | element | 895 | 22.9% | 0.8% | 0.0% | 41.1% | 0.7% | 34.5% | 0.0% |
| test_ext (95 questions) | BM25 | C2 | correct | relation | 585 | 26.3% | 7.7% | 0.2% | 0.7% | 0.3% | 64.8% | 0.0% |
| test_ext (95 questions) | BM25 | C2 | incorrect | sentence | 19 | 21.1% | 0.0% | 0.0% | 21.1% | 0.0% | 57.9% | 0.0% |
| test_ext (95 questions) | BM25 | C2 | incorrect | element | 39 | 15.4% | 0.0% | 0.0% | 41.0% | 0.0% | 43.6% | 0.0% |
| test_ext (95 questions) | BM25 | C2 | incorrect | relation | 28 | 21.4% | 7.1% | 0.0% | 3.6% | 0.0% | 67.9% | 0.0% |
| test_ext (95 questions) | BM25 | C4 | correct | sentence | 458 | 29.5% | 0.4% | 0.0% | 32.1% | 0.9% | 37.1% | 0.0% |
| test_ext (95 questions) | BM25 | C4 | correct | element | 969 | 23.9% | 0.6% | 0.0% | 40.1% | 0.7% | 34.6% | 0.0% |
| test_ext (95 questions) | BM25 | C4 | correct | relation | 626 | 26.4% | 7.2% | 0.5% | 0.8% | 0.5% | 64.7% | 0.0% |
| test_ext (95 questions) | BM25 | C4 | incorrect | sentence | 14 | 28.6% | 0.0% | 0.0% | 21.4% | 0.0% | 50.0% | 0.0% |
| test_ext (95 questions) | BM25 | C4 | incorrect | element | 31 | 16.1% | 0.0% | 0.0% | 38.7% | 0.0% | 45.2% | 0.0% |
| test_ext (95 questions) | BM25 | C4 | incorrect | relation | 20 | 15.0% | 0.0% | 5.0% | 5.0% | 0.0% | 75.0% | 0.0% |
| test_ext (95 questions) | BM25 | C3 | correct | sentence | 461 | 29.9% | 0.4% | 0.0% | 32.3% | 0.4% | 36.9% | 0.0% |
| test_ext (95 questions) | BM25 | C3 | correct | element | 1030 | 24.2% | 0.8% | 0.0% | 39.0% | 0.5% | 35.5% | 0.0% |
| test_ext (95 questions) | BM25 | C3 | correct | relation | 687 | 26.2% | 6.3% | 0.3% | 1.5% | 0.6% | 65.2% | 0.0% |
| test_ext (95 questions) | BM25 | C3 | incorrect | sentence | 14 | 28.6% | 0.0% | 0.0% | 21.4% | 0.0% | 50.0% | 0.0% |
| test_ext (95 questions) | BM25 | C3 | incorrect | element | 31 | 16.1% | 0.0% | 0.0% | 38.7% | 0.0% | 45.2% | 0.0% |
| test_ext (95 questions) | BM25 | C3 | incorrect | relation | 20 | 15.0% | 0.0% | 5.0% | 5.0% | 0.0% | 75.0% | 0.0% |
| test_ext (95 questions) | v2 | C1 | correct | sentence | 383 | 42.8% | 5.0% | 0.0% | 28.2% | 0.8% | 23.2% | 0.0% |
| test_ext (95 questions) | v2 | C1 | incorrect | sentence | 14 | 42.9% | 0.0% | 0.0% | 21.4% | 0.0% | 35.7% | 0.0% |
| test_ext (95 questions) | v2 | C2 | correct | sentence | 412 | 40.5% | 3.4% | 0.0% | 28.4% | 1.5% | 26.2% | 0.0% |
| test_ext (95 questions) | v2 | C2 | correct | element | 910 | 39.5% | 1.1% | 0.0% | 42.2% | 0.4% | 16.8% | 0.0% |
| test_ext (95 questions) | v2 | C2 | correct | relation | 593 | 51.8% | 11.0% | 0.7% | 0.8% | 0.5% | 35.2% | 0.0% |
| test_ext (95 questions) | v2 | C2 | incorrect | sentence | 15 | 40.0% | 0.0% | 0.0% | 20.0% | 0.0% | 40.0% | 0.0% |
| test_ext (95 questions) | v2 | C2 | incorrect | element | 34 | 32.4% | 2.9% | 0.0% | 35.3% | 2.9% | 26.5% | 0.0% |
| test_ext (95 questions) | v2 | C2 | incorrect | relation | 24 | 41.7% | 16.7% | 0.0% | 4.2% | 0.0% | 37.5% | 0.0% |
| test_ext (95 questions) | v2 | C4 | correct | sentence | 458 | 40.0% | 1.1% | 0.0% | 31.2% | 0.2% | 27.5% | 0.0% |
| test_ext (95 questions) | v2 | C4 | correct | element | 925 | 39.0% | 0.5% | 0.0% | 42.4% | 0.6% | 17.4% | 0.0% |
| test_ext (95 questions) | v2 | C4 | correct | relation | 604 | 51.0% | 10.4% | 0.2% | 1.5% | 0.5% | 36.4% | 0.0% |
| test_ext (95 questions) | v2 | C4 | incorrect | sentence | 22 | 40.9% | 0.0% | 0.0% | 22.7% | 0.0% | 36.4% | 0.0% |
| test_ext (95 questions) | v2 | C4 | incorrect | element | 35 | 34.3% | 0.0% | 0.0% | 37.1% | 0.0% | 28.6% | 0.0% |
| test_ext (95 questions) | v2 | C4 | incorrect | relation | 24 | 41.7% | 4.2% | 4.2% | 4.2% | 4.2% | 41.7% | 0.0% |
| test_ext (95 questions) | v2 | C3 | correct | sentence | 457 | 39.8% | 0.9% | 0.0% | 31.1% | 0.2% | 28.0% | 0.0% |
| test_ext (95 questions) | v2 | C3 | correct | element | 975 | 39.0% | 0.6% | 0.0% | 41.4% | 0.5% | 18.5% | 0.0% |
| test_ext (95 questions) | v2 | C3 | correct | relation | 652 | 50.3% | 8.3% | 0.2% | 2.5% | 0.8% | 38.0% | 0.0% |
| test_ext (95 questions) | v2 | C3 | incorrect | sentence | 28 | 46.4% | 0.0% | 0.0% | 21.4% | 0.0% | 32.1% | 0.0% |
| test_ext (95 questions) | v2 | C3 | incorrect | element | 45 | 44.4% | 2.2% | 0.0% | 33.3% | 0.0% | 20.0% | 0.0% |
| test_ext (95 questions) | v2 | C3 | incorrect | relation | 31 | 54.8% | 6.5% | 3.2% | 3.2% | 3.2% | 29.0% | 0.0% |

## Descriptive statistics

| view | questions | passages shared by the two top 10s: mean · median · min–max | distribution (shared: questions) | without a valid plan (keep BM25) | plans singling out an option |
|---|---:|---|---|---:|---:|
| combined (123 questions) | 123 | 0.69 · 0.0 · 0–6 | 0: 77, 1: 22, 2: 13, 3: 9, 4: 1, 6: 1 | 0 | 20 |
| test (28 questions) | 28 | 0.89 · 0.0 · 0–6 | 0: 16, 1: 6, 2: 3, 3: 1, 4: 1, 6: 1 | 0 | 8 |
| test_ext (95 questions) | 95 | 0.63 · 0.0 · 0–3 | 0: 61, 1: 16, 2: 10, 3: 8 | 0 | 12 |

## Cost (USD)

BM25: spent in Experiment 1. v2 system and judge costs are estimated from tokens as in Experiment 1; planning and relevance costs are those recorded by the runs.

| item | combined (123 questions) | test (28 questions) | test_ext (95 questions) |
|---|---:|---:|---:|
| BM25: system C1 | 1.2752 | 0.2972 | 0.9780 |
| BM25: system C2 | 3.4997 | 0.8225 | 2.6772 |
| BM25: system C3 | 17.7436 | 4.0495 | 13.6941 |
| BM25: judge | 51.3326 | 11.8499 | 39.4827 |
| BM25: total | 73.8511 | 17.0191 | 56.8320 |
| v2: system C1 | 1.2686 | 0.2927 | 0.9759 |
| v2: system C2 | 3.5250 | 0.8095 | 2.7155 |
| v2: system C3 | 18.1078 | 4.0684 | 14.0394 |
| v2: judge | 62.9682 | 13.9693 | 48.9989 |
| v2: total | 85.8696 | 19.1399 | 66.7297 |
| v2: query planning | 0.3758 | 0.0853 | 0.2905 |
| relevance judge (both retrievals) | 24.8385 | 5.6460 | 19.1926 |
| experiment 2 (v2 total + query planning + relevance judge) | 111.0839 | 24.8711 | 86.2128 |

## Model ids named by the responses

| side | split | step | model: responses |
|---|---|---|---|
| BM25 | test | runs | `gpt-6.2-sol`: 216 |
| BM25 | test | judge | `gpt-6.2-astra`: 1596 |
| BM25 | test_ext | runs | `gpt-6.2-sol`: 749 |
| BM25 | test_ext | judge | `gpt-6.2-astra`: 5333 |
| v2 | test | runs | `gpt-6.2-sol`: 212 |
| v2 | test | judge | `gpt-6.2-astra`: 1792 |
| v2 | test_ext | runs | `gpt-6.2-sol`: 743 |
| v2 | test_ext | judge | `gpt-6.2-astra`: 6236 |
| v2 retrieval | test | query_planning | `gpt-6.2-sol`: 28 |
| v2 retrieval | test | relevance_judge | `gpt-6.2-astra`: 535 |
| v2 retrieval | test_ext | query_planning | `gpt-6.2-sol`: 95 |
| v2 retrieval | test_ext | relevance_judge | `gpt-6.2-astra`: 1840 |
