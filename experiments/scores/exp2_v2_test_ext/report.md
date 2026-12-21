# Extension split (test_ext): results (exploratory)

95 questions. Frozen configuration `thesis-test-v2`. C4 = C3 round 0 (offline); C3 = fewest-findings selection. All statistics are **exploratory**: no correction for multiple comparisons. Reference answers do not appear in this report.

## Answers and outputs

| | C1 | C2 | C4 | C3 |
|---|---:|---:|---:|---:|
| accuracy | 92/95 (96.8%) | 92/95 (96.8%) | 91/95 (95.8%) | 90/95 (94.7%) |
| abstain | 0 | 0 | 0 | 1 |
| invalid outputs | 0 | 0 | 0 | 0 |
| missing | 0 | 0 | 0 | 0 |
| citation validity (ids in E_q) | 100.0% | 100.0% | 100.0% | 100.0% |
| grounding of sentences (question · passages · none) | Q 28.7% · P 47.6% · N 23.7% | Q 29.5% · P 43.8% · N 26.7% | Q 31.0% · P 41.0% · N 27.9% | Q 30.7% · P 41.0% · N 28.2% |
| grounding of elements (question · passages · none) | — | Q 42.5% · P 40.4% · N 17.2% | Q 42.8% · P 39.4% · N 17.8% | Q 41.6% · P 39.9% · N 18.5% |
| grounding of relations (question · passages · none) | — | Q 1.5% · P 63.2% · N 35.3% | Q 2.2% · P 61.1% · N 36.6% | Q 3.4% · P 59.0% · N 37.6% |
| question quotes verbatim | 100.0% | 100.0% | 100.0% | 100.0% |
| graph: all validators pass | — | 95/95 | 94/95 | 94/95 |
| graph: valid support path | — | 100.0% | 100.0% | 100.0% |

## C3 repair

- entered repair: 87 of 95; repair rounds used: {'0': 8, '1': 40, '2': 47}
- stop reasons: {'accepted': 19, 'budget_exhausted': 6, 'no_progress': 70}
- selected round (fewest findings): {'0': 41, '1': 44, '2': 10}
- findings per round: round 0: total 292, mean 3.07, zero 8/95; round 1: total 213, mean 2.45, zero 7/87; round 2: total 132, mean 2.81, zero 4/47
- answer changes round 0 → final (counts): {'correct_to_correct': 90, 'correct_to_wrong': 1, 'wrong_to_correct': 0, 'wrong_to_wrong_changed': 0, 'wrong_to_wrong_same': 4}
- invalid agent outputs: {'evidence': 0, 'reasoning': 0, 'verification': 0}

## Judge (same tables as the pilot report)

| | C1 | C2 | C4 | C3 |
|---|---:|---:|---:|---:|
| **explanation sentences**: supported-element rate (strict) | 70.8% | 68.6% | 70.8% | 70.7% |
| explanation sentences: lenient (incl. partial) | 75.6% | 71.9% | 71.9% | 71.5% |
| explanation sentences: `supported` | 42.8% | 40.5% | 40.0% | 40.2% |
| explanation sentences: `partially_supported` | 4.8% | 3.3% | 1.0% | 0.8% |
| explanation sentences: `not_supported` | 0.0% | 0.0% | 0.0% | 0.0% |
| explanation sentences: `question_correct` | 28.0% | 28.1% | 30.8% | 30.5% |
| explanation sentences: `question_incorrect` | 0.8% | 1.4% | 0.2% | 0.2% |
| explanation sentences: `none` | 23.7% | 26.7% | 27.9% | 28.2% |
| explanation sentences: `judge_invalid` | 0.0% | 0.0% | 0.0% | 0.0% |
| explanation sentences: items | 397 | 427 | 480 | 485 |
| **graph elements**: supported-element rate (strict) | — | 81.1% | 81.0% | 80.3% |
| graph elements: lenient (incl. partial) | — | 82.3% | 81.6% | 81.0% |
| graph elements: `supported` | — | 39.2% | 38.9% | 39.2% |
| graph elements: `partially_supported` | — | 1.2% | 0.5% | 0.7% |
| graph elements: `not_supported` | — | 0.0% | 0.0% | 0.0% |
| graph elements: `question_correct` | — | 41.9% | 42.2% | 41.1% |
| graph elements: `question_incorrect` | — | 0.5% | 0.6% | 0.5% |
| graph elements: `none` | — | 17.2% | 17.8% | 18.5% |
| graph elements: `judge_invalid` | — | 0.0% | 0.0% | 0.0% |
| graph elements: items | 0 | 944 | 960 | 1020 |
| **graph relations**: supported-element rate (strict) | — | 52.4% | 52.2% | 53.0% |
| graph relations: lenient (incl. partial) | — | 63.5% | 62.4% | 61.2% |
| graph relations: `supported` | — | 51.4% | 50.6% | 50.5% |
| graph relations: `partially_supported` | — | 11.2% | 10.2% | 8.2% |
| graph relations: `not_supported` | — | 0.6% | 0.3% | 0.3% |
| graph relations: `question_correct` | — | 1.0% | 1.6% | 2.5% |
| graph relations: `question_incorrect` | — | 0.5% | 0.6% | 0.9% |
| graph relations: `none` | — | 35.3% | 36.6% | 37.6% |
| graph relations: `judge_invalid` | — | 0.0% | 0.0% | 0.0% |
| graph relations: items | 0 | 617 | 628 | 683 |
| restatement accuracy | 111/114 (97.4%) | 522/536 (97.4%) | 564/574 (98.3%) | 585/596 (98.2%) |
| path: best option = system answer | — | 95/95 (other 0, none 0) | 95/95 (other 0, none 0) | 94/94 (other 0, none 0) |
| key-finding coverage | 371/734 (50.5%) | 402/734 (54.8%) | 450/734 (61.3%) | 452/734 (61.6%) |
| judge cost attributed (USD) | 6.1066 | 18.9647 | 19.2796 | 20.0622 |

## Statistics (exploratory)

### Accuracy: exact McNemar tests

| pair | both correct | only first | only second | both wrong | p (exact, two-sided) |
|---|---:|---:|---:|---:|---:|
| C1 vs C2 | 92 | 0 | 0 | 3 | 1.000 |
| C2 vs C4 | 91 | 1 | 0 | 3 | 1.000 |
| C4 vs C3 | 90 | 1 | 0 | 4 | 1.000 |

### Question-level bootstrap (10,000 replicates, seed 20261129): estimate [95% percentile interval]

| | C1 | C2 | C4 | C3 |
|---|---:|---:|---:|---:|
| accuracy | 96.8% [92.6%, 100.0%] | 96.8% [92.6%, 100.0%] | 95.8% [91.6%, 98.9%] | 94.7% [89.5%, 98.9%] |
| coverage | 50.5% [46.8%, 54.2%] | 54.8% [51.2%, 58.3%] | 61.3% [57.6%, 65.0%] | 61.6% [57.9%, 65.2%] |
| element_lenient | — | 82.3% [79.1%, 85.5%] | 81.6% [78.3%, 84.8%] | 81.0% [77.7%, 84.2%] |
| element_strict | — | 81.1% [77.8%, 84.4%] | 81.0% [77.6%, 84.4%] | 80.3% [76.8%, 83.7%] |
| path_consistency | — | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] |
| relation_lenient | — | 63.5% [57.8%, 69.2%] | 62.4% [57.1%, 67.7%] | 61.2% [55.9%, 66.5%] |
| relation_strict | — | 52.4% [46.7%, 58.0%] | 52.2% [46.9%, 57.6%] | 53.0% [47.7%, 58.3%] |
| restatement_accuracy | 97.4% [94.1%, 100.0%] | 97.4% [96.0%, 98.6%] | 98.3% [97.0%, 99.3%] | 98.2% [97.0%, 99.1%] |
| sentence_lenient | 75.6% [71.7%, 79.5%] | 71.9% [67.7%, 76.1%] | 71.9% [68.4%, 75.3%] | 71.5% [68.1%, 74.9%] |
| sentence_strict | 70.8% [66.8%, 74.7%] | 68.6% [64.1%, 73.1%] | 70.8% [67.3%, 74.4%] | 70.7% [67.1%, 74.3%] |

### Paired differences (same resampled questions)

| metric | C2 - C1 | C4 - C2 | C3 - C4 |
|---|---:|---:|---:|
| accuracy | +0.0 pp [+0.0, +0.0] | -1.1 pp [-3.2, +0.0] | -1.1 pp [-3.2, +0.0] |
| coverage | +4.2 pp [+1.4, +7.0] | +6.5 pp [+4.4, +8.8] | +0.3 pp [+0.0, +0.7] |
| element_lenient | — | -0.7 pp [-2.8, +1.2] | -0.6 pp [-1.9, +0.8] |
| element_strict | — | -0.1 pp [-2.2, +1.9] | -0.7 pp [-2.1, +0.5] |
| path_consistency | — | +0.0 pp [+0.0, +0.0] | +0.0 pp [+0.0, +0.0] |
| relation_lenient | — | -1.1 pp [-4.3, +2.1] | -1.2 pp [-3.5, +1.2] |
| relation_strict | — | -0.1 pp [-4.0, +3.7] | +0.8 pp [-1.7, +3.0] |
| restatement_accuracy | +0.0 pp [-2.5, +3.2] | +0.9 pp [-0.1, +1.9] | -0.1 pp [-0.7, +0.4] |
| sentence_lenient | -3.7 pp [-6.4, -1.2] | -0.0 pp [-2.7, +2.6] | -0.3 pp [-0.9, +0.1] |
| sentence_strict | -2.2 pp [-5.2, +1.0] | +2.2 pp [-0.5, +5.0] | -0.1 pp [-0.6, +0.3] |

## Cost (USD)

| item | USD |
|---|---:|
| system C1 (estimated from tokens) | 0.9759 |
| system C2 (estimated from tokens) | 2.7155 |
| system C3 (estimated from tokens) | 14.0394 |
| system C4 (part of C3: round-0 calls) | 6.2175 |
| judge (all calls) | 48.9989 |
| total (C1 + C2 + C3 + judge) | 66.7297 |
