# Held-out test split: results (exploratory)

28 questions. Frozen configuration `thesis-test-v2`. C4 = C3 round 0 (offline); C3 = fewest-findings selection. All statistics are **exploratory**: no correction for multiple comparisons. Reference answers do not appear in this report.

## Answers and outputs

| | C1 | C2 | C4 | C3 |
|---|---:|---:|---:|---:|
| accuracy | 26/28 (92.9%) | 24/28 (85.7%) | 23/28 (82.1%) | 24/28 (85.7%) |
| abstain | 0 | 0 | 0 | 0 |
| invalid outputs | 0 | 0 | 0 | 0 |
| missing | 0 | 0 | 0 | 0 |
| citation validity (ids in E_q) | 100.0% | 100.0% | 100.0% | 100.0% |
| grounding of sentences (question · passages · none) | Q 29.5% · P 47.5% · N 23.0% | Q 28.4% · P 39.6% · N 32.1% | Q 29.0% · P 42.1% · N 29.0% | Q 29.3% · P 41.5% · N 29.3% |
| grounding of elements (question · passages · none) | — | Q 43.4% · P 37.9% · N 18.8% | Q 43.7% · P 39.2% · N 17.1% | Q 42.1% · P 41.4% · N 16.5% |
| grounding of relations (question · passages · none) | — | Q 3.8% · P 55.4% · N 40.9% | Q 2.7% · P 61.0% · N 36.4% | Q 2.9% · P 60.1% · N 37.0% |
| question quotes verbatim | 100.0% | 100.0% | 100.0% | 100.0% |
| graph: all validators pass | — | 28/28 | 28/28 | 28/28 |
| graph: valid support path | — | 100.0% | 100.0% | 100.0% |

## C3 repair

- entered repair: 27 of 28; repair rounds used: {'0': 1, '1': 18, '2': 9}
- stop reasons: {'accepted': 4, 'budget_exhausted': 1, 'no_progress': 23}
- selected round (fewest findings): {'0': 16, '1': 11, '2': 1}
- findings per round: round 0: total 87, mean 3.11, zero 1/28; round 1: total 81, mean 3, zero 3/27; round 2: total 19, mean 2.11, zero 0/9
- answer changes round 0 → final (counts): {'correct_to_correct': 23, 'correct_to_wrong': 0, 'wrong_to_correct': 1, 'wrong_to_wrong_changed': 0, 'wrong_to_wrong_same': 4}
- invalid agent outputs: {'evidence': 0, 'reasoning': 0, 'verification': 0}

## Judge (same tables as the pilot report)

| | C1 | C2 | C4 | C3 |
|---|---:|---:|---:|---:|
| **explanation sentences**: supported-element rate (strict) | 73.0% | 64.2% | 67.6% | 68.0% |
| explanation sentences: lenient (incl. partial) | 77.0% | 67.2% | 71.0% | 70.7% |
| explanation sentences: `supported` | 43.4% | 36.6% | 38.6% | 38.8% |
| explanation sentences: `partially_supported` | 4.1% | 3.0% | 3.4% | 2.7% |
| explanation sentences: `not_supported` | 0.0% | 0.0% | 0.0% | 0.0% |
| explanation sentences: `question_correct` | 29.5% | 27.6% | 29.0% | 29.3% |
| explanation sentences: `question_incorrect` | 0.0% | 0.7% | 0.0% | 0.0% |
| explanation sentences: `none` | 23.0% | 32.1% | 29.0% | 29.3% |
| explanation sentences: `judge_invalid` | 0.0% | 0.0% | 0.0% | 0.0% |
| explanation sentences: items | 122 | 134 | 145 | 147 |
| **graph elements**: supported-element rate (strict) | — | 80.1% | 82.5% | 82.5% |
| graph elements: lenient (incl. partial) | — | 80.5% | 82.9% | 83.5% |
| graph elements: `supported` | — | 37.5% | 38.8% | 40.5% |
| graph elements: `partially_supported` | — | 0.4% | 0.3% | 1.0% |
| graph elements: `not_supported` | — | 0.0% | 0.0% | 0.0% |
| graph elements: `question_correct` | — | 42.6% | 43.7% | 42.1% |
| graph elements: `question_incorrect` | — | 0.7% | 0.0% | 0.0% |
| graph elements: `none` | — | 18.8% | 17.1% | 16.5% |
| graph elements: `judge_invalid` | — | 0.0% | 0.0% | 0.0% |
| graph elements: items | 0 | 272 | 286 | 309 |
| **graph relations**: supported-element rate (strict) | — | 46.2% | 50.8% | 50.0% |
| graph relations: lenient (incl. partial) | — | 57.5% | 62.6% | 62.0% |
| graph relations: `supported` | — | 43.0% | 48.1% | 47.1% |
| graph relations: `partially_supported` | — | 11.3% | 11.8% | 12.0% |
| graph relations: `not_supported` | — | 1.1% | 1.1% | 1.0% |
| graph relations: `question_correct` | — | 3.2% | 2.7% | 2.9% |
| graph relations: `question_incorrect` | — | 0.5% | 0.0% | 0.0% |
| graph relations: `none` | — | 40.9% | 36.4% | 37.0% |
| graph relations: `judge_invalid` | — | 0.0% | 0.0% | 0.0% |
| graph relations: items | 0 | 186 | 187 | 208 |
| restatement accuracy | 36/36 (100.0%) | 159/163 (97.5%) | 172/172 (100.0%) | 179/179 (100.0%) |
| path: best option = system answer | — | 28/28 (other 0, none 0) | 28/28 (other 0, none 0) | 28/28 (other 0, none 0) |
| key-finding coverage | 130/216 (60.2%) | 137/216 (63.4%) | 143/216 (66.2%) | 144/216 (66.7%) |
| judge cost attributed (USD) | 1.8059 | 5.3521 | 5.7215 | 6.1230 |

## Statistics (exploratory)

### Accuracy: exact McNemar tests

| pair | both correct | only first | only second | both wrong | p (exact, two-sided) |
|---|---:|---:|---:|---:|---:|
| C1 vs C2 | 24 | 2 | 0 | 2 | 0.500 |
| C2 vs C4 | 22 | 2 | 1 | 3 | 1.000 |
| C4 vs C3 | 23 | 0 | 1 | 4 | 1.000 |

### Question-level bootstrap (10,000 replicates, seed 20261129): estimate [95% percentile interval]

| | C1 | C2 | C4 | C3 |
|---|---:|---:|---:|---:|
| accuracy | 92.9% [82.1%, 100.0%] | 85.7% [71.4%, 96.4%] | 82.1% [67.9%, 96.4%] | 85.7% [71.4%, 96.4%] |
| coverage | 60.2% [52.6%, 67.8%] | 63.4% [58.0%, 69.2%] | 66.2% [60.0%, 73.1%] | 66.7% [60.2%, 73.8%] |
| element_lenient | — | 80.5% [74.0%, 86.5%] | 82.9% [75.9%, 89.3%] | 83.5% [76.8%, 89.7%] |
| element_strict | — | 80.1% [73.6%, 86.1%] | 82.5% [75.4%, 89.0%] | 82.5% [75.7%, 88.8%] |
| path_consistency | — | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] |
| relation_lenient | — | 57.5% [46.9%, 67.4%] | 62.6% [53.1%, 71.7%] | 62.0% [53.6%, 70.2%] |
| relation_strict | — | 46.2% [36.5%, 55.7%] | 50.8% [41.2%, 60.6%] | 50.0% [40.9%, 59.0%] |
| restatement_accuracy | 100.0% [100.0%, 100.0%] | 97.5% [94.2%, 100.0%] | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] |
| sentence_lenient | 77.0% [68.9%, 85.0%] | 67.2% [59.1%, 75.0%] | 71.0% [65.2%, 76.8%] | 70.7% [64.9%, 76.6%] |
| sentence_strict | 73.0% [64.8%, 80.8%] | 64.2% [56.3%, 72.0%] | 67.6% [60.1%, 74.8%] | 68.0% [60.8%, 75.0%] |

### Paired differences (same resampled questions)

| metric | C2 - C1 | C4 - C2 | C3 - C4 |
|---|---:|---:|---:|
| accuracy | -7.1 pp [-17.9, +0.0] | -3.6 pp [-14.3, +7.1] | +3.6 pp [+0.0, +10.7] |
| coverage | +3.2 pp [-1.4, +8.0] | +2.8 pp [-0.9, +7.3] | +0.5 pp [+0.0, +1.5] |
| element_lenient | — | +2.4 pp [-1.4, +6.2] | +0.6 pp [-1.4, +2.8] |
| element_strict | — | +2.4 pp [-1.3, +6.0] | +0.0 pp [-2.0, +2.0] |
| path_consistency | — | +0.0 pp [+0.0, +0.0] | +0.0 pp [+0.0, +0.0] |
| relation_lenient | — | +5.0 pp [-1.6, +11.8] | -0.5 pp [-3.9, +2.6] |
| relation_strict | — | +4.6 pp [-2.0, +11.4] | -0.8 pp [-4.8, +2.9] |
| restatement_accuracy | -2.5 pp [-5.8, +0.0] | +2.5 pp [+0.0, +5.8] | +0.0 pp [+0.0, +0.0] |
| sentence_lenient | -9.9 pp [-14.6, -5.3] | +3.9 pp [-1.7, +9.7] | -0.3 pp [-1.4, +0.5] |
| sentence_strict | -8.8 pp [-13.9, -3.7] | +3.4 pp [-3.0, +9.5] | +0.4 pp [-1.3, +2.7] |

## Cost (USD)

| item | USD |
|---|---:|
| system C1 (estimated from tokens) | 0.2927 |
| system C2 (estimated from tokens) | 0.8095 |
| system C3 (estimated from tokens) | 4.0684 |
| system C4 (part of C3: round-0 calls) | 1.8549 |
| judge (all calls) | 13.9693 |
| total (C1 + C2 + C3 + judge) | 19.1399 |
