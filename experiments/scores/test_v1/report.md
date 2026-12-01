# Held-out test split: results (exploratory)

28 questions. Frozen configuration `thesis-test-v1`. C4 = C3 round 0 (offline); C3 = fewest-findings selection. All statistics are **exploratory**: no correction for multiple comparisons. Reference answers do not appear in this report.

## Answers and outputs

| | C1 | C2 | C4 | C3 |
|---|---:|---:|---:|---:|
| accuracy | 24/28 (85.7%) | 22/28 (78.6%) | 25/28 (89.3%) | 25/28 (89.3%) |
| abstain | 0 | 0 | 0 | 0 |
| invalid outputs | 0 | 0 | 0 | 0 |
| missing | 0 | 0 | 0 | 0 |
| citation validity (ids in E_q) | 100.0% | 100.0% | 100.0% | 100.0% |
| grounding of sentences (question · passages · none) | Q 30.3% · P 30.3% · N 39.3% | Q 31.6% · P 28.6% · N 39.8% | Q 31.9% · P 27.8% · N 40.3% | Q 31.5% · P 28.1% · N 40.4% |
| grounding of elements (question · passages · none) | — | Q 44.5% · P 24.9% · N 30.6% | Q 45.5% · P 23.6% · N 30.9% | Q 42.6% · P 22.7% · N 34.7% |
| grounding of relations (question · passages · none) | — | Q 4.7% · P 35.2% · N 60.1% | Q 3.5% · P 32.2% · N 64.3% | Q 3.9% · P 29.3% · N 66.8% |
| question quotes verbatim | 100.0% | 100.0% | 100.0% | 100.0% |
| graph: all validators pass | — | 28/28 | 28/28 | 28/28 |
| graph: valid support path | — | 100.0% | 100.0% | 100.0% |

## C3 repair

- entered repair: 28 of 28; repair rounds used: {'1': 18, '2': 10}
- stop reasons: {'accepted': 6, 'budget_exhausted': 4, 'no_progress': 18}
- selected round (fewest findings): {'0': 13, '1': 10, '2': 5}
- findings per round: round 0: total 76, mean 2.71, zero 0/28; round 1: total 65, mean 2.32, zero 5/28; round 2: total 23, mean 2.3, zero 1/10
- answer changes round 0 → final (counts): {'correct_to_correct': 25, 'correct_to_wrong': 0, 'wrong_to_correct': 0, 'wrong_to_wrong_changed': 0, 'wrong_to_wrong_same': 3}
- invalid agent outputs: {'evidence': 0, 'reasoning': 0, 'verification': 0}

## Judge (same tables as the pilot report)

| | C1 | C2 | C4 | C3 |
|---|---:|---:|---:|---:|
| **explanation sentences**: supported-element rate (strict) | 59.0% | 57.1% | 57.6% | 58.2% |
| explanation sentences: lenient (incl. partial) | 60.7% | 60.2% | 59.7% | 59.6% |
| explanation sentences: `supported` | 28.7% | 25.6% | 25.7% | 26.7% |
| explanation sentences: `partially_supported` | 1.6% | 3.0% | 2.1% | 1.4% |
| explanation sentences: `not_supported` | 0.0% | 0.0% | 0.0% | 0.0% |
| explanation sentences: `question_correct` | 30.3% | 31.6% | 31.9% | 31.5% |
| explanation sentences: `question_incorrect` | 0.0% | 0.0% | 0.0% | 0.0% |
| explanation sentences: `none` | 39.3% | 39.8% | 40.3% | 40.4% |
| explanation sentences: `judge_invalid` | 0.0% | 0.0% | 0.0% | 0.0% |
| explanation sentences: items | 122 | 133 | 144 | 146 |
| **graph elements**: supported-element rate (strict) | — | 68.7% | 68.8% | 65.0% |
| graph elements: lenient (incl. partial) | — | 69.0% | 69.1% | 65.3% |
| graph elements: `supported` | — | 24.6% | 23.3% | 22.4% |
| graph elements: `partially_supported` | — | 0.4% | 0.3% | 0.3% |
| graph elements: `not_supported` | — | 0.0% | 0.0% | 0.0% |
| graph elements: `question_correct` | — | 44.1% | 45.5% | 42.6% |
| graph elements: `question_incorrect` | — | 0.4% | 0.0% | 0.0% |
| graph elements: `none` | — | 30.6% | 30.9% | 34.7% |
| graph elements: `judge_invalid` | — | 0.0% | 0.0% | 0.0% |
| graph elements: items | 0 | 281 | 301 | 331 |
| **graph relations**: supported-element rate (strict) | — | 34.2% | 30.2% | 28.4% |
| graph relations: lenient (incl. partial) | — | 38.3% | 35.2% | 33.2% |
| graph relations: `supported` | — | 29.5% | 26.6% | 24.5% |
| graph relations: `partially_supported` | — | 4.1% | 5.0% | 4.8% |
| graph relations: `not_supported` | — | 1.6% | 0.5% | 0.0% |
| graph relations: `question_correct` | — | 4.7% | 3.5% | 3.9% |
| graph relations: `question_incorrect` | — | 0.0% | 0.0% | 0.0% |
| graph relations: `none` | — | 60.1% | 64.3% | 66.8% |
| graph relations: `judge_invalid` | — | 0.0% | 0.0% | 0.0% |
| graph relations: items | 0 | 193 | 199 | 229 |
| restatement accuracy | 37/37 (100.0%) | 175/176 (99.4%) | 190/190 (100.0%) | 196/196 (100.0%) |
| path: best option = system answer | — | 28/28 (other 0, none 0) | 28/28 (other 0, none 0) | 28/28 (other 0, none 0) |
| key-finding coverage | 134/216 (62.0%) | 145/216 (67.1%) | 155/216 (71.8%) | 155/216 (71.8%) |
| judge cost attributed (USD) | 1.5715 | 4.5736 | 4.7214 | 4.9127 |

## Statistics (exploratory)

### Accuracy: exact McNemar tests

| pair | both correct | only first | only second | both wrong | p (exact, two-sided) |
|---|---:|---:|---:|---:|---:|
| C1 vs C2 | 22 | 2 | 0 | 4 | 0.500 |
| C2 vs C4 | 22 | 0 | 3 | 3 | 0.250 |
| C4 vs C3 | 25 | 0 | 0 | 3 | 1.000 |

### Question-level bootstrap (10,000 replicates, seed 20261129): estimate [95% percentile interval]

| | C1 | C2 | C4 | C3 |
|---|---:|---:|---:|---:|
| accuracy | 85.7% [71.4%, 96.4%] | 78.6% [64.3%, 92.9%] | 89.3% [78.5%, 100.0%] | 89.3% [78.5%, 100.0%] |
| coverage | 62.0% [54.7%, 69.3%] | 67.1% [60.6%, 73.9%] | 71.8% [65.1%, 78.8%] | 71.8% [65.1%, 78.8%] |
| element_lenient | — | 69.0% [60.9%, 77.2%] | 69.1% [61.3%, 76.6%] | 65.3% [57.8%, 72.5%] |
| element_strict | — | 68.7% [60.7%, 76.8%] | 68.8% [61.1%, 76.2%] | 65.0% [57.5%, 72.1%] |
| path_consistency | — | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] |
| relation_lenient | — | 38.3% [27.4%, 49.7%] | 35.2% [24.6%, 46.1%] | 33.2% [23.8%, 43.0%] |
| relation_strict | — | 34.2% [23.3%, 45.9%] | 30.2% [21.0%, 39.9%] | 28.4% [20.1%, 37.0%] |
| restatement_accuracy | 100.0% [100.0%, 100.0%] | 99.4% [98.2%, 100.0%] | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] |
| sentence_lenient | 60.7% [52.8%, 68.6%] | 60.2% [52.6%, 67.9%] | 59.7% [52.5%, 66.7%] | 59.6% [52.7%, 66.2%] |
| sentence_strict | 59.0% [50.9%, 67.2%] | 57.1% [50.0%, 64.7%] | 57.6% [51.0%, 64.5%] | 58.2% [51.7%, 64.8%] |

### Paired differences (same resampled questions)

| metric | C2 - C1 | C4 - C2 | C3 - C4 |
|---|---:|---:|---:|
| accuracy | -7.1 pp [-17.9, +0.0] | +10.7 pp [+0.0, +25.0] | +0.0 pp [+0.0, +0.0] |
| coverage | +5.1 pp [+1.4, +9.3] | +4.6 pp [+1.3, +8.9] | +0.0 pp [+0.0, +0.0] |
| element_lenient | — | +0.1 pp [-5.5, +5.4] | -3.8 pp [-6.8, -1.1] |
| element_strict | — | +0.1 pp [-5.2, +5.4] | -3.8 pp [-6.8, -1.1] |
| path_consistency | — | +0.0 pp [+0.0, +0.0] | +0.0 pp [+0.0, +0.0] |
| relation_lenient | — | -3.2 pp [-11.5, +4.7] | -2.0 pp [-4.9, +0.4] |
| relation_strict | — | -4.0 pp [-12.0, +3.5] | -1.8 pp [-5.6, +2.0] |
| restatement_accuracy | -0.6 pp [-1.8, +0.0] | +0.6 pp [+0.0, +1.8] | +0.0 pp [+0.0, +0.0] |
| sentence_lenient | -0.5 pp [-4.8, +3.8] | -0.4 pp [-4.2, +3.3] | -0.1 pp [-1.2, +0.8] |
| sentence_strict | -1.9 pp [-6.7, +2.8] | +0.5 pp [-4.3, +5.0] | +0.6 pp [-0.9, +2.4] |

## Cost (USD)

| item | USD |
|---|---:|
| system C1 (estimated from tokens) | 0.2972 |
| system C2 (estimated from tokens) | 0.8225 |
| system C3 (estimated from tokens) | 4.0495 |
| system C4 (part of C3: round-0 calls) | 1.8265 |
| judge (all calls) | 11.8499 |
| total (C1 + C2 + C3 + judge) | 17.0191 |
