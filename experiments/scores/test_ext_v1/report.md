# Extension split (test_ext): results (exploratory)

95 questions. Frozen configuration `thesis-test-v1.1`. C4 = C3 round 0 (offline); C3 = fewest-findings selection. All statistics are **exploratory**: no correction for multiple comparisons. Reference answers do not appear in this report.

## Answers and outputs

| | C1 | C2 | C4 | C3 |
|---|---:|---:|---:|---:|
| accuracy | 92/95 (96.8%) | 91/95 (95.8%) | 92/95 (96.8%) | 92/95 (96.8%) |
| abstain | 0 | 0 | 0 | 0 |
| invalid outputs | 0 | 0 | 0 | 0 |
| missing | 0 | 0 | 0 | 0 |
| citation validity (ids in E_q) | 100.0% | 100.0% | 100.0% | 100.0% |
| grounding of sentences (question · passages · none) | Q 31.4% · P 31.4% · N 37.2% | Q 28.3% · P 31.1% · N 40.5% | Q 32.6% · P 29.9% · N 37.5% | Q 32.4% · P 30.3% · N 37.3% |
| grounding of elements (question · passages · none) | — | Q 41.8% · P 23.3% · N 34.9% | Q 40.8% · P 24.3% · N 34.9% | Q 39.5% · P 24.7% · N 35.8% |
| grounding of relations (question · passages · none) | — | Q 1.1% · P 33.9% · N 64.9% | Q 1.4% · P 33.6% · N 65.0% | Q 2.1% · P 32.4% · N 65.5% |
| question quotes verbatim | 100.0% | 100.0% | 100.0% | 100.0% |
| graph: all validators pass | — | 94/95 | 88/95 | 92/95 |
| graph: valid support path | — | 100.0% | 96.8% | 96.8% |

## C3 repair

- entered repair: 92 of 95; repair rounds used: {'0': 3, '1': 47, '2': 45}
- stop reasons: {'accepted': 18, 'budget_exhausted': 7, 'no_progress': 70}
- selected round (fewest findings): {'0': 37, '1': 49, '2': 9}
- findings per round: round 0: total 271, mean 2.85, zero 3/95; round 1: total 192, mean 2.09, zero 13/92; round 2: total 104, mean 2.31, zero 2/45
- answer changes round 0 → final (counts): {'correct_to_correct': 92, 'correct_to_wrong': 0, 'wrong_to_correct': 0, 'wrong_to_wrong_changed': 0, 'wrong_to_wrong_same': 3}
- invalid agent outputs: {'evidence': 0, 'reasoning': 0, 'verification': 0}

## Judge (same tables as the pilot report)

| | C1 | C2 | C4 | C3 |
|---|---:|---:|---:|---:|
| **explanation sentences**: supported-element rate (strict) | 60.7% | 57.1% | 61.2% | 61.9% |
| explanation sentences: lenient (incl. partial) | 61.7% | 58.8% | 61.7% | 62.3% |
| explanation sentences: `supported` | 30.4% | 29.5% | 29.4% | 29.9% |
| explanation sentences: `partially_supported` | 1.0% | 1.6% | 0.4% | 0.4% |
| explanation sentences: `not_supported` | 0.0% | 0.0% | 0.0% | 0.0% |
| explanation sentences: `question_correct` | 30.4% | 27.6% | 31.8% | 32.0% |
| explanation sentences: `question_incorrect` | 1.0% | 0.7% | 0.8% | 0.4% |
| explanation sentences: `none` | 37.2% | 40.5% | 37.5% | 37.3% |
| explanation sentences: `judge_invalid` | 0.0% | 0.0% | 0.0% | 0.0% |
| explanation sentences: items | 392 | 427 | 472 | 475 |
| **graph elements**: supported-element rate (strict) | — | 63.7% | 63.8% | 63.0% |
| graph elements: lenient (incl. partial) | — | 64.5% | 64.4% | 63.7% |
| graph elements: `supported` | — | 22.6% | 23.7% | 23.9% |
| graph elements: `partially_supported` | — | 0.7% | 0.6% | 0.8% |
| graph elements: `not_supported` | — | 0.0% | 0.0% | 0.0% |
| graph elements: `question_correct` | — | 41.1% | 40.1% | 39.0% |
| graph elements: `question_incorrect` | — | 0.6% | 0.7% | 0.5% |
| graph elements: `none` | — | 34.9% | 34.9% | 35.8% |
| graph elements: `judge_invalid` | — | 0.0% | 0.0% | 0.0% |
| graph elements: items | 0 | 934 | 1000 | 1061 |
| **graph relations**: supported-element rate (strict) | — | 26.9% | 26.9% | 27.4% |
| graph relations: lenient (incl. partial) | — | 34.6% | 33.9% | 33.5% |
| graph relations: `supported` | — | 26.1% | 26.0% | 25.9% |
| graph relations: `partially_supported` | — | 7.7% | 7.0% | 6.1% |
| graph relations: `not_supported` | — | 0.2% | 0.6% | 0.4% |
| graph relations: `question_correct` | — | 0.8% | 0.9% | 1.6% |
| graph relations: `question_incorrect` | — | 0.3% | 0.5% | 0.6% |
| graph relations: `none` | — | 64.9% | 65.0% | 65.5% |
| graph relations: `judge_invalid` | — | 0.0% | 0.0% | 0.0% |
| graph relations: items | 0 | 613 | 646 | 707 |
| restatement accuracy | 119/123 (96.7%) | 507/518 (97.9%) | 557/571 (97.5%) | 577/588 (98.1%) |
| path: best option = system answer | — | 95/95 (other 0, none 0) | 94/95 (other 0, none 1) | 94/95 (other 0, none 1) |
| key-finding coverage | 386/734 (52.6%) | 420/734 (57.2%) | 455/734 (62.0%) | 458/734 (62.4%) |
| judge cost attributed (USD) | 5.3184 | 14.5953 | 15.5498 | 16.1655 |

## Statistics (exploratory)

### Accuracy: exact McNemar tests

| pair | both correct | only first | only second | both wrong | p (exact, two-sided) |
|---|---:|---:|---:|---:|---:|
| C1 vs C2 | 91 | 1 | 0 | 3 | 1.000 |
| C2 vs C4 | 91 | 0 | 1 | 3 | 1.000 |
| C4 vs C3 | 92 | 0 | 0 | 3 | 1.000 |

### Question-level bootstrap (10,000 replicates, seed 20261129): estimate [95% percentile interval]

| | C1 | C2 | C4 | C3 |
|---|---:|---:|---:|---:|
| accuracy | 96.8% [92.6%, 100.0%] | 95.8% [91.6%, 98.9%] | 96.8% [92.6%, 100.0%] | 96.8% [92.6%, 100.0%] |
| coverage | 52.6% [48.8%, 56.4%] | 57.2% [53.6%, 60.9%] | 62.0% [58.2%, 65.8%] | 62.4% [58.7%, 66.1%] |
| element_lenient | — | 64.5% [60.2%, 68.8%] | 64.4% [60.0%, 68.7%] | 63.7% [59.3%, 68.1%] |
| element_strict | — | 63.7% [59.6%, 68.0%] | 63.8% [59.5%, 68.1%] | 63.0% [58.6%, 67.3%] |
| path_consistency | — | 100.0% [100.0%, 100.0%] | 98.9% [96.8%, 100.0%] | 98.9% [96.8%, 100.0%] |
| relation_lenient | — | 34.6% [28.4%, 40.9%] | 33.9% [27.9%, 40.1%] | 33.5% [27.8%, 39.6%] |
| relation_strict | — | 26.9% [21.7%, 32.3%] | 26.9% [21.6%, 32.6%] | 27.4% [22.0%, 33.2%] |
| restatement_accuracy | 96.7% [93.4%, 99.2%] | 97.9% [96.5%, 99.0%] | 97.5% [96.1%, 98.8%] | 98.1% [96.9%, 99.2%] |
| sentence_lenient | 61.7% [57.6%, 65.8%] | 58.8% [54.7%, 62.9%] | 61.7% [58.0%, 65.4%] | 62.3% [58.7%, 66.0%] |
| sentence_strict | 60.7% [56.7%, 64.7%] | 57.1% [53.1%, 61.2%] | 61.2% [57.4%, 65.1%] | 61.9% [58.1%, 65.7%] |

### Paired differences (same resampled questions)

| metric | C2 - C1 | C4 - C2 | C3 - C4 |
|---|---:|---:|---:|
| accuracy | -1.1 pp [-3.2, +0.0] | +1.1 pp [+0.0, +3.2] | +0.0 pp [+0.0, +0.0] |
| coverage | +4.6 pp [+2.2, +7.2] | +4.8 pp [+2.4, +7.1] | +0.4 pp [-0.1, +1.2] |
| element_lenient | — | -0.1 pp [-2.2, +2.2] | -0.7 pp [-2.0, +0.6] |
| element_strict | — | +0.1 pp [-2.0, +2.3] | -0.8 pp [-2.2, +0.6] |
| path_consistency | — | -1.1 pp [-3.2, +0.0] | +0.0 pp [+0.0, +0.0] |
| relation_lenient | — | -0.7 pp [-3.7, +2.5] | -0.4 pp [-2.6, +1.7] |
| relation_strict | — | +0.0 pp [-2.9, +3.0] | +0.5 pp [-1.3, +2.3] |
| restatement_accuracy | +1.1 pp [-1.5, +4.2] | -0.3 pp [-1.8, +1.1] | +0.6 pp [-0.2, +1.6] |
| sentence_lenient | -3.0 pp [-5.6, -0.4] | +2.9 pp [+0.6, +5.1] | +0.7 pp [+0.1, +1.7] |
| sentence_strict | -3.6 pp [-6.4, -0.9] | +4.1 pp [+1.5, +6.8] | +0.7 pp [+0.1, +1.7] |

## Cost (USD)

| item | USD |
|---|---:|
| system C1 (estimated from tokens) | 0.9780 |
| system C2 (estimated from tokens) | 2.6772 |
| system C3 (estimated from tokens) | 13.6941 |
| system C4 (part of C3: round-0 calls) | 5.9367 |
| judge (all calls) | 39.4827 |
| total (C1 + C2 + C3 + judge) | 56.8320 |
