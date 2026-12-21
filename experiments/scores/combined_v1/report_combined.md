# Original and extension questions combined (exploratory)

123 questions = 28 (test, `thesis-test-v1`) + 95 (test_ext, `thesis-test-v1.1`). Both splits used the same model settings, prompts and schemas (checked). C4 = C3 round 0 (offline); C3 = fewest-findings selection. All statistics are **exploratory**: no correction for multiple comparisons. Reference answers do not appear in this report. The answers-and-outputs, C3 repair, judge and cost sections add up the counts of the two splits' recorded outputs.

## Answers and outputs

| | C1 | C2 | C4 | C3 |
|---|---:|---:|---:|---:|
| accuracy | 116/123 (94.3%) | 113/123 (91.9%) | 117/123 (95.1%) | 117/123 (95.1%) |
| abstain | 0 | 0 | 0 | 0 |
| invalid outputs | 0 | 0 | 0 | 0 |
| missing | 0 | 0 | 0 | 0 |
| citation validity (ids in E_q) | 100.0% | 100.0% | 100.0% | 100.0% |
| grounding of sentences (question · passages · none) | Q 31.1% · P 31.1% · N 37.7% | Q 29.1% · P 30.5% · N 40.4% | Q 32.5% · P 29.4% · N 38.1% | Q 32.2% · P 29.8% · N 38.0% |
| grounding of elements (question · passages · none) | — | Q 42.4% · P 23.7% · N 33.9% | Q 41.9% · P 24.1% · N 34.0% | Q 40.2% · P 24.2% · N 35.6% |
| grounding of relations (question · passages · none) | — | Q 2.0% · P 34.2% · N 63.8% | Q 1.9% · P 33.3% · N 64.9% | Q 2.6% · P 31.6% · N 65.8% |
| question quotes verbatim | 100.0% | 100.0% | 100.0% | 100.0% |
| graph: all validators pass | — | 122/123 | 116/123 | 120/123 |
| graph: valid support path | — | 100.0% | 97.6% | 97.6% |

## C3 repair

- entered repair: 120 of 123; repair rounds used: {'0': 3, '1': 65, '2': 55}
- stop reasons: {'accepted': 24, 'budget_exhausted': 11, 'no_progress': 88}
- selected round (fewest findings): {'0': 50, '1': 59, '2': 14}
- findings per round: round 0: total 347, mean 2.82, zero 3/123; round 1: total 257, mean 2.14, zero 18/120; round 2: total 127, mean 2.31, zero 3/55
- answer changes round 0 → final (counts): {'correct_to_correct': 117, 'correct_to_wrong': 0, 'wrong_to_correct': 0, 'wrong_to_wrong_changed': 0, 'wrong_to_wrong_same': 6}
- invalid agent outputs: {'evidence': 0, 'reasoning': 0, 'verification': 0}

## Judge (same tables as the pilot report)

| | C1 | C2 | C4 | C3 |
|---|---:|---:|---:|---:|
| **explanation sentences**: supported-element rate (strict) | 60.3% | 57.1% | 60.4% | 61.0% |
| explanation sentences: lenient (incl. partial) | 61.5% | 59.1% | 61.2% | 61.7% |
| explanation sentences: `supported` | 30.0% | 28.6% | 28.6% | 29.1% |
| explanation sentences: `partially_supported` | 1.2% | 2.0% | 0.8% | 0.6% |
| explanation sentences: `not_supported` | 0.0% | 0.0% | 0.0% | 0.0% |
| explanation sentences: `question_correct` | 30.4% | 28.6% | 31.8% | 31.9% |
| explanation sentences: `question_incorrect` | 0.8% | 0.5% | 0.6% | 0.3% |
| explanation sentences: `none` | 37.7% | 40.4% | 38.1% | 38.0% |
| explanation sentences: `judge_invalid` | 0.0% | 0.0% | 0.0% | 0.0% |
| explanation sentences: items | 514 | 560 | 616 | 621 |
| **graph elements**: supported-element rate (strict) | — | 64.9% | 65.0% | 63.4% |
| graph elements: lenient (incl. partial) | — | 65.5% | 65.5% | 64.1% |
| graph elements: `supported` | — | 23.0% | 23.6% | 23.6% |
| graph elements: `partially_supported` | — | 0.7% | 0.5% | 0.6% |
| graph elements: `not_supported` | — | 0.0% | 0.0% | 0.0% |
| graph elements: `question_correct` | — | 41.8% | 41.4% | 39.9% |
| graph elements: `question_incorrect` | — | 0.6% | 0.5% | 0.4% |
| graph elements: `none` | — | 33.9% | 34.0% | 35.6% |
| graph elements: `judge_invalid` | — | 0.0% | 0.0% | 0.0% |
| graph elements: items | 0 | 1215 | 1301 | 1392 |
| **graph relations**: supported-element rate (strict) | — | 28.7% | 27.7% | 27.7% |
| graph relations: lenient (incl. partial) | — | 35.5% | 34.2% | 33.4% |
| graph relations: `supported` | — | 26.9% | 26.2% | 25.5% |
| graph relations: `partially_supported` | — | 6.8% | 6.5% | 5.8% |
| graph relations: `not_supported` | — | 0.5% | 0.6% | 0.3% |
| graph relations: `question_correct` | — | 1.7% | 1.5% | 2.1% |
| graph relations: `question_incorrect` | — | 0.2% | 0.4% | 0.4% |
| graph relations: `none` | — | 63.8% | 64.9% | 65.8% |
| graph relations: `judge_invalid` | — | 0.0% | 0.0% | 0.0% |
| graph relations: items | 0 | 806 | 845 | 936 |
| restatement accuracy | 156/160 (97.5%) | 682/694 (98.3%) | 747/761 (98.2%) | 773/784 (98.6%) |
| path: best option = system answer | — | 123/123 (other 0, none 0) | 122/123 (other 0, none 1) | 122/123 (other 0, none 1) |
| key-finding coverage | 520/950 (54.7%) | 565/950 (59.5%) | 610/950 (64.2%) | 613/950 (64.5%) |
| judge cost attributed (USD) | 6.8899 | 19.1689 | 20.2712 | 21.0782 |

## Estimates by split

The questions of `test` come from the source test partition and those of `test_ext` from the source training partition, so these are also the results by source partition.

| metric | questions | C1 | C2 | C4 | C3 |
|---|---|---:|---:|---:|---:|
| accuracy | test | 85.7% | 78.6% | 89.3% | 89.3% |
| accuracy | test_ext | 96.8% | 95.8% | 96.8% | 96.8% |
| accuracy | **combined** | 94.3% | 91.9% | 95.1% | 95.1% |
| coverage | test | 62.0% | 67.1% | 71.8% | 71.8% |
| coverage | test_ext | 52.6% | 57.2% | 62.0% | 62.4% |
| coverage | **combined** | 54.7% | 59.5% | 64.2% | 64.5% |
| element_lenient | test | — | 69.0% | 69.1% | 65.3% |
| element_lenient | test_ext | — | 64.5% | 64.4% | 63.7% |
| element_lenient | **combined** | — | 65.5% | 65.5% | 64.1% |
| element_strict | test | — | 68.7% | 68.8% | 65.0% |
| element_strict | test_ext | — | 63.7% | 63.8% | 63.0% |
| element_strict | **combined** | — | 64.9% | 65.0% | 63.4% |
| path_consistency | test | — | 100.0% | 100.0% | 100.0% |
| path_consistency | test_ext | — | 100.0% | 98.9% | 98.9% |
| path_consistency | **combined** | — | 100.0% | 99.2% | 99.2% |
| relation_lenient | test | — | 38.3% | 35.2% | 33.2% |
| relation_lenient | test_ext | — | 34.6% | 33.9% | 33.5% |
| relation_lenient | **combined** | — | 35.5% | 34.2% | 33.4% |
| relation_strict | test | — | 34.2% | 30.2% | 28.4% |
| relation_strict | test_ext | — | 26.9% | 26.9% | 27.4% |
| relation_strict | **combined** | — | 28.7% | 27.7% | 27.7% |
| restatement_accuracy | test | 100.0% | 99.4% | 100.0% | 100.0% |
| restatement_accuracy | test_ext | 96.7% | 97.9% | 97.5% | 98.1% |
| restatement_accuracy | **combined** | 97.5% | 98.3% | 98.2% | 98.6% |
| sentence_lenient | test | 60.7% | 60.2% | 59.7% | 59.6% |
| sentence_lenient | test_ext | 61.7% | 58.8% | 61.7% | 62.3% |
| sentence_lenient | **combined** | 61.5% | 59.1% | 61.2% | 61.7% |
| sentence_strict | test | 59.0% | 57.1% | 57.6% | 58.2% |
| sentence_strict | test_ext | 60.7% | 57.1% | 61.2% | 61.9% |
| sentence_strict | **combined** | 60.3% | 57.1% | 60.4% | 61.0% |

## Statistics (exploratory)

### Accuracy: exact McNemar tests

| pair | both correct | only first | only second | both wrong | p (exact, two-sided) |
|---|---:|---:|---:|---:|---:|
| C1 vs C2 | 113 | 3 | 0 | 7 | 0.250 |
| C2 vs C4 | 113 | 0 | 4 | 6 | 0.125 |
| C4 vs C3 | 117 | 0 | 0 | 6 | 1.000 |

### Question-level bootstrap (10,000 replicates, seed 20261129): estimate [95% percentile interval]

| | C1 | C2 | C4 | C3 |
|---|---:|---:|---:|---:|
| accuracy | 94.3% [90.2%, 97.6%] | 91.9% [87.0%, 96.7%] | 95.1% [91.1%, 98.4%] | 95.1% [91.1%, 98.4%] |
| coverage | 54.7% [51.3%, 58.3%] | 59.5% [56.2%, 62.8%] | 64.2% [60.8%, 67.7%] | 64.5% [61.1%, 68.0%] |
| element_lenient | — | 65.5% [61.6%, 69.3%] | 65.5% [61.7%, 69.2%] | 64.1% [60.3%, 67.8%] |
| element_strict | — | 64.9% [61.1%, 68.5%] | 65.0% [61.2%, 68.6%] | 63.4% [59.7%, 67.2%] |
| path_consistency | — | 100.0% [100.0%, 100.0%] | 99.2% [97.6%, 100.0%] | 99.2% [97.6%, 100.0%] |
| relation_lenient | — | 35.5% [30.0%, 41.0%] | 34.2% [29.0%, 39.6%] | 33.4% [28.5%, 38.7%] |
| relation_strict | — | 28.7% [23.8%, 33.6%] | 27.7% [22.9%, 32.6%] | 27.7% [23.0%, 32.5%] |
| restatement_accuracy | 97.5% [94.9%, 99.4%] | 98.3% [97.2%, 99.2%] | 98.2% [97.0%, 99.1%] | 98.6% [97.7%, 99.4%] |
| sentence_lenient | 61.5% [57.8%, 65.2%] | 59.1% [55.5%, 62.8%] | 61.2% [57.9%, 64.5%] | 61.7% [58.5%, 65.0%] |
| sentence_strict | 60.3% [56.7%, 64.0%] | 57.1% [53.6%, 60.7%] | 60.4% [57.1%, 63.8%] | 61.0% [57.8%, 64.3%] |

### Paired differences (same resampled questions)

| metric | C2 - C1 | C4 - C2 | C3 - C4 |
|---|---:|---:|---:|
| accuracy | -2.4 pp [-5.7, +0.0] | +3.3 pp [+0.8, +6.5] | +0.0 pp [+0.0, +0.0] |
| coverage | +4.7 pp [+2.7, +6.9] | +4.7 pp [+2.8, +6.8] | +0.3 pp [-0.1, +0.9] |
| element_lenient | — | -0.0 pp [-2.1, +2.1] | -1.4 pp [-2.7, -0.2] |
| element_strict | — | +0.1 pp [-1.9, +2.2] | -1.5 pp [-2.8, -0.2] |
| path_consistency | — | -0.8 pp [-2.4, +0.0] | +0.0 pp [+0.0, +0.0] |
| relation_lenient | — | -1.3 pp [-4.4, +1.9] | -0.8 pp [-2.6, +0.9] |
| relation_strict | — | -1.0 pp [-4.0, +2.0] | -0.0 pp [-1.7, +1.6] |
| restatement_accuracy | +0.8 pp [-1.3, +3.1] | -0.1 pp [-1.3, +1.0] | +0.4 pp [-0.2, +1.2] |
| sentence_lenient | -2.4 pp [-4.6, -0.1] | +2.1 pp [+0.1, +4.0] | +0.5 pp [-0.1, +1.3] |
| sentence_strict | -3.2 pp [-5.6, -0.8] | +3.2 pp [+0.9, +5.6] | +0.6 pp [-0.0, +1.5] |

## Cost (USD)

| item | USD |
|---|---:|
| system C1 (estimated from tokens) | 1.2752 |
| system C2 (estimated from tokens) | 3.4997 |
| system C3 (estimated from tokens) | 17.7436 |
| system C4 (part of C3: round-0 calls) | 7.7632 |
| judge (all calls) | 51.3326 |
| total (C1 + C2 + C3 + judge) | 73.8511 |
