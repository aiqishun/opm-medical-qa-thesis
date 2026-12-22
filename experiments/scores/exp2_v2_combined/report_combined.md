# Original and extension questions combined (exploratory)

123 questions = 28 (test, `thesis-test-v2`) + 95 (test_ext, `thesis-test-v2`). Both splits used the same model settings, prompts and schemas (checked). C4 = C3 round 0 (offline); C3 = fewest-findings selection. All statistics are **exploratory**: no correction for multiple comparisons. Reference answers do not appear in this report. The answers-and-outputs, C3 repair, judge and cost sections add up the counts of the two splits' recorded outputs.

## Answers and outputs

| | C1 | C2 | C4 | C3 |
|---|---:|---:|---:|---:|
| accuracy | 118/123 (95.9%) | 116/123 (94.3%) | 114/123 (92.7%) | 114/123 (92.7%) |
| abstain | 0 | 0 | 0 | 1 |
| invalid outputs | 0 | 0 | 0 | 0 |
| missing | 0 | 0 | 0 | 0 |
| citation validity (ids in E_q) | 100.0% | 100.0% | 100.0% | 100.0% |
| grounding of sentences (question · passages · none) | Q 28.9% · P 47.6% · N 23.5% | Q 29.2% · P 42.8% · N 28.0% | Q 30.6% · P 41.3% · N 28.2% | Q 30.4% · P 41.1% · N 28.5% |
| grounding of elements (question · passages · none) | — | Q 42.7% · P 39.8% · N 17.5% | Q 43.0% · P 39.3% · N 17.7% | Q 41.7% · P 40.3% · N 18.1% |
| grounding of relations (question · passages · none) | — | Q 2.0% · P 61.4% · N 36.6% | Q 2.3% · P 61.1% · N 36.6% | Q 3.3% · P 59.3% · N 37.5% |
| question quotes verbatim | 100.0% | 100.0% | 100.0% | 100.0% |
| graph: all validators pass | — | 123/123 | 122/123 | 122/123 |
| graph: valid support path | — | 100.0% | 100.0% | 100.0% |

## C3 repair

- entered repair: 114 of 123; repair rounds used: {'0': 9, '1': 58, '2': 56}
- stop reasons: {'accepted': 23, 'budget_exhausted': 7, 'no_progress': 93}
- selected round (fewest findings): {'0': 57, '1': 55, '2': 11}
- findings per round: round 0: total 379, mean 3.08, zero 9/123; round 1: total 294, mean 2.58, zero 10/114; round 2: total 151, mean 2.7, zero 4/56
- answer changes round 0 → final (counts): {'correct_to_correct': 113, 'correct_to_wrong': 1, 'wrong_to_correct': 1, 'wrong_to_wrong_changed': 0, 'wrong_to_wrong_same': 8}
- invalid agent outputs: {'evidence': 0, 'reasoning': 0, 'verification': 0}

## Judge (same tables as the pilot report)

| | C1 | C2 | C4 | C3 |
|---|---:|---:|---:|---:|
| **explanation sentences**: supported-element rate (strict) | 71.3% | 67.6% | 70.1% | 70.1% |
| explanation sentences: lenient (incl. partial) | 75.9% | 70.8% | 71.7% | 71.4% |
| explanation sentences: `supported` | 43.0% | 39.6% | 39.7% | 39.9% |
| explanation sentences: `partially_supported` | 4.6% | 3.2% | 1.6% | 1.3% |
| explanation sentences: `not_supported` | 0.0% | 0.0% | 0.0% | 0.0% |
| explanation sentences: `question_correct` | 28.3% | 28.0% | 30.4% | 30.2% |
| explanation sentences: `question_incorrect` | 0.6% | 1.2% | 0.2% | 0.2% |
| explanation sentences: `none` | 23.5% | 28.0% | 28.2% | 28.5% |
| explanation sentences: `judge_invalid` | 0.0% | 0.0% | 0.0% | 0.0% |
| explanation sentences: items | 519 | 561 | 625 | 632 |
| **graph elements**: supported-element rate (strict) | — | 80.9% | 81.4% | 80.8% |
| graph elements: lenient (incl. partial) | — | 81.9% | 81.9% | 81.6% |
| graph elements: `supported` | — | 38.8% | 38.8% | 39.5% |
| graph elements: `partially_supported` | — | 1.0% | 0.5% | 0.8% |
| graph elements: `not_supported` | — | 0.0% | 0.0% | 0.0% |
| graph elements: `question_correct` | — | 42.1% | 42.5% | 41.3% |
| graph elements: `question_incorrect` | — | 0.6% | 0.5% | 0.4% |
| graph elements: `none` | — | 17.5% | 17.7% | 18.1% |
| graph elements: `judge_invalid` | — | 0.0% | 0.0% | 0.0% |
| graph elements: items | 0 | 1216 | 1246 | 1329 |
| **graph relations**: supported-element rate (strict) | — | 50.9% | 51.9% | 52.3% |
| graph relations: lenient (incl. partial) | — | 62.1% | 62.5% | 61.4% |
| graph relations: `supported` | — | 49.4% | 50.1% | 49.7% |
| graph relations: `partially_supported` | — | 11.2% | 10.6% | 9.1% |
| graph relations: `not_supported` | — | 0.7% | 0.5% | 0.4% |
| graph relations: `question_correct` | — | 1.5% | 1.8% | 2.6% |
| graph relations: `question_incorrect` | — | 0.5% | 0.5% | 0.7% |
| graph relations: `none` | — | 36.6% | 36.6% | 37.5% |
| graph relations: `judge_invalid` | — | 0.0% | 0.0% | 0.0% |
| graph relations: items | 0 | 803 | 815 | 891 |
| restatement accuracy | 147/150 (98.0%) | 681/699 (97.4%) | 736/746 (98.7%) | 764/775 (98.6%) |
| path: best option = system answer | — | 123/123 (other 0, none 0) | 123/123 (other 0, none 0) | 122/122 (other 0, none 0) |
| key-finding coverage | 501/950 (52.7%) | 539/950 (56.7%) | 593/950 (62.4%) | 596/950 (62.7%) |
| judge cost attributed (USD) | 7.9125 | 24.3168 | 25.0011 | 26.1852 |

## Estimates by split

The questions of `test` come from the source test partition and those of `test_ext` from the source training partition, so these are also the results by source partition.

| metric | questions | C1 | C2 | C4 | C3 |
|---|---|---:|---:|---:|---:|
| accuracy | test | 92.9% | 85.7% | 82.1% | 85.7% |
| accuracy | test_ext | 96.8% | 96.8% | 95.8% | 94.7% |
| accuracy | **combined** | 95.9% | 94.3% | 92.7% | 92.7% |
| coverage | test | 60.2% | 63.4% | 66.2% | 66.7% |
| coverage | test_ext | 50.5% | 54.8% | 61.3% | 61.6% |
| coverage | **combined** | 52.7% | 56.7% | 62.4% | 62.7% |
| element_lenient | test | — | 80.5% | 82.9% | 83.5% |
| element_lenient | test_ext | — | 82.3% | 81.6% | 81.0% |
| element_lenient | **combined** | — | 81.9% | 81.9% | 81.6% |
| element_strict | test | — | 80.1% | 82.5% | 82.5% |
| element_strict | test_ext | — | 81.1% | 81.0% | 80.3% |
| element_strict | **combined** | — | 80.9% | 81.4% | 80.8% |
| path_consistency | test | — | 100.0% | 100.0% | 100.0% |
| path_consistency | test_ext | — | 100.0% | 100.0% | 100.0% |
| path_consistency | **combined** | — | 100.0% | 100.0% | 100.0% |
| relation_lenient | test | — | 57.5% | 62.6% | 62.0% |
| relation_lenient | test_ext | — | 63.5% | 62.4% | 61.2% |
| relation_lenient | **combined** | — | 62.1% | 62.5% | 61.4% |
| relation_strict | test | — | 46.2% | 50.8% | 50.0% |
| relation_strict | test_ext | — | 52.4% | 52.2% | 53.0% |
| relation_strict | **combined** | — | 50.9% | 51.9% | 52.3% |
| restatement_accuracy | test | 100.0% | 97.5% | 100.0% | 100.0% |
| restatement_accuracy | test_ext | 97.4% | 97.4% | 98.3% | 98.2% |
| restatement_accuracy | **combined** | 98.0% | 97.4% | 98.7% | 98.6% |
| sentence_lenient | test | 77.0% | 67.2% | 71.0% | 70.7% |
| sentence_lenient | test_ext | 75.6% | 71.9% | 71.9% | 71.5% |
| sentence_lenient | **combined** | 75.9% | 70.8% | 71.7% | 71.4% |
| sentence_strict | test | 73.0% | 64.2% | 67.6% | 68.0% |
| sentence_strict | test_ext | 70.8% | 68.6% | 70.8% | 70.7% |
| sentence_strict | **combined** | 71.3% | 67.6% | 70.1% | 70.1% |

## Statistics (exploratory)

### Accuracy: exact McNemar tests

| pair | both correct | only first | only second | both wrong | p (exact, two-sided) |
|---|---:|---:|---:|---:|---:|
| C1 vs C2 | 116 | 2 | 0 | 5 | 0.500 |
| C2 vs C4 | 113 | 3 | 1 | 6 | 0.625 |
| C4 vs C3 | 113 | 1 | 1 | 8 | 1.000 |

### Question-level bootstrap (10,000 replicates, seed 20261129): estimate [95% percentile interval]

| | C1 | C2 | C4 | C3 |
|---|---:|---:|---:|---:|
| accuracy | 95.9% [91.9%, 99.2%] | 94.3% [90.2%, 98.4%] | 92.7% [87.8%, 96.7%] | 92.7% [87.8%, 96.7%] |
| coverage | 52.7% [49.4%, 56.2%] | 56.7% [53.6%, 59.8%] | 62.4% [59.3%, 65.7%] | 62.7% [59.6%, 66.0%] |
| element_lenient | — | 81.9% [79.0%, 84.7%] | 81.9% [78.8%, 84.8%] | 81.6% [78.6%, 84.5%] |
| element_strict | — | 80.9% [77.9%, 83.9%] | 81.4% [78.2%, 84.4%] | 80.8% [77.6%, 83.9%] |
| path_consistency | — | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] |
| relation_lenient | — | 62.1% [57.1%, 67.0%] | 62.5% [57.7%, 67.0%] | 61.4% [56.8%, 65.8%] |
| relation_strict | — | 50.9% [45.9%, 55.8%] | 51.9% [47.2%, 56.5%] | 52.3% [47.6%, 56.8%] |
| restatement_accuracy | 98.0% [95.4%, 100.0%] | 97.4% [96.2%, 98.6%] | 98.7% [97.7%, 99.5%] | 98.6% [97.7%, 99.4%] |
| sentence_lenient | 75.9% [72.3%, 79.4%] | 70.8% [67.0%, 74.5%] | 71.7% [68.7%, 74.7%] | 71.4% [68.4%, 74.3%] |
| sentence_strict | 71.3% [67.6%, 74.9%] | 67.6% [63.7%, 71.4%] | 70.1% [66.8%, 73.2%] | 70.1% [66.9%, 73.2%] |

### Paired differences (same resampled questions)

| metric | C2 - C1 | C4 - C2 | C3 - C4 |
|---|---:|---:|---:|
| accuracy | -1.6 pp [-4.1, +0.0] | -1.6 pp [-4.9, +1.6] | +0.0 pp [-2.4, +2.4] |
| coverage | +4.0 pp [+1.7, +6.4] | +5.7 pp [+3.8, +7.7] | +0.3 pp [+0.0, +0.7] |
| element_lenient | — | -0.0 pp [-1.9, +1.7] | -0.3 pp [-1.4, +0.9] |
| element_strict | — | +0.5 pp [-1.4, +2.2] | -0.6 pp [-1.6, +0.5] |
| path_consistency | — | +0.0 pp [+0.0, +0.0] | +0.0 pp [+0.0, +0.0] |
| relation_lenient | — | +0.3 pp [-2.6, +3.2] | -1.1 pp [-3.0, +1.0] |
| relation_strict | — | +1.0 pp [-2.4, +4.4] | +0.4 pp [-1.7, +2.4] |
| restatement_accuracy | -0.6 pp [-2.7, +2.0] | +1.2 pp [+0.3, +2.3] | -0.1 pp [-0.5, +0.3] |
| sentence_lenient | -5.1 pp [-7.5, -2.8] | +0.9 pp [-1.5, +3.4] | -0.3 pp [-0.8, +0.1] |
| sentence_strict | -3.7 pp [-6.4, -1.0] | +2.5 pp [-0.0, +5.1] | +0.0 pp [-0.5, +0.6] |

## Cost (USD)

| item | USD |
|---|---:|
| system C1 (estimated from tokens) | 1.2686 |
| system C2 (estimated from tokens) | 3.5250 |
| system C3 (estimated from tokens) | 18.1078 |
| system C4 (part of C3: round-0 calls) | 8.0724 |
| judge (all calls) | 62.9682 |
| total (C1 + C2 + C3 + judge) | 85.8696 |
