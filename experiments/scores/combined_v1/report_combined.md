# Original and extension questions combined (exploratory)

123 questions = 28 (test, `thesis-test-v1`) + 95 (test_ext, `thesis-test-v1.1`). Both splits used the same model settings, prompts and schemas (checked). C4 = C3 round 0 (offline); C3 = fewest-findings selection. All statistics are **exploratory**: no correction for multiple comparisons. Reference answers do not appear in this report.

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
