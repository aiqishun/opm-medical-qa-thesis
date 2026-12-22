# Manual check of the relevance judge: the author against the judge (60 pilot pairs)

Judge run `20261210T072842Z_relevance_pilot_9e36ec8`; key `experiments/manual_eval_keys/retrieval_relevance_check_20261210T072842Z_relevance_pilot_9e36ec8.json`; filled sheet sha256 `201191d221291b67d8fce820acae5e6d07586bde3eae882319ed7d94a8f6cc7b` (not committed: contains textbook passage text). Measures and reading rules: `docs/decisions/2026-12-09_retrieval_v2_development.md`, 2026-12-10 17:40 and 18:00 JST; how the author labelled the sheet: the entry recorded there before this run. In every table the rows are the author and the columns the judge.

## Summary

| Judgment | n | Raw agreement | Cohen's κ (unweighted) |
|---|---:|---:|---:|
| `label`, three classes | 60 | 78.3% (47/60) | 0.671 |
| `label`, mechanism against the other two | 60 | 85.0% (51/60) | 0.682 |
| `supports_options`, identical sets | 60 | 96.7% (58/60) | – |
| `supports_options`, one yes/no judgment per option | 240 | 99.2% (238/240) | 0.853 |

## `label`, three classes

| author \ judge | mechanism | topical | irrelevant | total |
|---|---:|---:|---:|---:|
| mechanism | 17 | 0 | 0 | 17 |
| topical | 9 | 18 | 0 | 27 |
| irrelevant | 0 | 4 | 12 | 16 |
| total | 26 | 22 | 12 | 60 |

## `label`, mechanism against the other two

| author \ judge | mechanism | other | total |
|---|---:|---:|---:|
| mechanism | 17 | 0 | 17 |
| other | 9 | 34 | 43 |
| total | 26 | 34 | 60 |

## `supports_options`

(a) The two sets are identical in 58 of 60 pairs; in 52 of these both are empty.

(b) 240 yes/no judgments, "the passage supports this option as the answer":

| author \ judge | yes | no | total |
|---|---:|---:|---:|
| yes | 6 | 0 | 6 |
| no | 2 | 232 | 234 |
| total | 8 | 232 | 240 |

"Yes": author 6, judge 8, both 6, at least one side 8.

**Threshold** (18:00 JST): 8 judgments are "yes" on at least one side; the minimum is 10. **The manual check gives too little ground to validate this diagnostic: the agreement on supports_options, and correct-option and distractor evidence@10, are exploratory only.**

## Disagreements

The direction is a description, not a measure of agreement. More lenient: the higher label (mechanism > topical > irrelevant), or more letters.

- `label`, number of pairs: the judge is higher 13, the author is higher 0.
  - author topical, judge mechanism: 9
  - author irrelevant, judge topical: 4
- `supports_options`, number of pairs: the judge lists more letters 2, the author lists more 0, each lists a letter that the other does not 0.

| row | label: author | label: judge | supports_options: author | supports_options: judge |
|---|---|---|---|---|
| R02 | topical | mechanism | – | – |
| R05 | topical | mechanism | – | C |
| R15 | irrelevant | topical | – | – |
| R17 | topical | mechanism | – | – |
| R19 | topical | mechanism | – | – |
| R21 | topical | mechanism | – | – |
| R26 | topical | mechanism | – | – |
| R35 | irrelevant | topical | – | – |
| R43 | topical | mechanism | – | A |
| R45 | topical | mechanism | – | – |
| R53 | irrelevant | topical | – | – |
| R57 | irrelevant | topical | – | – |
| R59 | topical | mechanism | – | – |
