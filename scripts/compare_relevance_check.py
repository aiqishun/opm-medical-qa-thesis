#!/usr/bin/env python3
"""Retrieval v2: the manual check of the relevance judge, the author's labels against the judge's.

    python3 scripts/compare_relevance_check.py experiments/retrieval_relevance/<run_id> --check-only
    python3 scripts/compare_relevance_check.py experiments/retrieval_relevance/<run_id> --sheet-sha256 <sha256>

The measures, the reading rules and the threshold were fixed before the author labelled the sheet, in
docs/decisions/2026-12-09_retrieval_v2_development.md (2026-12-10 17:40 JST; the threshold: 18:00 JST).

First the sheet is checked. Any problem stops the script; it names the rows and writes nothing. The sheet is
only read, never changed.
- The judge run is the one in the committed key (sha256 of its manifest and its pairs).
- The sheet is no longer the blank original of the key. For the comparison it must have the sha256 given with
  ``--sheet-sha256``, the one in the decision record, and the working tree must be clean.
- The rows, their ids and their order are those of the key. The question, the options and the passage of a row,
  rendered into the judge's user prompt, must give the sha256 in the judgment of the key's pair: the row shows
  exactly what the judge saw for that pair. So no question file and no passage file is read.
- ``label`` is one of the three labels. ``supports_options`` holds the letters A-D, separated by commas or
  spaces, case ignored, read as a set; an empty cell is the empty set. Any other content is a problem that only
  the author can resolve.

Then the comparison (``--check-only`` stops before it and shows no count of labels):
- ``label``: raw agreement and Cohen's kappa (unweighted), for the three classes and for mechanism against the
  other two, each with its table of counts;
- ``supports_options``: (a) the share of the pairs in which the two sets are identical (two empty sets are);
  (b) one yes/no judgment per pair and option: the 2 x 2 table, raw agreement, kappa and the "yes" of each side;
- kappa is undefined when the expected agreement is 1, that is, when both sides use one and the same category
  throughout. If only one side uses a single category, the formula gives 0, and a note says why;
- if fewer than THRESHOLD judgments are "yes" on at least one side, the manual check gives too little ground to
  validate the diagnostic, and it is exploratory only.
The direction of the disagreements is reported as a description, not as a measure of agreement.

Outputs, written once to experiments/retrieval_relevance_check/<run_id>/: ``agreement.json`` and
``agreement.md`` (aggregate results; the .md also lists the rows that differ) and ``pairs.json`` (per pair: the
row, the two ids, and the label and supports_options of each side). They hold no question stem, option text,
passage, judge's reason or note. The notes column is not used.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from agents.base import PromptFile  # noqa: E402
from evidence import relevance  # noqa: E402
from experiment.records import git_info, sha256_bytes, sha256_file, sha256_text, write_once_json  # noqa: E402
from manual_agreement import _f, _matrix_md  # noqa: E402
from manual_agreement import agreement as count_agreement  # noqa: E402

RECORD = "docs/decisions/2026-12-09_retrieval_v2_development.md"
KEY_DIR = ROOT / "experiments/manual_eval_keys"
OUT_ROOT = ROOT / "experiments/retrieval_relevance_check"
SHOWN = ("question", "options", "passage")  # the columns that repeat the judge's input
LETTERS = ("A", "B", "C", "D")
MECHANISM = "mechanism"
TWO_CLASSES = (MECHANISM, "other")
YES_NO = ("yes", "no")
RANK = {label: rank for rank, label in enumerate(relevance.LABELS)}  # mechanism 0, topical 1, irrelevant 2
THRESHOLD = 10  # "yes" judgments on at least one side (2026-12-10 18:00 JST)
DIAGNOSTICS = "the agreement on supports_options, and correct-option and distractor evidence@10,"


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def read_label(cell: Any) -> str:
    if cell not in relevance.LABELS:
        raise ValueError(f"label {cell!r} is not one of {', '.join(relevance.LABELS)}")
    return cell


def read_options(cell: Any) -> list[str]:
    """The letters of a ``supports_options`` cell, as a sorted set; any other content raises ValueError."""
    if cell is None:
        return []
    letters = [part.upper() for part in re.split("[, ]+", cell) if part] if isinstance(cell, str) else [cell]
    if any(letter not in LETTERS for letter in letters):
        raise ValueError(f"supports_options {cell!r} is not a list of the letters A-D separated by commas or spaces")
    return sorted(set(letters))


def read_sheet(content: bytes, key: Mapping[str, Any], judged: Mapping[tuple[str, str], Mapping[str, Any]],
               user_prompt: PromptFile) -> tuple[list[dict[str, Any]], list[str]]:
    """The pairs with both sides' answers, in the order of the key, and the problems found.

    A problem names the row; of the sheet's text it shows only a wrong label or supports_options cell.
    """
    from openpyxl import load_workbook

    workbook = load_workbook(io.BytesIO(content))
    if "pairs" not in workbook.sheetnames:
        return [], ['the workbook has no sheet "pairs"']
    cells = [list(row) for row in workbook["pairs"].iter_rows(values_only=True)]
    while cells and all(value is None for value in cells[-1]):
        cells.pop()
    columns = key["sheet"]["columns"]
    if not cells or cells[0][:len(columns)] != columns:
        return [], ["the column names differ from the key's"]
    problems = [f"line {line}: content outside the {len(columns)} columns" for line, row in enumerate(cells, 1)
                if any(value is not None for value in row[len(columns):])]
    if [row[0] for row in cells[1:]] != [row["row"] for row in key["rows"]]:
        return [], problems + [f"the row ids or their order differ from the key's ({len(cells) - 1} rows in the "
                               f"sheet, {len(key['rows'])} in the key)"]
    rows = []
    for expected, values in zip(key["rows"], cells[1:]):
        cell = dict(zip(columns, values))
        judgment = judged[(expected["question_id"], expected["passage_id"])]
        shown = user_prompt.render({name: str(cell[name]) for name in SHOWN})
        if sha256_text(shown) != judgment["rendered_prompt_sha256"]["user"]:
            problems.append(f"{expected['row']}: the question, the options or the passage is not what the judge saw "
                            "for the key's pair")
        author: dict[str, Any] = {}
        for name, read in (("label", read_label), ("supports_options", read_options)):
            try:
                author[name] = read(cell[name])
            except ValueError as error:
                problems.append(f"{expected['row']}: {error}")
        judge = judgment["counted_as"]
        rows.append({**{name: expected[name] for name in ("row", "question_id", "passage_id")},
                     "author_label": author.get("label"), "author_supports_options": author.get("supports_options"),
                     "judge_label": judge["label"], "judge_supports_options": judge["supports_options"]})
    return rows, problems


def agreement(pairs: list[tuple[str, str]], categories: tuple[str, ...]) -> dict[str, Any]:
    """Raw agreement, kappa and the table of counts for (author, judge) pairs; a note if a side is constant."""
    result = count_agreement(pairs, categories)
    result["confusion_matrix"]["rows"] = "author"
    result["marginals"] = {"author": result["marginals"]["manual"], "judge": result["marginals"]["judge"]}
    constant = [side for side, counts in result["marginals"].items() if sum(n > 0 for n in counts.values()) == 1]
    result["kappa_note"] = None
    if result["cohen_kappa"] is None:
        result["kappa_note"] = "undefined: the expected agreement is 1 (both sides use one category throughout)"
    elif constant:
        result["kappa_note"] = f"one category throughout: {', '.join(constant)}; the formula then gives 0"
    return result


def directions(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Which side is more lenient where the two differ: the higher label, or more letters."""
    cells = Counter((r["author_label"], r["judge_label"]) for r in rows if r["author_label"] != r["judge_label"])
    sets = [(set(r["author_supports_options"]), set(r["judge_supports_options"])) for r in rows]
    return {
        "note": "a description, not a measure of agreement; labels from high to low: " + ", ".join(relevance.LABELS),
        "label": {
            "judge_higher": sum(n for (author, judge), n in cells.items() if RANK[judge] < RANK[author]),
            "author_higher": sum(n for (author, judge), n in cells.items() if RANK[author] < RANK[judge]),
            "cells": [{"author": author, "judge": judge, "pairs": cells[(author, judge)]}
                      for author in relevance.LABELS for judge in relevance.LABELS if cells[(author, judge)]],
        },
        "supports_options": {
            "judge_lists_more": sum(author < judge for author, judge in sets),  # proper subsets
            "author_lists_more": sum(judge < author for author, judge in sets),
            "each_lists_a_letter_the_other_does_not": sum(bool(a - j and j - a) for a, j in sets),
        },
    }


def measures(rows: list[dict[str, Any]]) -> dict[str, Any]:
    labels = [(r["author_label"], r["judge_label"]) for r in rows]
    two = [tuple(label if label == MECHANISM else "other" for label in pair) for pair in labels]
    votes = [tuple("yes" if letter in r[f"{side}_supports_options"] else "no" for side in ("author", "judge"))
             for r in rows for letter in LETTERS]
    same = [r for r in rows if r["author_supports_options"] == r["judge_supports_options"]]
    yes_no = agreement(votes, YES_NO)
    table = yes_no["confusion_matrix"]["matrix"]
    either = table["yes"]["yes"] + table["yes"]["no"] + table["no"]["yes"]
    return {
        "label": {"three_classes": agreement(labels, relevance.LABELS),
                  "mechanism_against_other": agreement(two, TWO_CLASSES)},
        "supports_options": {
            "identical_sets": {"pairs": len(rows), "identical": len(same), "share": len(same) / len(rows),
                               "of_these_both_empty": sum(not r["author_supports_options"] for r in same)},
            "yes_no_judgments": yes_no,
            "yes": {"author": yes_no["marginals"]["author"]["yes"], "judge": yes_no["marginals"]["judge"]["yes"],
                    "both": table["yes"]["yes"], "at_least_one_side": either},
            "threshold": {"rule": f"fewer than {THRESHOLD} judgments that are yes on at least one side: too little "
                                  f"ground to validate the diagnostic; {DIAGNOSTICS} are exploratory only",
                          "minimum": THRESHOLD, "at_least_one_side": either,
                          "too_little_ground": either < THRESHOLD},
        },
        "direction_of_disagreements": directions(rows),
    }


def _letters(letters: list[str]) -> str:
    return ", ".join(letters) or "–"


def _summary(name: str, a: Mapping[str, Any]) -> str:
    kappa = "undefined" if a["cohen_kappa"] is None else _f(a["cohen_kappa"])
    return f"| {name} | {a['n']} | {_f(a['raw_agreement'], True)} ({a['agree']}/{a['n']}) | {kappa} |"


def format_report(result: Mapping[str, Any], rows: list[dict[str, Any]]) -> str:
    three, two = result["label"]["three_classes"], result["label"]["mechanism_against_other"]
    options = result["supports_options"]
    same, yes_no, yes, limit = (options[k] for k in ("identical_sets", "yes_no_judgments", "yes", "threshold"))
    direction = result["direction_of_disagreements"]
    out = [f"# Manual check of the relevance judge: the author against the judge ({same['pairs']} pilot pairs)", "",
           f"Judge run `{result['judge_run']['run_id']}`; key `{result['key']['path']}`; filled sheet sha256 "
           f"`{result['sheet']['sha256']}` (not committed: {result['sheet']['reason']}). Measures and reading rules: "
           f"`{RECORD}`, 2026-12-10 17:40 and 18:00 JST; how the author labelled the sheet: the entry recorded "
           "there before this run. In every table the rows are the author and the columns the judge.", "",
           "## Summary", "", "| Judgment | n | Raw agreement | Cohen's κ (unweighted) |", "|---|---:|---:|---:|",
           _summary("`label`, three classes", three), _summary("`label`, mechanism against the other two", two),
           f"| `supports_options`, identical sets | {same['pairs']} | {_f(same['share'], True)} "
           f"({same['identical']}/{same['pairs']}) | – |",
           _summary("`supports_options`, one yes/no judgment per option", yes_no), ""]
    for name, a in (("three classes", three), ("mechanism against the other two", two), ("yes/no", yes_no)):
        out += [f"κ, {name}: {a['kappa_note']}.", ""] if a["kappa_note"] else []
    out += ["## `label`, three classes", "", *_matrix_md(three, relevance.LABELS, "author"), "",
            "## `label`, mechanism against the other two", "", *_matrix_md(two, TWO_CLASSES, "author"), "",
            "## `supports_options`", "",
            f"(a) The two sets are identical in {same['identical']} of {same['pairs']} pairs; in "
            f"{same['of_these_both_empty']} of these both are empty.", "",
            f"(b) {yes_no['n']} yes/no judgments, \"the passage supports this option as the answer\":", "",
            *_matrix_md(yes_no, YES_NO, "author"), "",
            f"\"Yes\": author {yes['author']}, judge {yes['judge']}, both {yes['both']}, at least one side "
            f"{yes['at_least_one_side']}.", "",
            f"**Threshold** (18:00 JST): {limit['at_least_one_side']} judgments are \"yes\" on at least one side; the "
            f"minimum is {limit['minimum']}. "
            + (f"**The manual check gives too little ground to validate this diagnostic: {DIAGNOSTICS} are "
               "exploratory only.**" if limit["too_little_ground"] else
               "**The minimum is reached, so this rule does not make the diagnostic exploratory only.**"), "",
            "## Disagreements", "",
            "The direction is a description, not a measure of agreement. More lenient: the higher label "
            f"({' > '.join(relevance.LABELS)}), or more letters.", "",
            f"- `label`, number of pairs: the judge is higher {direction['label']['judge_higher']}, the author is "
            f"higher {direction['label']['author_higher']}."]
    out += [f"  - author {c['author']}, judge {c['judge']}: {c['pairs']}" for c in direction["label"]["cells"]]
    sets = direction["supports_options"]
    out += [f"- `supports_options`, number of pairs: the judge lists more letters {sets['judge_lists_more']}, the "
            f"author lists more {sets['author_lists_more']}, each lists a letter that the other does not "
            f"{sets['each_lists_a_letter_the_other_does_not']}.", "",
            "| row | label: author | label: judge | supports_options: author | supports_options: judge |",
            "|---|---|---|---|---|"]
    out += [f"| {r['row']} | {r['author_label']} | {r['judge_label']} | {_letters(r['author_supports_options'])} | "
            f"{_letters(r['judge_supports_options'])} |" for r in rows
            if r["author_label"] != r["judge_label"] or r["author_supports_options"] != r["judge_supports_options"]]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("judge_run", type=Path, help="experiments/retrieval_relevance/<run_id>")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-only", action="store_true", help="check the sheet and stop; nothing is compared")
    mode.add_argument("--sheet-sha256", help="compare; the sheet's sha256 as recorded before the run")
    parser.add_argument("--sheet", type=Path, help="default: the path in the key")
    parser.add_argument("--key-dir", type=Path, default=KEY_DIR)
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT)
    args = parser.parse_args(argv)

    def fail(message: str) -> int:
        print(f"error: {message}", file=sys.stderr)
        return 2

    manifest = json.loads((args.judge_run / "manifest.json").read_text(encoding="utf-8"))
    run_id = manifest["run_id"]
    key_path = args.key_dir / f"retrieval_relevance_check_{run_id}.json"
    key = json.loads(key_path.read_text(encoding="utf-8"))
    for name in ("manifest", "pairs"):
        if sha256_file(args.judge_run / f"{name}.json") != key["judge_run"][f"{name}_sha256"]:
            return fail(f"{name}.json of {run_id} differs from the one in the key")
    user_prompt = PromptFile.load(relevance.PROMPT_DIR / "user.md")
    if user_prompt.sha256 != manifest["prompt_files"]["user"]["sha256"]:
        return fail("the judge's user prompt differs from the one the judge run used")
    content = (args.sheet or ROOT / key["sheet"]["path"]).read_bytes()
    sheet_sha256 = sha256_bytes(content)
    if sheet_sha256 == key["sheet"]["sha256"]:
        return fail("the sheet is still the blank original")
    if not args.check_only and sheet_sha256 != args.sheet_sha256:
        return fail(f"the sheet's sha256 is {sheet_sha256}, not the recorded one")
    rows, problems = read_sheet(content, key, relevance.read_judgments(args.judge_run), user_prompt)
    if problems:
        return fail("the sheet cannot be compared; only the author changes it:\n  " + "\n  ".join(problems))
    print(f"sheet sha256 {sheet_sha256} (blank original in the key: {key['sheet']['sha256']})\n"
          f"{len(rows)} rows: number, ids and order as in the key; question, options and passage of every row are "
          "what the judge saw for the key's pair\n"
          "every row has one of the three labels and a readable supports_options cell")
    if args.check_only:
        return 0

    git = git_info(ROOT)
    if git["dirty"] is not False:
        return fail("the comparison needs a clean working tree: the committed script, record and judgments")
    out_dir = args.out_root / run_id
    if out_dir.exists():
        return fail(f"{out_dir} exists; the outputs are written once")
    result = {
        "purpose": "retrieval v2: agreement of the author and the relevance judge on the pairs of the manual check",
        "rules": f"{RECORD} (2026-12-10 17:40 and 18:00 JST)",
        "judge_run": key["judge_run"],
        "key": {"path": rel(key_path), "sha256": sha256_file(key_path)},
        "sheet": {"path": key["sheet"]["path"], "sha256": sheet_sha256, "committed": False,
                  "reason": key["sheet"]["reason"], "sha256_of_the_blank_original": key["sheet"]["sha256"]},
        "kappa": "Cohen's kappa, unweighted; undefined (null) when the expected agreement is 1",
        **measures(rows),
        "not_included": "question stems, options, passages, the judge's reasons and the author's notes",
        "git": git,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    write_once_json(out_dir / "agreement.json", result)
    write_once_json(out_dir / "pairs.json", {"judge_run": run_id, "key": result["key"], "pairs": rows,
                                             "sheet_sha256": sheet_sha256, "not_included": result["not_included"]})
    with (out_dir / "agreement.md").open("x", encoding="utf-8") as handle:
        handle.write(format_report(result, rows))
    print(f"written: {rel(out_dir)}/agreement.json, agreement.md and pairs.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
