#!/usr/bin/env python3
"""Retrieval v2, step 5: the sheet of 60 judged pairs for the manual check of the relevance judge.

    python3 scripts/make_relevance_check_sheet.py experiments/retrieval_relevance/<run_id>

Decided in docs/decisions/2026-12-09_retrieval_v2_development.md ("Manual check" and the entry of
2026-12-10 16:25 JST). SAMPLE_SIZE pairs are drawn with random.Random(SEED).sample from all pairs of the
judge run, sorted by (question id, passage id); the rows keep the order in which they were drawn.

The workbook has two sheets:
- "definitions": the judge prompt's rule paragraph ("Judge only what the passage states. ...") and items 1
  and 2 of its "Return", verbatim, with a line on how to fill in the columns;
- "pairs": per row, the question stem, the options and the passage as the judge saw it ([passage id], then
  the text), and the empty columns "label" (mechanism / topical / irrelevant), "supports_options" (letters,
  or empty) and "notes".

The sheet shows no judge label, reason or supports_options, no retrieval and no answer. It contains textbook
text, so it is written only outside the repository (default: SHEET_DIR, next to the repository). The
committed key, experiments/manual_eval_keys/retrieval_relevance_check_<run_id>.json, holds the seed, the
pairs, the judge run with its hashes and the sheet's sha256, and no text.

Only the pilot questions (inputs/), the passage file and the judge run are read; no evaluator_only file.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from agents.base import format_options  # noqa: E402
from evidence import relevance  # noqa: E402
from experiment import inputs as data  # noqa: E402
from experiment.records import git_info, sha256_file, write_once_json  # noqa: E402
from run_condition import rel  # noqa: E402

SEED = 20261209
SAMPLE_SIZE = 60
SHEET_DIR = ROOT.parent / "opm-medical-qa-thesis-local/retrieval_relevance_check"
KEY_DIR = ROOT / "experiments/manual_eval_keys"
COLUMNS = ("row", "question", "options", "passage", "label", "supports_options", "notes")
EMPTY_COLUMNS = ("label", "supports_options", "notes")
HOW_TO_FILL = ("Fill in the columns label (mechanism, topical or irrelevant) and supports_options (the letters, "
               "separated by commas, for example A or A, C; leave it empty if no option is supported) of the "
               "sheet \"pairs\". You are not told which option is correct.")


def definitions(system_prompt: str) -> list[str]:
    """The rule paragraph and items 1 and 2 of "Return", verbatim (the judge's own reason is left out)."""
    rule_start = system_prompt.index("Judge only what the passage states.")
    rule = system_prompt[rule_start:system_prompt.index("\n", rule_start)]
    items = system_prompt[system_prompt.index("1. `label`"):system_prompt.index("3. `reason`")].rstrip("\n")
    return [rule, ""] + items.split("\n")


def draw(pairs: list[tuple[str, str]], n: int = SAMPLE_SIZE, seed: int = SEED) -> list[tuple[str, str]]:
    return random.Random(seed).sample(sorted(pairs), n)


def inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def write_sheet(path: Path, rows: list[list[str]], definition_lines: list[str]) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    ws = wb.active
    ws.title = "definitions"
    ws.column_dimensions["A"].width = 120
    for line in ["Manual check of the relevance judge (retrieval v2, pilot).", HOW_TO_FILL, "",
                 "The rules below are copied verbatim from the judge's prompt.", ""] + definition_lines:
        ws.append([line])
    for row in ws.iter_rows():
        row[0].alignment = Alignment(wrap_text=True, vertical="top")

    sheet = wb.create_sheet("pairs")
    sheet.append(list(COLUMNS))
    for cell in sheet[1]:
        cell.font = Font(bold=True)
    for values in rows:
        sheet.append(values)
    for column, width in zip("ABCDEFG", (6, 60, 32, 90, 14, 18, 30)):
        sheet.column_dimensions[column].width = width
    for row in sheet.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    label_column = "ABCDEFG"[COLUMNS.index("label")]
    validation = DataValidation(type="list", formula1='"' + ",".join(relevance.LABELS) + '"', allow_blank=True)
    sheet.add_data_validation(validation)
    validation.add(f"{label_column}2:{label_column}{len(rows) + 1}")
    sheet.freeze_panes = "A2"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:  # written once
        wb.save(handle)


def main(argv: list[str] | None = None, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("judge_run", type=Path, help="experiments/retrieval_relevance/<run_id>")
    parser.add_argument("--sheet-dir", type=Path, default=SHEET_DIR, help="outside the repository")
    parser.add_argument("--key-dir", type=Path, default=KEY_DIR)
    parser.add_argument("--passages", type=Path, default=data.CORPUS_PASSAGES)
    args = parser.parse_args(argv)

    def fail(message: str) -> int:
        print(f"error: {message}", file=sys.stderr)
        return 2

    if inside(args.sheet_dir, root):
        return fail(f"{args.sheet_dir} lies inside the repository; the sheet holds textbook text")
    manifest = json.loads((args.judge_run / "manifest.json").read_text(encoding="utf-8"))
    run_id = manifest["run_id"]
    if manifest["split"] != "pilot":
        return fail(f"{run_id} judged the {manifest['split']} split")
    pairs = [(p["question_id"], p["passage_id"])
             for p in json.loads((args.judge_run / "pairs.json").read_text(encoding="utf-8"))["pairs"]]
    judged = relevance.read_judgments(args.judge_run)
    if any(pair not in judged for pair in pairs):
        return fail(f"{sum(pair not in judged for pair in pairs)} pair(s) of {run_id} have no judgment yet")
    question_path = data.question_file("pilot")
    if sha256_file(question_path) != manifest["inputs"]["questions"]["sha256"]:
        return fail("the question file differs from the one the judge run used")
    if sha256_file(args.passages) != manifest["inputs"]["passages"]["sha256"]:
        return fail("the passage file differs from the one the judge run used")
    system_path = relevance.PROMPT_DIR / "system.md"
    if sha256_file(system_path) != manifest["prompt_files"]["system"]["sha256"]:
        return fail("the judge prompt differs from the one the judge run used")
    sheet_path = args.sheet_dir / f"relevance_check_{run_id}.xlsx"
    key_path = args.key_dir / f"retrieval_relevance_check_{run_id}.json"
    if sheet_path.exists() or key_path.exists():
        return fail(f"{sheet_path if sheet_path.exists() else key_path} exists; the sheet and key are written once")

    questions = {q.id: q for q in data.load_questions(question_path)}
    sample = draw(pairs)
    texts = data.load_passage_texts(args.passages, {pid for _, pid in sample})
    rows = [[f"R{i:02d}", questions[qid].question, format_options(questions[qid]),
             relevance.passage_text(pid, texts[pid]), "", "", ""] for i, (qid, pid) in enumerate(sample, 1)]
    write_sheet(sheet_path, rows, definitions(system_path.read_text(encoding="utf-8")))

    key: dict[str, Any] = {
        "purpose": "retrieval v2: key of the manual check of the relevance judge "
                   "(docs/decisions/2026-12-09_retrieval_v2_development.md, 2026-12-10 16:25 JST)",
        "judge_run": {"run_id": run_id, "dir": rel(args.judge_run),
                      "manifest_sha256": sha256_file(args.judge_run / "manifest.json"),
                      "pairs_sha256": sha256_file(args.judge_run / "pairs.json")},
        "population": {"pairs": len(pairs), "order": "sorted by (question id, passage id)"},
        "seed": SEED,
        "sample_size": SAMPLE_SIZE,
        "draw": "random.Random(seed).sample(sorted pairs, sample_size); the rows keep the order drawn",
        "rows": [{"row": f"R{i:02d}", "question_id": qid, "passage_id": pid} for i, (qid, pid) in enumerate(sample, 1)],
        "sheet": {"path": os.path.relpath(sheet_path.resolve(), root.resolve()), "sha256": sha256_file(sheet_path),
                  "committed": False, "reason": "contains textbook passage text", "columns": list(COLUMNS),
                  "empty_columns": list(EMPTY_COLUMNS),
                  "not_shown": "judge label, reason and supports_options; retrievals; answers"},
        "definitions_from": {"path": rel(system_path), "sha256": sha256_file(system_path)},
        "inputs": {"questions": {"path": rel(question_path), "sha256": sha256_file(question_path)},
                   "passages": {"path": rel(args.passages), "sha256": sha256_file(args.passages)}},
        "git": git_info(root),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    write_once_json(key_path, key)
    print(f"sheet ({len(rows)} rows): {sheet_path}\nkey: {key_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
