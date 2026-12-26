#!/usr/bin/env python3
"""The blind sheet of 60 (output, key finding) pairs for the manual check of the coverage judgments.

    python3 scripts/make_coverage_check_sheet.py \
        --bm25 experiments/judge/<test run> experiments/judge/<test_ext run> \
        --v2 experiments/judge/<test run> experiments/judge/<test_ext run>

Decided in docs/decisions/2026-12-26_coverage_manual_check.md. The population is every coverage judgment of
the outputs of C1, C2 and C3 in the given judge runs. PER_STRATUM pairs are drawn from each of the six strata
(retrieval x condition) with one random.Random(SEED): the strata in the order of STRATA, each sorted by
(question id, finding id); the 60 pairs are then shuffled with the same generator.

The workbook has two sheets:
- "definitions": how to fill in the sheet (in Chinese), the labels of the judge prompt, verbatim, and an
  invented example;
- "pairs": one block per pair. The first row of a block holds the key finding, as the judge saw it, and the
  empty cells "label" (covered / not_covered) and "notes". The rows below hold the explanation, as the judge
  saw it, one line per row.

Every text is rendered again from the stored output, and the pair is used only if the sha256 of the complete
judge input equals the one recorded by the judge run. The sheet shows no condition, retrieval, question id,
judge label or reason. It is written only outside the repository (default: SHEET_DIR, next to the repository).
The committed key, experiments/manual_eval_keys/coverage_check_v1.json, holds the seed, the pairs with their
input hashes, the judge runs with their hashes and the sheet's sha256, and no label.

Only the stored outputs, the items of the judge runs and the judge's prompt are read; no judge label, no
evaluator_only file. No API is called.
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

from experiment.records import git_info, sha256_file, write_once_json  # noqa: E402
from judge.caller import JudgeConfig, JudgeTask  # noqa: E402
from judge.items import output_for_view  # noqa: E402
from judge.render import explanation_text  # noqa: E402
from make_manual_eval_sheet import label_section  # noqa: E402
from make_relevance_check_sheet import inside  # noqa: E402
from run_condition import rel  # noqa: E402

SEED = 20261226
PER_STRATUM = 10
RETRIEVALS = ("BM25", "v2")
CONDITIONS = ("C1", "C2", "C3")
STRATA = tuple((retrieval, condition) for retrieval in RETRIEVALS for condition in CONDITIONS)
LABELS = ("covered", "not_covered")
NAME = "coverage_check_v1"
SHEET_DIR = ROOT.parent / "opm-medical-qa-thesis-local/coverage_check"
KEY_DIR = ROOT / "experiments/manual_eval_keys"
RUNS_DIR = ROOT / "experiments/runs"
CONFIG = ROOT / "configs/judge.json"
PROMPT = ROOT / "prompts/judge/coverage/system.md"
COLUMNS = ("row", "text", "label", "notes")
HEADINGS = ("Sentences:", "Graph:", "Elements:", "Relations:")

INSTRUCTIONS = (
    "填法",
    "1. 只填 pairs 表里黄色的 label 格，每对一个，从下拉框选 covered 或 not_covered；填好的格子会变成绿色。其他格子请不要改。",
    "2. 每对是一个区块：蓝底的一行是病例的一条关键发现（括号里是题干原文），下面是一份输出的完整解释。",
    "3. 要判断的只有一件事：这条发现有没有出现在下面的解释里。解释包括句子（Sentences）和图（Graph）；有的输出没有图。",
    "4. 不判断解释对不对，也不判断答案对不对。",
    "5. 定义没有写到的情形（例如只提到一部分），按你自己的理解选一个。想说明就写在 notes 里；notes 可以不填，也不参与比较。",
    "6. 填完之前，请不要看仓库里的 experiments/manual_eval_keys/coverage_check_v1.json 和 judge 的判定。",
    "7. 进度显示在 pairs 表的右上角。填完后保存并关闭，告诉我一声。",
)
EXAMPLE = (  # (text, label, is the row of the key finding)
    ("Fever for 3 days (question text: “a 3-day history of fever”)", "covered", True),
    ("Sentences:", "", False),
    ("- The raised temperature over the past three days points to an infection.", "", False),
    ("Cough (question text: “a cough”)", "not_covered", True),
    ("Sentences:", "", False),
    ("- The raised temperature over the past three days points to an infection.", "", False),
)


def population(judge_runs: dict[str, list[Path]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Every coverage occurrence of C1, C2 and C3, by (retrieval, condition), sorted by question and finding id."""
    strata: dict[tuple[str, str], list[dict[str, Any]]] = {stratum: [] for stratum in STRATA}
    for retrieval, run_dirs in judge_runs.items():
        for run_dir in run_dirs:
            manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
            judged = {run["label"]: run for run in manifest["judged_runs"]}
            for occ in json.loads((run_dir / "items.json").read_text(encoding="utf-8"))["occurrences"]:
                if occ["unit"] != "coverage" or occ["condition"] not in CONDITIONS:
                    continue
                strata[retrieval, occ["condition"]].append({
                    "retrieval": retrieval, "condition": occ["condition"], "judge_run": manifest["run_id"],
                    "judged_run": judged[occ["condition"]], "question_id": occ["question_id"],
                    "finding_id": occ["locator"], "finding": occ["item_text"], "judge_input_sha256": occ["input_hash"]})
    return {stratum: sorted(pairs, key=lambda p: (p["question_id"], p["finding_id"])) for stratum, pairs in strata.items()}


def draw(strata: dict[tuple[str, str], list[dict[str, Any]]], per_stratum: int = PER_STRATUM,
         seed: int = SEED) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    sample = [pair for stratum in STRATA for pair in rng.sample(strata[stratum], per_stratum)]
    rng.shuffle(sample)
    return sample


def explanation(pair: dict[str, Any], task: JudgeTask, runs_dir: Path) -> str:
    """The explanation as the judge saw it, rendered from the stored output and checked against the judge's input."""
    run = pair["judged_run"]
    run_dir = runs_dir / run["run_id"]
    if sha256_file(run_dir / "manifest.json") != run["manifest_sha256"]:
        raise ValueError(f"the manifest of {run['run_id']} differs from the one the judge run recorded")
    prediction = json.loads((run_dir / "predictions" / f"{pair['question_id']}.json").read_text(encoding="utf-8"))
    text = explanation_text(output_for_view(prediction, run["view"]))
    if task.input_hash({"finding": pair["finding"], "explanation": text}) != pair["judge_input_sha256"]:
        raise ValueError(f"{pair['judge_run']}: a pair of {pair['condition']} does not give the recorded judge input")
    return text


def write_sheet(path: Path, blocks: list[tuple[str, str, str]], definition_text: str) -> None:
    """``blocks``: (row id, finding, explanation) per pair, in the order of the sheet."""
    from openpyxl import Workbook
    from openpyxl.formatting.rule import FormulaRule
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.worksheet.datavalidation import DataValidation

    plain, bold = Font(name="Arial", size=11), Font(name="Arial", size=11, bold=True)
    wrap = Alignment(wrap_text=True, vertical="top")
    blue, yellow = PatternFill("solid", fgColor="DDEBF7"), PatternFill("solid", fgColor="FFFF00")
    green = PatternFill("solid", bgColor="C6E0B4")  # of a conditional format: Excel reads bgColor there
    line = Side(style="medium", color="808080")

    wb = Workbook()
    ws = wb.active
    ws.title = "definitions"
    ws.column_dimensions["A"].width, ws.column_dimensions["B"].width = 110, 16
    head = [("覆盖率判定的人工核对：60 对", True), ("", False)]
    head += [(text, i == 0) for i, text in enumerate(INSTRUCTIONS)]
    head += [("", False), ("标签定义（从 judge 的 prompt 原样复制，以英文为准）", True)]
    head += [(text, False) for text in definition_text.split("\n")]
    head += [("", False), ("示例（编出来的，不在 60 对里）", True)]
    for text, is_bold in head:
        ws.append([text or None])
        ws.cell(ws.max_row, 1).font = bold if is_bold else plain
    for text, label, is_finding in EXAMPLE:
        ws.append([text, label or None])
        for cell in ws[ws.max_row]:
            cell.font = bold if is_finding else plain
            if is_finding:
                cell.fill = blue
    for row in ws.iter_rows():
        for cell in row:
            cell.alignment = wrap

    sheet = wb.create_sheet("pairs")
    sheet.append(list(COLUMNS))
    label_rows: list[int] = []
    for row_id, finding, text in blocks:
        sheet.append([row_id, finding])
        label_rows.append(sheet.max_row)
        for part in text.split("\n"):
            sheet.append([None, part or None])
            sheet.cell(sheet.max_row, 2).font = bold if part in HEADINGS else plain
    last = sheet.max_row
    for row in sheet.iter_rows(min_row=2, max_row=last, max_col=len(COLUMNS)):
        for cell in row:
            cell.alignment = wrap
    for cell in sheet[1]:
        cell.font = bold
    validation = DataValidation(type="list", formula1='"' + ",".join(LABELS) + '"', allow_blank=True,
                                showErrorMessage=True, errorTitle="label", error="请选 covered 或 not_covered")
    sheet.add_data_validation(validation)
    for number in label_rows:
        for cell in sheet[number][:len(COLUMNS)]:
            cell.font, cell.fill, cell.border = bold, blue, Border(top=line)
        validation.add(f"C{number}")
        sheet.cell(number, 3).fill = yellow
        sheet.conditional_formatting.add(f"C{number}", FormulaRule(formula=[f'C{number}<>""'], fill=green))
        sheet.cell(number, 4).font = plain
    progress = "+".join(f'COUNTIF(C2:C{last},"{label}")' for label in LABELS)
    sheet["E1"] = f'="已填 "&({progress})&" / {len(blocks)}"'
    sheet["E1"].font = bold
    for column, width in zip("ABCDE", (6, 110, 15, 30, 14)):
        sheet.column_dimensions[column].width = width
    sheet.freeze_panes = "A2"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:  # written once
        wb.save(handle)


def main(argv: list[str] | None = None, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bm25", type=Path, nargs="+", required=True, help="judge runs of the BM25 outputs")
    parser.add_argument("--v2", type=Path, nargs="+", required=True, help="judge runs of the retrieval v2 outputs")
    parser.add_argument("--sheet-dir", type=Path, default=SHEET_DIR, help="outside the repository")
    parser.add_argument("--key-dir", type=Path, default=KEY_DIR)
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    args = parser.parse_args(argv)

    def fail(message: str) -> int:
        print(f"error: {message}", file=sys.stderr)
        return 2

    sheet_path, key_path = args.sheet_dir / f"{NAME}.xlsx", args.key_dir / f"{NAME}.json"
    if inside(args.sheet_dir, root):
        return fail(f"{args.sheet_dir} lies inside the repository")
    if sheet_path.exists() or key_path.exists():
        return fail(f"{sheet_path if sheet_path.exists() else key_path} exists; the sheet and key are written once")
    judge_runs = {"BM25": args.bm25, "v2": args.v2}
    strata = population(judge_runs)
    sample = draw(strata)
    task = JudgeTask("coverage", JudgeConfig.load(CONFIG))
    try:
        texts = [explanation(pair, task, args.runs_dir) for pair in sample]
    except ValueError as error:
        return fail(str(error))
    row_ids = [f"R{i:02d}" for i in range(1, len(sample) + 1)]
    write_sheet(sheet_path, [(row_id, pair["finding"], text) for row_id, pair, text in zip(row_ids, sample, texts)],
                label_section(PROMPT.read_text(encoding="utf-8")))

    key = {
        "purpose": "key of the manual check of the coverage judgments "
                   "(docs/decisions/2026-12-26_coverage_manual_check.md)",
        "judge_runs": [{"retrieval": retrieval, "run_id": run_dir.name, "dir": rel(run_dir),
                        "manifest_sha256": sha256_file(run_dir / "manifest.json"),
                        "items_sha256": sha256_file(run_dir / "items.json")}
                       for retrieval, run_dirs in judge_runs.items() for run_dir in run_dirs],
        "population": [{"retrieval": r, "condition": c, "pairs": len(strata[r, c])} for r, c in STRATA],
        "seed": SEED, "per_stratum": PER_STRATUM, "sample_size": len(sample),
        "draw": "one random.Random(seed): per stratum, in the order of population, rng.sample(pairs sorted by "
                "(question id, finding id), per_stratum); then rng.shuffle of all drawn pairs",
        "rows": [{"row": row_id, **{k: pair[k] for k in ("retrieval", "condition", "judge_run", "question_id",
                                                         "finding_id", "judge_input_sha256")}}
                 for row_id, pair in zip(row_ids, sample)],
        "sheet": {"path": os.path.relpath(sheet_path.resolve(), root.resolve()), "sha256": sha256_file(sheet_path),
                  "committed": False, "columns": list(COLUMNS), "empty_columns": ["label", "notes"],
                  "not_shown": "condition, retrieval, question id, judge label and reason"},
        "definitions_from": {"path": rel(PROMPT), "sha256": sha256_file(PROMPT)},
        "git": git_info(root),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    write_once_json(key_path, key)
    print(f"sheet ({len(sample)} pairs, {sum(len(t.split()) for t in texts)} words of explanation): {sheet_path}\n"
          f"key: {key_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
