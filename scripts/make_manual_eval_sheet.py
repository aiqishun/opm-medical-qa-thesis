#!/usr/bin/env python3
"""Blind sheet for the manual evaluation of the judge on the test split (generated before any judge result).

    python3 scripts/make_manual_eval_sheet.py --run C1=<dir> --run C2=<dir> --run C3=<dir>:fewest \
        --run C4=<dir>:round0 [--seed 20261129] [--questions 10] [--question-items 30]

1. A seeded sample of ``--questions`` test questions.
2. Sheet "support": every item of these questions in any judged output that
   cites passages of its E_q (explanation sentences, graph elements,
   relations), deduplicated by content (the same key as the judge: question,
   options, item text and cited passages). Columns: stem, options, item text,
   the cited passages' text, an empty label column (supported /
   partially_supported / not_supported) and a notes column.
3. Sheet "question": ``--question-items`` items with grounding "question",
   deduplicated in the same way and drawn with the same seed. Columns: stem,
   quoted span, item text, an empty label column (correct / incorrect), notes.
4. Sheet "definitions" (first): the label definitions copied verbatim from the
   frozen judge prompts (the paragraphs from "Labels:" to the output
   instruction, except one about the judge's own reason).

Rows are shuffled with the seed. The sheet never contains a condition name,
run id, judge label or reason, or reference answer. Because it contains
textbook text, it is written only to the gitignored ``experiments/manual_eval/``.
The committed key, ``experiments/manual_eval_keys/<name>.json``, lists the
seed, the sampled question ids and, per row id, the judge input hash and the
occurrences (condition, locator). It contains no passage text.

Only ``inputs/`` and the run outputs are read; no evaluator_only file.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from agents.base import format_options  # noqa: E402
from experiment import inputs as data  # noqa: E402
from experiment.records import git_info, sha256_file  # noqa: E402
from judge.caller import JudgeConfig, JudgeTask  # noqa: E402
from judge.items import collect, sample_questions  # noqa: E402
from run_judge import parse_run  # noqa: E402

SHEET_DIR = ROOT / "experiments/manual_eval"
KEY_DIR = ROOT / "experiments/manual_eval_keys"
SUPPORT_LABELS = ("supported", "partially_supported", "not_supported")
QUESTION_LABELS = ("correct", "incorrect")


def label_section(prompt: str) -> str:
    """The prompt from "Labels:" up to "Give a reason", verbatim, without paragraphs about the judge's reason."""
    start = prompt.index("Labels:")
    end = prompt.index("Give a reason")
    paragraphs = prompt[start:end].strip().split("\n\n")
    return "\n\n".join(p for p in paragraphs if "your reason" not in p)


def build(specs, questions, passage_texts, judge_tasks, n_questions: int, n_question_items: int, seed: int):
    test_ids = sorted({qid for spec in specs for qid in json.loads(
        (spec.run_dir / "manifest.json").read_text(encoding="utf-8"))["question_ids"]})
    sampled = sample_questions(test_ids, n_questions, seed)
    collected = collect(specs, questions, passage_texts, None, judge_tasks, set(sampled))
    groups: dict[str, dict[str, Any]] = {}
    for occ in collected.occurrences:
        if occ.get("task") not in ("support", "restatement"):
            continue
        g = groups.setdefault(occ["input_hash"], {"task": occ["task"], "question_id": occ["question_id"],
                                                  "unit": occ["unit"], "item_text": occ["item_text"],
                                                  "passage_ids": occ["passage_ids"],
                                                  "question_quote": occ.get("question_quote"), "occurrences": []})
        g["occurrences"].append({"condition": occ["condition"], "locator": occ["locator"]})
    rng = random.Random(seed)
    support = [h for h in sorted(groups) if groups[h]["task"] == "support"]
    rng.shuffle(support)
    restate_all = sorted(h for h in groups if groups[h]["task"] == "restatement")
    restate = rng.sample(restate_all, min(n_question_items, len(restate_all)))
    excluded = sum(1 for o in collected.occurrences if o.get("auto_label"))
    return sampled, groups, support, restate, len(restate_all), excluded


def write_sheet(path: Path, groups, support, restate, questions, passage_texts, definitions: dict[str, str]) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    ws = wb.active
    ws.title = "definitions"
    ws.column_dimensions["A"].width = 120
    rows = ["Manual evaluation: label each row in the sheets \"support\" and \"question\".",
            "The definitions below are copied verbatim from the judge prompts.", "",
            "Sheet \"support\": do the cited passages support the item?",
            "Judge only what the passages state. The question and the options are context, so that you understand "
            "what the item refers to; they are not evidence.", definitions["support"], "",
            "Sheet \"question\": does the item restate the question stem faithfully?",
            "The quoted span only helps you locate the relevant part of the stem; judge the item against the whole "
            "stem.", definitions["restatement"]]
    for r in rows:
        ws.append([r])
    for row in ws.iter_rows():
        row[0].alignment = Alignment(wrap_text=True, vertical="top")

    def sheet(title, header, widths, body, labels):
        s = wb.create_sheet(title)
        s.append(header)
        for cell in s[1]:
            cell.font = Font(bold=True)
        for values in body:
            s.append(values)
        for col, w in zip("ABCDEFGH", widths):
            s.column_dimensions[col].width = w
        for row in s.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        label_col = "ABCDEFGH"[header.index("label")]
        dv = DataValidation(type="list", formula1='"' + ",".join(labels) + '"', allow_blank=True)
        s.add_data_validation(dv)
        dv.add(f"{label_col}2:{label_col}{len(body) + 1}")
        s.freeze_panes = "A2"

    body = []
    for i, h in enumerate(support, 1):
        g = groups[h]
        q = questions[g["question_id"]]
        passages = "\n\n".join(f"[{pid}]\n{passage_texts[pid]}" for pid in g["passage_ids"])
        body.append([f"S{i:03d}", q.question, format_options(q), g["item_text"], passages, "", ""])
    sheet("support", ["row", "question stem", "options", "item", "cited passages", "label", "notes"],
          [7, 60, 30, 50, 90, 20, 30], body, SUPPORT_LABELS)
    body = []
    for i, h in enumerate(restate, 1):
        g = groups[h]
        q = questions[g["question_id"]]
        body.append([f"Q{i:03d}", q.question, g["question_quote"], g["item_text"], "", ""])
    sheet("question", ["row", "question stem", "quoted span", "item", "label", "notes"],
          [7, 70, 40, 50, 14, 30], body, QUESTION_LABELS)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:  # written once
        wb.save(handle)


def check_blind(text: str, labels: list[str]) -> list[str]:
    hits = [lab for lab in labels if re.search(rf"\b{re.escape(lab)}\b", text)]
    return hits


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", dest="runs", action="append", type=parse_run, required=True)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--questions", type=int, default=10)
    parser.add_argument("--question-items", type=int, default=30)
    parser.add_argument("--name", default="test_v1")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/judge.json")
    parser.add_argument("--sheet-dir", type=Path, default=SHEET_DIR)
    parser.add_argument("--key-dir", type=Path, default=KEY_DIR)
    args = parser.parse_args(argv)

    manifests = {s.label: json.loads((s.run_dir / "manifest.json").read_text(encoding="utf-8")) for s in args.runs}
    splits = {m["split"] for m in manifests.values()}
    if len(splits) != 1:
        print(f"error: runs from several splits: {sorted(splits)}", file=sys.stderr)
        return 2
    [split] = splits
    config = JudgeConfig.load(args.config)
    judge_tasks = {t: JudgeTask(t, config) for t in ("support", "restatement", "path", "coverage")}
    questions = {q.id: q for q in data.load_questions(data.question_file(split))}
    wanted = {pid for m in manifests.values() for ids in m["passage_ids"].values() for pid in ids}
    passage_texts = data.load_passage_texts(data.CORPUS_PASSAGES, wanted)
    sampled, groups, support, restate, n_restate, excluded = build(
        args.runs, questions, passage_texts, judge_tasks, args.questions, args.question_items, args.seed)

    definitions = {t: label_section((ROOT / f"prompts/judge/{t}/system.md").read_text(encoding="utf-8"))
                   for t in ("support", "restatement")}
    sheet_path = args.sheet_dir / f"{args.name}_manual_eval.xlsx"
    write_sheet(sheet_path, groups, support, restate, questions, passage_texts, definitions)

    from openpyxl import load_workbook
    wb = load_workbook(sheet_path)
    text = "\n".join(str(c.value) for ws in wb for row in ws.iter_rows() for c in row if c.value is not None)
    forbidden = [s.label for s in args.runs] + [m["run_id"] for m in manifests.values()] + ["evaluator_only"]
    hits = check_blind(text, forbidden)
    if hits:
        print(f"warning: the sheet contains {hits}; check whether this is item content", file=sys.stderr)

    key = {
        "name": args.name, "split": split, "seed": args.seed,
        "sampled_question_ids": sampled,
        "runs": [{"label": s.label, "run_id": manifests[s.label]["run_id"], "view": s.view} for s in args.runs],
        "judge_prompts": {t: jt.provenance() for t, jt in judge_tasks.items() if t in ("support", "restatement")},
        "sheet": {"path": str(sheet_path.relative_to(ROOT)) if ROOT in sheet_path.parents else str(sheet_path),
                  "sha256": sha256_file(sheet_path), "committed": False,
                  "reason": "contains textbook passage text"},
        "support_items": {"rows": len(support), "auto_labelled_occurrences_not_included": excluded,
                          "dedup_key": "judge support input hash (question, options, item text, cited passages)"},
        "question_items": {"rows": len(restate), "drawn_from": n_restate},
        "blind_check_hits": hits,
        "git": git_info(ROOT),
        "rows": [{"row": f"S{i:03d}", "judge_input_sha256": h, **{k: groups[h][k] for k in (
                     "question_id", "unit", "item_text", "passage_ids", "occurrences")}}
                 for i, h in enumerate(support, 1)]
               + [{"row": f"Q{i:03d}", "judge_input_sha256": h, **{k: groups[h][k] for k in (
                     "question_id", "unit", "item_text", "question_quote", "occurrences")}}
                  for i, h in enumerate(restate, 1)],
    }
    args.key_dir.mkdir(parents=True, exist_ok=True)
    with (args.key_dir / f"{args.name}.json").open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(key, indent=2, ensure_ascii=False) + "\n")
    print(f"questions (seed {args.seed}): {', '.join(q[:15] for q in sampled)}")
    print(f"support rows {len(support)} (auto-labelled occurrences not included: {excluded}); "
          f"question rows {len(restate)} of {n_restate}")
    print(f"sheet (local, not committed): {sheet_path}\nkey: {args.key_dir / (args.name + '.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
