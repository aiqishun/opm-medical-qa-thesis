#!/usr/bin/env python3
"""Agreement between the manual evaluation and the frozen judge (test split).

    python3 scripts/manual_agreement.py --judge-run experiments/judge/<run_id> \
        [--key experiments/manual_eval_keys/test_v1.json] \
        [--annotated experiments/manual_eval/test_v1_manual_eval_annotated.xlsx] \
        [--exclude S001,S007,...] [--annotation-note TEXT] [--out-dir experiments/scores/test_v1]

1. Check the annotated sheet against the blank original (whose sha256 is in
   the key): the same sheets, headers and row ids in the same order; every cell
   except the label and notes columns is unchanged; nothing is written outside
   the original columns; every row has a valid label. Any difference stops
   the script.
2. For each row, the judge's label is the label of the judge call with the
   row's judge input hash.
3. Support rows: three-class labels and binary (supported vs other);
   restatement rows: correct / incorrect. For each: n, raw agreement, Cohen's
   kappa (unweighted) and the confusion matrix (rows: manual, columns: judge).
   Two versions: all rows, and all rows minus ``--exclude``.
4. Every disagreement (three-class for support): row id, item text, the manual
   label, the judge's label and reason.

Outputs (written once): ``manual_agreement.json`` and ``manual_agreement.md``.
They contain row ids, item texts (system outputs), labels and judge reasons,
but no passage text and not the rater's notes. The sheets themselves contain
textbook text and stay in the gitignored ``experiments/manual_eval/``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from experiment.records import git_info, sha256_file  # noqa: E402
from score_judge import _read_calls  # noqa: E402

SUPPORT_LABELS = ("supported", "partially_supported", "not_supported")
BINARY_LABELS = ("supported", "other")
QUESTION_LABELS = ("correct", "incorrect")
FILLED_COLUMNS = ("label", "notes")
DEFAULT_EXCLUDE = ("S001", "S007", "S022", "S024", "S032")
DEFAULT_NOTE = {
    "zh": "标签由作者决定；AI 助手用于解释英文段落和起草英文备注；S001、S007、S022、S024、S032 这 5 条在定标签前与助手讨论过。",
    "en": "The labels were decided by the author. An AI assistant was used to explain English passages and to draft "
          "English notes. Rows S001, S007, S022, S024 and S032 were discussed with the assistant before their labels "
          "were decided.",
}


def verify_sheet(original: Path, annotated: Path) -> tuple[list[str], dict[str, dict[str, str]]]:
    """Problems found, and per sheet {row id: label} of the annotated sheet."""
    from openpyxl import load_workbook

    o_wb, a_wb = load_workbook(original), load_workbook(annotated)
    problems: list[str] = []
    labels: dict[str, dict[str, str]] = {}
    if o_wb.sheetnames != a_wb.sheetnames:
        return [f"sheet names differ: {o_wb.sheetnames} vs {a_wb.sheetnames}"], labels
    for name in o_wb.sheetnames:
        o_rows = [list(r) for r in o_wb[name].iter_rows(values_only=True)]
        a_rows = [list(r) for r in a_wb[name].iter_rows(values_only=True)]
        width = o_wb[name].max_column
        for i, row in enumerate(a_rows):
            if any(v not in (None, "") for v in row[width:]):
                problems.append(f"{name}: row {i + 1} has values outside the original columns")
        while a_rows and all(v in (None, "") for v in a_rows[-1]):
            a_rows.pop()
        if len(o_rows) != len(a_rows):
            problems.append(f"{name}: {len(o_rows)} rows in the original, {len(a_rows)} annotated")
            continue
        if name == "definitions":
            if [r[:width] for r in o_rows] != [r[:width] for r in a_rows]:
                problems.append("definitions: changed")
            continue
        header = o_rows[0]
        if a_rows[0][:width] != header:
            problems.append(f"{name}: header changed")
            continue
        free = {header.index(c) for c in FILLED_COLUMNS}
        allowed = SUPPORT_LABELS if name == "support" else QUESTION_LABELS
        labels[name] = {}
        for o_row, a_row in zip(o_rows[1:], a_rows[1:]):
            rid = o_row[0]
            if a_row[0] != rid:
                problems.append(f"{name}: row id {a_row[0]!r} where the original has {rid!r}")
                continue
            changed = [header[j] for j in range(width) if j not in free and o_row[j] != a_row[j]]
            if changed:
                problems.append(f"{name} {rid}: changed {changed}")
            label = (a_row[header.index("label")] or "").strip()
            if label not in allowed:
                problems.append(f"{name} {rid}: label {label!r} not in {allowed}")
            labels[name][rid] = label
    return problems, labels


def agreement(pairs: list[tuple[str, str]], categories: tuple[str, ...]) -> dict[str, Any]:
    """Raw agreement, Cohen's kappa and confusion matrix for (manual, judge) pairs."""
    n = len(pairs)
    matrix = {m: {j: 0 for j in categories} for m in categories}
    for m, j in pairs:
        matrix[m][j] += 1
    agree = sum(matrix[c][c] for c in categories)
    manual = Counter(m for m, _ in pairs)
    judge = Counter(j for _, j in pairs)
    p_o = agree / n if n else None
    p_e = sum(manual[c] * judge[c] for c in categories) / n ** 2 if n else None
    kappa = None if not n or p_e == 1 else (p_o - p_e) / (1 - p_e)
    return {"n": n, "agree": agree, "raw_agreement": p_o, "expected_agreement": p_e, "cohen_kappa": kappa,
            "confusion_matrix": {"rows": "manual", "columns": "judge", "matrix": matrix},
            "marginals": {"manual": {c: manual.get(c, 0) for c in categories},
                          "judge": {c: judge.get(c, 0) for c in categories}}}


def binary(label: str) -> str:
    return "supported" if label == "supported" else "other"


def compute(key: dict[str, Any], labels: dict[str, dict[str, str]], calls: dict[str, dict[str, Any]],
            exclude: set[str]) -> dict[str, Any]:
    rows = []
    for r in key["rows"]:
        task = "support" if r["row"].startswith("S") else "restatement"
        record = calls.get(r["judge_input_sha256"])
        judgment = record["judgment"] if record else None
        if judgment is None:
            raise ValueError(f"{r['row']}: no valid judge call for input {r['judge_input_sha256'][:12]}")
        sheet = "support" if task == "support" else "question"
        rows.append({"row": r["row"], "task": task, "question_id": r["question_id"], "unit": r["unit"],
                     "item_text": r["item_text"],
                     "conditions": sorted({o["condition"] for o in r["occurrences"]}),
                     "manual_label": labels[sheet][r["row"]], "judge_label": judgment["label"],
                     "judge_reason": judgment["reason"], "excluded_in_sensitivity": r["row"] in exclude})
    unknown = exclude - {r["row"] for r in rows}
    if unknown:
        raise ValueError(f"--exclude names rows that are not in the key: {sorted(unknown)}")

    def block(subset: list[dict[str, Any]]) -> dict[str, Any]:
        sup = [(r["manual_label"], r["judge_label"]) for r in subset if r["task"] == "support"]
        res = [(r["manual_label"], r["judge_label"]) for r in subset if r["task"] == "restatement"]
        return {"support_three_class": agreement(sup, SUPPORT_LABELS),
                "support_binary": agreement([(binary(m), binary(j)) for m, j in sup], BINARY_LABELS),
                "restatement": agreement(res, QUESTION_LABELS)}

    disagreements = [{k: r[k] for k in ("row", "task", "unit", "conditions", "item_text", "manual_label",
                                        "judge_label", "judge_reason", "excluded_in_sensitivity")}
                     | ({"binary_disagreement": binary(r["manual_label"]) != binary(r["judge_label"])}
                        if r["task"] == "support" else {})
                     for r in rows if r["manual_label"] != r["judge_label"]]
    return {"all_rows": block(rows),
            "excluding_discussed_rows": block([r for r in rows if not r["excluded_in_sensitivity"]]),
            "disagreements": disagreements,
            "rows": [{k: r[k] for k in ("row", "task", "question_id", "unit", "conditions", "manual_label",
                                        "judge_label", "excluded_in_sensitivity")} for r in rows]}


def _f(x: float | None, pct: bool = False) -> str:
    if x is None:
        return "n/a"
    return f"{100 * x:.1f}%" if pct else f"{x:.3f}"


def _matrix_md(a: dict[str, Any], categories: tuple[str, ...], rows: str = "manual",
               columns: str = "judge") -> list[str]:
    m = a["confusion_matrix"]["matrix"]
    lines = [f"| {rows} \\ {columns} | " + " | ".join(categories) + " | total |",
             "|---|" + "---:|" * (len(categories) + 1)]
    for c in categories:
        lines.append(f"| {c} | " + " | ".join(str(m[c][j]) for j in categories) + f" | {sum(m[c].values())} |")
    lines.append("| total | " + " | ".join(str(a["marginals"]["judge"][j]) for j in categories) + f" | {a['n']} |")
    return lines


def format_report(result: dict[str, Any]) -> str:
    out = ["# Manual evaluation vs frozen judge: agreement (test split, exploratory)", "",
           f"Judge run `{result['judge_run']}`; key `{result['key']['path']}`; annotated sheet sha256 "
           f"`{result['sheets']['annotated']['sha256'][:16]}…` (not committed: contains textbook text).", "",
           "## Annotation", "", result["annotation_note"]["zh"], "", result["annotation_note"]["en"], "",
           f"Sensitivity version: excluding {', '.join(result['excluded_rows'])}.", "",
           "Rater notes are not included in the committed results.", "",
           "## Summary", "",
           "| Version | Judgment | n | Raw agreement | Cohen's κ |", "|---|---|---:|---:|---:|"]
    names = {"support_three_class": "support, 3 classes", "support_binary": "support, supported vs other",
             "restatement": "restatement"}
    for version, title in (("all_rows", "all rows"), ("excluding_discussed_rows", "excluding the 5 rows")):
        for k, name in names.items():
            a = result[version][k]
            out.append(f"| {title} | {name} | {a['n']} | {_f(a['raw_agreement'], True)} ({a['agree']}/{a['n']}) "
                       f"| {_f(a['cohen_kappa'])} |")
    out.append("")
    cats = {"support_three_class": SUPPORT_LABELS, "support_binary": BINARY_LABELS, "restatement": QUESTION_LABELS}
    for version, title in (("all_rows", "All rows"), ("excluding_discussed_rows", "Excluding the 5 rows")):
        out += [f"## Confusion matrices: {title.lower()}", ""]
        for k, name in names.items():
            out += [f"**{name}**", "", *_matrix_md(result[version][k], cats[k]), ""]
    out += ["## Disagreements", "",
            "Support: three-class disagreements; \"binary\" marks those that also disagree on supported vs other. "
            "\"discussed\" marks the 5 rows discussed with the assistant.", ""]
    for d in result["disagreements"]:
        flags = [f for f, on in (("binary", d.get("binary_disagreement")),
                                 ("discussed", d["excluded_in_sensitivity"])) if on]
        out += [f"### {d['row']} ({d['task']}, {d['unit']}{'; ' + ', '.join(flags) if flags else ''})", "",
                "Item: " + d["item_text"].replace("\n", " / "), "",
                f"Manual: **{d['manual_label']}**. Judge: **{d['judge_label']}**.", "",
                f"Judge reason: {d['judge_reason']}", ""]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--judge-run", type=Path, required=True)
    parser.add_argument("--key", type=Path, default=ROOT / "experiments/manual_eval_keys/test_v1.json")
    parser.add_argument("--original", type=Path)
    parser.add_argument("--annotated", type=Path)
    parser.add_argument("--exclude", default=",".join(DEFAULT_EXCLUDE))
    parser.add_argument("--annotation-note-zh", default=DEFAULT_NOTE["zh"])
    parser.add_argument("--annotation-note-en", default=DEFAULT_NOTE["en"])
    parser.add_argument("--out-dir", type=Path, default=ROOT / "experiments/scores/test_v1")
    parser.add_argument("--name", default="manual_agreement")
    args = parser.parse_args(argv)

    key = json.loads(args.key.read_text(encoding="utf-8"))
    sheet_path = Path(key["sheet"]["path"])
    original = args.original or (sheet_path if sheet_path.is_absolute() else ROOT / sheet_path)
    annotated = args.annotated or original.with_name(original.stem + "_annotated.xlsx")
    if sha256_file(original) != key["sheet"]["sha256"]:
        print(f"error: {original} is not the sheet recorded in the key (sha256 differs)", file=sys.stderr)
        return 2
    problems, labels = verify_sheet(original, annotated)
    if problems:
        print("error: the annotated sheet differs from the original beyond the label and notes columns:",
              file=sys.stderr)
        for p in problems[:50]:
            print(f"  {p}", file=sys.stderr)
        return 2
    exclude = {r.strip() for r in args.exclude.split(",") if r.strip()}
    calls = _read_calls(args.judge_run)
    manifest = json.loads((args.judge_run / "manifest.json").read_text(encoding="utf-8"))
    result = {
        "kind": "manual_judge_agreement", "exploratory": True, "split": key["split"],
        "judge_run": manifest["run_id"],
        "key": {"path": str(args.key.relative_to(ROOT)) if ROOT in args.key.parents else str(args.key),
                "sha256": sha256_file(args.key)},
        "sheets": {"original": {"sha256": sha256_file(original)},
                   "annotated": {"file": annotated.name, "sha256": sha256_file(annotated), "committed": False,
                                 "reason": "contains textbook passage text"},
                   "check": "identical to the original except the label and notes columns"},
        "annotation_note": {"zh": args.annotation_note_zh, "en": args.annotation_note_en},
        "excluded_rows": sorted(exclude),
        "kappa": "Cohen's kappa, unweighted; confusion matrices have the manual label as rows",
        "not_included": "passage text and the rater's notes",
        **compute(key, labels, calls, exclude),
        "git": git_info(ROOT),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / f"{args.name}.json").open("x", encoding="utf-8") as handle:  # written once
        handle.write(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    with (args.out_dir / f"{args.name}.md").open("x", encoding="utf-8") as handle:
        handle.write(format_report(result) + "\n")
    print(f"written {args.out_dir / args.name}.json and .md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
