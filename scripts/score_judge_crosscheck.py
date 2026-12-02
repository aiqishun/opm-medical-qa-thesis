#!/usr/bin/env python3
"""Agreement of the DeepSeek cross-check with the author and with the frozen judge (exploratory).

    python3 scripts/score_judge_crosscheck.py --crosscheck-run experiments/judge_crosscheck/<run_id> \
        --judge-run experiments/judge/<frozen judge run> [--key experiments/manual_eval_keys/test_v1.json] \
        [--annotated <annotated sheet>] [--exclude S001,...] [--out-dir experiments/scores/test_v1]

Decision record: docs/decisions/2026-12-02_judge_crosscheck_deepseek.md.

1. DeepSeek vs the author, and DeepSeek vs the frozen judge (gpt-6.2-astra):
   support (three classes; supported vs other) and restatement, with n, raw
   agreement, Cohen's kappa (unweighted) and the confusion matrix. Rows whose
   DeepSeek output is invalid (or missing) are left out; n is the number of
   rows used. The frozen judge vs the author on the same rows is given for
   comparison.
2. Three-way: per row, whether all three agree, only DeepSeek agrees with the
   author, only the frozen judge agrees with the author, the two models agree
   against the author, or all three differ.
3. Leniency: among the rows the author labelled partially_supported or
   not_supported, how many each model labelled supported.
4. Every DeepSeek-author disagreement: row id, item text, both labels (and the
   frozen judge's), DeepSeek's reason. Invalid rows are listed with the reason.

All of it for all rows and without ``--exclude`` (the rows discussed with the AI
assistant before labelling). The author's labels are read from the annotated
sheet after the same check as ``manual_agreement.py``. The outputs contain no
passage text and no rater notes.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for sub in ("src", "scripts"):
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))

from experiment.records import git_info, sha256_file  # noqa: E402
from manual_agreement import (BINARY_LABELS, DEFAULT_EXCLUDE, DEFAULT_NOTE, QUESTION_LABELS,  # noqa: E402
                              SUPPORT_LABELS, _f, _matrix_md, agreement, binary, verify_sheet)
from score_judge import _read_calls  # noqa: E402

THREE_WAY = ("all_three_agree", "only_deepseek_agrees_with_author", "only_astra_agrees_with_author",
             "models_agree_author_differs", "all_three_differ")
COMPARISONS = {"deepseek_vs_author": ("author", "deepseek"), "deepseek_vs_astra": ("astra", "deepseek"),
               "astra_vs_author_same_rows": ("author", "astra")}
JUDGMENTS = {"support_three_class": "support, 3 classes", "support_binary": "support, supported vs other",
             "restatement": "restatement"}
CATEGORIES = {"support_three_class": SUPPORT_LABELS, "support_binary": BINARY_LABELS,
              "restatement": QUESTION_LABELS}
VERSIONS = {"all_rows": "all rows", "excluding_discussed_rows": "excluding the 5 discussed rows"}


def read_crosscheck(run_dir: Path) -> dict[str, dict[str, Any]]:
    """input hash -> call record; a record with model output is kept over an API error (a resume adds it later)."""
    records: dict[str, dict[str, Any]] = {}
    for path in sorted((run_dir / "calls").glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        current = records.get(record["input_sha256"])
        if current is None or not current["api_ok"]:
            records[record["input_sha256"]] = record
    return records


def build_rows(key, author, astra_calls, deepseek_calls, exclude) -> list[dict[str, Any]]:
    rows = []
    for r in key["rows"]:
        task = "support" if r["row"].startswith("S") else "restatement"
        digest = r["judge_input_sha256"]
        astra = astra_calls[digest]["judgment"]
        record = deepseek_calls.get(digest)
        valid = bool(record and record["parse"]["valid"])
        rows.append({"row": r["row"], "task": task, "unit": r["unit"], "item_text": r["item_text"],
                     "author": author["support" if task == "support" else "question"][r["row"]],
                     "astra": astra["label"], "deepseek": record["judgment"]["label"] if valid else None,
                     "deepseek_reason": record["judgment"]["reason"] if valid else None,
                     "deepseek_invalid": None if valid else (record["parse"]["reason"] if record else "not_called"),
                     "excluded_in_sensitivity": r["row"] in exclude})
    return rows


def _pairs(rows, a, b, judgment):
    task = "restatement" if judgment == "restatement" else "support"
    pairs = [(r[a], r[b]) for r in rows if r["task"] == task and r["deepseek"] is not None]
    return [(binary(x), binary(y)) for x, y in pairs] if judgment == "support_binary" else pairs


def three_way(rows, judgment) -> dict[str, int]:
    counts: Counter = Counter()
    for a, d, j in ((r["author"], r["deepseek"], r["astra"]) for r in rows
                    if r["task"] == ("restatement" if judgment == "restatement" else "support")
                    and r["deepseek"] is not None):
        if judgment == "support_binary":
            a, d, j = binary(a), binary(d), binary(j)
        if a == d == j:
            counts["all_three_agree"] += 1
        elif d == a:
            counts["only_deepseek_agrees_with_author"] += 1
        elif j == a:
            counts["only_astra_agrees_with_author"] += 1
        elif d == j:
            counts["models_agree_author_differs"] += 1
        else:
            counts["all_three_differ"] += 1
    return {"n": sum(counts.values()), **{k: counts.get(k, 0) for k in THREE_WAY}}


def _lenient_block(subset, flag) -> dict[str, int]:
    valid = [r for r in subset if r["deepseek"] is not None]
    return {"rows": len(subset), "deepseek_valid": len(valid),
            "deepseek": sum(flag(r["deepseek"]) for r in valid),
            "astra": sum(flag(r["astra"]) for r in subset),
            "astra_on_deepseek_valid_rows": sum(flag(r["astra"]) for r in valid),
            "both": sum(flag(r["astra"]) and flag(r["deepseek"]) for r in valid)}


def leniency(rows) -> dict[str, Any]:
    """Author partially/not -> model says supported (lenient); author supported -> model says other (strict)."""
    support = [r for r in rows if r["task"] == "support"]
    return {"author_partially_or_not__model_supported": _lenient_block(
                [r for r in support if r["author"] != "supported"], lambda label: label == "supported"),
            "author_supported__model_other": _lenient_block(
                [r for r in support if r["author"] == "supported"], lambda label: label != "supported")}


def compute(rows) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for version, keep in (("all_rows", lambda r: True), ("excluding_discussed_rows",
                                                         lambda r: not r["excluded_in_sensitivity"])):
        subset = [r for r in rows if keep(r)]
        out[version] = {
            "agreement": {name: {j: agreement(_pairs(subset, a, b, j), CATEGORIES[j]) for j in JUDGMENTS}
                          for name, (a, b) in COMPARISONS.items()},
            "three_way": {j: three_way(subset, j) for j in JUDGMENTS},
            "leniency": leniency(subset)}
    return out


def format_report(result: dict[str, Any]) -> str:
    ds = result["deepseek_run"]
    out = ["# Judge cross-check with DeepSeek: agreement (test split, manual-evaluation sample, exploratory)", "",
           f"Cross-check run `{ds['run_id']}`; frozen judge run `{result['judge_run']}`. "
           f"Decision record: `{result['decision_record']}`.", "",
           f"Model requested `{ds['model_requested']}`; returned {ds['models_returned']}. "
           f"Valid outputs {ds['valid']} of {ds['rows']}; invalid {ds['invalid']} {ds['invalid_reasons']}. "
           f"Cost ${ds['cost_usd']} at the scheduled price (${ds['cost_usd_at_peak']} at peak prices); "
           f"balance difference {ds['balance']}.", "",
           "Rows with an invalid DeepSeek output are left out of every comparison (n = rows used). "
           "\"astra vs author (same rows)\" repeats the frozen judge's agreement with the author on those rows.", "",
           "Annotation: " + result["annotation_note"]["en"], "",
           "## Agreement", "",
           "| Version | Comparison | Judgment | n | Raw agreement | Cohen's κ |", "|---|---|---|---:|---:|---:|"]
    for version, vname in VERSIONS.items():
        for comp in COMPARISONS:
            for j, jname in JUDGMENTS.items():
                a = result[version]["agreement"][comp][j]
                out.append(f"| {vname} | {comp.replace('_', ' ')} | {jname} | {a['n']} | "
                           f"{_f(a['raw_agreement'], True)} ({a['agree']}/{a['n']}) | {_f(a['cohen_kappa'])} |")
    out.append("")
    for version, vname in VERSIONS.items():
        out += [f"## Confusion matrices: {vname}", ""]
        for comp, (a_name, b_name) in COMPARISONS.items():
            if comp == "astra_vs_author_same_rows":
                continue
            for j, jname in JUDGMENTS.items():
                out += [f"**{comp.replace('_', ' ')}, {jname}** (rows: {a_name}, columns: {b_name})", "",
                        *_matrix_md(result[version]["agreement"][comp][j], CATEGORIES[j], a_name, b_name), ""]
    out += ["## Three-way comparison", "", "| Version | Judgment | n | " + " | ".join(k.replace("_", " ")
            for k in THREE_WAY) + " |", "|---|---|---:|" + "---:|" * len(THREE_WAY)]
    for version, vname in VERSIONS.items():
        for j, jname in JUDGMENTS.items():
            t = result[version]["three_way"][j]
            out.append(f"| {vname} | {jname} | {t['n']} | " + " | ".join(str(t[k]) for k in THREE_WAY) + " |")
    out += ["", "## Leniency", "",
            "| Version | Author label | rows | DeepSeek valid | DeepSeek | astra | astra (DeepSeek-valid rows) | both |",
            "|---|---|---:|---:|---:|---:|---:|---:|"]
    names = {"author_partially_or_not__model_supported": "partially or not → model says supported",
             "author_supported__model_other": "supported → model says other"}
    for version, vname in VERSIONS.items():
        for k, label in names.items():
            b = result[version]["leniency"][k]
            out.append(f"| {vname} | {label} | {b['rows']} | {b['deepseek_valid']} | {b['deepseek']} | {b['astra']} "
                       f"| {b['astra_on_deepseek_valid_rows']} | {b['both']} |")
    out += ["", "## DeepSeek–author disagreements", "",
            "Support: three-class disagreements; \"binary\" marks those that also disagree on supported vs other; "
            "\"discussed\" marks the 5 rows discussed with the assistant.", ""]
    for d in result["disagreements_deepseek_vs_author"]:
        flags = [f for f, on in (("binary", d.get("binary_disagreement")),
                                 ("discussed", d["excluded_in_sensitivity"])) if on]
        out += [f"### {d['row']} ({d['task']}, {d['unit']}{'; ' + ', '.join(flags) if flags else ''})", "",
                "Item: " + d["item_text"].replace("\n", " / "), "",
                f"Author: **{d['author']}**. DeepSeek: **{d['deepseek']}**. Frozen judge: {d['astra']}.", "",
                f"DeepSeek reason: {d['deepseek_reason']}", ""]
    out += ["## Invalid DeepSeek outputs", ""]
    out += [f"- {r['row']} ({r['task']}): {r['deepseek_invalid']}" for r in result["invalid_rows"]] or ["None."]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--crosscheck-run", type=Path, required=True)
    parser.add_argument("--judge-run", type=Path, required=True)
    parser.add_argument("--key", type=Path, default=ROOT / "experiments/manual_eval_keys/test_v1.json")
    parser.add_argument("--original", type=Path)
    parser.add_argument("--annotated", type=Path)
    parser.add_argument("--exclude", default=",".join(DEFAULT_EXCLUDE))
    parser.add_argument("--out-dir", type=Path, default=ROOT / "experiments/scores/test_v1")
    parser.add_argument("--name", default="judge_crosscheck_deepseek")
    args = parser.parse_args(argv)

    key = json.loads(args.key.read_text(encoding="utf-8"))
    sheet_path = Path(key["sheet"]["path"])
    original = args.original or (sheet_path if sheet_path.is_absolute() else ROOT / sheet_path)
    annotated = args.annotated or original.with_name(original.stem + "_annotated.xlsx")
    if sha256_file(original) != key["sheet"]["sha256"]:
        print(f"error: {original} is not the sheet recorded in the key", file=sys.stderr)
        return 2
    problems, author = verify_sheet(original, annotated)
    if problems:
        print("error: the annotated sheet differs from the original beyond label and notes:\n  "
              + "\n  ".join(problems[:20]), file=sys.stderr)
        return 2
    manifest = json.loads((args.crosscheck_run / "manifest.json").read_text(encoding="utf-8"))
    complete = json.loads((args.crosscheck_run / "complete.json").read_text(encoding="utf-8"))
    if manifest["key"]["sha256"] != sha256_file(args.key):
        print("error: the cross-check run used a different key", file=sys.stderr)
        return 2
    judge_manifest = json.loads((args.judge_run / "manifest.json").read_text(encoding="utf-8"))
    exclude = {r.strip() for r in args.exclude.split(",") if r.strip()}
    if exclude - {r["row"] for r in key["rows"]}:
        print(f"error: --exclude names unknown rows {sorted(exclude - {r['row'] for r in key['rows']})}",
              file=sys.stderr)
        return 2
    rows = build_rows(key, author, _read_calls(args.judge_run), read_crosscheck(args.crosscheck_run), exclude)
    invalid_rows = [{"row": r["row"], "task": r["task"], "deepseek_invalid": r["deepseek_invalid"]}
                    for r in rows if r["deepseek"] is None]
    result = {
        "kind": "judge_crosscheck_agreement", "exploratory": True, "split": key["split"],
        "decision_record": manifest["decision_record"]["path"],
        "deepseek_run": {"run_id": manifest["run_id"], "model_requested": manifest["model"],
                         "models_returned": complete["models_returned"], "rows": len(rows),
                         "valid": len(rows) - len(invalid_rows), "invalid": len(invalid_rows),
                         "invalid_reasons": dict(Counter(r["deepseek_invalid"].split(":")[0] for r in invalid_rows)),
                         "cost_usd": complete["cost_usd"], "cost_usd_at_peak": complete["cost_usd_at_peak"],
                         "balance": complete["balance"].get("spent") or complete["balance"].get("note"),
                         "price_periods": complete["price_periods"],
                         "reasoning_returned": complete["reasoning_returned"]},
        "judge_run": judge_manifest["run_id"], "judge_model": judge_manifest["model"],
        "key": {"path": str(args.key.relative_to(ROOT)) if ROOT in args.key.parents else str(args.key),
                "sha256": sha256_file(args.key)},
        "sheets": {"annotated": {"sha256": sha256_file(annotated), "committed": False}},
        "annotation_note": DEFAULT_NOTE, "excluded_rows": sorted(exclude),
        "kappa": "Cohen's kappa, unweighted; confusion-matrix rows are the first named rater",
        "not_included": "passage text and the rater's notes",
        **compute(rows),
        "disagreements_deepseek_vs_author": [
            {k: r[k] for k in ("row", "task", "unit", "item_text", "author", "deepseek", "astra", "deepseek_reason",
                               "excluded_in_sensitivity")}
            | ({"binary_disagreement": binary(r["author"]) != binary(r["deepseek"])} if r["task"] == "support" else {})
            for r in rows if r["deepseek"] is not None and r["deepseek"] != r["author"]],
        "invalid_rows": invalid_rows,
        "rows": [{k: r[k] for k in ("row", "task", "author", "astra", "deepseek", "deepseek_invalid",
                                    "excluded_in_sensitivity")} for r in rows],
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
