#!/usr/bin/env python3
"""Three judges (frozen gpt-6.2-astra, DeepSeek, Gemini) vs the author on the manual-evaluation sample (exploratory).

    python3 scripts/score_judge_panel.py --judge-run experiments/judge/<frozen judge run> \
        --crosscheck deepseek=experiments/judge_crosscheck/<run> --crosscheck gemini=experiments/judge_crosscheck/<run> \
        [--key experiments/manual_eval_keys/test_v1.json] [--annotated <sheet>] [--exclude S001,...] \
        [--out-dir experiments/scores/test_v1] [--name judge_panel]

Decision record: docs/decisions/2026-12-02_judge_crosscheck_deepseek.md (amendment 1).
Not run: the Gemini judge was cancelled before any Gemini judgment (amendment 2), so this
script was never applied to the thesis data. It is kept with its tests.

Each measure is given for all rows and without ``--exclude`` (the rows discussed
with the AI assistant before labelling). Judgments: support with three classes,
support as supported vs other, and restatement. Measures: n, raw agreement,
Cohen's kappa (unweighted) and the confusion matrix.

1. Each judge vs the author, on the judge's valid rows, and on the rows where
   all judges are valid.
2. Every pair of judges, on the rows where both are valid.
3. The majority label of the three judges vs the author, on the rows where all
   three are valid. The majority label is the label that at least two judges
   give; for support with three classes and three different labels it is the
   middle label, partially_supported (the median of supported >
   partially_supported > not_supported). Supported vs other and restatement
   always have a majority (the majority of the binary labels equals the binary
   form of the median).
4. Leniency: among the rows the author labelled partially_supported or
   not_supported, how many each judge (and the majority) labelled supported;
   and the reverse (author supported, judge other).
5. Per cross-check judge: the run (returned model names, output mode, invalid
   outputs, cost), a three-way comparison with the frozen judge and the author,
   and every disagreement with the author (row id, item text, labels, the
   judge's reason).

Also checked: every cross-check judge received the identical system and user
prompt for every row. No passage text and no rater notes are written.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from itertools import combinations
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
from score_judge_crosscheck import read_crosscheck  # noqa: E402

JUDGMENTS = {"support_three_class": "support, 3 classes", "support_binary": "support, supported vs other",
             "restatement": "restatement"}
CATEGORIES = {"support_three_class": SUPPORT_LABELS, "support_binary": BINARY_LABELS,
              "restatement": QUESTION_LABELS}
VERSIONS = {"all_rows": "all rows", "excluding_discussed_rows": "excluding the 5 discussed rows"}
ORDINAL = {"not_supported": 0, "partially_supported": 1, "supported": 2}
THREE_WAY = ("all_three_agree", "only_judge_agrees_with_author", "only_astra_agrees_with_author",
             "judges_agree_author_differs", "all_three_differ")
DISPLAY = {"astra": "astra", "deepseek": "DeepSeek", "gemini": "Gemini", "majority": "majority"}


def _task(judgment: str) -> str:
    return "restatement" if judgment == "restatement" else "support"


def _conv(label: str, judgment: str) -> str:
    return binary(label) if judgment == "support_binary" else label


def majority_label(labels: list[str | None], task: str) -> str | None:
    """Majority of the judges' labels (support: the ordinal median); None if any label is missing."""
    if any(label is None for label in labels):
        return None
    if task == "support":
        return sorted(labels, key=ORDINAL.__getitem__)[len(labels) // 2]
    return Counter(labels).most_common(1)[0][0]


def compare(rows, a, b, judgment) -> dict[str, Any]:
    """Agreement of two raters (functions of a row) on one judgment, over the rows where both have a label."""
    pairs = []
    for r in rows:
        if r["task"] != _task(judgment):
            continue
        x, y = a(r), b(r)
        if x is not None and y is not None:
            pairs.append((_conv(x, judgment), _conv(y, judgment)))
    return agreement(pairs, CATEGORIES[judgment])


def _rater(name: str):
    if name == "author":
        return lambda r: r["author"]
    if name == "majority":
        return lambda r: r["majority"]
    return lambda r: r["labels"][name]


def three_way(rows, judge: str, judgment: str) -> dict[str, int]:
    counts: Counter = Counter()
    for r in rows:
        a, d, j = r["author"], r["labels"][judge], r["labels"]["astra"]
        if r["task"] != _task(judgment) or d is None or j is None:
            continue
        a, d, j = (_conv(x, judgment) for x in (a, d, j))
        key = ("all_three_agree" if a == d == j else "only_judge_agrees_with_author" if d == a
               else "only_astra_agrees_with_author" if j == a else "judges_agree_author_differs" if d == j
               else "all_three_differ")
        counts[key] += 1
    return {"n": sum(counts.values()), **{k: counts.get(k, 0) for k in THREE_WAY}}


def leniency(rows, raters: list[str]) -> dict[str, Any]:
    support = [r for r in rows if r["task"] == "support"]
    out: dict[str, Any] = {}
    for name, keep, hit in (("author_partially_or_not__judge_supported", lambda r: r["author"] != "supported",
                             lambda label: label == "supported"),
                            ("author_supported__judge_other", lambda r: r["author"] == "supported",
                             lambda label: label != "supported")):
        subset = [r for r in support if keep(r)]
        out[name] = {"rows": len(subset), **{
            rater: {"valid": sum(1 for r in subset if _rater(rater)(r) is not None),
                    "count": sum(1 for r in subset if _rater(rater)(r) is not None and hit(_rater(rater)(r)))}
            for rater in raters}}
    return out


def unanimity(rows, judges: list[str], judgment: str) -> dict[str, int]:
    unanimous = [r for r in rows if r["task"] == _task(judgment) and all(r["labels"][j] is not None for j in judges)
                 and len({_conv(r["labels"][j], judgment) for j in judges}) == 1]
    return {"rows_all_judges_agree": len(unanimous),
            "author_agrees": sum(1 for r in unanimous if _conv(r["author"], judgment)
                                 == _conv(r["labels"][judges[0]], judgment))}


def block(rows, judges: list[str], cross: list[str]) -> dict[str, Any]:
    common = [r for r in rows if all(r["labels"][j] is not None for j in judges)]
    author = _rater("author")
    return {
        "per_judge_vs_author": {j: {g: compare(rows, author, _rater(j), g) for g in JUDGMENTS} for j in judges},
        "per_judge_vs_author_common_rows": {j: {g: compare(common, author, _rater(j), g) for g in JUDGMENTS}
                                            for j in judges},
        "pairwise": {f"{a}_vs_{b}": {g: compare(rows, _rater(a), _rater(b), g) for g in JUDGMENTS}
                     for a, b in combinations(judges, 2)},
        "majority_vs_author": {g: compare(common, author, _rater("majority"), g) for g in JUDGMENTS},
        "unanimity": {g: unanimity(rows, judges, g) for g in JUDGMENTS},
        "leniency": leniency(rows, [*judges, "majority"]),
        "three_way": {j: {g: three_way(rows, j, g) for g in JUDGMENTS} for j in cross},
    }


def run_summary(run_dir: Path, chosen: dict[str, dict[str, Any]]) -> dict[str, Any]:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    complete = json.loads((run_dir / "complete.json").read_text(encoding="utf-8"))
    resumes = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((run_dir / "resumes").glob("*.json"))] \
        if (run_dir / "resumes").exists() else []
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((run_dir / "calls").glob("*.json"))]
    invalid = {r["row"]: r["parse"]["reason"] for r in chosen.values() if not r["parse"]["valid"]}
    probe_cost = sum(p.get("cost_usd") or 0 for p in manifest.get("output_mode_probe") or [])
    return {"run_id": manifest["run_id"], "provider": manifest["provider"],
            "sdk": manifest.get("sdk"), "model_requested": manifest["model"],
            "models_returned": dict(Counter(r["model_returned"] or "(none)" for r in records)),
            "output_mode": manifest.get("output_mode") or "json_object",
            "output_mode_probe": [{k: p[k] for k in ("mode", "task", "accepted", "status_code")}
                                  for p in manifest.get("output_mode_probe") or []],
            "calls": len(records), "resumes": len(resumes),
            "rows": len(chosen), "valid": len(chosen) - len(invalid), "invalid": len(invalid),
            "invalid_reasons": dict(Counter(v.split(":")[0] for v in invalid.values())),
            "aborted": [x["aborted"] for x in [complete, *resumes] if x.get("aborted")],
            "cost_usd": round(sum(r["cost_usd"] for r in records) + probe_cost, 4),
            "cost_usd_probe": round(probe_cost, 6),
            "balance": (complete.get("balance") or {}).get("spent")}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--judge-run", type=Path, required=True)
    parser.add_argument("--crosscheck", action="append", required=True, help="NAME=RUN_DIR (repeat)")
    parser.add_argument("--key", type=Path, default=ROOT / "experiments/manual_eval_keys/test_v1.json")
    parser.add_argument("--original", type=Path)
    parser.add_argument("--annotated", type=Path)
    parser.add_argument("--exclude", default=",".join(DEFAULT_EXCLUDE))
    parser.add_argument("--out-dir", type=Path, default=ROOT / "experiments/scores/test_v1")
    parser.add_argument("--name", default="judge_panel")
    args = parser.parse_args(argv)

    cross = {}
    for spec in args.crosscheck:
        name, _, path = spec.partition("=")
        if not name or not path or name in ("astra", "author", "majority"):
            parser.error(f"--crosscheck expects NAME=RUN_DIR with a new name, got {spec!r}")
        cross[name] = Path(path)
    key = json.loads(args.key.read_text(encoding="utf-8"))
    sheet_path = Path(key["sheet"]["path"])
    original = args.original or (sheet_path if sheet_path.is_absolute() else ROOT / sheet_path)
    annotated = args.annotated or original.with_name(original.stem + "_annotated.xlsx")
    if sha256_file(original) != key["sheet"]["sha256"]:
        print(f"error: {original} is not the sheet recorded in the key", file=sys.stderr)
        return 2
    problems, author = verify_sheet(original, annotated)
    exclude = {r.strip() for r in args.exclude.split(",") if r.strip()}
    if exclude - {r["row"] for r in key["rows"]}:
        problems.append(f"--exclude names unknown rows {sorted(exclude - {r['row'] for r in key['rows']})}")
    chosen = {name: read_crosscheck(run) for name, run in cross.items()}
    for name, run in cross.items():
        if json.loads((run / "manifest.json").read_text(encoding="utf-8"))["key"]["sha256"] != sha256_file(args.key):
            problems.append(f"{name}: the run used a different key")
    if problems:
        print("error:\n  " + "\n  ".join(problems[:20]), file=sys.stderr)
        return 2

    astra_calls = _read_calls(args.judge_run)
    judges = ["astra", *cross]
    rows, prompt_mismatch = [], []
    for r in key["rows"]:
        task = "support" if r["row"].startswith("S") else "restatement"
        digest = r["judge_input_sha256"]
        astra = (astra_calls.get(digest) or {}).get("judgment")
        labels, reasons, invalid = {"astra": astra["label"] if astra else None}, {}, {}
        for name in cross:
            record = chosen[name].get(digest)
            valid = bool(record and record["parse"]["valid"])
            labels[name] = record["judgment"]["label"] if valid else None
            reasons[name] = record["judgment"]["reason"] if valid else None
            invalid[name] = None if valid else (record["parse"]["reason"] if record else "not_called")
        prompts = {(rec["system_prompt_sha256"], rec["user_prompt_sha256"])
                   for rec in (chosen[n].get(digest) for n in cross) if rec}
        if len(prompts) > 1:
            prompt_mismatch.append(r["row"])
        rows.append({"row": r["row"], "task": task, "unit": r["unit"], "item_text": r["item_text"],
                     "author": author["support" if task == "support" else "question"][r["row"]],
                     "labels": labels, "reasons": reasons, "invalid": invalid,
                     "majority": majority_label([labels[j] for j in judges], task),
                     "excluded_in_sensitivity": r["row"] in exclude})

    judge_manifest = json.loads((args.judge_run / "manifest.json").read_text(encoding="utf-8"))
    names = list(cross)
    result = {
        "kind": "judge_panel_agreement", "exploratory": True, "split": key["split"],
        "judges": {"astra": {"run_id": judge_manifest["run_id"], "model": judge_manifest["model"],
                             "role": "frozen judge"},
                   **{n: run_summary(cross[n], chosen[n]) for n in names}},
        "identical_prompts_across_crosscheck_judges": not prompt_mismatch, "prompt_mismatch_rows": prompt_mismatch,
        "majority_rule": "per row, the label given by at least two of the three judges; support with three "
                         "different labels: partially_supported (ordinal median); rows with any invalid judge "
                         "output are left out",
        "key": {"path": str(args.key.relative_to(ROOT)) if ROOT in args.key.parents else str(args.key),
                "sha256": sha256_file(args.key)},
        "sheets": {"annotated": {"sha256": sha256_file(annotated), "committed": False}},
        "annotation_note": DEFAULT_NOTE, "excluded_rows": sorted(exclude),
        "kappa": "Cohen's kappa, unweighted; confusion-matrix rows are the first named rater",
        "not_included": "passage text and the rater's notes",
        **{v: block([r for r in rows if keep(r)], judges, names)
           for v, keep in (("all_rows", lambda r: True),
                           ("excluding_discussed_rows", lambda r: not r["excluded_in_sensitivity"]))},
        "disagreements_with_author": {
            n: [{"row": r["row"], "task": r["task"], "unit": r["unit"], "item_text": r["item_text"],
                 "author": r["author"], "labels": r["labels"], "reason": r["reasons"][n],
                 "binary_disagreement": (binary(r["author"]) != binary(r["labels"][n])) if r["task"] == "support"
                 else None, "excluded_in_sensitivity": r["excluded_in_sensitivity"]}
                for r in rows if r["labels"][n] is not None and r["labels"][n] != r["author"]] for n in names},
        "invalid_rows": {n: [{"row": r["row"], "task": r["task"], "reason": r["invalid"][n]}
                             for r in rows if r["invalid"][n]] for n in names},
        "rows": [{"row": r["row"], "task": r["task"], "author": r["author"], **r["labels"], "majority": r["majority"],
                  "excluded_in_sensitivity": r["excluded_in_sensitivity"]} for r in rows],
        "git": git_info(ROOT),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / f"{args.name}.json").open("x", encoding="utf-8") as handle:  # written once
        handle.write(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    with (args.out_dir / f"{args.name}.md").open("x", encoding="utf-8") as handle:
        handle.write(format_report(result, judges, names) + "\n")
    print(f"written {args.out_dir / args.name}.json and .md")
    return 0


def _row(a: dict[str, Any]) -> str:
    return f"{a['n']} | {_f(a['raw_agreement'], True)} ({a['agree']}/{a['n']}) | {_f(a['cohen_kappa'])}"


def format_report(result: dict[str, Any], judges: list[str], names: list[str]) -> str:
    d = DISPLAY.get
    out = ["# Three judges vs the author: agreement (test split, manual-evaluation sample, exploratory)", "",
           "Judges: " + "; ".join(f"{d(j, j)} (`{result['judges'][j]['run_id']}`)" for j in judges) + ".", "",
           f"Identical system and user prompts for every row across {', '.join(d(n, n) for n in names)}: "
           f"{'yes' if result['identical_prompts_across_crosscheck_judges'] else 'NO'}.", "",
           "Majority rule: " + result["majority_rule"] + ".", "",
           "Annotation: " + result["annotation_note"]["en"], "", "## Runs", "",
           "| Judge | model requested | models returned | output mode | valid | invalid | cost (USD) |",
           "|---|---|---|---|---:|---:|---:|"]
    for n in names:
        s = result["judges"][n]
        out.append(f"| {d(n, n)} | `{s['model_requested']}` | {s['models_returned']} | {s['output_mode']} | "
                   f"{s['valid']} | {s['invalid']} {s['invalid_reasons'] or ''} | {s['cost_usd']} |")
    for title, field_ in (("Each judge vs the author (each judge's valid rows)", "per_judge_vs_author"),
                          ("Each judge vs the author (rows where all judges are valid)",
                           "per_judge_vs_author_common_rows")):
        out += ["", f"## {title}", "", "| Version | Judge | Judgment | n | Raw agreement | Cohen's κ |",
                "|---|---|---|---:|---:|---:|"]
        for v, vname in VERSIONS.items():
            for j in judges:
                for g, gname in JUDGMENTS.items():
                    out.append(f"| {vname} | {d(j, j)} | {gname} | {_row(result[v][field_][j][g])} |")
    out += ["", "## Judge pairs", "", "| Version | Pair | Judgment | n | Raw agreement | Cohen's κ |",
            "|---|---|---|---:|---:|---:|"]
    for v, vname in VERSIONS.items():
        for pair, by in result[v]["pairwise"].items():
            a, b = pair.split("_vs_")
            for g, gname in JUDGMENTS.items():
                out.append(f"| {vname} | {d(a, a)} – {d(b, b)} | {gname} | {_row(by[g])} |")
    out += ["", "## Majority of the three judges vs the author", "",
            "| Version | Judgment | n | Raw agreement | Cohen's κ | rows where all judges agree | author agrees |",
            "|---|---|---:|---:|---:|---:|---:|"]
    for v, vname in VERSIONS.items():
        for g, gname in JUDGMENTS.items():
            u = result[v]["unanimity"][g]
            out.append(f"| {vname} | {gname} | {_row(result[v]['majority_vs_author'][g])} | "
                       f"{u['rows_all_judges_agree']} | {u['author_agrees']} |")
    out += ["", "## Leniency", "", "| Version | Author label → judge label | rows | "
            + " | ".join(d(r, r) for r in [*judges, "majority"]) + " |",
            "|---|---|---:|" + "---:|" * (len(judges) + 1)]
    for v, vname in VERSIONS.items():
        for k, label in (("author_partially_or_not__judge_supported", "partially or not → supported"),
                         ("author_supported__judge_other", "supported → other")):
            le = result[v]["leniency"][k]
            out.append(f"| {vname} | {label} | {le['rows']} | "
                       + " | ".join(f"{le[r]['count']} (of {le[r]['valid']})" for r in [*judges, "majority"]) + " |")
    out += ["", "## Three-way comparison (cross-check judge, frozen judge, author)", "",
            "| Version | Judge | Judgment | n | " + " | ".join(k.replace("_", " ") for k in THREE_WAY) + " |",
            "|---|---|---|---:|" + "---:|" * len(THREE_WAY)]
    for v, vname in VERSIONS.items():
        for n in names:
            for g, gname in JUDGMENTS.items():
                t = result[v]["three_way"][n][g]
                out.append(f"| {vname} | {d(n, n)} | {gname} | {t['n']} | " + " | ".join(str(t[k]) for k in THREE_WAY)
                           + " |")
    out += ["", "## Confusion matrices (all rows, support with three classes and restatement)", ""]
    for j in [*judges, "majority"]:
        for g in ("support_three_class", "restatement"):
            a = (result["all_rows"]["majority_vs_author"][g] if j == "majority"
                 else result["all_rows"]["per_judge_vs_author"][j][g])
            out += [f"**author vs {d(j, j)}, {JUDGMENTS[g]}**", "", *_matrix_md(a, CATEGORIES[g], "author", d(j, j)), ""]
    for n in names:
        out += [f"## {d(n, n)}–author disagreements", "",
                "Support: three-class disagreements; \"binary\" marks those that also disagree on supported vs other; "
                "\"discussed\" marks the 5 rows discussed with the assistant.", ""]
        for x in result["disagreements_with_author"][n]:
            flags = [f for f, on in (("binary", x["binary_disagreement"]), ("discussed", x["excluded_in_sensitivity"]))
                     if on]
            others = ", ".join(f"{d(j, j)}: {x['labels'][j]}" for j in judges if j != n)
            out += [f"### {x['row']} ({x['task']}, {x['unit']}{'; ' + ', '.join(flags) if flags else ''})", "",
                    "Item: " + x["item_text"].replace("\n", " / "), "",
                    f"Author: **{x['author']}**. {d(n, n)}: **{x['labels'][n]}**. {others}.", "",
                    f"{d(n, n)} reason: {x['reason']}", ""]
        out += [f"Invalid {d(n, n)} outputs: "
                + (", ".join(f"{i['row']} ({i['reason'].split(':')[0]})" for i in result["invalid_rows"][n]) or "none")
                + ".", ""]
    return "\n".join(out)


if __name__ == "__main__":
    raise SystemExit(main())
