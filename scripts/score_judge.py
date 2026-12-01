#!/usr/bin/env python3
"""Summarize an LLM-judge run per condition (Chapter 5 metrics).

    python3 scripts/score_judge.py experiments/judge/<run_id> [--examples 5] [--out x.json]

Per condition and per unit (explanation sentences, graph elements, relations):
- the share of items in each class:
  - passages items: supported, partially_supported, not_supported;
  - question items: question_correct, question_incorrect;
  - none;
  - judge_invalid: no usable judgment.
- supported-element rate (strict): (supported + question_correct) / all items.
  partially_supported, not_supported, incorrect restatements and none count as
  unsupported.
- lenient rate: also counts partially_supported (sensitivity check only).

A question item counts as question_correct only if its quote is verbatim in the
stem and the judge labels the restatement correct. A passages item that cites
nothing, or a passage outside E_q, is not_supported without a judge call.

Also reported:
- restatement accuracy;
- path consistency: the share of judged support paths whose best-supported
  option (judged without seeing the system's answer) is the system's answer;
  paths whose best option is another option or "none" are counted separately;
- key-finding coverage: covered (output, finding) pairs / all pairs;
- judge cost: the total, and per condition the cost of the tasks that
  condition uses (shared tasks count fully for each condition).

Examples: ``--examples N`` draws N random occurrences per label (fixed seed)
with item text, cited passage ids, label and the judge's reason.
``--all-label LABEL`` lists every distinct item with that label (e.g.
partially_supported).

A negative-control run (``scripts/run_judge_control.py``) is scored as a label
distribution of its support judgments.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

UNITS = ("sentence", "element", "relation")
CLASSES = ("supported", "partially_supported", "not_supported", "question_correct", "question_incorrect", "none",
           "judge_invalid")


def example_reason(occ: dict[str, Any], record: dict[str, Any] | None) -> str | None:
    if occ.get("grounding") == "none":
        return "The output declares no source for this item (grounding=none)."
    if occ.get("auto_reason"):
        return occ["auto_reason"]
    if record and record["judgment"]:
        reason = record["judgment"].get("reason")
        if occ.get("quote_verbatim") is False:
            return f"The quote does not match the stem verbatim. Judge: {reason}"
        return reason
    return record["parse"]["reason"] if record else None


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def item_class(occ: dict[str, Any], judgment: dict[str, Any] | None) -> str:
    grounding = occ["grounding"]
    if grounding == "none":
        return "none"
    if grounding == "passages":
        if occ.get("auto_label"):
            return occ["auto_label"]
        return judgment["label"] if judgment else "judge_invalid"
    if judgment is None:
        return "judge_invalid"
    return "question_correct" if judgment["label"] == "correct" and occ.get("quote_verbatim") else "question_incorrect"


def path_class(occ: dict[str, Any], judgment: dict[str, Any]) -> str:
    """best_is_selected / best_is_other / best_is_none, from the judge's best option and the system's answer."""
    best = judgment["best_supported_option"]
    return "best_is_none" if best == "none" else ("best_is_selected" if best == occ["selected"] else "best_is_other")


def _ratio(a: float, b: float) -> float | None:
    return a / b if b else None


EXAMPLE_FIELDS = ("condition", "question_id", "unit", "locator", "item_text", "passage_ids", "question_quote",
                  "finding", "selected", "best_supported_option", "reason")


def _read_calls(run_dir: Path) -> dict[str, dict[str, Any]]:
    calls = {}
    for path in sorted((run_dir / "calls").glob("*.json")):
        record = read_json(path)
        calls[record["input_sha256"]] = record
    return calls


def _distinct(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    unique: dict[Any, dict[str, Any]] = {}
    for e in entries:
        key = e.get("input_hash") or (e["question_id"], e.get("item_text"), tuple(e.get("passage_ids", [])))
        unique.setdefault(key, e)
    return list(unique.values())


def _cost_summary(calls: dict[str, dict[str, Any]]) -> dict[str, Any]:
    all_calls = list(calls.values())
    return {"calls": len(all_calls), "invalid": sum(1 for c in all_calls if not c["parse"]["valid"]),
            "api_errors": sum(1 for c in all_calls if not c["api_ok"]),
            "cost_usd": round(sum(c["cost_usd"] for c in all_calls), 4),
            "tokens": {k: sum((c["usage"][k] or 0) for c in all_calls)
                       for k in ("input_tokens", "output_tokens", "reasoning_tokens")}}


def score_control(run_dir: Path) -> dict[str, Any]:
    """Label distribution of a negative-control run (support items with passages of another question)."""
    manifest = read_json(run_dir / "manifest.json")
    items = read_json(run_dir / "items.json")
    calls = _read_calls(run_dir)
    labels = Counter()
    rows = []
    for item in items["items"]:
        record = calls.get(item["input_hash"])
        label = "not_judged" if record is None else (record["judgment"] or {}).get("label", "judge_invalid")
        labels[label] += 1
        rows.append({**{k: item[k] for k in ("question_id", "item_text", "original_passage_ids",
                                             "donor_question_id", "passage_ids")},
                     "label": label, "reason": record["judgment"]["reason"] if record and record["judgment"] else None})
    return {"judge_run": manifest["run_id"], "kind": "negative_control", "items": len(items["items"]),
            "labels": {k: labels.get(k, 0) for k in ("not_supported", "partially_supported", "supported",
                                                     "judge_invalid", "not_judged")},
            "judge": _cost_summary(calls), "rows": rows}


def score_judge(run_dir: Path, examples: int = 0, seed: int = 0,
                all_labels: tuple[str, ...] = ()) -> dict[str, Any]:
    manifest = read_json(run_dir / "manifest.json")
    if manifest.get("kind") == "negative_control":
        return score_control(run_dir)
    items = read_json(run_dir / "items.json")
    calls = _read_calls(run_dir)
    conditions = [r["label"] for r in manifest["judged_runs"]]

    summary: dict[str, Any] = {}
    labelled: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for cond in conditions:
        occs = [o for o in items["occurrences"] if o["condition"] == cond]
        units = {}
        for unit in UNITS:
            classes = Counter()
            for o in (x for x in occs if x["unit"] == unit):
                if o.get("task") and o["input_hash"] not in calls:
                    classes["not_judged"] += 1
                    continue
                record = calls.get(o.get("input_hash"))
                judgment = record["judgment"] if record else None
                label = item_class(o, judgment)
                classes[label] += 1
                labelled[label].append({**o, "reason": example_reason(o, record)})
            total = sum(v for k, v in classes.items() if k != "not_judged")
            units[unit] = {
                "items": total,
                "counts": {c: classes.get(c, 0) for c in CLASSES} | ({"not_judged": classes["not_judged"]}
                                                                    if classes.get("not_judged") else {}),
                "shares": {c: _ratio(classes.get(c, 0), total) for c in CLASSES},
                "supported_element_rate": _ratio(classes["supported"] + classes["question_correct"], total),
                "supported_element_rate_lenient": _ratio(classes["supported"] + classes["partially_supported"]
                                                         + classes["question_correct"], total),
            }
        question_items = [o for o in occs if o.get("task") == "restatement" and o["input_hash"] in calls]
        restated = [calls[o["input_hash"]]["judgment"] for o in question_items]
        paths = [(o, calls[o["input_hash"]]["judgment"]) for o in occs
                 if o["unit"] == "path" and o["input_hash"] in calls]
        coverage = [calls[o["input_hash"]]["judgment"] for o in occs
                    if o["unit"] == "coverage" and o["input_hash"] in calls]
        for o in occs:
            if o["unit"] not in ("path", "coverage") or o["input_hash"] not in calls:
                continue
            record = calls[o["input_hash"]]
            j = record["judgment"]
            if j is None:
                key = "judge_invalid"
            elif o["unit"] == "path":
                key = f"path_{path_class(o, j)}"
            else:
                key = f"coverage_{j['label']}"
            labelled[key].append({**o, "reason": example_reason(o, record),
                                  "best_supported_option": (j or {}).get("best_supported_option")})
        used = {o["input_hash"] for o in occs if o.get("input_hash") in calls}
        summary[cond] = {
            "units": units,
            "restatement": {"judged": len(restated),
                            "correct": sum(1 for j in restated if j and j["label"] == "correct"),
                            "accuracy": _ratio(sum(1 for j in restated if j and j["label"] == "correct"),
                                               sum(1 for j in restated if j)),
                            "quote_not_verbatim": sum(1 for o in question_items if not o.get("quote_verbatim"))},
            "path": {"paths": len(paths),
                     "judged": sum(1 for _, j in paths if j),
                     **{f"best_is_{c}": sum(1 for o, j in paths if j and path_class(o, j) == f"best_is_{c}")
                        for c in ("selected", "other", "none")},
                     "consistency_rate": _ratio(
                         sum(1 for o, j in paths if j and path_class(o, j) == "best_is_selected"),
                         sum(1 for _, j in paths if j))},
            "coverage": {"pairs": len(coverage),
                         "covered": sum(1 for j in coverage if j and j["label"] == "covered"),
                         "coverage_rate": _ratio(sum(1 for j in coverage if j and j["label"] == "covered"),
                                                 sum(1 for j in coverage if j))},
            "judge_cost_usd_attributed": round(sum(calls[h]["cost_usd"] for h in used), 4),
        }

    rng = random.Random(seed)
    samples = {}
    if examples:
        for label in sorted(labelled):
            pool = _distinct(labelled[label])
            samples[label] = [{"label": label, **{k: e.get(k) for k in EXAMPLE_FIELDS}}
                              for e in rng.sample(pool, min(examples, len(pool)))]
    listed = {}
    for label in all_labels:
        # every distinct judge input with this label, with the conditions that produced it
        entries = labelled.get(label, [])
        conds = defaultdict(list)
        for e in entries:
            conds[e.get("input_hash") or id(e)].append(e["condition"])
        listed[label] = [{"label": label, **{k: e.get(k) for k in EXAMPLE_FIELDS},
                          "conditions": sorted(set(conds[e.get("input_hash") or id(e)]))}
                         for e in sorted(_distinct(entries), key=lambda e: (e["question_id"], e.get("locator") or ""))]
    return {
        "judge_run": manifest["run_id"],
        "judged_runs": manifest["judged_runs"],
        "conditions": summary,
        "judge": _cost_summary(calls),
        "examples": samples,
        "all_with_label": listed,
    }


def _pct(x: float | None) -> str:
    return "–" if x is None else f"{x:.1%}"


def format_control(score: dict[str, Any]) -> str:
    labels = score["labels"]
    j = score["judge"]
    return (f"Negative control {score['judge_run']}: {score['items']} support items with passages of another question\n"
            + "\n".join(f"  {k:<20} {v}" for k, v in labels.items())
            + f"\nJudge calls {j['calls']} (invalid {j['invalid']}), cost ${j['cost_usd']:.4f}")


def format_summary(score: dict[str, Any]) -> str:
    if score.get("kind") == "negative_control":
        return format_control(score)
    conds = list(score["conditions"])
    lines = [f"Judge run {score['judge_run']}: " + ", ".join(f"{r['label']}={r['run_id']}:{r['view']}"
                                                              for r in score["judged_runs"])]
    header = f"{'':<36}" + "".join(f"{c:>14}" for c in conds)
    lines.append(header)
    for unit in UNITS:
        for cls in CLASSES:
            lines.append(f"{unit + ' ' + cls:<36}" + "".join(
                f"{_pct(score['conditions'][c]['units'][unit]['shares'][cls]):>14}" for c in conds))
        lines.append(f"{unit + ' supported-element rate':<36}" + "".join(
            f"{_pct(score['conditions'][c]['units'][unit]['supported_element_rate']):>14}" for c in conds))
        lines.append(f"{unit + ' (lenient, incl. partial)':<36}" + "".join(
            f"{_pct(score['conditions'][c]['units'][unit]['supported_element_rate_lenient']):>14}" for c in conds))
        lines.append(f"{unit + ' items':<36}" + "".join(
            f"{score['conditions'][c]['units'][unit]['items']:>14}" for c in conds))
    for key, label in (("restatement", "accuracy"), ("path", "consistency_rate"), ("coverage", "coverage_rate")):
        lines.append(f"{key + ' ' + label:<36}" + "".join(
            f"{_pct(score['conditions'][c][key][label]):>14}" for c in conds))
    lines.append(f"{'judge cost attributed (USD)':<36}" + "".join(
        f"{score['conditions'][c]['judge_cost_usd_attributed']:>14}" for c in conds))
    j = score["judge"]
    lines.append(f"Judge calls {j['calls']} (invalid {j['invalid']}, api errors {j['api_errors']}), "
                 f"cost ${j['cost_usd']:.4f}, tokens {j['tokens']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("judge_run", type=Path)
    parser.add_argument("--examples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--all-label", action="append", default=[],
                        help="list every distinct item with this label (repeatable)")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    score = score_judge(args.judge_run, args.examples, args.seed, tuple(args.all_label))
    print(format_summary(score))
    if args.out:
        if args.judge_run.resolve() in args.out.resolve().parents:
            print("error: do not write into the judge run directory", file=sys.stderr)
            return 2
        args.out.write_text(json.dumps(score, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
