#!/usr/bin/env python3
"""Exploratory statistics for a held-out split: test (Chapter 6) or the extension test_ext.

    python3 scripts/stats_test.py --run C1=<C1 run> --run C2=<C2 run> --run C3=<C3 run> \
        --judge experiments/judge/<test judge run> [--boot 10000] [--seed 20261129] --out-dir <dir>

C4 is C3 round 0, scored offline from the C3 run. C3 uses the fewest-findings
selection rule. The judge must have evaluated these exact runs and views. All
runs must be from one held-out split, which is read from their manifests.
scripts/stats_combined.py combines the two splits.

- Accuracy: paired exact McNemar tests (two-sided binomial test on the
  discordant pairs) for C1 vs C2, C2 vs C4 and C4 vs C3.
- Ratio metrics (accuracy; strict and lenient supported-element rates of
  sentences, elements and relations; restatement accuracy; path consistency;
  key-finding coverage): a question-level bootstrap (questions resampled with
  replacement; ``--boot`` replicates, fixed ``--seed``). A ratio metric is
  sum of numerators / sum of denominators over the resampled questions.
  Reported: the point estimate, the 95% percentile interval, and for each
  pair the 95% percentile interval of the paired difference (the same
  resampled questions for both conditions).

All results are exploratory (no correction for multiple comparisons).

Reference answers are read only through scripts/score_run.py. They and the
per-question correctness flags never appear in the output: only aggregate
counts, the McNemar tables and the bootstrap summaries are written.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for sub in ("src", "scripts"):
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))

import score_judge  # noqa: E402
import score_run  # noqa: E402
from experiment.inputs import is_held_out  # noqa: E402
from experiment.records import sha256_file  # noqa: E402

PAIRS = (("C1", "C2"), ("C2", "C4"), ("C4", "C3"))
VIEWS = {"C1": ("C1", "final"), "C2": ("C2", "final"), "C4": ("C3", "round0"), "C3": ("C3", "fewest")}
ORDER = tuple(VIEWS)
UNITS = ("sentence", "element", "relation")


def mcnemar_exact(a: list[bool], b: list[bool]) -> dict[str, Any]:
    """Exact two-sided McNemar test on paired booleans (a[i], b[i])."""
    both = sum(1 for x, y in zip(a, b) if x and y)
    only_a = sum(1 for x, y in zip(a, b) if x and not y)
    only_b = sum(1 for x, y in zip(a, b) if y and not x)
    neither = sum(1 for x, y in zip(a, b) if not x and not y)
    n = only_a + only_b
    k = min(only_a, only_b)
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"both_correct": both, "only_first_correct": only_a, "only_second_correct": only_b,
            "both_wrong": neither, "discordant": n, "p_value_exact_two_sided": p}


def judge_tallies(judge_dir: Path, questions: set[str]) -> dict[str, dict[str, dict[str, list[float]]]]:
    """Per condition, metric and question: [numerator, denominator] from a judge run."""
    items = score_judge.read_json(judge_dir / "items.json")
    calls = score_judge._read_calls(judge_dir)
    out: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(lambda: defaultdict(dict))

    def add(cond, metric, qid, num, den):
        cell = out[cond][metric].setdefault(qid, [0.0, 0.0])
        cell[0] += num
        cell[1] += den

    for o in items["occurrences"]:
        cond, qid, unit = o["condition"], o["question_id"], o["unit"]
        if cond not in VIEWS or qid not in questions:
            raise ValueError("judge items include a condition or question outside the test runs")
        record = calls.get(o.get("input_hash")) if o.get("input_hash") else None
        judgment = record["judgment"] if record else None
        if o.get("task") and record is None:
            raise ValueError("missing judge call for a test item; use score_judge.py for partial runs")
        if unit in UNITS:
            label = score_judge.item_class(o, judgment)
            add(cond, f"{unit}_strict", qid, label in ("supported", "question_correct"), 1)
            add(cond, f"{unit}_lenient", qid, label in ("supported", "partially_supported", "question_correct"), 1)
            if o.get("task") == "restatement" and judgment:
                add(cond, "restatement_accuracy", qid, judgment["label"] == "correct", 1)
        elif unit == "path" and judgment:
            add(cond, "path_consistency", qid, score_judge.path_class(o, judgment) == "best_is_selected", 1)
        elif unit == "coverage" and judgment:
            add(cond, "coverage", qid, judgment["label"] == "covered", 1)
    return out


def ratio(tally: dict[str, list[float]], sample: list[str]) -> float | None:
    num = sum(tally[q][0] for q in sample if q in tally)
    den = sum(tally[q][1] for q in sample if q in tally)
    return num / den if den else None


def percentile(values: list[float], q: float) -> float:
    values = sorted(values)
    pos = (len(values) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def interval(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"low": None, "high": None, "replicates": 0}
    return {"low": percentile(values, 0.025), "high": percentile(values, 0.975), "replicates": len(values)}


def bootstrap(tallies: dict[str, dict[str, dict[str, list[float]]]], questions: list[str], boot: int,
              seed: int) -> dict[str, Any]:
    metrics = sorted({m for cond in tallies.values() for m in cond})
    rng = random.Random(seed)
    draws = defaultdict(list)
    diffs = defaultdict(list)
    for _ in range(boot):
        sample = [questions[rng.randrange(len(questions))] for _ in questions]
        for m in metrics:
            values = {c: ratio(tallies[c][m], sample) if m in tallies[c] else None for c in ORDER if c in tallies}
            for c, v in values.items():
                if v is not None:
                    draws[(c, m)].append(v)
            for a, b in PAIRS:
                if values.get(a) is not None and values.get(b) is not None:
                    diffs[(a, b, m)].append(values[b] - values[a])
    result: dict[str, Any] = {"metrics": {}, "paired_differences": {}}
    for m in metrics:
        result["metrics"][m] = {}
        for c in ORDER:
            if c in tallies and m in tallies[c]:
                t = tallies[c][m]
                result["metrics"][m][c] = {"estimate": ratio(t, questions),
                                           "numerator": sum(v[0] for v in t.values()),
                                           "denominator": sum(v[1] for v in t.values()),
                                           "questions_with_items": sum(1 for v in t.values() if v[1]),
                                           "ci95": interval(draws[(c, m)])}
        result["paired_differences"][m] = {}
        for a, b in PAIRS:
            if a in tallies and b in tallies and m in tallies[a] and m in tallies[b]:
                point_a, point_b = ratio(tallies[a][m], questions), ratio(tallies[b][m], questions)
                result["paired_differences"][m][f"{b} - {a}"] = {
                    "estimate": None if point_a is None or point_b is None else point_b - point_a,
                    "ci95": interval(diffs[(a, b, m)])}
    return result


def validate_manifests(runs: dict[str, Path], judge: dict[str, Any] | None = None) -> None:
    """Check run identities before combining system answers with the judge's metrics."""
    split = score_run.read_json(runs["C1"] / "manifest.json").get("split")
    if split is None or not is_held_out(split):
        split = "test"  # so that the check below reports the C1 run
    sources = {}
    for label, run_dir in runs.items():
        path = run_dir / "manifest.json"
        manifest = score_run.read_json(path)
        if manifest.get("condition") != label or manifest.get("split") != split or not manifest.get("run_id"):
            raise ValueError(f"{path} must identify a {label} {split} run")
        sources[label] = (manifest["run_id"], sha256_file(path))

    if judge is None:
        return
    if judge.get("split") != split or not judge.get("run_id"):
        raise ValueError(f"the judge manifest must identify a {split} run")
    entries = judge.get("judged_runs", [])
    judged = {entry.get("label"): entry for entry in entries}
    if len(entries) != len(VIEWS) or judged.keys() != VIEWS.keys():
        raise ValueError("the judge manifest must contain exactly one entry for each of C1, C2, C3 and C4")
    for label, (source, view) in VIEWS.items():
        entry = judged[label]
        if entry.get("view") != view:
            raise ValueError(f"the judge must use the {view} view for {label}")
        if (entry.get("run_id"), entry.get("manifest_sha256")) != sources[source]:
            raise ValueError(f"judge entry {label} does not match the run ID or manifest hash of {source}")


def system_scores(
    runs: dict[str, Path], judge: dict[str, Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[bool]], list[str]]:
    """Redacted scores for the report, and per-question correctness (kept in memory only)."""
    validate_manifests(runs, judge)
    scores, correct = {}, {}
    questions: list[str] = []
    for cond, (source, view) in VIEWS.items():
        full = score_run.score_run(runs[source], round_=0 if view == "round0" else None, select="fewest", redact=False)
        ids = [e["question_id"] for e in full["per_question"]]
        if not questions:
            questions = ids
            if not ids or len(ids) != len(set(ids)):
                raise ValueError("test runs must contain a nonempty list of unique question IDs")
        if ids != questions:
            raise ValueError("runs cover different questions")
        correct[cond] = [bool(e["correct"]) for e in full["per_question"]]
        scores[cond] = score_run.redact_answers(full)
    sample = judge.get("question_sample") if judge else None
    if sample and set(sample.get("question_ids", [])) != set(questions):
        raise ValueError("judge sample does not cover the test runs; use score_judge.py for partial runs")
    return scores, correct, questions


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{x:.1%}"


def _ci(entry: dict[str, Any] | None, pct: bool = True) -> str:
    if not entry or entry.get("estimate") is None:
        return "—"
    f = _pct if pct else (lambda v: f"{v:+.3f}")
    lo, hi = entry["ci95"]["low"], entry["ci95"]["high"]
    if lo is None or hi is None:
        return "—"
    if pct and "numerator" not in entry:  # a difference
        return f"{entry['estimate'] * 100:+.1f} pp [{lo * 100:+.1f}, {hi * 100:+.1f}]"
    return f"{f(entry['estimate'])} [{f(lo)}, {f(hi)}]"


def report(scores: dict[str, dict[str, Any]], judge: dict[str, Any], stats: dict[str, Any],
           costs: dict[str, Any], frozen_tag: str, split: str = "test") -> str:
    """Markdown report: system summary, judge tables as in the pilot report, statistics, cost."""
    conds = [c for c in ORDER if c in scores]
    head = "| | " + " | ".join(conds) + " |\n|---|" + "---:|" * len(conds)
    title = "Held-out test split" if split == "test" else f"Extension split ({split})"
    lines = [f"# {title}: results (exploratory)", "",
             f"{stats['questions']} questions. Frozen configuration `{frozen_tag}`. C4 = C3 round 0 (offline); "
             "C3 = fewest-findings selection. All statistics are **exploratory**: no correction for multiple "
             "comparisons. Reference answers do not appear in this report.", "",
             "## Answers and outputs", "", head]
    row = lambda name, f: lines.append(f"| {name} | " + " | ".join(f(scores[c]) for c in conds) + " |")
    row("accuracy", lambda s: f"{s['answers']['correct']}/{s['answers']['n_questions']} "
                              f"({_pct(s['answers']['accuracy'])})")
    row("abstain", lambda s: str(s["answers"]["abstain"]))
    row("invalid outputs", lambda s: str(s["answers"]["invalid"]))
    row("missing", lambda s: str(s["answers"]["missing"]))
    row("citation validity (ids in E_q)", lambda s: _pct(s["citations"]["citation_validity_rate"]))
    for key, label in (("grounding", "sentences"), ("element_grounding", "elements"),
                       ("relation_grounding", "relations")):
        def g(s, key=key):
            src = s["grounding"] if key == "grounding" else s.get("graph", {}).get(key)
            if not src:
                return "—"
            sh = src["shares"]
            return f"Q {_pct(sh['question'])} · P {_pct(sh['passages'])} · N {_pct(sh['none'])}"
        row(f"grounding of {label} (question · passages · none)", g)
    row("question quotes verbatim", lambda s: _pct(s["grounding"]["question_quote_verbatim_rate"]))
    row("graph: all validators pass", lambda s: (f"{s['graph']['all_checks_passed']}/{s['graph']['validated']}"
                                                 if "graph" in s else "—"))
    row("graph: valid support path", lambda s: _pct(s["graph"]["support_path_valid_rate"]) if "graph" in s else "—")

    r = scores["C3"].get("repair")
    if r:
        lines += ["", "## C3 repair", "",
                  f"- entered repair: {r['entered_repair']} of {r['questions']}; repair rounds used: "
                  f"{r['repair_rounds_used']}",
                  f"- stop reasons: {r['stop_reasons']}",
                  f"- selected round (fewest findings): {r['selected_round']}",
                  "- findings per round: " + "; ".join(f"round {k}: total {v['total']}, mean {v['mean']}, "
                                                       f"zero {v['zero']}/{v['questions']}"
                                                       for k, v in r["findings_per_round"].items()),
                  f"- answer changes round 0 → final (counts): {r['answer_changes']}",
                  f"- invalid agent outputs: {r['invalid_agent_outputs']}"]

    lines += ["", "## Judge (same tables as the pilot report)", "", head]
    jc = judge["conditions"]
    for unit, name in (("sentence", "explanation sentences"), ("element", "graph elements"),
                       ("relation", "graph relations")):
        lines.append(f"| **{name}**: supported-element rate (strict) | " + " | ".join(
            _pct(jc[c]["units"][unit]["supported_element_rate"]) for c in conds) + " |")
        lines.append(f"| {name}: lenient (incl. partial) | " + " | ".join(
            _pct(jc[c]["units"][unit]["supported_element_rate_lenient"]) for c in conds) + " |")
        for cls in score_judge.CLASSES:
            lines.append(f"| {name}: `{cls}` | " + " | ".join(
                _pct(jc[c]["units"][unit]["shares"][cls]) if jc[c]["units"][unit]["items"] else "—"
                for c in conds) + " |")
        lines.append(f"| {name}: items | " + " | ".join(str(jc[c]["units"][unit]["items"]) for c in conds) + " |")
    lines.append("| restatement accuracy | " + " | ".join(
        f"{jc[c]['restatement']['correct']}/{jc[c]['restatement']['judged']} ({_pct(jc[c]['restatement']['accuracy'])})"
        for c in conds) + " |")
    lines.append("| path: best option = system answer | " + " | ".join(
        "—" if not jc[c]["path"]["paths"] else
        f"{jc[c]['path']['best_is_selected']}/{jc[c]['path']['judged']} (other {jc[c]['path']['best_is_other']}, "
        f"none {jc[c]['path']['best_is_none']})" for c in conds) + " |")
    lines.append("| key-finding coverage | " + " | ".join(
        f"{jc[c]['coverage']['covered']}/{jc[c]['coverage']['pairs']} ({_pct(jc[c]['coverage']['coverage_rate'])})"
        for c in conds) + " |")
    lines.append("| judge cost attributed (USD) | " + " | ".join(
        f"{jc[c]['judge_cost_usd_attributed']:.4f}" for c in conds) + " |")

    lines += statistics_section(stats, conds)

    lines += ["", "## Cost (USD)", "", "| item | USD |", "|---|---:|"]
    for name, value in costs.items():
        lines.append(f"| {name} | {value:.4f} |")
    return "\n".join(lines) + "\n"


def statistics_section(stats: dict[str, Any], conds: list[str]) -> list[str]:
    """McNemar tests, bootstrap estimates and paired differences as Markdown lines."""
    head = "| | " + " | ".join(conds) + " |\n|---|" + "---:|" * len(conds)
    lines = ["", "## Statistics (exploratory)", "", "### Accuracy: exact McNemar tests", "",
              "| pair | both correct | only first | only second | both wrong | p (exact, two-sided) |",
              "|---|---:|---:|---:|---:|---:|"]
    for pair, m in stats["mcnemar"].items():
        lines.append(f"| {pair} | {m['both_correct']} | {m['only_first_correct']} | {m['only_second_correct']} | "
                     f"{m['both_wrong']} | {m['p_value_exact_two_sided']:.3f} |")
    b = stats["bootstrap"]
    lines += ["", f"### Question-level bootstrap ({b['replicates']:,} replicates, seed {b['seed']}): "
                  "estimate [95% percentile interval]", "", head]
    for m in b["metrics"]:
        lines.append(f"| {m} | " + " | ".join(_ci(b["metrics"][m].get(c)) for c in conds) + " |")
    pairs = [f"{y} - {x}" for x, y in PAIRS]
    lines += ["", "### Paired differences (same resampled questions)", "",
              "| metric | " + " | ".join(pairs) + " |", "|---|" + "---:|" * len(pairs)]
    for m in b["paired_differences"]:
        lines.append(f"| {m} | " + " | ".join(_ci(b["paired_differences"][m].get(p)) for p in pairs) + " |")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="append", required=True, help="LABEL=RUN_DIR for C1, C2 and C3")
    parser.add_argument("--judge", type=Path, required=True)
    parser.add_argument("--boot", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.boot <= 0:
        parser.error("--boot must be positive")
    runs = dict((label, Path(path)) for label, _, path in (r.partition("=") for r in args.run))
    if len(args.run) != 3 or set(runs) != {"C1", "C2", "C3"}:
        parser.error("give --run C1=..., C2=..., C3=... exactly once each")

    try:
        judge_manifest = score_judge.read_json(args.judge / "manifest.json")
        scores, correct, questions = system_scores(runs, judge_manifest)
        tallies = judge_tallies(args.judge, set(questions))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    split = judge_manifest["split"]
    for cond in ORDER:
        tallies[cond]["accuracy"] = {q: [float(c), 1.0] for q, c in zip(questions, correct[cond])}
    stats = {
        "note": f"EXPLORATORY: {len(questions)} held-out questions; no correction for multiple comparisons.",
        "questions": len(questions),
        "mcnemar": {f"{a} vs {b}": mcnemar_exact(correct[a], correct[b]) for a, b in PAIRS},
        "bootstrap": {"replicates": args.boot, "seed": args.seed, "unit": "question",
                      "interval": "95% percentile", **bootstrap(tallies, questions, args.boot, args.seed)},
        "judge_run": judge_manifest["run_id"],
        "runs": {c: str(p) for c, p in runs.items()},
        **({"split": split} if split != "test" else {}),  # the frozen test report has no split field
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for cond, score in scores.items():
        (args.out_dir / f"score_{cond}.json").write_text(json.dumps(score, indent=2, ensure_ascii=False) + "\n",
                                                         encoding="utf-8")
    (args.out_dir / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n",
                                             encoding="utf-8")
    judge = score_judge.score_judge(args.judge)
    (args.out_dir / "judge_score.json").write_text(json.dumps({k: v for k, v in judge.items() if k != "examples"},
                                                              indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    costs = {f"system {c} (estimated from tokens)": scores[c]["cost"]["estimated_cost_usd"] for c in ("C1", "C2", "C3")}
    costs["system C4 (part of C3: round-0 calls)"] = scores["C4"]["cost"]["estimated_cost_usd"]
    costs["judge (all calls)"] = judge["judge"]["cost_usd"]
    costs["total (C1 + C2 + C3 + judge)"] = sum(scores[c]["cost"]["estimated_cost_usd"] for c in ("C1", "C2", "C3")) \
        + judge["judge"]["cost_usd"]
    frozen_tag = judge_manifest.get("frozen_tag") or "unrecorded"
    (args.out_dir / "report.md").write_text(report(scores, judge, stats, costs, frozen_tag, split), encoding="utf-8")
    for pair, m in stats["mcnemar"].items():
        print(f"McNemar {pair}: discordant {m['only_first_correct']}/{m['only_second_correct']}, "
              f"p = {m['p_value_exact_two_sided']:.3f}")
    print(f"written to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
