#!/usr/bin/env python3
"""Exploratory statistics for the original and the extension questions combined.

    python3 scripts/stats_combined.py --test-stats experiments/scores/<test> --ext-stats experiments/scores/<test_ext> \
        --out-dir <dir> [--boot 10000] [--seed 20261129]

The inputs are two output directories of scripts/stats_test.py. The runs and
judge runs they name are read again and checked, and every metric, McNemar test
and bootstrap is recomputed on the pooled questions with the functions of
stats_test.py. Each question counts once; the bootstrap resamples the pooled
questions and is not stratified by split.

The script refuses to combine two splits that were not run and judged with the
same model settings, prompts and schemas, or whose recorded McNemar tables
differ from the recomputed ones.

Source partitions: all questions of ``test`` come from the source test
partition and all questions of ``test_ext`` from the source training partition
(thesis-v0.3 manifest), so the two separate columns are also the results by
source partition.

As in stats_test.py, only aggregate numbers are written: no reference answer
and no per-question correctness flag.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for sub in ("src", "scripts"):
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))

import score_judge  # noqa: E402
import stats_test  # noqa: E402
from stats_test import ORDER, PAIRS, _pct  # noqa: E402

JUDGE_DIR = ROOT / "experiments/judge"
# The parts of a manifest that must not differ between the two splits
RUN_SETTINGS = ("model_config", "prompt_files", "schema", "agents", "repair_budget", "retry_policy")
JUDGE_SETTINGS = ("model", "reasoning_effort", "max_output_tokens", "shuffle_seed", "tasks")


def load_split(stats_dir: Path, split: str, judge_dir: Path) -> dict[str, Any]:
    """Re-read and re-check the runs named in a stats_test.py output directory."""
    recorded = score_judge.read_json(stats_dir / "stats.json")
    runs = {label: ROOT / path for label, path in recorded["runs"].items()}  # absolute paths are kept as they are
    judge_run = judge_dir / recorded["judge_run"]
    judge = score_judge.read_json(judge_run / "manifest.json")
    if judge.get("split") != split:
        raise ValueError(f"{stats_dir} is for split {judge.get('split')}, expected {split}")
    _, correct, questions = stats_test.system_scores(runs, judge)
    if {f"{a} vs {b}": stats_test.mcnemar_exact(correct[a], correct[b]) for a, b in PAIRS} != recorded["mcnemar"]:
        raise ValueError(f"{stats_dir}: the recorded McNemar tables do not match the runs")
    tallies = stats_test.judge_tallies(judge_run, set(questions))
    for cond in ORDER:
        tallies[cond]["accuracy"] = {q: [float(c), 1.0] for q, c in zip(questions, correct[cond])}
    manifests = {label: score_judge.read_json(path / "manifest.json") for label, path in runs.items()}
    return {"questions": questions, "correct": correct, "tallies": tallies,
            "settings": {**{label: {k: m.get(k) for k in RUN_SETTINGS} for label, m in manifests.items()},
                         "judge": {k: judge.get(k) for k in JUDGE_SETTINGS}},
            "record": {"questions": len(questions), "stats": str(stats_dir), "runs": recorded["runs"],
                       "judge_run": recorded["judge_run"], "frozen_tag": judge.get("frozen_tag"),
                       "key_findings": judge.get("key_findings")}}


def combine(parts: dict[str, dict[str, Any]], boot: int, seed: int) -> dict[str, Any]:
    first, second = parts.values()
    if set(first["questions"]) & set(second["questions"]):
        raise ValueError("the two splits share questions")
    different = [name for name in first["settings"] if first["settings"][name] != second["settings"][name]]
    if different:
        raise ValueError(f"the two splits were not run with the same frozen settings: {', '.join(different)}")
    questions = first["questions"] + second["questions"]
    correct = {c: first["correct"][c] + second["correct"][c] for c in ORDER}
    tallies: dict[str, dict[str, dict[str, list[float]]]] = {c: {} for c in ORDER}
    for part in parts.values():
        for cond in ORDER:
            for metric, by_question in part["tallies"][cond].items():
                tallies[cond].setdefault(metric, {}).update(by_question)
    result = stats_test.bootstrap(tallies, questions, boot, seed)
    by_split = {metric: {split: {c: stats_test.ratio(part["tallies"][c][metric], part["questions"])
                                 for c in ORDER if metric in part["tallies"][c]} for split, part in parts.items()}
                for metric in result["metrics"]}
    return {
        "note": f"EXPLORATORY: {len(questions)} held-out questions; no correction for multiple comparisons.",
        "questions": len(questions), "splits": {split: part["record"] for split, part in parts.items()},
        "mcnemar": {f"{a} vs {b}": stats_test.mcnemar_exact(correct[a], correct[b]) for a, b in PAIRS},
        "estimates_by_split": by_split,
        "bootstrap": {"replicates": boot, "seed": seed, "unit": "question (pooled, not stratified)",
                      "interval": "95% percentile", **result},
    }


def report(stats: dict[str, Any]) -> str:
    splits = stats["splits"]
    sizes = " + ".join(f"{r['questions']} ({split}, `{r['frozen_tag']}`)" for split, r in splits.items())
    lines = ["# Original and extension questions combined (exploratory)", "",
             f"{stats['questions']} questions = {sizes}. Both splits used the same model settings, prompts and schemas "
             "(checked). C4 = C3 round 0 (offline); C3 = fewest-findings selection. All statistics are "
             "**exploratory**: no correction for multiple comparisons. Reference answers do not appear in this "
             "report.", "", "## Estimates by split", "",
             "The questions of `test` come from the source test partition and those of `test_ext` from the source "
             "training partition, so these are also the results by source partition.", "",
             "| metric | questions | " + " | ".join(ORDER) + " |", "|---|---|" + "---:|" * len(ORDER)]
    for metric, by_split in stats["estimates_by_split"].items():
        for split, values in by_split.items():
            lines.append(f"| {metric} | {split} | " + " | ".join(_pct(values.get(c)) for c in ORDER) + " |")
        pooled = stats["bootstrap"]["metrics"][metric]
        lines.append(f"| {metric} | **combined** | " + " | ".join(
            _pct(pooled.get(c, {}).get("estimate")) for c in ORDER) + " |")
    return "\n".join(lines + stats_test.statistics_section(stats, list(ORDER))) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test-stats", type=Path, required=True, help="stats_test.py output for the test split")
    parser.add_argument("--ext-stats", type=Path, required=True, help="stats_test.py output for test_ext")
    parser.add_argument("--judge-dir", type=Path, default=JUDGE_DIR, help="directory of the judge runs")
    parser.add_argument("--boot", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.boot <= 0:
        parser.error("--boot must be positive")
    try:
        parts = {"test": load_split(args.test_stats, "test", args.judge_dir),
                 "test_ext": load_split(args.ext_stats, "test_ext", args.judge_dir)}
        stats = combine(parts, args.boot, args.seed)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, text in (("stats_combined.json", json.dumps(stats, indent=2, ensure_ascii=False) + "\n"),
                       ("report_combined.md", report(stats))):
        (args.out_dir / name).write_text(text, encoding="utf-8")
    for pair, m in stats["mcnemar"].items():
        print(f"McNemar {pair}: discordant {m['only_first_correct']}/{m['only_second_correct']}, "
              f"p = {m['p_value_exact_two_sided']:.3f}")
    print(f"written to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
