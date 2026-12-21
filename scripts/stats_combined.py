#!/usr/bin/env python3
"""Exploratory statistics for the original and the extension questions combined.

    python3 scripts/stats_combined.py --test-stats experiments/scores/<test> --ext-stats experiments/scores/<test_ext> \
        --out-dir <dir> [--boot 10000] [--seed 20261129]

The inputs are two output directories of scripts/stats_test.py. The runs and
judge runs they name are read again and checked, and every metric, McNemar test
and bootstrap is recomputed on the pooled questions with the functions of
stats_test.py. Each question counts once; the bootstrap resamples the pooled
questions and is not stratified by split.

The report has the sections of stats_test.py's report.md: answers and outputs
(with structural validity), C3 repair, the judge tables, the statistics and the
cost, plus the estimates by split. The numbers of the answers-and-outputs, C3
repair, judge and cost sections are the counts of the two recorded output
directories added together (score_C*.json, judge_score.json, and for the
restatement and coverage denominators stats.json); rates are recomputed from
the summed counts with the definitions of score_run.py and score_judge.py, and
the tables are drawn by stats_test.report. Pooling the counts of one split alone
reproduces that split's report.md.

The script refuses to combine two splits that were not run and judged with the
same model settings, prompts and schemas, or whose recorded McNemar tables,
score files, judge scores or bootstrap counts differ from the ones recomputed
from the runs.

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

SECTIONS = ("Answers and outputs", "C3 repair", "Judge (same tables as the pilot report)",
            "Statistics (exploratory)", "Cost (USD)")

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
    scores, correct, questions = stats_test.system_scores(runs, judge)
    if {f"{a} vs {b}": stats_test.mcnemar_exact(correct[a], correct[b]) for a, b in PAIRS} != recorded["mcnemar"]:
        raise ValueError(f"{stats_dir}: the recorded McNemar tables do not match the runs")
    tallies = stats_test.judge_tallies(judge_run, set(questions))
    for cond in ORDER:
        tallies[cond]["accuracy"] = {q: [float(c), 1.0] for q, c in zip(questions, correct[cond])}
    counts = read_recorded(stats_dir)
    for cond in ORDER:
        if counts["scores"][cond] != json.loads(json.dumps(scores[cond])):
            raise ValueError(f"{stats_dir}: score_{cond}.json does not match the runs")
    rescored = score_judge.score_judge(judge_run)
    if counts["judge"] != json.loads(json.dumps({k: v for k, v in rescored.items() if k != "examples"})):
        raise ValueError(f"{stats_dir}: judge_score.json does not match the judge run")
    for metric, by_cond in recorded["bootstrap"]["metrics"].items():
        for cond, entry in by_cond.items():
            t = tallies[cond].get(metric, {}).values()
            if (entry["numerator"], entry["denominator"]) != (sum(v[0] for v in t), sum(v[1] for v in t)):
                raise ValueError(f"{stats_dir}: the recorded {metric} counts of {cond} do not match the runs")
    manifests = {label: score_judge.read_json(path / "manifest.json") for label, path in runs.items()}
    return {"questions": questions, "correct": correct, "tallies": tallies,
            "settings": {**{label: {k: m.get(k) for k in RUN_SETTINGS} for label, m in manifests.items()},
                         "judge": {k: judge.get(k) for k in JUDGE_SETTINGS}},
            "record": {"questions": len(questions), "stats": str(stats_dir), "runs": recorded["runs"],
                       "judge_run": recorded["judge_run"], "frozen_tag": judge.get("frozen_tag"),
                       "key_findings": judge.get("key_findings")},
            "counts": counts}


# --------------------------------------------------------------------------- pooled counts

def read_recorded(stats_dir: Path) -> dict[str, Any]:
    """The aggregate files a stats_test.py output directory holds."""
    return {"scores": {c: score_judge.read_json(stats_dir / f"score_{c}.json") for c in ORDER},
            "judge": score_judge.read_json(stats_dir / "judge_score.json"),
            "stats": score_judge.read_json(stats_dir / "stats.json")}


def _ratio(num: float, den: float) -> float | None:
    return num / den if den else None


def _sum(dicts: list[dict[str, int]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for d in dicts:
        for key, value in d.items():
            out[key] = out.get(key, 0) + value
    return out


def _by_round(dicts: list[dict[str, int]]) -> dict[str, int]:
    return dict(sorted(_sum(dicts).items(), key=lambda kv: int(kv[0])))


def _same(values: list[Any], what: str) -> Any:
    if any(v != values[0] for v in values):
        raise ValueError(f"the splits differ in {what}")
    return values[0]


def pool_grounding(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """score_run.py's grounding summary from summed counts (shares over all items, as there)."""
    counts = _sum([g["counts"] for g in parts])
    unlabelled = sum(g["unlabelled"] for g in parts)
    total = sum(counts.values()) + unlabelled
    checked, verbatim = (sum(g[k] for g in parts) for k in ("question_quotes_checked", "question_quotes_verbatim"))
    return {"items": total, "counts": counts, "unlabelled": unlabelled,
            "shares": {k: _ratio(v, total) for k, v in counts.items()},
            "question_quotes_checked": checked, "question_quotes_verbatim": verbatim,
            "question_quote_verbatim_rate": _ratio(verbatim, checked)}


def pool_repair(parts: list[dict[str, Any]]) -> dict[str, Any]:
    per_round = {}
    for k in sorted({k for r in parts for k in r["findings_per_round"]}, key=int):
        rounds = [r["findings_per_round"][k] for r in parts if k in r["findings_per_round"]]
        questions, total = sum(x["questions"] for x in rounds), sum(x["total"] for x in rounds)
        mean = total // questions if total % questions == 0 else total / questions  # as statistics.mean of ints
        per_round[k] = {"questions": questions, "total": total, "mean": round(mean, 2),
                        "zero": sum(x["zero"] for x in rounds)}
    return {"questions": sum(r["questions"] for r in parts),
            "entered_repair": sum(r["entered_repair"] for r in parts),
            "repair_rounds_used": _by_round([r["repair_rounds_used"] for r in parts]),
            "stop_reasons": dict(sorted(_sum([r["stop_reasons"] for r in parts]).items())),
            "selected_round": _by_round([r["selected_round"] for r in parts]),
            "findings_per_round": per_round,
            "answer_changes": _sum([r["answer_changes"] for r in parts]),
            "invalid_agent_outputs": _sum([r["invalid_agent_outputs"] for r in parts])}


def pool_scores(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """The fields of score_run.py's summary that the report shows, from summed counts."""
    answers = {k: sum(s["answers"][k] for s in parts) for k in ("n_questions", "correct", "abstain", "invalid",
                                                                   "missing")}
    answers["accuracy"] = _ratio(answers["correct"], answers["n_questions"])
    cited, legal = (sum(s["citations"][k] for s in parts) for k in ("cited_ids", "cited_ids_in_Eq"))
    out: dict[str, Any] = {
        "answers": answers,
        "citations": {"cited_ids": cited, "cited_ids_in_Eq": legal, "citation_validity_rate": _ratio(legal, cited)},
        "grounding": pool_grounding([s["grounding"] for s in parts]),
        "cost": {"estimated_cost_usd": sum(s["cost"]["estimated_cost_usd"] for s in parts)},
    }
    if _same(["graph" in s for s in parts], "which conditions have a graph"):
        graphs = [s["graph"] for s in parts]
        valid, applicable = (sum(g[k] for g in graphs) for k in ("support_path_valid", "support_path_applicable"))
        out["graph"] = {**{k: sum(g[k] for g in graphs) for k in ("graphs", "validated", "all_checks_passed")},
                        "support_path_valid": valid, "support_path_applicable": applicable,
                        "support_path_valid_rate": _ratio(valid, applicable)}
        for key in ("element_grounding", "relation_grounding"):
            if _same([bool(g.get(key)) for g in graphs], key):
                out["graph"][key] = pool_grounding([g[key] for g in graphs])
    if _same([bool(s.get("repair")) for s in parts], "which conditions have a repair summary"):
        out["repair"] = pool_repair([s["repair"] for s in parts])
    return out


def pool_judge(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """score_judge.py's per-condition summary from summed counts.

    Restatement accuracy and coverage divide by the valid judgments, which
    judge_score.json does not list; they are the denominators of the same
    metrics in stats.json (whose numerators must equal the correct and covered
    counts).
    """
    conditions = _same([list(p["judge"]["conditions"]) for p in parts], "judged conditions")
    pooled = {}
    for cond in conditions:
        js = [p["judge"]["conditions"][cond] for p in parts]
        units = {}
        for unit in score_judge.UNITS:
            counts = _sum([j["units"][unit]["counts"] for j in js])
            items = sum(j["units"][unit]["items"] for j in js)
            units[unit] = {"items": items, "counts": counts,
                           "shares": {c: _ratio(counts.get(c, 0), items) for c in score_judge.CLASSES},
                           "supported_element_rate": _ratio(counts["supported"] + counts["question_correct"], items),
                           "supported_element_rate_lenient": _ratio(
                               counts["supported"] + counts["partially_supported"] + counts["question_correct"],
                               items)}
        valid = {}
        for metric, key, field in (("restatement_accuracy", "restatement", "correct"),
                                   ("coverage", "coverage", "covered")):
            valid[key] = 0
            for p, j in zip(parts, js):
                entry = p["stats"]["bootstrap"]["metrics"].get(metric, {}).get(cond)
                if (entry["numerator"] if entry else 0) != j[key][field]:
                    raise ValueError(f"{metric} of {cond}: stats.json and judge_score.json disagree")
                valid[key] += int(entry["denominator"]) if entry else 0
        restated = {k: sum(j["restatement"][k] for j in js) for k in ("judged", "correct", "quote_not_verbatim")}
        path = {k: sum(j["path"][k] for j in js) for k in ("paths", "judged", "best_is_selected", "best_is_other",
                                                          "best_is_none")}
        coverage = {k: sum(j["coverage"][k] for j in js) for k in ("pairs", "covered")}
        pooled[cond] = {
            "units": units,
            "restatement": {**restated, "valid": valid["restatement"],
                            "accuracy": _ratio(restated["correct"], valid["restatement"])},
            "path": {**path, "consistency_rate": _ratio(path["best_is_selected"], path["judged"])},
            "coverage": {**coverage, "valid": valid["coverage"],
                         "coverage_rate": _ratio(coverage["covered"], valid["coverage"])},
            "judge_cost_usd_attributed": round(sum(j["judge_cost_usd_attributed"] for j in js), 4),
        }
    return {"conditions": pooled, "judge": {"cost_usd": round(sum(p["judge"]["judge"]["cost_usd"] for p in parts), 4)}}


def cost_table(scores: dict[str, dict[str, Any]], judge: dict[str, Any]) -> dict[str, float]:
    """The cost rows of stats_test.py's report."""
    costs = {f"system {c} (estimated from tokens)": scores[c]["cost"]["estimated_cost_usd"] for c in ("C1", "C2", "C3")}
    costs["system C4 (part of C3: round-0 calls)"] = scores["C4"]["cost"]["estimated_cost_usd"]
    costs["judge (all calls)"] = judge["judge"]["cost_usd"]
    costs["total (C1 + C2 + C3 + judge)"] = sum(scores[c]["cost"]["estimated_cost_usd"] for c in ("C1", "C2", "C3")) \
        + judge["judge"]["cost_usd"]
    return costs


def pool(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """Pooled counts of the recorded output directories (one or more)."""
    scores = {c: pool_scores([p["scores"][c] for p in parts]) for c in ORDER}
    judge = pool_judge(parts)
    return {"scores": scores, "judge": judge, "costs": cost_table(scores, judge)}


def report_sections(pooled: dict[str, Any], stats: dict[str, Any], frozen_tag: str = "", split: str = "test") -> str:
    """stats_test.report drawn with pooled counts."""
    return stats_test.report(pooled["scores"], pooled["judge"], stats, pooled["costs"], frozen_tag, split)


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
        "pooled_counts": pool([part["counts"] for part in parts.values()]),
    }


def report(stats: dict[str, Any]) -> str:
    splits = stats["splits"]
    sizes = " + ".join(f"{r['questions']} ({split}, `{r['frozen_tag']}`)" for split, r in splits.items())
    lines = ["# Original and extension questions combined (exploratory)", "",
             f"{stats['questions']} questions = {sizes}. Both splits used the same model settings, prompts and schemas "
             "(checked). C4 = C3 round 0 (offline); C3 = fewest-findings selection. All statistics are "
             "**exploratory**: no correction for multiple comparisons. Reference answers do not appear in this "
             "report. The answers-and-outputs, C3 repair, judge and cost sections add up the counts of the two "
             "splits' recorded outputs.", ""]
    by_split = ["Estimates by split", "",
                "The questions of `test` come from the source test partition and those of `test_ext` from the source "
                "training partition, so these are also the results by source partition.", "",
                "| metric | questions | " + " | ".join(ORDER) + " |", "|---|---|" + "---:|" * len(ORDER)]
    for metric, values_by_split in stats["estimates_by_split"].items():
        for split, values in values_by_split.items():
            by_split.append(f"| {metric} | {split} | " + " | ".join(_pct(values.get(c)) for c in ORDER) + " |")
        pooled = stats["bootstrap"]["metrics"][metric]
        by_split.append(f"| {metric} | **combined** | " + " | ".join(
            _pct(pooled.get(c, {}).get("estimate")) for c in ORDER) + " |")
    _, *sections = report_sections(stats["pooled_counts"], stats).split("\n## ")
    if [s.split("\n", 1)[0] for s in sections] != list(SECTIONS):
        raise ValueError("unexpected sections in the stats_test.py report")
    sections.insert(SECTIONS.index("Statistics (exploratory)"), "\n".join(by_split) + "\n")
    return "\n".join(lines) + "\n## " + "\n## ".join(sections)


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
