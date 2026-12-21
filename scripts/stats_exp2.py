#!/usr/bin/env python3
"""Experiment 2: retrieval v2 against BM25, paired by question.

    python3 scripts/stats_exp2.py \\
        --bm25 test=experiments/scores/test_v1 --bm25 test_ext=experiments/scores/test_ext_v1 \\
        --v2 test=experiments/scores/<v2 test> --v2 test_ext=experiments/scores/<v2 test_ext> \\
        --relevance test=experiments/retrieval_relevance/<run> \\
        --relevance test_ext=experiments/retrieval_relevance/<run> \\
        --plans test=experiments/retrieval_plans/<run> --plans test_ext=experiments/retrieval_plans/<run> \\
        --out-dir experiments/scores/exp2_v1 [--boot 10000] [--seed 20261129]

Decided in docs/decisions/2026-12-21_experiment2.md (decisions 1-7).

Inputs. Each side is given by the output directories of scripts/stats_test.py,
one per split: for BM25 those of Experiment 1 (experiments/scores/test_v1 and
test_ext_v1), for v2 those of the runs made at the tag thesis-test-v2. The runs
and judge runs they name are read again and checked as in
scripts/stats_combined.py (``load_split``). Further, for each split:
- both sides have the same questions, in the same order, and the same run
  settings, prompts and schemas (only E_q differs), the same judge settings and
  the same key findings;
- the relevance judge run judged the BM25 retrieval of the split and
  kc30-noorig-concept; the E_q of every BM25-side run is the BM25 retrieval and
  that of every v2-side run is kc30-noorig-concept (records file sha256 and
  the passage ids of every question);
- the planning run is the one the v2 retrieval used.

Results, each for three views: the questions of both splits together (123),
``test`` (28, the source test partition) and ``test_ext`` (95, the source
training partition).
1. The primary comparison (the only one): the strict supported-element rate of
   the relations of C3, v2 - BM25.
2. Secondary metrics (exploratory, no correction for multiple comparisons), for
   C1, C2, C4 and C3 where they apply: the strict and lenient supported-element
   rates of sentences, elements and relations; the share of relations with
   grounding none; key-finding coverage; accuracy; structural validity; answer-
   graph consistency (see METRICS for the definitions).
3. Accuracy: exact McNemar tests, BM25 against v2, for each condition.
4. The support-path grounding of C2, C4 and C3 by the method of item 3 of the
   post hoc diagnostics (scripts/posthoc_diagnostics.py).
5. Retrieval quality from the relevance judgments, with the definitions of
   scripts/score_retrieval.py: mechanism@10, P@10, nDCG@10, the questions with
   a mechanism passage, and, as diagnostics, correct-option and distractor
   evidence@10.
6. The diagnostic pre-registered on 2026-12-09 22:32 JST: the support metrics
   (per unit the label shares and the strict rate; the support-path grounding)
   of the correctly and of the incorrectly answered questions, for both sides.
7. Descriptive statistics: the passages the two top 10s share, the questions
   without a valid query plan (they keep BM25), the plans that single out an
   option; the cost; the model ids the responses named.

Bootstrap, as in scripts/stats_test.py: the questions of a view are resampled
with replacement (BOOT replicates, random.Random(SEED), the same draws as
stats_test.py); a ratio metric is the sum of numerators over the sum of
denominators of the resampled questions; 95% percentile intervals. Paired: each
replicate serves both sides, and the difference is v2 - BM25 on the same
resampled questions. Every view is resampled with the same seed, as the
per-split and the combined statistics of Experiment 1 were. The retrieval
metrics use scripts/score_retrieval.py's bootstrap with the same seed.

Reference answers are read only in process, by scripts/score_run.py (through
stats_test.py and stats_combined.py) and by score_retrieval.question_table.
Only aggregate numbers are written: no answer letter, no question id and no
per-question result.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections import Counter
from operator import itemgetter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for sub in ("src", "scripts"):
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))

import posthoc_diagnostics as posthoc  # noqa: E402
import score_judge  # noqa: E402
import score_retrieval  # noqa: E402
import score_run  # noqa: E402  (reads the reference answers in process; nothing is written from them)
import stats_combined  # noqa: E402
import stats_test  # noqa: E402
from evidence import hybrid, relevance  # noqa: E402
from experiment import inputs as data  # noqa: E402
from experiment.records import safe_component, sha256_file  # noqa: E402
from stats_test import ORDER, VIEWS, _ci, _pct, interval, mcnemar_exact  # noqa: E402

RECORD = "docs/decisions/2026-12-21_experiment2.md"
SPLITS = ("test", "test_ext")
SIDES = ("bm25", "v2")
SIDE_NAMES = {"bm25": "BM25", "v2": "v2"}
JUDGE_DIR = ROOT / "experiments/judge"
BOOT = 10_000
SEED = 20261129
PRIMARY = ("C3", "relation_strict")
GRAPH_CONDITIONS = ("C2", "C4", "C3")
# metric -> (source in stats_test.judge_tallies or None if computed here, definition)
METRICS = {
    "relation_strict": ("relation_strict", "graph relations: (supported + question_correct) / judged items "
                                           "(scripts/stats_test.py)"),
    "sentence_strict": ("sentence_strict", "explanation sentences: (supported + question_correct) / judged items"),
    "element_strict": ("element_strict", "graph elements: (supported + question_correct) / judged items"),
    "sentence_lenient": ("sentence_lenient", "explanation sentences: (supported + partially_supported + "
                                             "question_correct) / judged items"),
    "element_lenient": ("element_lenient", "graph elements: (supported + partially_supported + question_correct) "
                                           "/ judged items"),
    "relation_lenient": ("relation_lenient", "graph relations: (supported + partially_supported + "
                                             "question_correct) / judged items"),
    "relation_grounding_none": (None, "graph relations whose grounding is none / all relations of the scored "
                                      "graphs (scripts/score_run.py, graph.relation_grounding)"),
    "coverage": ("coverage", "key-finding coverage: covered / valid coverage judgments"),
    "accuracy": ("accuracy", "correct answers / questions (scripts/score_run.py)"),
    "structural_validity": (None, "graphs that pass all validator checks / validated graphs (scripts/score_run.py: "
                                  "graph.all_checks_passed / graph.validated)"),
    "answer_graph_consistency": ("path_consistency", "judged support paths whose best-supported option (judged "
                                                     "without the system's answer) is the system's answer / judged "
                                                     "paths (the judge's path consistency, docs/judge.md)"),
}
RETRIEVAL_METRICS = score_retrieval.METRICS
PATH_CLASSES = posthoc.CLASSES + ("no_graph",)
# judge manifest fields that must not differ between the sides (beyond stats_combined.JUDGE_SETTINGS)
JUDGE_PINS = ("judge_frozen", "blinding", "extension_config", "prices_usd_per_million")


# --------------------------------------------------------------------------- loading and checks

def resolve(path_text: str | Path) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else ROOT / path


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def graph_tallies(runs: dict[str, Path], questions: list[str]) -> dict[str, dict[str, dict[str, list[float]]]]:
    """Per graph condition: structural validity and relations with grounding none, per question."""
    out: dict[str, dict[str, dict[str, list[float]]]] = {}
    for cond in GRAPH_CONDITIONS:
        source, view = VIEWS[cond]
        round_ = 0 if view == "round0" else None
        full = score_run.score_run(runs[source], round_=round_, select="fewest", redact=False)
        valid = {e["question_id"]: [float(e["graph"]["all_checks_passed"]), 1.0] for e in full["per_question"]
                 if e.get("graph") and e["graph"]["all_checks_passed"] is not None}
        none: dict[str, list[float]] = {}
        for path in sorted((runs[source] / "predictions").glob("*.json")):
            pred = score_run.round_view(read(path), round_, "fewest")
            if pred["question_id"] not in questions or pred["validity"] != "valid" or "graph" not in pred["output"]:
                continue
            relations = pred["output"]["graph"]["relations"]
            none[pred["question_id"]] = [float(sum(r.get("grounding") == "none" for r in relations)),
                                         float(len(relations))]
        graph = full["graph"]
        if (sum(v[0] for v in valid.values()), len(valid)) != (graph["all_checks_passed"], graph["validated"]):
            raise ValueError(f"{cond}: structural validity per question does not add up to score_run.py's count")
        recorded = graph["relation_grounding"]
        if (sum(v[0] for v in none.values()), sum(v[1] for v in none.values())) != \
                (recorded["counts"].get("none", 0), recorded["items"]):
            raise ValueError(f"{cond}: relations with grounding none do not add up to score_run.py's count")
        out[cond] = {"structural_validity": valid, "relation_grounding_none": none}
    return out


def unit_labels(judge_run: Path, questions: set[str]) -> dict[str, dict[str, dict[str, Counter]]]:
    """Per condition, question and unit: the counts of score_judge.py's item classes."""
    items = score_judge.read_json(judge_run / "items.json")
    calls = score_judge._read_calls(judge_run)
    out: dict[str, dict[str, dict[str, Counter]]] = {c: {} for c in ORDER}
    for o in items["occurrences"]:
        if o["unit"] not in score_judge.UNITS:
            continue
        if o["condition"] not in VIEWS or o["question_id"] not in questions:
            raise ValueError("judge items include a condition or question outside the runs")
        record = calls.get(o.get("input_hash")) if o.get("input_hash") else None
        if o.get("task") and record is None:
            raise ValueError("missing judge call for an item")
        cls = score_judge.item_class(o, record["judgment"] if record else None)
        out[o["condition"]].setdefault(o["question_id"], {}).setdefault(o["unit"], Counter())[cls] += 1
    return out


def path_grounding(judge_run: Path, runs: dict[str, Path], questions: list[str]) -> dict[str, dict[str, tuple]]:
    """Per graph condition and question: (class, path relations, of which grounding none), as in post hoc item 3."""
    ctx = posthoc.load_context(judge_run, sorted({p.parent for p in runs.values()}))
    out: dict[str, dict[str, tuple]] = {}
    for cond in GRAPH_CONDITIONS:
        out[cond] = {}
        for qid in questions:
            output = ctx.outputs[cond].get(qid)
            out[cond][qid] = ("no_graph", 0, 0) if output is None or "graph" not in output else \
                posthoc.path_grounding(ctx, cond, qid)
    return out


def calls_models(directory: Path, pattern: str = "calls/*.json") -> Counter:
    """The model ids named by the responses of a run (calls with an API response only)."""
    models: Counter = Counter()
    for path in sorted(directory.glob(pattern)):
        record = read(path)
        if record.get("api_ok", True) and record.get("model_returned"):
            models[record["model_returned"]] += 1
    return models


def load_side(stats_dir: Path, split: str, judge_dir: Path) -> dict[str, Any]:
    part = stats_combined.load_split(stats_dir, split, judge_dir)
    runs = {label: resolve(path) for label, path in part["record"]["runs"].items()}
    judge_run = judge_dir / part["record"]["judge_run"]
    questions = part["questions"]
    tallies: dict[str, dict[str, dict[str, list[float]]]] = {c: {} for c in ORDER}
    for cond in ORDER:
        for metric, (source, _) in METRICS.items():
            if source and source in part["tallies"][cond]:
                tallies[cond][metric] = dict(part["tallies"][cond][source])
    for cond, extra in graph_tallies(runs, questions).items():
        tallies[cond].update(extra)
    manifests = {label: read(path / "manifest.json") for label, path in runs.items()}
    models = {"runs": sum((calls_models(path) for path in runs.values()), Counter()),
              "judge": calls_models(judge_run)}
    return {"questions": questions, "correct": {c: dict(zip(questions, part["correct"][c])) for c in ORDER},
            "tallies": tallies, "settings": part["settings"], "record": part["record"], "counts": part["counts"],
            "runs": runs, "manifests": manifests, "judge_run": judge_run,
            "judge_manifest": read(judge_run / "manifest.json"),
            "labels": unit_labels(judge_run, set(questions)),
            "paths": path_grounding(judge_run, runs, questions), "models": models}


def load_retrieval_side(relevance_dir: Path, plans_dir: Path, split: str) -> dict[str, Any]:
    manifest, retrievals, question_ids, judged, values = score_retrieval.question_table(relevance_dir)
    if manifest["split"] != split:
        raise ValueError(f"{relevance_dir.name} judged the {manifest['split']} split, not {split}")
    by_name = {r.name: r for r in retrievals}
    recorded = manifest["inputs"]["retrievals"]
    top_k = hybrid.load_config(relevance.HYBRID_CONFIG)["top_k"]
    if resolve(recorded[relevance.BASELINE]["dir"]).resolve() != data.retrieval_dir(split).resolve():
        raise ValueError(f"{relevance_dir.name}: its BM25 retrieval is not {data.retrieval_dir(split)}")
    selected = resolve(recorded[relevance.SELECTED_VARIANT]["dir"])
    if not selected.name.endswith(f"__hybrid-v2-{relevance.SELECTED_VARIANT}_k{top_k}__{split}"):
        raise ValueError(f"{relevance_dir.name}: its v2 retrieval is not the copied {relevance.SELECTED_VARIANT}")
    v2_manifest = read(selected / "manifest.json")
    questions_sha = sha256_file(data.question_file(split))
    plans, plan_info = hybrid.load_plan_run(plans_dir, question_ids, questions_sha, split)
    if v2_manifest.get("query_plans", {}).get("run_id") != plan_info["run_id"]:
        raise ValueError(f"{selected.name} was not made from the plans of {plans_dir.name}")
    fallback = [q for q in question_ids if plans[q] is None]
    if v2_manifest.get("counts", {}).get("fallback") != len(fallback):
        raise ValueError(f"{selected.name}: its fallback count differs from the planning run")
    singles_out = set()
    for qid in question_ids:
        if plans[qid] is not None:
            record = read(plans_dir / "plans" / f"{safe_component(qid)}.json")
            if record["diagnostics"]["singles_out_option"]:
                singles_out.add(qid)
    return {
        "manifest": manifest, "question_ids": question_ids, "judged": judged,
        "top": {name: r.top for name, r in by_name.items()},
        "records_sha256": {name: r.records_sha256 for name, r in by_name.items()},
        "values": {name: {m: dict(zip(question_ids, column)) for m, column in metrics.items()}
                   for name, metrics in values.items()},
        "fallback": set(fallback), "singles_out": singles_out, "plans_run": plan_info["run_id"],
        "costs": {"query_planning": round(sum(read(p).get("cost_usd") or 0.0
                                              for p in sorted((plans_dir / "calls").glob("*.json"))), 6),
                  "relevance_judge": round(sum(read(p).get("cost_usd") or 0.0
                                               for p in sorted((relevance_dir / "judgments").glob("*.json"))), 6)},
        "models": {"query_planning": calls_models(plans_dir),
                   "relevance_judge": calls_models(relevance_dir, "judgments/*.json")},
        "record": {"relevance_run": manifest["run_id"], "plans_run": plan_info["run_id"],
                   "retrievals": {name: {"dir": recorded[name]["dir"], "records_sha256": r.records_sha256}
                                  for name, r in by_name.items()},
                   "pairs": len(judged), "invalid_outputs": sum(not r["valid"] for r in judged.values())},
    }


def check_split(split: str, sides: dict[str, dict[str, Any]], retrieval: dict[str, Any]) -> None:
    """The two sides differ only in E_q, and each side used the retrieval the relevance judge labelled for it."""
    bm25, v2 = sides["bm25"], sides["v2"]
    if bm25["questions"] != v2["questions"]:
        raise ValueError(f"{split}: the two sides cover different questions or another order")
    if retrieval["question_ids"] != bm25["questions"]:
        raise ValueError(f"{split}: the relevance judge run covers other questions or another order")
    different = [name for name in bm25["settings"] if bm25["settings"][name] != v2["settings"][name]]
    if different:
        raise ValueError(f"{split}: the two sides were not run with the same settings: {', '.join(different)}")
    if bm25["record"]["key_findings"] != v2["record"]["key_findings"]:
        raise ValueError(f"{split}: the two sides were judged with different key findings")
    for name in JUDGE_PINS:
        if bm25["judge_manifest"].get(name) != v2["judge_manifest"].get(name):
            raise ValueError(f"{split}: the two judge runs differ in {name}")
    for side, retrieval_name in (("bm25", relevance.BASELINE), ("v2", relevance.SELECTED_VARIANT)):
        top = retrieval["top"][retrieval_name]
        for label, manifest in sides[side]["manifests"].items():
            questions_sha = manifest["inputs"]["questions"]["sha256"]
            if questions_sha != retrieval["manifest"]["inputs"]["questions"]["sha256"]:
                raise ValueError(f"{split}: the {SIDE_NAMES[side]} {label} run used another question file")
            if manifest["inputs"]["retrieval"]["sha256"] != retrieval["records_sha256"][retrieval_name]:
                raise ValueError(f"{split}: the E_q of the {SIDE_NAMES[side]} {label} run is not {retrieval_name}")
            if any(list(top[q]) != manifest["passage_ids"][q] for q in sides[side]["questions"]):
                raise ValueError(f"{split}: the passage ids of the {SIDE_NAMES[side]} {label} run differ from "
                                 f"{retrieval_name}")


# --------------------------------------------------------------------------- statistics

def paired_bootstrap(tallies: dict[str, dict[str, dict[str, dict[str, list[float]]]]], questions: list[str],
                     boot: int, seed: int) -> dict[str, Any]:
    """Estimates and intervals of every (condition, metric) per side, and of v2 - BM25 on the same draws."""
    n = len(questions)
    index = {q: i for i, q in enumerate(questions)}
    keys = [(c, m) for m in METRICS for c in ORDER if any(m in tallies[s][c] for s in SIDES)]
    vectors: dict[tuple[str, str, str], tuple[list[float], list[float]]] = {}
    for side in SIDES:
        for cond, metric in keys:
            tally = tallies[side][cond].get(metric)
            if tally is None:
                continue
            num, den = [0.0] * n, [0.0] * n
            for qid, (a, b) in tally.items():
                if qid in index:
                    num[index[qid]], den[index[qid]] = a, b
            vectors[(side, cond, metric)] = (num, den)
    draws: dict[tuple[str, str, str], list[float]] = {key: [] for key in vectors}
    diffs: dict[tuple[str, str], list[float]] = {key: [] for key in keys}
    rng = random.Random(seed)
    for _ in range(boot):
        sample = [rng.randrange(n) for _ in questions]  # the draws of stats_test.bootstrap
        pick = itemgetter(*sample) if n > 1 else (lambda v, i=sample[0]: (v[i],))
        values = {}
        for key, (num, den) in vectors.items():
            total = sum(pick(den))
            if total:
                values[key] = sum(pick(num)) / total
                draws[key].append(values[key])
        for cond, metric in keys:
            a, b = values.get(("bm25", cond, metric)), values.get(("v2", cond, metric))
            if a is not None and b is not None:
                diffs[(cond, metric)].append(b - a)

    def point(side: str, cond: str, metric: str) -> dict[str, Any] | None:
        if (side, cond, metric) not in vectors:
            return None
        num, den = vectors[(side, cond, metric)]
        return {"estimate": sum(num) / sum(den) if sum(den) else None, "numerator": sum(num),
                "denominator": sum(den), "questions_with_items": sum(1 for d in den if d),
                "ci95": interval(draws[(side, cond, metric)])}

    result: dict[str, Any] = {}
    for cond, metric in keys:
        entry = {side: point(side, cond, metric) for side in SIDES}
        a, b = entry["bm25"], entry["v2"]
        estimate = None if not a or not b or a["estimate"] is None or b["estimate"] is None \
            else b["estimate"] - a["estimate"]
        entry["v2 - bm25"] = {"estimate": estimate, "ci95": interval(diffs[(cond, metric)])}
        result.setdefault(metric, {})[cond] = entry
    return result


def retrieval_statistics(retrieval: dict[str, dict[str, Any]], questions: list[str], boot: int,
                         seed: int) -> dict[str, Any]:
    names = (relevance.BASELINE, relevance.SELECTED_VARIANT)
    values = {name: {m: [] for m in RETRIEVAL_METRICS} for name in names}
    for split_data in retrieval.values():
        for name in names:
            for m in RETRIEVAL_METRICS:
                column = split_data["values"][name][m]
                values[name][m] += [column[q] for q in questions if q in column]
    if any(len(column) != len(questions) for metrics in values.values() for column in metrics.values()):
        raise ValueError("the relevance judgments do not cover the questions of the view")
    means = {name: {m: score_retrieval.mean(column) for m, column in metrics.items()} for name, metrics in
             values.items()}
    floats = {name: {m: [float(v) for v in column] for m, column in metrics.items()}
              for name, metrics in values.items()}
    intervals, diff_intervals = score_retrieval.bootstrap(floats, len(questions), boot, seed)
    side_of = {relevance.BASELINE: "bm25", relevance.SELECTED_VARIANT: "v2"}
    out: dict[str, Any] = {}
    for m in RETRIEVAL_METRICS:
        out[m] = {}
        for name in names:
            value = means[name][m]
            out[m][side_of[name]] = {"estimate": float(value), "ci95": intervals[(name, m)],
                                     **({"exact": f"{value.numerator}/{value.denominator}"}
                                        if hasattr(value, "numerator") else {})}
        out[m]["v2 - bm25"] = {"estimate": float(means[relevance.SELECTED_VARIANT][m])
                               - float(means[relevance.BASELINE][m]),
                               "ci95": diff_intervals[(relevance.SELECTED_VARIANT, m)]}
    out["questions_with_a_mechanism_passage"] = {
        side_of[name]: int(sum(values[name]["any_mechanism"])) for name in names}
    return out


def support_summary(labels: dict[str, dict[str, Counter]], paths: dict[str, tuple] | None,
                    questions: list[str]) -> dict[str, Any]:
    units = {}
    for unit in score_judge.UNITS:
        counts: Counter = Counter()
        for qid in questions:
            counts.update(labels.get(qid, {}).get(unit, {}))
        items = sum(counts.values())
        units[unit] = {"items": items, "counts": {c: counts.get(c, 0) for c in score_judge.CLASSES},
                       "shares": {c: counts.get(c, 0) / items if items else None for c in score_judge.CLASSES},
                       "strict_rate": (counts["supported"] + counts["question_correct"]) / items if items else None}
    out: dict[str, Any] = {"questions": len(questions), "units": units}
    if paths is not None:
        classes = Counter(paths[q][0] for q in questions)
        out["support_path"] = {"classes": {c: classes.get(c, 0) for c in PATH_CLASSES},
                               "path_relations": sum(paths[q][1] for q in questions),
                               "path_relations_grounding_none": sum(paths[q][2] for q in questions)}
    return out


def overlap_summary(retrieval: dict[str, dict[str, Any]], questions: list[str]) -> dict[str, Any]:
    shared = []
    for split_data in retrieval.values():
        bm25, v2 = split_data["top"][relevance.BASELINE], split_data["top"][relevance.SELECTED_VARIANT]
        shared += [len(set(bm25[q]) & set(v2[q])) for q in questions if q in bm25]
    top_k = hybrid.load_config(relevance.HYBRID_CONFIG)["top_k"]
    return {"questions": len(shared), "distribution": {str(k): shared.count(k) for k in range(top_k + 1)},
            "mean": round(statistics.mean(shared), 2), "median": float(statistics.median(shared)),
            "min": min(shared), "max": max(shared)}


def view_statistics(name: str, splits: tuple[str, ...], sides: dict[str, dict[str, dict[str, Any]]],
                    retrieval: dict[str, dict[str, Any]], boot: int, seed: int) -> dict[str, Any]:
    questions = [q for split in splits for q in sides["bm25"][split]["questions"]]
    tallies = {side: {c: {} for c in ORDER} for side in SIDES}
    correct = {side: {c: {} for c in ORDER} for side in SIDES}
    labels = {side: {c: {} for c in ORDER} for side in SIDES}
    paths = {side: {c: {} for c in GRAPH_CONDITIONS} for side in SIDES}
    for side in SIDES:
        for split in splits:
            part = sides[side][split]
            for cond in ORDER:
                for metric, tally in part["tallies"][cond].items():
                    tallies[side][cond].setdefault(metric, {}).update(tally)
                correct[side][cond].update(part["correct"][cond])
                labels[side][cond].update(part["labels"][cond])
            for cond in GRAPH_CONDITIONS:
                paths[side][cond].update(part["paths"][cond])
    split_retrieval = {s: retrieval[s] for s in splits}

    diagnostic = {}
    for side in SIDES:
        diagnostic[side] = {}
        for cond in ORDER:
            groups = {"correct": [q for q in questions if correct[side][cond][q]],
                      "incorrect": [q for q in questions if not correct[side][cond][q]]}
            diagnostic[side][cond] = {group: support_summary(labels[side][cond], paths[side].get(cond), qids)
                                      for group, qids in groups.items()}
    return {
        "view": name, "splits": list(splits), "questions": len(questions),
        "metrics": paired_bootstrap(tallies, questions, boot, seed),
        "mcnemar": {cond: mcnemar_exact([correct["bm25"][cond][q] for q in questions],
                                        [correct["v2"][cond][q] for q in questions]) for cond in ORDER},
        "support_path": {side: {cond: support_summary({}, paths[side][cond], questions)["support_path"]
                                for cond in GRAPH_CONDITIONS} for side in SIDES},
        "retrieval": retrieval_statistics(split_retrieval, questions, boot, seed),
        "diagnostic_by_correctness": diagnostic,
        "descriptive": {
            "shared_passages_in_top_10": overlap_summary(split_retrieval, questions),
            "questions_without_a_valid_plan": sum(len(r["fallback"]) for r in split_retrieval.values()),
            "plans_singling_out_an_option": sum(len(r["singles_out"]) for r in split_retrieval.values()),
        },
    }


def cost_table(sides: dict[str, dict[str, dict[str, Any]]], retrieval: dict[str, dict[str, Any]],
               splits: tuple[str, ...]) -> dict[str, float]:
    costs: dict[str, float] = {}
    for side in SIDES:
        name = SIDE_NAMES[side]
        for cond in ("C1", "C2", "C3"):
            costs[f"{name}: system {cond}"] = sum(sides[side][s]["counts"]["scores"][cond]["cost"]["estimated_cost_usd"]
                                                 for s in splits)
        costs[f"{name}: judge"] = sum(sides[side][s]["counts"]["judge"]["judge"]["cost_usd"] for s in splits)
        costs[f"{name}: total"] = sum(costs[f"{name}: {item}"] for item in ("system C1", "system C2", "system C3",
                                                                            "judge"))
    costs["v2: query planning"] = sum(retrieval[s]["costs"]["query_planning"] for s in splits)
    costs["relevance judge (both retrievals)"] = sum(retrieval[s]["costs"]["relevance_judge"] for s in splits)
    costs["experiment 2 (v2 total + query planning + relevance judge)"] = (
        costs["v2: total"] + costs["v2: query planning"] + costs["relevance judge (both retrievals)"])
    return {k: round(v, 4) for k, v in costs.items()}


def compute(sides: dict[str, dict[str, dict[str, Any]]], retrieval: dict[str, dict[str, Any]], boot: int,
            seed: int) -> dict[str, Any]:
    for split in SPLITS:
        check_split(split, {side: sides[side][split] for side in SIDES}, retrieval[split])
    if set(sides["bm25"]["test"]["questions"]) & set(sides["bm25"]["test_ext"]["questions"]):
        raise ValueError("the two splits share questions")
    views = {"combined": SPLITS, "test": ("test",), "test_ext": ("test_ext",)}
    return {
        "note": "Primary comparison: C3 relation_strict, v2 - BM25 (the only one). Everything else is exploratory: "
                "no correction for multiple comparisons.",
        "decision_record": RECORD,
        "questions": {split: len(sides["bm25"][split]["questions"]) for split in SPLITS},
        "primary": {"condition": PRIMARY[0], "metric": PRIMARY[1], "difference": "v2 - bm25",
                    "view": "combined"},
        "definitions": {m: definition for m, (_, definition) in METRICS.items()},
        "retrieval_definitions": score_retrieval.DEFINITIONS | {
            "ndcg_at_10": score_retrieval.DEFINITIONS["ndcg_at_10"].replace("(13 retrievals)", "(2 retrievals)")},
        "bootstrap": {"unit": "question", "replicates": boot, "seed": seed, "interval": "95% percentile",
                      "paired": "each replicate serves both sides; difference v2 - bm25",
                      "views": "each view resampled on its own questions with the same seed",
                      "as_in": "scripts/stats_test.py (system metrics), scripts/score_retrieval.py (retrieval)"},
        "inputs": {side: {split: {**sides[side][split]["record"],
                                  "tag": sides[side][split]["judge_manifest"].get("frozen_tag")}
                          for split in SPLITS} for side in SIDES}
        | {"retrieval": {split: retrieval[split]["record"] for split in SPLITS}},
        "views": {name: view_statistics(name, splits, sides, retrieval, boot, seed) for name, splits in views.items()},
        "costs_usd": {name: cost_table(sides, retrieval, splits) for name, splits in views.items()},
        "models_returned": {
            **{side: {split: {k: dict(sorted(v.items())) for k, v in sides[side][split]["models"].items()}
                      for split in SPLITS} for side in SIDES},
            "v2 retrieval": {split: {k: dict(sorted(v.items())) for k, v in retrieval[split]["models"].items()}
                             for split in SPLITS}},
        "reference_answers": "read only in process (scripts/score_run.py, score_retrieval.question_table); "
                             "only aggregate numbers are written",
    }


# --------------------------------------------------------------------------- report

def _view_title(view: dict[str, Any]) -> str:
    return f"{view['view']} ({view['questions']} questions)"


def _ci_num(entry: dict[str, Any] | None, signed: bool = False) -> str:
    if not entry or entry.get("estimate") is None or entry["ci95"]["low"] is None:
        return "—"
    f = (lambda v: f"{v:+.3f}") if signed else (lambda v: f"{v:.3f}")
    return f"{f(entry['estimate'])} [{f(entry['ci95']['low'])}, {f(entry['ci95']['high'])}]"


def report(stats: dict[str, Any]) -> str:
    views = stats["views"]
    q = stats["questions"]
    tags = {side: " / ".join(f"`{stats['inputs'][side][s]['tag']}`" for s in SPLITS) for side in SIDES}
    b = stats["bootstrap"]
    lines = ["# Experiment 2: retrieval v2 against BM25, paired by question", "",
             f"{q['test'] + q['test_ext']} questions = {q['test']} (test) + {q['test_ext']} (test_ext). "
             f"BM25: the runs and judge runs of Experiment 1 ({tags['bm25']}); v2: the runs and judge runs with "
             f"E_q kc30-noorig-concept ({tags['v2']}). Within each split both sides used the same settings, prompts, "
             "schemas, judge and key findings (checked); only E_q differs. C4 = C3 round 0; C3 = fewest-findings "
             "selection.", "",
             f"The primary comparison is the only one ({stats['decision_record']}, decision 2). Everything else is "
             "**exploratory**: no correction for multiple comparisons. Question-level paired bootstrap "
             f"({b['replicates']:,} replicates, seed {b['seed']}; each view resampled on its own questions): "
             "estimate [95% percentile interval]. Reference answers and per-question results do not appear in "
             "this report.", "",
             "## Primary comparison", "",
             "C3, strict supported-element rate of the graph relations, v2 − BM25.", "",
             "| view | BM25 | v2 | v2 − BM25 |", "|---|---:|---:|---:|"]
    for view in views.values():
        e = view["metrics"][PRIMARY[1]][PRIMARY[0]]
        lines.append(f"| {_view_title(view)}{' **(primary)**' if view['view'] == 'combined' else ''} | "
                     f"{_ci(e['bm25'])} | {_ci(e['v2'])} | {_ci(e['v2 - bm25'])} |")

    lines += ["", "## Secondary metrics (exploratory)"]
    for view in views.values():
        lines += ["", f"### {_view_title(view)}", "", "| metric | condition | BM25 | v2 | v2 − BM25 |",
                  "|---|---|---:|---:|---:|"]
        for metric, by_cond in view["metrics"].items():
            for cond, e in by_cond.items():
                lines.append(f"| {metric} | {cond} | {_ci(e['bm25'])} | {_ci(e['v2'])} | {_ci(e['v2 - bm25'])} |")
    lines += ["", "Definitions:", ""] + [f"- `{m}`: {d}" for m, d in stats["definitions"].items()]

    lines += ["", "## Accuracy: exact McNemar tests (BM25 against v2)", "",
              "| view | condition | both correct | only BM25 | only v2 | both wrong | p (exact, two-sided) |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for view in views.values():
        for cond, m in view["mcnemar"].items():
            lines.append(f"| {_view_title(view)} | {cond} | {m['both_correct']} | {m['only_first_correct']} | "
                         f"{m['only_second_correct']} | {m['both_wrong']} | {m['p_value_exact_two_sided']:.3f} |")

    def path_cells(p: dict[str, Any]) -> str:
        k = p["classes"]
        extra = "".join(f" (+{k[c]} {c.replace('_', ' ')})" for c in ("no_relations", "no_graph") if k[c])
        return f"{k['all']} / {k['partial']} / {k['none']}{extra} | {p['path_relations']} | " \
               f"{p['path_relations_grounding_none']}"

    lines += ["", "## Support-path grounding (method of post hoc item 3)", "",
              "Path relations strictly grounded: all / partly / none. Counts.", "",
              "| view | condition | side | all / partly / none | path relations | of which grounding none |",
              "|---|---|---|---|---:|---:|"]
    for view in views.values():
        for cond in GRAPH_CONDITIONS:
            for side in SIDES:
                lines.append(f"| {_view_title(view)} | {cond} | {SIDE_NAMES[side]} | "
                             f"{path_cells(view['support_path'][side][cond])} |")

    lines += ["", "## Retrieval quality (relevance judge)", "",
              "Union of the BM25 top 10 and the v2 top 10 of every question, labelled by the frozen relevance "
              "judge. Correct-option and distractor evidence@10 are diagnostics (decision 4).", "",
              "| view | metric | BM25 | v2 | v2 − BM25 |", "|---|---|---:|---:|---:|"]
    for view in views.values():
        r = view["retrieval"]
        for m in RETRIEVAL_METRICS:
            lines.append(f"| {_view_title(view)} | {m}{' (diagnostic)' if m in score_retrieval.SECONDARY else ''} | "
                         f"{_ci_num(r[m]['bm25'])} | {_ci_num(r[m]['v2'])} | {_ci_num(r[m]['v2 - bm25'], True)} |")
        n = r["questions_with_a_mechanism_passage"]
        lines.append(f"| {_view_title(view)} | questions with a mechanism passage | {n['bm25']} | {n['v2']} | "
                     f"{n['v2'] - n['bm25']:+d} |")
    lines += ["", "| split | relevance run | pairs judged | invalid outputs (counted as irrelevant) |",
              "|---|---|---:|---:|"]
    for split, rec in stats["inputs"]["retrieval"].items():
        lines.append(f"| {split} | `{rec['relevance_run']}` | {rec['pairs']} | {rec['invalid_outputs']} |")

    lines += ["", "## Diagnostic: correctly and incorrectly answered questions (pre-registered 2026-12-09 22:32)", "",
              "Groups by the correctness of each side's own condition. Strict rate = (supported + question_correct) "
              "/ items.", "",
              "| view | side | condition | group | questions | sentences: strict (items) | elements: strict (items) | "
              "relations: strict (items) | path: all / partly / none | path relations | of which none |",
              "|---|---|---|---|---:|---|---|---|---|---:|---:|"]
    shares = ["", "Label shares per unit:", "",
              "| view | side | condition | group | unit | items | " + " | ".join(score_judge.CLASSES) + " |",
              "|---|---|---|---|---|---:|" + "---:|" * len(score_judge.CLASSES)]
    for view in views.values():
        for side in SIDES:
            for cond in ORDER:
                for group, g in view["diagnostic_by_correctness"][side][cond].items():
                    units = " | ".join(f"{_pct(g['units'][u]['strict_rate'])} ({g['units'][u]['items']})"
                                       if g["units"][u]["items"] else "—" for u in score_judge.UNITS)
                    path = path_cells(g["support_path"]) if "support_path" in g else "— | — | —"
                    lines.append(f"| {_view_title(view)} | {SIDE_NAMES[side]} | {cond} | {group} | "
                                 f"{g['questions']} | {units} | {path} |")
                    for unit in score_judge.UNITS:
                        u = g["units"][unit]
                        if u["items"]:
                            shares.append(f"| {_view_title(view)} | {SIDE_NAMES[side]} | {cond} | {group} | {unit} | "
                                          f"{u['items']} | " + " | ".join(_pct(u["shares"][c])
                                                                          for c in score_judge.CLASSES) + " |")
    lines += shares

    lines += ["", "## Descriptive statistics", "",
              "| view | questions | passages shared by the two top 10s: mean · median · min–max | distribution "
              "(shared: questions) | without a valid plan (keep BM25) | plans singling out an option |",
              "|---|---:|---|---|---:|---:|"]
    for view in views.values():
        d = view["descriptive"]
        o = d["shared_passages_in_top_10"]
        dist = ", ".join(f"{k}: {v}" for k, v in o["distribution"].items() if v)
        lines.append(f"| {_view_title(view)} | {view['questions']} | {o['mean']:.2f} · {o['median']:.1f} · "
                     f"{o['min']}–{o['max']} | {dist} | {d['questions_without_a_valid_plan']} | "
                     f"{d['plans_singling_out_an_option']} |")

    names = list(stats["views"])
    lines += ["", "## Cost (USD)", "", "BM25: spent in Experiment 1. v2 system and judge costs are estimated from "
              "tokens as in Experiment 1; planning and relevance costs are those recorded by the runs.", "",
              "| item | " + " | ".join(_view_title(views[n]) for n in names) + " |", "|---|" + "---:|" * len(names)]
    for item in stats["costs_usd"]["combined"]:
        lines.append(f"| {item} | " + " | ".join(f"{stats['costs_usd'][n][item]:.4f}" for n in names) + " |")

    lines += ["", "## Model ids named by the responses", "", "| side | split | step | model: responses |",
              "|---|---|---|---|"]
    for side, by_split in stats["models_returned"].items():
        for split, steps in by_split.items():
            for step, models in steps.items():
                lines.append(f"| {SIDE_NAMES.get(side, side)} | {split} | {step} | "
                             + ", ".join(f"`{m}`: {n}" for m, n in models.items()) + " |")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- main

def _pairs(parser: argparse.ArgumentParser, values: list[str], option: str) -> dict[str, Path]:
    out = {}
    for value in values:
        split, sep, path = value.partition("=")
        if not sep or split not in SPLITS or split in out:
            parser.error(f"{option}: give test=DIR and test_ext=DIR once each")
        out[split] = Path(path)
    if set(out) != set(SPLITS):
        parser.error(f"{option}: give test=DIR and test_ext=DIR once each")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bm25", action="append", required=True, help="SPLIT=DIR: stats_test.py output (BM25)")
    parser.add_argument("--v2", action="append", required=True, help="SPLIT=DIR: stats_test.py output (v2)")
    parser.add_argument("--relevance", action="append", required=True, help="SPLIT=DIR: relevance judge run")
    parser.add_argument("--plans", action="append", required=True, help="SPLIT=DIR: query planning run")
    parser.add_argument("--judge-dir", type=Path, default=JUDGE_DIR, help="directory of the judge runs")
    parser.add_argument("--boot", type=int, default=BOOT)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.boot <= 0:
        parser.error("--boot must be positive")
    stats_dirs = {"bm25": _pairs(parser, args.bm25, "--bm25"), "v2": _pairs(parser, args.v2, "--v2")}
    relevance_dirs, plans_dirs = _pairs(parser, args.relevance, "--relevance"), _pairs(parser, args.plans, "--plans")
    try:
        sides = {side: {split: load_side(stats_dirs[side][split], split, args.judge_dir) for split in SPLITS}
                 for side in SIDES}
        retrieval = {split: load_retrieval_side(relevance_dirs[split], plans_dirs[split], split) for split in SPLITS}
        stats = compute(sides, retrieval, args.boot, args.seed)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, text in (("stats_exp2.json", json.dumps(stats, indent=2, ensure_ascii=False) + "\n"),
                       ("report_exp2.md", report(stats))):
        (args.out_dir / name).write_text(text, encoding="utf-8")
    e = stats["views"]["combined"]["metrics"][PRIMARY[1]][PRIMARY[0]]
    print(f"primary (C3 relation_strict, v2 - BM25, {sum(stats['questions'].values())} questions): "
          f"{_ci(e['v2 - bm25'])}")
    print(f"written to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
