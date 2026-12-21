#!/usr/bin/env python3
"""Retrieval v2: score the 13 retrievals of the pilot from the relevance judgments.

    python3 scripts/score_retrieval.py experiments/retrieval_relevance/<run_id>

Decided in docs/decisions/2026-12-09_retrieval_v2_development.md ("Metrics",
"Candidates and selection rule" and the entry of 2026-12-10 16:05 JST).

Per question, over the top 10 of each retrieval:
- mechanism@10: the mechanism passages, divided by 10;
- P@10: the mechanism or topical passages, divided by 10;
- nDCG@10: gains 2 / 1 / 0 for mechanism / topical / irrelevant,
  DCG = sum of gain_r / log2(r + 1). The ideal DCG uses the 10 highest gains
  among all judged passages of the question (all 13 retrievals); nDCG is 0
  when the ideal DCG is 0;
- at least one mechanism passage (1 or 0);
- secondary, a diagnostic only: correct-option evidence@10, the passages whose
  supports_options contains the correct option, and distractor evidence@10,
  the passages whose supports_options is not empty and does not contain it.
  Both are counts (0-10), not divided by 10.
Each metric is averaged over the questions. An invalid judgment counts as
irrelevant with no supported option.

Question-level bootstrap as in scripts/stats_test.py: BOOT replicates, seed
SEED, 95% percentile intervals, for each retrieval and for each variant's
paired difference from BM25. One set of replicates serves every metric.

Selection among the 12 variants (BM25 is the baseline): the highest mean
mechanism@10; if tied, the higher mean nDCG@10; if still tied, the smaller k_c;
then the original channel kept before dropped, max before concept. The
secondary metrics take no part. Ties are exact: mechanism@10 is compared as a
fraction, nDCG@10 as computed (the same code, in the same order).

The scorer refuses unless every pair in the top 10 of the 13 retrievals has a
judgment and the retrieval files have the sha256 recorded by the judge run.

The pilot reference answers are read only through score_run.load_gold, only
for the two secondary metrics, and kept in memory. The output holds aggregate
numbers only: no answer letter and no per-question value.

Output (written once): experiments/retrieval_scores/<judge run_id>/scores.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import score_run  # noqa: E402  (reads evaluator_only/; nothing else here does)
from evidence import hybrid, relevance  # noqa: E402
from experiment import inputs as data  # noqa: E402
from experiment.records import git_info, sha256_file, write_once_json  # noqa: E402
from run_condition import rel  # noqa: E402
from stats_test import interval  # noqa: E402

OUT_ROOT = ROOT / "experiments/retrieval_scores"
SPLIT = "pilot"
BOOT = 10_000
SEED = 20261129
GAINS = {"mechanism": 2, "topical": 1, "irrelevant": 0}
PRIMARY = ("mechanism_at_10", "precision_at_10", "ndcg_at_10", "any_mechanism")
SECONDARY = ("correct_option_evidence_at_10", "distractor_evidence_at_10")
METRICS = PRIMARY + SECONDARY
DEFINITIONS = {
    "mechanism_at_10": "mechanism passages in the top 10 / 10",
    "precision_at_10": "mechanism or topical passages in the top 10 / 10",
    "ndcg_at_10": "gains 2/1/0; DCG = sum gain_r / log2(r + 1); ideal DCG from the 10 highest gains among all "
                  "judged passages of the question (13 retrievals); 0 if the ideal DCG is 0",
    "any_mechanism": "1 if the top 10 holds a mechanism passage, else 0 (the mean is the share of questions)",
    "correct_option_evidence_at_10": "passages in the top 10 whose supports_options contains the correct option "
                                     "(a count, 0-10); diagnostic only",
    "distractor_evidence_at_10": "passages in the top 10 whose supports_options is not empty and does not contain "
                                 "the correct option (a count, 0-10); diagnostic only",
}
RULE = ["the highest mean mechanism@10", "if tied, the higher mean nDCG@10", "if still tied, the smaller k_c",
        "if still tied, the first in the order: original channel kept before dropped, then max before concept"]


def dcg(gains: Sequence[int]) -> float:
    return sum(gain / math.log2(rank + 1) for rank, gain in enumerate(gains, 1))


def question_values(top: Sequence[str], judged: Mapping[str, Mapping[str, Any]], gold: str,
                    top_k: int) -> dict[str, Fraction | float]:
    """Every metric of one question; ``judged`` maps each judged passage of the question to what it counts as."""
    labels = [judged[pid]["label"] for pid in top]
    options = [set(judged[pid]["supports_options"]) for pid in top]
    ideal = dcg(sorted((GAINS[j["label"]] for j in judged.values()), reverse=True)[:top_k])
    return {
        "mechanism_at_10": Fraction(labels.count("mechanism"), top_k),
        "precision_at_10": Fraction(sum(label != "irrelevant" for label in labels), top_k),
        "ndcg_at_10": dcg([GAINS[label] for label in labels]) / ideal if ideal else 0.0,
        "any_mechanism": Fraction(int("mechanism" in labels)),
        "correct_option_evidence_at_10": Fraction(sum(gold in o for o in options)),
        "distractor_evidence_at_10": Fraction(sum(bool(o) and gold not in o for o in options)),
    }


def mean(values: Sequence[Fraction | float]) -> Fraction | float:
    """Exact for fractions; floats are summed in question order."""
    return sum(values, Fraction(0) if all(isinstance(v, Fraction) for v in values) else 0.0) / len(values)


def bootstrap(values: Mapping[str, Mapping[str, Sequence[float]]], n: int, boot: int, seed: int,
              baseline: str = relevance.BASELINE) -> tuple[dict, dict]:
    """95% percentile intervals of each mean and of each paired difference from the baseline (stats_test.py)."""
    rng = random.Random(seed)
    names = list(values)
    draws: dict[tuple[str, str], list[float]] = {(r, m): [] for r in names for m in METRICS}
    diffs: dict[tuple[str, str], list[float]] = {(r, m): [] for r in names if r != baseline for m in METRICS}
    for _ in range(boot):
        sample = [rng.randrange(n) for _ in range(n)]
        for (r, m), out in draws.items():
            column = values[r][m]
            out.append(sum(column[i] for i in sample) / n)
        for (r, m), out in diffs.items():
            out.append(draws[(r, m)][-1] - draws[(baseline, m)][-1])
    return ({key: interval(v) for key, v in draws.items()}, {key: interval(v) for key, v in diffs.items()})


def select(means: Mapping[str, Mapping[str, Any]], variants: Sequence[hybrid.Variant]) -> dict[str, Any]:
    """The selection rule over the variants, given in the order of its last tie-break."""
    pool = list(variants)
    steps = []

    def keep(criterion: str, survivors: list[hybrid.Variant], value: Any) -> None:
        steps.append({"criterion": criterion, "value": value, "remaining": [v.name for v in survivors]})

    best = max(means[v.name]["mechanism_at_10"] for v in pool)
    pool = [v for v in pool if means[v.name]["mechanism_at_10"] == best]
    keep(RULE[0], pool, f"{best.numerator}/{best.denominator}")
    if len(pool) > 1:
        best_ndcg = max(means[v.name]["ndcg_at_10"] for v in pool)
        pool = [v for v in pool if means[v.name]["ndcg_at_10"] == best_ndcg]
        keep(RULE[1], pool, best_ndcg)
    if len(pool) > 1:
        smallest = min(v.k_c for v in pool)
        pool = [v for v in pool if v.k_c == smallest]
        keep(RULE[2], pool, smallest)
    if len(pool) > 1:
        pool = pool[:1]
        keep(RULE[3], pool, None)
    return {"rule": RULE, "steps": steps, "selected": pool[0].name,
            "secondary_metrics": "not used (a diagnostic only)"}


def resolve(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else ROOT / path


def load_judged(judge_dir: Path, top_k: int) -> tuple[dict[str, Any], list[relevance.Retrieval], list[str],
                                                      dict[tuple[str, str], dict[str, Any]]]:
    """The judge run's inputs, checked again, and what each pair counts as."""
    manifest = json.loads((judge_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["split"] != SPLIT:
        raise ValueError(f"{judge_dir.name} judged the {manifest['split']} split; only {SPLIT} is scored")
    question_path = data.question_file(SPLIT)
    if sha256_file(question_path) != manifest["inputs"]["questions"]["sha256"]:
        raise ValueError("the question file differs from the one the judge run used")
    question_ids = [q.id for q in data.load_questions(question_path)]
    config = hybrid.load_config(relevance.HYBRID_CONFIG)
    expected = [relevance.BASELINE] + [v.name for v in hybrid.variants(config)]
    recorded = manifest["inputs"]["retrievals"]
    if sorted(recorded) != sorted(expected):
        raise ValueError(f"the judge run covers other retrievals: {sorted(recorded)}")
    retrievals = []
    for name in expected:
        retrieval = relevance.load_retrieval(name, resolve(recorded[name]["dir"]), SPLIT, question_ids, top_k)
        if retrieval.records_sha256 != recorded[name]["records_sha256"]:
            raise ValueError(f"{name}: the retrieval file differs from the one the judge run used")
        retrievals.append(retrieval)
    pairs = relevance.judge_pairs(retrievals)
    listed = json.loads((judge_dir / "pairs.json").read_text(encoding="utf-8"))["pairs"]
    if sorted((p["question_id"], p["passage_id"]) for p in listed) != pairs:
        raise ValueError("the judge run's pairs differ from the top 10 of the 13 retrievals")
    judged = relevance.read_judgments(judge_dir)
    missing = [pair for pair in pairs if pair not in judged]
    if missing:
        raise ValueError(f"{len(missing)} of {len(pairs)} pairs have no judgment; resume the judge run first")
    if set(judged) - set(pairs):
        raise ValueError("the judge run holds judgments of other pairs")
    return manifest, retrievals, question_ids, judged


def score(judge_dir: Path, boot: int = BOOT, seed: int = SEED) -> dict[str, Any]:
    top_k = hybrid.load_config(relevance.HYBRID_CONFIG)["top_k"]
    manifest, retrievals, question_ids, judged = load_judged(judge_dir, top_k)
    counts = {pair: record["counted_as"] for pair, record in judged.items()}
    by_question: dict[str, dict[str, dict[str, Any]]] = {qid: {} for qid in question_ids}
    for (qid, pid), count in counts.items():
        by_question[qid][pid] = count

    gold = score_run.load_gold(SPLIT, data.dataset_dir(SPLIT))  # in memory only; never written or printed
    if any(qid not in gold or gold[qid] not in data.OPTION_LABELS for qid in question_ids):
        raise ValueError("the reference answers do not cover every pilot question with a letter A-D")

    values = {r.name: {m: [] for m in METRICS} for r in retrievals}
    for r in retrievals:
        for qid in question_ids:
            for metric, value in question_values(r.top[qid], by_question[qid], gold[qid], top_k).items():
                values[r.name][metric].append(value)
    del gold
    means = {name: {m: mean(column) for m, column in metrics.items()} for name, metrics in values.items()}
    floats = {name: {m: [float(v) for v in column] for m, column in metrics.items()}
              for name, metrics in values.items()}
    intervals, diff_intervals = bootstrap(floats, len(question_ids), boot, seed)

    def entry(value: Fraction | float, ci: dict[str, Any]) -> dict[str, Any]:
        exact = f"{value.numerator}/{value.denominator}" if isinstance(value, Fraction) else None
        return {"estimate": float(value), "exact": exact, "ci95": ci}

    config = hybrid.load_config(relevance.HYBRID_CONFIG)
    records = list(judged.values())
    return {
        "purpose": "retrieval v2: retrieval metrics of the pilot (docs/decisions/2026-12-09_retrieval_v2_development.md)",
        "split": SPLIT,
        "questions": len(question_ids),
        "judge_run": {"run_id": manifest["run_id"], "dir": rel(judge_dir),
                      "manifest_sha256": sha256_file(judge_dir / "manifest.json"),
                      "pairs_sha256": sha256_file(judge_dir / "pairs.json"), "pairs": len(judged),
                      "invalid_outputs": sum(not r["valid"] for r in records),
                      "outputs_with_a_repeated_letter": sum(bool(r["repeated_letter"]) for r in records)},
        "retrievals": {r.name: {"dir": rel(r.directory), "records_sha256": r.records_sha256} for r in retrievals},
        "definitions": DEFINITIONS,
        "invalid_judgments": "count as irrelevant with no supported option",
        "bootstrap": {"unit": "question", "replicates": boot, "seed": seed, "interval": "95% percentile",
                      "as_in": "scripts/stats_test.py", "paired_differences": "variant - bm25, same replicates"},
        "results": {name: {m: entry(means[name][m], intervals[(name, m)]) for m in METRICS} for name in values},
        "paired_differences_from_bm25": {
            name: {m: {"estimate": float(means[name][m]) - float(means[relevance.BASELINE][m]),
                       "ci95": diff_intervals[(name, m)]} for m in METRICS}
            for name in values if name != relevance.BASELINE},
        "selection": select(means, hybrid.variants(config)),
        "reference_answers": {"read_through": "scripts/score_run.py load_gold", "split": SPLIT,
                              "used_for": list(SECONDARY),
                              "output": "aggregate numbers only: no answer letter and no per-question value"},
        "git": git_info(ROOT),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def print_summary(result: dict[str, Any]) -> None:
    names = list(result["results"])
    print(f"{result['questions']} questions; judge run {result['judge_run']['run_id']}; "
          f"{result['judge_run']['invalid_outputs']} invalid output(s)")
    header = ["retrieval", "mech@10", "P@10", "nDCG@10", "any mech", "correct-opt ev", "distractor ev"]
    print(" | ".join(header))
    for name in names:
        row = result["results"][name]
        print(" | ".join([name] + [f"{row[m]['estimate']:.3f}" for m in METRICS]))
    print(f"selected: {result['selection']['selected']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("judge_run", type=Path, help="experiments/retrieval_relevance/<run_id>")
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT)
    args = parser.parse_args(argv)
    out = args.out_root / args.judge_run.resolve().name / "scores.json"
    if out.exists():
        print(f"error: {out} exists; scores are written once", file=sys.stderr)
        return 2
    try:
        result = score(args.judge_run)
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if result["judge_run"]["run_id"] != out.parent.name:
        print(f"error: the directory name differs from the run id {result['judge_run']['run_id']}", file=sys.stderr)
        return 2
    write_once_json(out, result)
    print_summary(result)
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
