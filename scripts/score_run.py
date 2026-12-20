#!/usr/bin/env python3
"""Score a frozen run directory against the evaluator-only reference answers.

    python3 scripts/score_run.py experiments/runs/<run_id> [--out score.json]

This is the only experiment script that reads ``evaluator_only/``. It never
modifies the run directory. Counting rules (thesis protocol):

* accuracy denominator = every question in the run manifest; abstentions,
  invalid outputs and missing predictions all count as incorrect;
* citation validity = share of cited passage ids that belong to that
  question's fixed passage set E_q (computed over valid outputs);
* grounding: every explanation sentence (and, for C2, every graph element and
  relation) is labelled question / passages / none. ``question_quote`` must
  occur verbatim in the question stem after normalization (NFKC, case-fold,
  unified quotes and dashes, collapsed whitespace, outer punctuation stripped).
  Rule violations are reported, but they do not make an output invalid;
* graphs (C2): the deterministic validators are re-run on the raw outputs with
  the *current* validator code (its sha256 is recorded in the score). The
  validation written into the run directory at run time is left unchanged as
  a historical record; questions whose result differs from it are listed.
  Reported: pass rate per check, graph sizes, and the share of valid support
  paths. A graph that fails validation is still a valid output; denominators
  are valid outputs with a graph;
* cost = input tokens x $2/M + output tokens x $10/M. Output tokens include
  reasoning tokens (OpenAI usage convention), which are also reported separately.

Held-out splits (test, test_ext): reference answers never appear in the output. The per-question
entries carry no reference answer and no correctness flag, and the C3 answer
changes list only the round-0 and final answers (``redact_answers``);
aggregate counts are kept.

Pilot results are for development only and must not be reported as held-out results.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from evidence_graph.grounding import GROUNDINGS, grounding_violations, normalize_text, quote_in_stem  # noqa: E402,F401
from evidence_graph.finding_match import RULES as MATCH_RULES, compare_rounds, normalize_label, text_similarity  # noqa: E402,E501
from evidence_graph.validate import CHECKS, validate_graph  # noqa: E402
from experiment.inputs import dataset_dir as split_dataset_dir, is_held_out  # noqa: E402
from experiment.records import sha256_file  # noqa: E402

VALIDATOR_FILES = ("src/evidence_graph/validate.py", "src/evidence_graph/grounding.py")


def redact_answers(score: dict[str, Any]) -> dict[str, Any]:
    """Remove every per-question reference answer and correctness flag (held-out splits)."""
    for entry in score.get("per_question", []):
        entry.pop("gold", None)
        entry.pop("correct", None)
    repair = score.get("repair")
    if repair:
        repair["changed_questions"] = [{k: c[k] for k in ("question_id", "round0", "final")}
                                       for c in repair.get("changed_questions", [])]
    score["answers_redacted"] = True
    return score


def validator_fingerprint() -> dict[str, str]:
    """sha256 of the validator code used to recompute graph checks at scoring time."""
    return {path: sha256_file(ROOT / path) for path in VALIDATOR_FILES}

DECISIONS_FILE = ROOT / "experiments/manual_decisions/c3_finding_matching.json"
GOLD_FILES = {"pilot": "evaluator_only/pilot_gold.jsonl", "test": "evaluator_only/test_answers.jsonl",
              "test_ext": "evaluator_only/test_ext_answers.jsonl"}
PRICE_INPUT_PER_M = 2.0
PRICE_OUTPUT_PER_M = 10.0

sentence_violations = grounding_violations  # name used by the C1 scorer


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_gold(split: str, dataset_dir: Path) -> dict[str, str]:
    gold = {}
    with (dataset_dir / GOLD_FILES[split]).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                gold[record["id"]] = record["answer_idx"]
    return gold


def load_stems(path: Path) -> dict[str, str]:
    stems = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                stems[record["id"]] = record["question"]
    return stems


def _distribution(values: list[int]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    return {"n": len(values), "zero": sum(1 for v in values if v == 0), "min": min(values), "max": max(values),
            "mean": round(statistics.mean(values), 1), "median": statistics.median(values)}


def _sum(values: list[int | None]) -> int:
    return sum(v for v in values if v is not None)


def _ratio(num: int, den: int) -> float | None:
    return num / den if den else None


class GroundingTally:
    """Grounding statistics over a set of grounded items (sentences, elements or relations)."""

    def __init__(self) -> None:
        self.counts = {g: 0 for g in GROUNDINGS}
        self.unlabelled = 0
        self.quotes_checked = self.quotes_verbatim = 0
        self.quote_lengths: list[int] = []
        self.p_items = self.p_items_all_legal = self.p_cited = self.p_cited_legal = 0
        self.violations: dict[str, int] = {}

    def add(self, items: Iterable[dict[str, Any]], stem: str, allowed: set[str]) -> list[str]:
        """Tally items; returns the quotes that are not verbatim in the stem."""
        bad_quotes = []
        for item in items:
            grounding = item.get("grounding")
            if grounding in self.counts:
                self.counts[grounding] += 1
            else:
                self.unlabelled += 1
            for problem in grounding_violations(item):
                self.violations[problem] = self.violations.get(problem, 0) + 1
            if grounding == "question" and item.get("question_quote"):
                self.quotes_checked += 1
                self.quote_lengths.append(len(item["question_quote"]))
                if quote_in_stem(item["question_quote"], stem):
                    self.quotes_verbatim += 1
                else:
                    bad_quotes.append(item["question_quote"])
            if grounding == "passages":
                ids = item["passage_ids"]
                legal = sum(1 for pid in ids if pid in allowed)
                self.p_items += 1
                self.p_cited += len(ids)
                self.p_cited_legal += legal
                self.p_items_all_legal += bool(ids) and legal == len(ids)
        return bad_quotes

    def summary(self, unit: str) -> dict[str, Any]:
        total = sum(self.counts.values()) + self.unlabelled
        return {
            unit: total,
            "counts": self.counts,
            "unlabelled": self.unlabelled,
            "shares": {g: _ratio(v, total) for g, v in self.counts.items()},
            "question_quotes_checked": self.quotes_checked,
            "question_quotes_verbatim": self.quotes_verbatim,
            "question_quote_verbatim_rate": _ratio(self.quotes_verbatim, self.quotes_checked),
            "question_quote_length_chars": _distribution(self.quote_lengths),
            f"passages_{unit}": self.p_items,
            f"passages_{unit}_all_ids_in_Eq": self.p_items_all_legal,
            "passages_cited_ids": self.p_cited,
            "passages_cited_ids_in_Eq": self.p_cited_legal,
            "passages_citation_validity_rate": _ratio(self.p_cited_legal, self.p_cited),
            "rule_violations": self.violations,
        }


def _graph_items(graph: dict[str, Any], keys: tuple[str, ...]) -> list[dict[str, Any]]:
    return [item for key in keys for item in graph.get(key, [])]


SELECTION_RULES = {
    "last": "the last valid round (the round at which the controller stopped)",
    "fewest": "the valid round with the fewest findings; ties go to the earlier round; rounds whose "
              "Verification Agent output was valid are preferred over rounds where it was invalid",
}


def select_round(extra: dict[str, Any], select: str) -> dict[str, Any] | None:
    """The C3 round used as the final output under a selection rule (computed from the stored rounds)."""
    valid = [r for r in extra.get("rounds", []) if r.get("reasoning_valid")]
    if not valid:
        return None
    if select == "last":
        return valid[-1]
    if select == "fewest":
        verified = [r for r in valid if r.get("verifier_valid")] or valid
        return min(verified, key=lambda r: (r["n_findings"], r["round"]))
    raise ValueError(f"unknown selection rule {select!r}")


def round_view(pred: dict[str, Any], round_: int | None, select: str = "last") -> dict[str, Any]:
    """The prediction as scored.

    For C3: with ``round_`` set, the output of that round (round 0 = C4);
    otherwise the round chosen by the selection rule ``select``.
    """
    rounds = pred.get("extra", {}).get("rounds")
    if rounds is None:
        return {**pred, "runtime_validation": pred.get("extra", {}).get("validation")}
    if round_ is None:
        chosen = select_round(pred["extra"], select)
        if chosen is None:
            return {**pred, "answer": None, "validity": "invalid", "output": None, "runtime_validation": None}
        return {**pred, "answer": chosen["answer"], "validity": "valid", "invalid_reason": None,
                "output": chosen["output"], "runtime_validation": chosen.get("validation"),
                "selected_round": chosen["round"]}
    chosen = next((r for r in rounds if r["round"] == round_), None)
    if chosen is None or not chosen.get("reasoning_valid"):
        reason = (chosen or {}).get("reasoning_invalid_reason") or pred.get("invalid_reason") or f"no round {round_}"
        return {**pred, "answer": None, "validity": "invalid", "invalid_reason": reason, "output": None,
                "runtime_validation": None}
    return {**pred, "answer": chosen["answer"], "validity": "valid", "invalid_reason": None,
            "output": chosen["output"], "runtime_validation": chosen.get("validation")}


def load_decisions(path: Path | None, run_id: str) -> dict[str, Any]:
    """Manual decisions on pending matcher pairs for this run (see experiments/manual_decisions/)."""
    if path is None or not path.exists():
        return {"file": None, "sha256": None, "decisions": []}
    data = read_json(path)
    rel = str(path.resolve().relative_to(ROOT)) if ROOT in path.resolve().parents else str(path)
    return {"file": rel, "sha256": sha256_file(path), "decided_by": data.get("decided_by"), "date": data.get("date"),
            "decisions": [d for d in data["decisions"] if d["run_id"] == run_id]}


def _canon(value: Any) -> str:
    return json.dumps(value, sort_keys=True)


def score_run(run_dir: Path, dataset_dir: Path | None = None, round_: int | None = None,
              select: str = "fewest", decisions_path: Path | None = DECISIONS_FILE,
              redact: bool | None = None) -> dict[str, Any]:
    """Score a run. ``redact`` (default: True for the held-out splits) removes per-question answers.

    ``dataset_dir`` defaults to the dataset version that holds the run's split.
    """
    manifest = read_json(run_dir / "manifest.json")
    split = manifest["split"]
    gold = load_gold(split, split_dataset_dir(split) if dataset_dir is None else dataset_dir)
    question_ids: list[str] = manifest["question_ids"]
    passage_sets = {qid: set(ids) for qid, ids in manifest["passage_ids"].items()}

    predictions = {}
    for path in sorted((run_dir / "predictions").glob("*.json")):
        record = read_json(path)
        predictions[record["question_id"]] = record
    calls = [read_json(path) for path in sorted((run_dir / "calls").glob("*.json"))]
    all_calls = calls
    if round_ is not None:
        calls = [c for c in calls if c["round"] <= round_]

    stem_path = Path(manifest["inputs"]["questions"]["path"])
    stems = load_stems(stem_path if stem_path.is_absolute() else ROOT / stem_path)

    per_question = []
    sentences_tally, elements_tally, relations_tally = GroundingTally(), GroundingTally(), GroundingTally()
    correct = abstain = invalid = missing = 0
    cited_total = cited_legal = 0
    sentences_total = sentences_cited = 0
    outputs_all_legal = outputs_with_citations = 0
    graphs: list[dict[str, Any]] = []
    validation_changes: list[dict[str, Any]] = []
    for qid in question_ids:
        if qid not in gold:
            raise KeyError(f"question {qid} has no reference answer in {GOLD_FILES[split]}")
        pred = predictions.get(qid)
        if pred is not None:
            pred = round_view(pred, round_, select)
        entry: dict[str, Any] = {"question_id": qid, "gold": gold[qid]}
        if pred is None:
            missing += 1
            entry.update(status="missing", correct=False)
            per_question.append(entry)
            continue
        entry["answer"] = pred["answer"]
        if pred["validity"] != "valid":
            invalid += 1
            entry.update(status="invalid", reason=pred["invalid_reason"], correct=False)
            per_question.append(entry)
            continue
        is_correct = pred["answer"] == gold[qid]
        correct += is_correct
        abstain += pred["answer"] == "abstain"
        output, allowed, stem = pred["output"], passage_sets[qid], stems[qid]
        sentences = output["explanation"]
        cited = [pid for sentence in sentences for pid in sentence["passage_ids"]]
        illegal = [pid for pid in cited if pid not in allowed]
        sentences_total += len(sentences)
        sentences_cited += sum(1 for s in sentences if s["passage_ids"])
        cited_total += len(cited)
        cited_legal += len(cited) - len(illegal)
        if cited:
            outputs_with_citations += 1
            outputs_all_legal += not illegal
        bad_quotes = sentences_tally.add(sentences, stem, allowed)
        entry.update(status="abstain" if pred["answer"] == "abstain" else "answered", correct=is_correct,
                     n_sentences=len(sentences), n_citations=len(cited), illegal_citations=illegal,
                     grounding=[s.get("grounding") for s in sentences], non_verbatim_quotes=bad_quotes)
        if "graph" in output:
            graph = output["graph"]
            validation = validate_graph(graph, answer=output["answer"], stem=stem, allowed_passages=allowed)
            runtime = pred.get("runtime_validation")
            changed = _changed_checks(runtime, validation)
            if changed:
                validation_changes.append({"question_id": qid, "checks": changed})
            elements_tally.add(_graph_items(graph, ("objects", "processes", "states")), stem, allowed)
            relations_tally.add(graph["relations"], stem, allowed)
            graphs.append({"graph": graph, "validation": validation})
            entry["graph"] = {
                "size": {key: len(graph[key]) for key in ("objects", "processes", "states", "relations")},
                "all_checks_passed": validation["all_passed"] if validation else None,
                "failed_checks": [n for n, c in validation["checks"].items() if not c["passed"]] if validation else None,
                "support_path_valid": validation["support_path_valid"] if validation else None,
                "checks_changed_vs_runtime": changed,
            }
        per_question.append(entry)

    n = len(question_ids)
    usage = [c["usage"] for c in calls]
    input_tokens = _sum([u["input_tokens"] for u in usage])
    output_tokens = _sum([u["output_tokens"] for u in usage])
    reasoning_tokens = _sum([u["reasoning_tokens"] for u in usage])
    cached_tokens = _sum([u.get("cached_input_tokens") for u in usage])
    latencies = [c["total_latency_s"] for c in calls]
    cost = input_tokens / 1e6 * PRICE_INPUT_PER_M + output_tokens / 1e6 * PRICE_OUTPUT_PER_M
    reasoning_per_question: dict[str, int] = {}
    output_per_question: dict[str, int] = {}
    for c in calls:
        u = c["usage"]
        if u["reasoning_tokens"] is not None:
            reasoning_per_question[c["question_id"]] = reasoning_per_question.get(c["question_id"], 0) + u["reasoning_tokens"]
        if u["output_tokens"] is not None:
            output_per_question[c["question_id"]] = output_per_question.get(c["question_id"], 0) + u["output_tokens"]

    score: dict[str, Any] = {
        "run_id": manifest["run_id"],
        "condition": manifest["condition"] if round_ is None else f"{manifest['condition']} round {round_}"
                     + (" (= C4)" if manifest["condition"] == "C3" and round_ == 0 else ""),
        "scored_round": round_,
        "selection_rule": (f"{select}: {SELECTION_RULES[select]}" if manifest["condition"] == "C3" and round_ is None
                           else None),
        "split": split,
        "note": ("DEVELOPMENT PILOT — not a held-out result." if split == "pilot" else "held-out evaluation split"),
        "complete": (run_dir / "complete.json").exists(),
        "models_returned": sorted({c["model_returned"] for c in calls if c["model_returned"]}),
        "answers": {
            "n_questions": n, "correct": correct, "accuracy": correct / n if n else None,
            "abstain": abstain, "invalid": invalid, "missing": missing,
        },
        "citations": {
            "sentences": sentences_total,
            "sentences_with_citation": sentences_cited,
            "cited_ids": cited_total,
            "cited_ids_in_Eq": cited_legal,
            "citation_validity_rate": cited_legal / cited_total if cited_total else None,
            "outputs_with_citations": outputs_with_citations,
            "outputs_all_citations_valid": outputs_all_legal,
        },
        "grounding": sentences_tally.summary("sentences"),
        "cost": {
            "calls": len(calls),
            "api_errors": sum(1 for c in calls if not c["api_ok"]),
            "retries": sum(c["attempts"] - 1 for c in calls),
            "input_tokens": input_tokens,
            "cached_input_tokens": cached_tokens,
            "output_tokens_incl_reasoning": output_tokens,
            "reasoning_tokens": reasoning_tokens,
            "mean_input_tokens_per_question": input_tokens / n if n else None,
            "mean_output_tokens_per_question": output_tokens / n if n else None,
            "mean_reasoning_tokens_per_question": reasoning_tokens / n if n else None,
            "reasoning_tokens_per_question": _distribution(list(reasoning_per_question.values())),
            "output_tokens_per_question": _distribution(list(output_per_question.values())),
            "latency_s_total": round(sum(latencies), 2),
            "latency_s_mean_per_call": round(statistics.mean(latencies), 2) if latencies else None,
            "latency_s_max": round(max(latencies), 2) if latencies else None,
            "prices_usd_per_million": {"input": PRICE_INPUT_PER_M, "output": PRICE_OUTPUT_PER_M},
            "estimated_cost_usd": round(cost, 4),
            "estimated_cost_usd_per_question": round(cost / n, 5) if n else None,
        },
        "per_question": per_question,
    }
    score["cost"]["per_agent"] = _per_agent(calls)
    score["cost"]["per_question_calls"] = _distribution(_count_by_question(calls))
    score["cost"]["per_question_cost_usd"] = _cost_distribution(calls)
    if manifest["condition"] == "C3" and round_ is None:
        decisions = load_decisions(decisions_path, manifest["run_id"])
        score["repair"] = repair_summary(predictions, question_ids, gold, all_calls, select, decisions["decisions"])
        score["repair"]["manual_decisions"] = {k: v for k, v in decisions.items() if k != "decisions"} | {
            "n_for_this_run": len(decisions["decisions"])}
    if graphs:
        score["graph"] = _graph_summary(graphs, elements_tally, relations_tally)
        score["graph"]["validator_sha256"] = validator_fingerprint()
        score["graph"]["validation_changed_vs_runtime"] = validation_changes
    if redact if redact is not None else is_held_out(split):
        redact_answers(score)
    return score


def _graph_summary(graphs: list[dict[str, Any]], elements: GroundingTally,
                   relations: GroundingTally) -> dict[str, Any]:
    validated = [g["validation"] for g in graphs if g["validation"]]
    checks = {}
    for name in CHECKS:
        passed = sum(1 for v in validated if v["checks"][name]["passed"])
        checks[name] = {"passed": passed, "of": len(validated), "rate": _ratio(passed, len(validated)),
                        "issues": sum(len(v["checks"][name]["issues"]) for v in validated)}
    paths = [v["support_path_valid"] for v in validated]
    path_applicable = [p for p in paths if p is not None]
    return {
        "graphs": len(graphs),
        "validated": len(validated),
        "all_checks_passed": sum(1 for v in validated if v["all_passed"]),
        "checks": checks,
        "support_path_valid": sum(1 for p in path_applicable if p),
        "support_path_applicable": len(path_applicable),
        "support_path_valid_rate": _ratio(sum(1 for p in path_applicable if p), len(path_applicable)),
        "size": {key: _distribution([len(g["graph"][key]) for g in graphs])
                 for key in ("objects", "processes", "states", "relations")},
        "question_findings": _distribution([
            sum(1 for o in g["graph"]["objects"] if o["is_question_finding"])
            + sum(1 for s in g["graph"]["states"] if s["is_question_finding"]) for g in graphs]),
        "relation_types": _type_counts(graphs),
        "element_grounding": elements.summary("items"),
        "relation_grounding": relations.summary("items"),
    }


def _call_cost(call: dict[str, Any]) -> float:
    u = call["usage"]
    return ((u["input_tokens"] or 0) / 1e6 * PRICE_INPUT_PER_M
            + (u["output_tokens"] or 0) / 1e6 * PRICE_OUTPUT_PER_M)


def _count_by_question(calls: list[dict[str, Any]]) -> list[int]:
    counts: dict[str, int] = {}
    for c in calls:
        counts[c["question_id"]] = counts.get(c["question_id"], 0) + 1
    return list(counts.values())


def _cost_distribution(calls: list[dict[str, Any]]) -> dict[str, Any]:
    costs: dict[str, float] = {}
    for c in calls:
        costs[c["question_id"]] = costs.get(c["question_id"], 0.0) + _call_cost(c)
    values = list(costs.values())
    if not values:
        return {"n": 0}
    return {"n": len(values), "min": round(min(values), 4), "median": round(statistics.median(values), 4),
            "mean": round(statistics.mean(values), 4), "max": round(max(values), 4)}


def _per_agent(calls: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    agents: dict[str, dict[str, Any]] = {}
    for c in calls:
        key = f"{c['agent']} r{c['round']}"
        a = agents.setdefault(key, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0,
                                    "latency_s": 0.0, "cost_usd": 0.0, "invalid": 0})
        u = c["usage"]
        a["calls"] += 1
        a["input_tokens"] += u["input_tokens"] or 0
        a["output_tokens"] += u["output_tokens"] or 0
        a["reasoning_tokens"] += u["reasoning_tokens"] or 0
        a["latency_s"] = round(a["latency_s"] + c["total_latency_s"], 2)
        a["cost_usd"] = round(a["cost_usd"] + _call_cost(c), 4)
        a["invalid"] += not c["parse"]["valid"]
    return dict(sorted(agents.items(), key=lambda kv: (int(kv[0].rsplit("r", 1)[1]), kv[0])))


def _none_share(output: dict[str, Any], key: str) -> tuple[int, int]:
    items = output["graph"][key] if key != "explanation" else output["explanation"]
    return sum(1 for i in items if i["grounding"] == "none"), len(items)


def repair_summary(predictions: dict[str, Any], question_ids: list[str], gold: dict[str, str],
                   calls: list[dict[str, Any]], select: str = "last",
                   decisions: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Bounded-repair statistics for C3 (round 0 = C4 vs the round chosen by ``select``)."""
    transitions: list[dict[str, Any]] = []
    selected_rounds: list[int] = []
    stops: dict[str, int] = {}
    used: list[int] = []
    per_round: dict[int, list[int]] = {}
    sources: dict[str, dict[str, int]] = {"round0": {}, "final": {}}
    actions: dict[str, dict[str, int]] = {"round0": {}, "final": {}}
    rel_none = {"round0": [0, 0], "final": [0, 0]}
    changes = {"correct_to_correct": 0, "correct_to_wrong": 0, "wrong_to_correct": 0,
               "wrong_to_wrong_changed": 0, "wrong_to_wrong_same": 0}
    changed_questions = []
    entered = verifier_invalid = evidence_invalid = reasoning_invalid = accept_mismatch = unknown_targets = 0
    copy_flags = no_candidates = candidates_outside = 0
    removed_findings: list[dict[str, Any]] = []
    for qid in question_ids:
        pred = predictions.get(qid)
        if pred is None or "rounds" not in pred.get("extra", {}):
            continue
        extra = pred["extra"]
        rounds = extra["rounds"]
        stops[extra["stop_reason"]] = stops.get(extra["stop_reason"], 0) + 1
        used.append(extra["repair_rounds_used"])
        entered += extra["repair_rounds_used"] > 0
        for r in rounds:
            ev = r.get("evidence") or {}
            evidence_invalid += ev.get("valid") is False
            copy_flags += len(ev.get("copy_flags", []))
            if r.get("reasoning_valid") is False:
                reasoning_invalid += 1
                continue
            if not r.get("reasoning_valid"):
                continue
            per_round.setdefault(r["round"], []).append(r["n_findings"])
            verifier_invalid += not r["verifier_valid"]
            accept_mismatch += r["accept"] is not None and r["accept"] != (not any(
                f["source"] == "verifier" for f in r["findings"]))
            unknown_targets += sum(1 for f in r["findings"] if f["source"] == "verifier" and not f["target_known"])
            no_candidates += sum(1 for f in r["findings"] if f.get("add_evidence_without_candidates"))
            candidates_outside += sum(len(f.get("candidates_not_in_Eq", [])) for f in r["findings"])
        valid_rounds = [r for r in rounds if r.get("reasoning_valid")]
        if not valid_rounds:
            continue
        first, final = valid_rounds[0], select_round(extra, select)
        selected_rounds.append(final["round"])
        for a, b in zip(valid_rounds, valid_rounds[1:]):
            comparison = compare_rounds(a["output"], a["findings"], b["output"], b["findings"])
            transitions.append({"question_id": qid, "from_round": a["round"], "to_round": b["round"],
                                "n_from": a["n_findings"], "n_to": b["n_findings"], **comparison})
        for label, r in (("round0", first), ("final", final)):
            for f in r["findings"]:
                sources[label][f["source"]] = sources[label].get(f["source"], 0) + 1
                actions[label][f["action"]] = actions[label].get(f["action"], 0) + 1
            none, total = _none_share(r["output"], "relations")
            rel_none[label][0] += none
            rel_none[label][1] += total
        lost = lost_question_findings(first["output"], final["output"])
        decided_removals = {d["finding"]: d["decision"] for d in decisions or []
                            if d["type"] == "question_finding_removal" and d["question_id"] == qid}
        still_pending, manual = [], []
        for item in lost["pending_review"]:
            key = item.split(" ~ ")[0]
            if key in decided_removals:
                manual.append({"finding": key, "decision": decided_removals[key]})
                if decided_removals[key] == "removed":
                    lost["removed"].append(key)
            else:
                still_pending.append(item)
        lost["pending_review"] = still_pending
        if lost["removed"] or lost["pending_review"] or manual:
            removed_findings.append({"question_id": qid, **lost, "manual_decisions": manual})
        before, after, truth = first["answer"], final["answer"], gold[qid]
        if before == truth:
            kind = "correct_to_correct" if after == truth else "correct_to_wrong"
        else:
            kind = "wrong_to_correct" if after == truth else (
                "wrong_to_wrong_changed" if after != before else "wrong_to_wrong_same")
        changes[kind] += 1
        if before != after:
            changed_questions.append({"question_id": qid, "round0": before, "final": after, "gold": truth,
                                      "kind": kind})
    return {
        "questions": len(used),
        "entered_repair": entered,
        "repair_rounds_used": {str(k): used.count(k) for k in sorted(set(used))},
        "stop_reasons": dict(sorted(stops.items())),
        "findings_per_round": {str(k): {"questions": len(v), "total": sum(v), "mean": round(statistics.mean(v), 2),
                                        "zero": sum(1 for x in v if x == 0)} for k, v in sorted(per_round.items())},
        "findings_by_source": sources,
        "findings_by_action": actions,
        "relation_none_share": {k: {"none": v[0], "relations": v[1], "share": _ratio(v[0], v[1])}
                                for k, v in rel_none.items()},
        "answer_changes": changes,
        "changed_questions": changed_questions,
        "invalid_agent_outputs": {"evidence": evidence_invalid, "reasoning": reasoning_invalid,
                                  "verification": verifier_invalid},
        "verifier_accept_inconsistent": accept_mismatch,
        "verifier_findings_with_unknown_target": unknown_targets,
        "evidence_copy_flags": copy_flags,
        "verifier_add_evidence_without_candidates": no_candidates,
        "verifier_candidate_ids_not_in_Eq": candidates_outside,
        "question_findings_removed_by_repair": removed_findings,
        "selected_round": {str(k): selected_rounds.count(k) for k in sorted(set(selected_rounds))},
        "finding_changes": _summarize_transitions(transitions, decisions or []),
    }


def _apply_match_decisions(transitions: list[dict[str, Any]], decisions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Resolve pending pairs with the author's decisions: 'persisted', or 'different' (= resolved + new)."""
    table = {(d["question_id"], d["from_round"], d["to_round"], d["check"], _canon(d["previous_target"]),
              _canon(d["next_target"])): d for d in decisions if d["type"] == "finding_match"}
    applied = []
    for t in transitions:
        remaining = []
        for pair in t["pending_review"]:
            key = (t["question_id"], t["from_round"], t["to_round"], pair["previous"]["check"],
                   _canon(pair["previous"]["target"]), _canon(pair["next"]["target"]))
            decision = table.get(key)
            if decision is None:
                remaining.append(pair)
                continue
            cat = "explanation" if pair["previous"]["target"][0] == "explanation" else "graph"
            t["counts"][cat]["pending"] -= 1
            if decision["decision"] == "persisted":
                t["counts"][cat]["persisted"] += 1
            elif decision["decision"] == "different":
                t["counts"][cat]["resolved"] += 1
                t["counts"][cat]["new"] += 1
                t["new_by_check"][pair["next"]["check"]] = t["new_by_check"].get(pair["next"]["check"], 0) + 1
            else:
                raise ValueError(f"unknown decision {decision['decision']!r}")
            applied.append({"question_id": t["question_id"], "from_round": t["from_round"], "to_round": t["to_round"],
                            "check": pair["previous"]["check"], "decision": decision["decision"]})
        t["pending_review"] = remaining
    return applied


def _summarize_transitions(transitions: list[dict[str, Any]], decisions: list[dict[str, Any]]) -> dict[str, Any]:
    applied = _apply_match_decisions(transitions, decisions)
    totals = {cat: {"persisted": 0, "resolved": 0, "new": 0, "pending": 0} for cat in ("graph", "explanation")}
    by_step: dict[str, dict[str, dict[str, int]]] = {}
    new_by_check: dict[str, int] = {}
    for t in transitions:
        step = by_step.setdefault(f"r{t['from_round']}->r{t['to_round']}",
                                  {cat: {"persisted": 0, "resolved": 0, "new": 0, "pending": 0}
                                   for cat in ("graph", "explanation")})
        for cat, counts in t["counts"].items():
            for name, value in counts.items():
                totals[cat][name] += value
                step[cat][name] += value
        for check, value in t["new_by_check"].items():
            new_by_check[check] = new_by_check.get(check, 0) + value
    return {
        "matching_rules": MATCH_RULES,
        "manual_decisions_applied": applied,
        "totals": totals,
        "by_step": by_step,
        "new_by_check": dict(sorted(new_by_check.items(), key=lambda kv: -kv[1])),
        "per_transition": [{k: t[k] for k in ("question_id", "from_round", "to_round", "n_from", "n_to", "counts",
                                              "new_by_check")} for t in transitions],
        "pending_review": [{"question_id": t["question_id"], "from_round": t["from_round"],
                            "to_round": t["to_round"], **p} for t in transitions for p in t["pending_review"]],
        "details": transitions,
    }


def lost_question_findings(before: dict[str, Any], after: dict[str, Any]) -> dict[str, list[str]]:
    """Question-finding elements of ``before`` without a counterpart among the findings of ``after``.

    The finding matcher's normalization is used (``finding_match.normalize_label``),
    and kinds may differ: a finding may change from state to object. A
    counterpart has the same id and label, the same normalized label, or the
    same normalized question quote. If there is no counterpart but a near
    label or quote exists (the finding matcher's near rule: one word different,
    or stop-word-free Jaccard >= 0.5), the finding is listed for manual review
    instead of as removed.
    """
    def findings(output: dict[str, Any]) -> list[dict[str, Any]]:
        graph = output["graph"]
        return [e for e in graph["objects"] + graph["states"] if e["is_question_finding"]]

    kept = findings(after)
    ids = {(e["id"], e["label"]) for e in kept}
    texts = {normalize_label(e["label"]) for e in kept} | {normalize_label(e["question_quote"])
                                                         for e in kept if e["question_quote"]}
    result: dict[str, list[str]] = {"removed": [], "pending_review": []}
    for e in findings(before):
        own = [normalize_label(e["label"])] + ([normalize_label(e["question_quote"])] if e["question_quote"] else [])
        if (e["id"], e["label"]) in ids or any(t in texts for t in own):
            continue
        # Prefer the closest match. The text breaks ties independently of set iteration order.
        near = max(((score, k) for t in own for k in texts
                    if (score := text_similarity(t, k)) is not None), default=None)
        key = "pending_review" if near else "removed"
        result[key].append(f"{e['id']}: {e['label']}" + (f" ~ {near[1]}" if near else ""))
    return result


def _changed_checks(runtime: dict[str, Any] | None, current: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Checks whose pass/fail differs between the run-time record and the re-computation."""
    if not runtime:
        return {}
    changed = {}
    for name, check in current["checks"].items():
        before = runtime.get("checks", {}).get(name, {}).get("passed")
        if before != check["passed"]:
            changed[name] = {"runtime": before, "current": check["passed"]}
    return changed


def _type_counts(graphs: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for g in graphs:
        for rel in g["graph"]["relations"]:
            counts[rel["type"]] = counts.get(rel["type"], 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.1%}"


def _dist_text(d: dict[str, Any]) -> str:
    if not d.get("n"):
        return "n/a"
    return f"zero {d['zero']}/{d['n']}, min {d['min']}, median {d['median']}, mean {d['mean']}, max {d['max']}"


def _len_text(d: dict[str, Any]) -> str:
    return "n/a" if not d.get("n") else f"min {d['min']}, median {d['median']}, max {d['max']}"


def _grounding_line(g: dict[str, Any], title: str, unit: str) -> str:
    c, sh = g["counts"], g["shares"]
    return (f"{title} ({g[unit]} {unit}): question {c['question']} ({_pct(sh['question'])}), "
            f"passages {c['passages']} ({_pct(sh['passages'])}), none {c['none']} ({_pct(sh['none'])})"
            + (f", unlabelled {g['unlabelled']}" if g["unlabelled"] else "")
            + f"\n  question_quote verbatim in stem: {g['question_quotes_verbatim']}/{g['question_quotes_checked']}"
              f" ({_pct(g['question_quote_verbatim_rate'])}); length chars: {_len_text(g['question_quote_length_chars'])}"
            + f"\n  passages {unit}: {g[f'passages_{unit}_all_ids_in_Eq']}/{g[f'passages_{unit}']} with all ids in E_q;"
              f" ids {g['passages_cited_ids_in_Eq']}/{g['passages_cited_ids']} ({_pct(g['passages_citation_validity_rate'])})"
            + f"\n  rule violations: {g['rule_violations'] or 'none'}")


def format_summary(score: dict[str, Any]) -> str:
    a, c, k = score["answers"], score["citations"], score["cost"]
    rate = c["citation_validity_rate"]
    lines = [
        f"Run {score['run_id']}  ({score['condition']}, {score['split']})  — {score['note']}",
        f"Model(s) returned: {', '.join(score['models_returned']) or '-'}; complete: {score['complete']}",
        f"Accuracy: {a['correct']}/{a['n_questions']} = {a['accuracy']:.3f}  "
        f"(abstain {a['abstain']}, invalid {a['invalid']}, missing {a['missing']}; all counted wrong)",
        f"Citations: {c['cited_ids_in_Eq']}/{c['cited_ids']} ids in E_q = "
        + (f"{rate:.3f}" if rate is not None else "n/a")
        + f"; {c['sentences_with_citation']}/{c['sentences']} sentences cite something; "
          f"{c['outputs_all_citations_valid']}/{c['outputs_with_citations']} outputs fully valid",
        _grounding_line(score["grounding"], "Grounding", "sentences"),
    ]
    if "graph" in score:
        g = score["graph"]
        lines.append(f"Validator re-run at scoring time; sha256 "
                     + ", ".join(f"{p.rsplit('/', 1)[-1]}={h[:12]}" for p, h in g["validator_sha256"].items())
                     + f"; results differing from run time: {len(g['validation_changed_vs_runtime'])} question(s)")
        for change in g["validation_changed_vs_runtime"]:
            lines.append(f"  changed {change['question_id'][:15]}: "
                         + ", ".join(f"{n} {c['runtime']}->{c['current']}" for n, c in change["checks"].items()))
        lines.append(f"Graphs: {g['graphs']} (validated {g['validated']}); all checks passed "
                     f"{g['all_checks_passed']}/{g['validated']}; support_path valid "
                     f"{g['support_path_valid']}/{g['support_path_applicable']} ({_pct(g['support_path_valid_rate'])})")
        for name, check in g["checks"].items():
            lines.append(f"  check {name:<18} {check['passed']}/{check['of']} ({_pct(check['rate'])}), issues {check['issues']}")
        for key, dist in g["size"].items():
            lines.append(f"  size {key:<10} {_dist_text(dist)}")
        lines.append(f"  question findings per graph: {_dist_text(g['question_findings'])}")
        lines.append(f"  relation types: {g['relation_types']}")
        lines.append(_grounding_line(g["element_grounding"], "Element grounding", "items"))
        lines.append(_grounding_line(g["relation_grounding"], "Relation grounding", "items"))
    if "repair" in score:
        r = score["repair"]
        lines.append(f"Repair: {r['entered_repair']}/{r['questions']} questions entered repair; rounds used "
                     f"{r['repair_rounds_used']}; stop reasons {r['stop_reasons']}")
        lines.append("  findings per round: " + "; ".join(
            f"r{k}: total {v['total']}, mean {v['mean']}, zero {v['zero']}/{v['questions']}"
            for k, v in r["findings_per_round"].items()))
        lines.append(f"  findings by source round0 {r['findings_by_source']['round0']} -> final "
                     f"{r['findings_by_source']['final']}")
        lines.append(f"  findings by action round0 {r['findings_by_action']['round0']} -> final "
                     f"{r['findings_by_action']['final']}")
        rn = r["relation_none_share"]
        lines.append(f"  relation grounding none: round0 {rn['round0']['none']}/{rn['round0']['relations']} "
                     f"({_pct(rn['round0']['share'])}) -> final {rn['final']['none']}/{rn['final']['relations']} "
                     f"({_pct(rn['final']['share'])})")
        lines.append(f"  answer changes: {r['answer_changes']}")
        for c in r["changed_questions"]:
            lines.append(f"    {c['question_id'][:15]}: {c['round0']} -> {c['final']}"
                         + (f" (gold {c['gold']}, {c['kind']})" if "gold" in c else ""))
        fc = r["finding_changes"]
        lines.append(f"  selection rule: {score['selection_rule']}; selected rounds {r['selected_round']}")
        for cat in ("graph", "explanation"):
            t = fc["totals"][cat]
            lines.append(f"  finding changes ({cat} targets): persisted {t['persisted']}, resolved {t['resolved']}, "
                         f"new {t['new']}, pending review {t['pending']}")
        for step, cats in fc["by_step"].items():
            lines.append(f"    {step}: graph {cats['graph']}; explanation {cats['explanation']}")
        lines.append(f"  new findings by check: {fc['new_by_check']}")
        md = r.get("manual_decisions", {})
        lines.append(f"  pending manual review: {len(fc['pending_review'])} pair(s); manual decisions applied: "
                     f"{len(fc['manual_decisions_applied'])} ({md.get('file')}, {md.get('date')}, "
                     f"sha256 {(md.get('sha256') or '')[:12]})")
        lines.append(f"  invalid agent outputs {r['invalid_agent_outputs']}; verifier accept inconsistent "
                     f"{r['verifier_accept_inconsistent']}; verifier unknown targets "
                     f"{r['verifier_findings_with_unknown_target']}; evidence copy flags {r['evidence_copy_flags']}")
        lines.append(f"  verifier add_evidence without candidates {r['verifier_add_evidence_without_candidates']}; "
                     f"candidate ids outside E_q {r['verifier_candidate_ids_not_in_Eq']}; question findings removed "
                     f"by repair: {sum(1 for i in r['question_findings_removed_by_repair'] if i['removed'])} "
                     f"question(s); pending review "
                     f"{sum(1 for i in r['question_findings_removed_by_repair'] if i['pending_review'])}")
        for item in r["question_findings_removed_by_repair"]:
            lines.append(f"    {item['question_id'][:15]}: removed {item['removed']}; review {item['pending_review']}"
                         + (f"; manual {item['manual_decisions']}" if item.get("manual_decisions") else ""))
    lines += [
        f"Calls: {k['calls']} (api errors {k['api_errors']}, retries {k['retries']})",
        f"Tokens: input {k['input_tokens']}, output {k['output_tokens_incl_reasoning']} "
        f"(of which reasoning {k['reasoning_tokens']})",
        f"Per question: input {k['mean_input_tokens_per_question']:.0f}, output "
        f"{k['mean_output_tokens_per_question']:.0f}, reasoning {k['mean_reasoning_tokens_per_question']:.0f}",
        f"Reasoning tokens per question: {_dist_text(k['reasoning_tokens_per_question'])}",
        f"Output tokens per question:    {_dist_text(k['output_tokens_per_question'])}",
        f"Latency: total {k['latency_s_total']} s, mean {k['latency_s_mean_per_call']} s/call, max {k['latency_s_max']} s",
        f"Estimated cost: ${k['estimated_cost_usd']:.4f} (${k['estimated_cost_usd_per_question']:.5f}/question)",
        f"Per question: calls {_dist_text(k['per_question_calls'])}; cost {k['per_question_cost_usd']}",
    ]
    if len(k["per_agent"]) > 1:
        lines.append("Per agent and round:")
        for name, a in k["per_agent"].items():
            lines.append(f"  {name:<22} calls {a['calls']:>3}, in {a['input_tokens']:>7}, out {a['output_tokens']:>6}, "
                         f"reasoning {a['reasoning_tokens']:>5}, {a['latency_s']:>7} s, ${a['cost_usd']:.4f}"
                         + (f", invalid {a['invalid']}" if a["invalid"] else ""))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--out", type=Path, help="also write the full score as JSON (must not be inside the run dir)")
    parser.add_argument("--dataset-dir", type=Path,
                        help="default: thesis-v0.2 for pilot and test, thesis-v0.3 for test_ext")
    parser.add_argument("--decisions", type=Path, default=DECISIONS_FILE,
                        help="manual decisions on pending matcher pairs (default: %(default)s)")
    parser.add_argument("--no-decisions", action="store_true", help="ignore manual decisions")
    parser.add_argument("--select", choices=sorted(SELECTION_RULES), default="fewest",
                        help="C3 only: which stored round is the final output (default: fewest, the controller's "
                             "rule since 2026-11-29; 'last' reproduces runs made before that)")
    parser.add_argument("--round", type=int, dest="round_",
                        help="C3 only: score the output of this round instead of the final one (0 = C4); "
                             "cost counts only calls up to this round")
    args = parser.parse_args(argv)
    score = score_run(args.run_dir, args.dataset_dir, args.round_, args.select,
                      None if args.no_decisions else args.decisions)
    print(format_summary(score))
    if args.out:
        if args.run_dir.resolve() in args.out.resolve().parents:
            print("error: do not write into the frozen run directory", file=sys.stderr)
            return 2
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(score, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
