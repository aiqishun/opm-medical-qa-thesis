#!/usr/bin/env python3
"""Post hoc diagnostics on the stored test outputs (exploratory).

    python3 scripts/posthoc_diagnostics.py numbers     # item 0: reproduce the post hoc numbers (no API)
    python3 scripts/posthoc_diagnostics.py estimate    # cost estimate for items 1 and 2 (no API)
    python3 scripts/posthoc_diagnostics.py judge       # items 1 and 2 with the frozen judge (API), then summaries
    python3 scripts/posthoc_diagnostics.py summarize --run experiments/posthoc/<run_id>   # summaries again
    python3 scripts/posthoc_diagnostics.py split       # item 3 (reference answers read only by score_run)

All definitions: docs/decisions/2026-12-03_posthoc_diagnostics.md. Only the
stored test outputs and the frozen judge are used; no system is run again.

Item 0 (no API): (a) the grounding of the support paths of C4 and C3 (all /
partly / none of the path relations strictly grounded); (b) findings, strictly
grounded relations and none relations of C4 and C3; (c) literal matching of the
answer element's label against the options, for the 84 graphs.

Item 1 (frozen support judge): the C4 path relations with grounding "none",
judged (a) against all 10 passages of E_q and, if not (partially) supported,
(b) against the BM25 top 10 for the relation's "Reading" (same implementation,
parameters, tokenizer and corpus as E_q); (c) the rest is "not found".

Item 2 (frozen path judge): the 84 graphs with the answer element's label
replaced by "[answer element]" in the rendered path.

Item 3 (no API): item 0(a) split by whether the condition answered the
question correctly. Correctness comes from scripts/score_run.py (in process);
only aggregate counts are written, except the author's exception for two
questions (correct / incorrect only, never an answer letter).

Records: API calls are written once to experiments/posthoc/<run_id>/ (frozen
judge call records, retrieval ids and scores; no prompt and no passage text;
runs of 12+ words of a cited passage in a judge output are replaced by a
marker). Results: experiments/scores/test_v1/posthoc_*.{json,md}.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import re
import subprocess
import sys
import threading
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
for sub in ("src", "scripts"):
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))

from agents.base import format_options  # noqa: E402
from agents.c3 import select_final_round  # noqa: E402
from evidence.bm25 import STOPWORDS, BM25Index, tokenize  # noqa: E402
from evidence.corpus import load_passages  # noqa: E402
from experiment import inputs as data  # noqa: E402
from experiment.records import git_info, sha256_file, write_once_json  # noqa: E402
from judge.caller import JudgeConfig, JudgeTask  # noqa: E402
from judge.items import output_for_view  # noqa: E402
from judge.render import GraphText  # noqa: E402
from run_judge import reserve_cost  # noqa: E402
from run_judge_crosscheck import redact_passage_text  # noqa: E402
from score_judge import _read_calls, item_class  # noqa: E402

JUDGE_RUN = ROOT / "experiments/judge/20261201T092437Z_judge_test_0d2cdce"
RUNS_DIR = ROOT / "experiments/runs"
OUT_DIR = ROOT / "experiments/scores/test_v1"
POSTHOC_DIR = ROOT / "experiments/posthoc"
CORPUS_DIR = ROOT / "data/corpus/medqa-textbooks-en-v1"
RETRIEVAL_MANIFEST = ROOT / "experiments/retrieval/medqa-textbooks-en-v1__bm25_k10/manifest.json"
DECISION = "docs/decisions/2026-12-03_posthoc_diagnostics.md"
SEED = 20261129
CONDITIONS = ("C2", "C4", "C3")
PATH_CONDITIONS = ("C4", "C3")
GROUNDED = ("supported", "question_correct")
FOUND = ("supported", "partially_supported")
MASK = "[answer element]"
CASE_QUESTIONS = ("mq_28dfd090", "mq_b9a2286e")
CLASSES = ("all", "partial", "none", "no_relations")
AUDIT_CLASSES = ("in_Eq_supported", "in_Eq_partially_supported", "targeted_supported",
                 "targeted_partially_supported", "not_found")
AUDIT_GROUPS = {"in_Eq": ("in_Eq_supported", "in_Eq_partially_supported"),
                "targeted": ("targeted_supported", "targeted_partially_supported"), "not_found": ("not_found",)}
EXPECTED = {"a": {"C4": {"all": 2, "partial": 14, "none": 12, "path_relations": 94, "path_relations_grounding_none": 55},
                  "C3": {"all": 2, "partial": 15, "none": 11}},
            "b": {"C4": {"findings": 76, "strict_relations": 60, "none_relations": 128},
                  "C3": {"findings": 47, "strict_relations": 65, "none_relations": 153}},
            "c": {"matches": 76, "graphs": 84}}
REDACT_N = 12


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- context

@dataclass
class Context:
    split: str
    judge_run: Path
    runs: dict[str, tuple[Path, str]]                 # condition -> (run dir, view)
    questions: dict[str, Any]
    question_ids: list[str]
    predictions: dict[str, dict[str, dict[str, Any]]]
    outputs: dict[str, dict[str, dict[str, Any] | None]]
    occ: dict[tuple[str, str, str, str], dict[str, Any]]
    calls: dict[str, dict[str, Any]]
    eq: dict[str, list[str]]
    judge_manifest: dict[str, Any] = field(default_factory=dict)


def find_run(run_id: str, bases: list[Path]) -> Path:
    for base in bases:
        if (base / run_id / "manifest.json").exists():
            return base / run_id
    raise FileNotFoundError(f"run {run_id} not found under {[str(b) for b in bases]}")


def load_context(judge_run: Path, runs_dirs: list[Path]) -> Context:
    manifest = read(judge_run / "manifest.json")
    runs = {j["label"]: (find_run(j["run_id"], runs_dirs), j["view"]) for j in manifest["judged_runs"]
            if j["label"] in CONDITIONS}
    if set(runs) != set(CONDITIONS) or runs["C4"][0] != runs["C3"][0]:
        raise ValueError(f"the judge run must cover C2, C4 and C3 (C4 and C3 from one C3 run): {sorted(runs)}")
    questions = {q.id: q for q in data.load_questions(data.question_file(manifest["split"]))}
    predictions, outputs = {}, {}
    for cond, (run_dir, view) in runs.items():
        preds = {p["question_id"]: p for p in (read(f) for f in sorted((run_dir / "predictions").glob("*.json")))}
        predictions[cond] = preds
        outputs[cond] = {qid: output_for_view(p, view) for qid, p in preds.items()}
    occ = {(o["condition"], o["question_id"], o["unit"], o["locator"]): o
           for o in read(judge_run / "items.json")["occurrences"] if o.get("locator") is not None}
    return Context(split=manifest["split"], judge_run=judge_run, runs=runs, questions=questions,
                   question_ids=sorted(outputs["C4"]), predictions=predictions, outputs=outputs, occ=occ,
                   calls=_read_calls(judge_run), eq=read(runs["C4"][0] / "manifest.json")["passage_ids"],
                   judge_manifest=manifest)


def strict_class(ctx: Context, cond: str, qid: str, unit: str, locator: str) -> str | None:
    o = ctx.occ.get((cond, qid, unit, locator))
    if o is None:
        return None
    judgment = (ctx.calls.get(o["input_hash"]) or {}).get("judgment") if o.get("input_hash") else None
    return item_class(o, judgment)


def graph_of(ctx: Context, cond: str, qid: str) -> dict[str, Any]:
    output = ctx.outputs[cond].get(qid)
    if output is None or "graph" not in output:
        raise ValueError(f"{cond} {qid}: no graph")
    return output["graph"]


# --------------------------------------------------------------------------- definitions (item 0)

def path_relation_ids(graph: dict[str, Any]) -> list[str]:
    """Relation ids at the odd positions of the support path (as rendered by the judge), each once."""
    path = graph.get("support_path") or []
    relation_ids = {r["id"] for r in graph["relations"]}
    return [i for i in dict.fromkeys(path[k] for k in range(1, len(path) - 1, 2)) if i in relation_ids]


def classify(flags: list[bool]) -> str:
    if not flags:
        return "no_relations"
    return "all" if all(flags) else "none" if not any(flags) else "partial"


def words(text: str) -> set[str]:
    """Lower-cased runs of letters and digits, without the retrieval's stop words (as a set)."""
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS}


def literal_prediction(label: str, options: dict[str, str]) -> str | None:
    """The option with the unique highest share of its words found in the label, if that share is above 0."""
    label_words = words(label)
    scores = {}
    for letter, text in options.items():
        option_words = words(text)
        scores[letter] = len(label_words & option_words) / len(option_words) if option_words else 0.0
    best = max(scores.values())
    winners = [letter for letter, s in scores.items() if s == best]
    return winners[0] if best > 0 and len(winners) == 1 else None


def element(graph: dict[str, Any], element_id: str | None) -> dict[str, Any] | None:
    for key in ("objects", "processes", "states"):
        for e in graph[key]:
            if e["id"] == element_id:
                return e
    return None


def path_grounding(ctx: Context, cond: str, qid: str) -> tuple[str, int, int]:
    """(class, path relations, path relations with grounding none) of one graph."""
    graph = graph_of(ctx, cond, qid)
    relations = {r["id"]: r for r in graph["relations"]}
    ids = path_relation_ids(graph)
    flags = []
    for rid in ids:
        cls = strict_class(ctx, cond, qid, "relation", rid)
        if cls is None:
            raise ValueError(f"{cond} {qid} {rid}: no judge occurrence")
        flags.append(cls in GROUNDED)
    return classify(flags), len(ids), sum(relations[i]["grounding"] == "none" for i in ids)


def item0(ctx: Context) -> dict[str, Any]:
    a = {}
    for cond in PATH_CONDITIONS:
        classes, n_rel, n_none = Counter(), 0, 0
        for qid in ctx.question_ids:
            cls, n, none = path_grounding(ctx, cond, qid)
            classes[cls] += 1
            n_rel += n
            n_none += none
        a[cond] = {"questions": {c: classes.get(c, 0) for c in CLASSES}, "path_relations": n_rel,
                   "path_relations_grounding_none": n_none}
    b = {}
    for cond in PATH_CONDITIONS:
        findings = 0
        for qid in ctx.question_ids:
            rounds = ctx.predictions[cond][qid]["extra"]["rounds"]
            chosen = (next(r for r in rounds if r["round"] == 0) if cond == "C4" else select_final_round(rounds))
            findings += chosen["n_findings"]
        strict = none = total = 0
        for qid in ctx.question_ids:
            for rel in graph_of(ctx, cond, qid)["relations"]:
                total += 1
                none += rel["grounding"] == "none"
                strict += strict_class(ctx, cond, qid, "relation", rel["id"]) in GROUNDED
        b[cond] = {"findings": findings, "strict_relations": strict, "none_relations": none, "relations": total}
    c: dict[str, Any] = {"by_condition": {}}
    matches = graphs = 0
    for cond in CONDITIONS:
        stats = Counter()
        mismatch = []
        for qid in ctx.question_ids:
            output = ctx.outputs[cond].get(qid)
            if output is None or "graph" not in output:
                stats["missing"] += 1
                mismatch.append(qid)
                continue
            graph = output["graph"]
            answer = element(graph, graph.get("answer_element_id"))
            prediction = literal_prediction(answer["label"], ctx.questions[qid].options) if answer else None
            stats["graphs"] += 1
            if prediction is None:
                stats["no_prediction"] += 1
            if prediction is not None and prediction == output["answer"]:
                stats["matches"] += 1
            else:
                mismatch.append(qid)
        c["by_condition"][cond] = {"graphs": stats["graphs"], "matches": stats["matches"],
                                   "no_prediction": stats["no_prediction"], "missing_graphs": stats["missing"],
                                   "unmatched_questions": mismatch}
        matches += stats["matches"]
        graphs += stats["graphs"]
    c.update({"matches": matches, "graphs": graphs})
    return {"a_support_path_grounding": a, "b_repair_counts": b, "c_literal_matching": c}


def compare_expected(result: dict[str, Any]) -> list[str]:
    diffs = []
    for cond, exp in EXPECTED["a"].items():
        got = result["a_support_path_grounding"][cond]
        for k, v in exp.items():
            value = got["questions"][k] if k in CLASSES else got[k]
            if value != v:
                diffs.append(f"0(a) {cond} {k}: expected {v}, got {value}")
    for cond, exp in EXPECTED["b"].items():
        for k, v in exp.items():
            if result["b_repair_counts"][cond][k] != v:
                diffs.append(f"0(b) {cond} {k}: expected {v}, got {result['b_repair_counts'][cond][k]}")
    c = result["c_literal_matching"]
    if (c["matches"], c["graphs"]) != (EXPECTED["c"]["matches"], EXPECTED["c"]["graphs"]):
        diffs.append(f"0(c): expected {EXPECTED['c']['matches']}/{EXPECTED['c']['graphs']}, "
                     f"got {c['matches']}/{c['graphs']}")
    return diffs


# --------------------------------------------------------------------------- items 1 and 2: inputs

def passages_block(ids: list[str], texts: dict[str, str]) -> str:
    return "\n\n".join(f"[{pid}]\n{texts[pid]}" for pid in ids)


def audit_objects(ctx: Context) -> list[dict[str, Any]]:
    """Item 1 objects: C4 path relations with grounding none, rendered exactly as by the frozen judge."""
    objects = []
    for qid in ctx.question_ids:
        graph = graph_of(ctx, "C4", qid)
        text = GraphText(graph)
        relations = {r["id"]: r for r in graph["relations"]}
        for rid in path_relation_ids(graph):
            rel = relations[rid]
            if rel["grounding"] != "none":
                continue
            item = text.relation_item(rel)
            occ = ctx.occ.get(("C4", qid, "relation", rid))
            if occ is None or occ["item_text"] != item:
                raise ValueError(f"C4 {qid} {rid}: the rendering differs from the frozen judge run")
            objects.append({"object": f"{qid}:{rid}", "question_id": qid, "relation_id": rid, "type": rel["type"],
                            "item_text": item, "reading": text.relation_reading(rel)})
    return objects


def support_values(ctx: Context, obj: dict[str, Any], ids: list[str], texts: dict[str, str]) -> dict[str, str]:
    q = ctx.questions[obj["question_id"]]
    return {"question": q.question, "options": format_options(q), "item": obj["item_text"],
            "passages": passages_block(ids, texts)}


def masked_graph(graph: dict[str, Any]) -> dict[str, Any]:
    masked = copy.deepcopy(graph)
    target = element(masked, masked.get("answer_element_id"))
    if target is None:
        raise ValueError("the graph has no answer element")
    target["label"] = MASK
    return masked


def path_values(ctx: Context, qid: str, graph: dict[str, Any]) -> dict[str, str]:
    q = ctx.questions[qid]
    return {"question": q.question, "options": format_options(q),
            "path": GraphText(graph).path(graph["support_path"], graph["answer_element_id"])}


def masked_path_jobs(ctx: Context, path_task: JudgeTask) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Item 2: masked path inputs (deduplicated by content); every unmasked input must match the frozen judge."""
    jobs: dict[str, dict[str, Any]] = {}
    graphs = []
    for cond in CONDITIONS:
        for qid in ctx.question_ids:
            output = ctx.outputs[cond].get(qid)
            if output is None or "graph" not in output:
                graphs.append({"condition": cond, "question_id": qid, "missing": True})
                continue
            graph = output["graph"]
            occ = ctx.occ.get((cond, qid, "path", "support_path"))
            if occ is None or path_task.input_hash(path_values(ctx, qid, graph)) != occ["input_hash"]:
                raise ValueError(f"{cond} {qid}: the unmasked path input differs from the frozen judge run")
            values = path_values(ctx, qid, masked_graph(graph))
            digest = path_task.input_hash(values)
            jobs.setdefault(digest, {"task": "path", "values": values, "objects": [], "passages": []})
            jobs[digest]["objects"].append(f"{cond}:{qid}")
            graphs.append({"condition": cond, "question_id": qid, "masked_input_sha256": digest,
                           "unmasked_input_sha256": occ["input_hash"], "system_answer": ctx.outputs[cond][qid]["answer"]})
    return jobs, graphs


def support_jobs(ctx, objects, support_task, ids_by_object, texts) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    jobs: dict[str, dict[str, Any]] = {}
    hash_by_object = {}
    for obj in objects:
        ids = ids_by_object[obj["object"]]
        if not ids:
            continue
        values = support_values(ctx, obj, ids, texts)
        digest = support_task.input_hash(values)
        jobs.setdefault(digest, {"task": "support", "values": values, "objects": [],
                                 "passages": [texts[p] for p in ids]})
        jobs[digest]["objects"].append(obj["object"])
        hash_by_object[obj["object"]] = digest
    return jobs, hash_by_object


# --------------------------------------------------------------------------- BM25 (item 1b)

class Retriever:
    """The E_q retrieval, reused: src/evidence/bm25.py on the same corpus, k1=1.5, b=0.75, top 10."""

    def __init__(self, corpus_dir: Path, retrieval_manifest: Path) -> None:
        manifest = read(retrieval_manifest)
        bm25_file = ROOT / "src/evidence/bm25.py"
        passages_file = corpus_dir / "passages.jsonl"
        problems = []
        if sha256_file(bm25_file) != manifest["bm25_sha256"]:
            problems.append("src/evidence/bm25.py differs from the retrieval run")
        if sha256_file(passages_file) != manifest["corpus_passages_sha256"]:
            problems.append("passages.jsonl differs from the retrieval run")
        if problems:
            raise ValueError("; ".join(problems))
        self.k1, self.b, self.k = manifest["retrieval"]["k1"], manifest["retrieval"]["b"], manifest["retrieval"]["k"]
        passages = load_passages(passages_file)
        self.ids = [p.id for p in passages]
        self.texts = {p.id: p.text for p in passages}
        self.index = BM25Index([tokenize(p.text) for p in passages], k1=self.k1, b=self.b)
        self.provenance = {"bm25_sha256": manifest["bm25_sha256"], "corpus_passages_sha256":
                           manifest["corpus_passages_sha256"], "k1": self.k1, "b": self.b, "k": self.k,
                           "tokenizer": manifest["retrieval"]["tokenizer"]}

    def search(self, query: str) -> list[tuple[str, float]]:
        return [(self.ids[doc], round(score, 6)) for doc, score in self.index.top_k(tokenize(query), self.k)]


# --------------------------------------------------------------------------- calls

class CostGate:
    def __init__(self, cap_usd: float) -> None:
        self.cap = math.floor(cap_usd * 1_000_000)
        self.spent = self.reserved = 0
        self._lock = threading.Lock()

    def reserve(self, units: int) -> bool:
        with self._lock:
            if self.spent + self.reserved + units > self.cap:
                return False
            self.reserved += units
            return True

    def settle(self, units: int, cost_usd: float) -> None:
        with self._lock:
            self.reserved -= units
            self.spent += round(cost_usd * 1_000_000)


def run_phase(phase: str, jobs: dict[str, dict[str, Any]], tasks: dict[str, JudgeTask], client, gate: CostGate,
              run_dir: Path, run_id: str, start_index: int, workers: int) -> tuple[dict[str, dict[str, Any]], bool]:
    results: dict[str, dict[str, Any]] = {}
    order = sorted(jobs, key=lambda h: (jobs[h]["objects"][0], h))
    pending: dict[Any, tuple[str, int, int]] = {}
    nxt, index = 0, start_index
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while nxt < len(order) or pending:
            while nxt < len(order) and len(pending) < workers:
                digest = order[nxt]
                job = jobs[digest]
                units = reserve_cost(tasks[job["task"]], job["values"])
                if not gate.reserve(units):
                    break
                nxt += 1
                index += 1
                meta = {"run_id": run_id, "call_index": index, "phase": phase, "objects": job["objects"]}
                pending[pool.submit(tasks[job["task"]].call, client, job["values"], meta)] = (digest, index, units)
            if not pending:
                break
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                digest, i, units = pending.pop(future)
                record = future.result()
                if record["input_sha256"] != digest:
                    raise AssertionError("input hash mismatch")
                passages = jobs[digest]["passages"]
                record["raw_text"], raw_spans = redact_passage_text(record["raw_text"], passages, REDACT_N)
                reason_spans = 0
                if record["judgment"] and "reason" in record["judgment"]:
                    record["judgment"]["reason"], reason_spans = redact_passage_text(
                        record["judgment"]["reason"], passages, REDACT_N)
                record["redacted_passage_spans"] = {"raw_text": raw_spans, "reason": reason_spans}
                write_once_json(run_dir / "calls" / f"{i:04d}_{phase}_{jobs[digest]['task']}_{digest[:12]}.json",
                                record)
                gate.settle(units, record["cost_usd"])
                results[digest] = record
                print(f"[{phase}] {len(results)}/{len(order)} · spent ${gate.spent / 1e6:.4f}", flush=True)
    return results, len(results) < len(order)


def label_of(record: dict[str, Any] | None, key: str = "label") -> str | None:
    if not record or not record["parse"]["valid"]:
        return None
    return record["judgment"].get(key)


# --------------------------------------------------------------------------- estimate

def estimate(ctx: Context, tasks: dict[str, JudgeTask], config: JudgeConfig, jobs_1a, jobs_2,
             n_objects: int) -> dict[str, Any]:
    """Input tokens: prompt characters over the characters per token of the frozen judge's own path inputs;
    output tokens: p90 (expected) and maximum (upper bound) of the frozen judge's test calls per task."""
    path_task = tasks["path"]
    chars = tokens = 0
    for cond in CONDITIONS:
        for qid in ctx.question_ids:
            occ = ctx.occ.get((cond, qid, "path", "support_path"))
            call = ctx.calls.get(occ["input_hash"]) if occ else None
            if call and call["usage"]["input_tokens"]:
                request = path_task.request(path_values(ctx, qid, graph_of(ctx, cond, qid)))
                chars += len(request.system_prompt) + len(request.user_prompt)
                tokens += call["usage"]["input_tokens"]
    per_token = chars / tokens if tokens else 4.0
    outputs: dict[str, list[int]] = {}
    for call in ctx.calls.values():
        outputs.setdefault(call["task"], []).append(call["usage"]["output_tokens"] or 0)
    out_stats = {t: {"p90": sorted(v)[int(0.9 * len(v))], "max": max(v)} for t, v in outputs.items()}

    def cost(jobs, kind):
        total_in = sum((len(tasks[j["task"]].request(j["values"]).system_prompt)
                        + len(tasks[j["task"]].request(j["values"]).user_prompt)) / per_token for j in jobs.values())
        total_out = sum(out_stats[j["task"]][kind] for j in jobs.values())
        return config.cost(int(total_in), 0, int(total_out)), int(total_in)

    a_exp, a_in = cost(jobs_1a, "p90")
    a_max, _ = cost(jobs_1a, "max")
    p_exp, p_in = cost(jobs_2, "p90")
    p_max, _ = cost(jobs_2, "max")
    per_a = (a_exp / len(jobs_1a)) if jobs_1a else 0.0
    per_a_max = (a_max / len(jobs_1a)) if jobs_1a else 0.0
    return {"chars_per_token": round(per_token, 3), "output_tokens": out_stats,
            "calls": {"1a": len(jobs_1a), "1b_at_most": n_objects, "2": len(jobs_2)},
            "input_tokens": {"1a": a_in, "2": p_in},
            "expected_usd": round(a_exp + p_exp + per_a * n_objects, 2),
            "upper_bound_usd": round(a_max + p_max + per_a_max * n_objects, 2),
            "assumptions": "1(b) is costed as if every object reached it, at the mean 1(a) cost per call; "
                           "expected uses the p90 output tokens of the frozen judge's test calls, the upper bound "
                           "their maximum"}


# --------------------------------------------------------------------------- item 1 and 2 summaries

def summarize(run_dir: Path, out_dir: Path, seed: int = SEED) -> dict[str, Any]:
    manifest = read(run_dir / "manifest.json")
    records = {}
    for path in sorted((run_dir / "calls").glob("*.json")):
        r = read(path)
        records[(r["phase"], r["input_sha256"])] = r
    retrieval = read(run_dir / "retrieval.json") if (run_dir / "retrieval.json").exists() else {}
    complete = read(run_dir / "complete.json")
    rows, by_type = [], {}
    for obj in manifest["item1_objects"]:
        a = records.get(("1a", obj["input_sha256_1a"]))
        la = label_of(a)
        row = {"object": obj["object"], "question_id": obj["question_id"], "relation_id": obj["relation_id"],
               "type": obj["type"], "item_text": obj["item_text"], "label_1a": la,
               "reason_1a": a["judgment"]["reason"] if la else None, "invalid_1a": a is not None and la is None}
        if la in FOUND:
            row["class"] = f"in_Eq_{la}"
            row["passage_ids"] = manifest["eq"][obj["question_id"]]
        else:
            ret = retrieval.get(obj["object"], {})
            b = records.get(("1b", ret.get("input_sha256", "")))
            lb = label_of(b)
            row.update({"passage_ids": [p for p, _ in ret.get("top", [])], "overlap_with_Eq": ret.get("overlap"),
                        "label_1b": lb, "reason_1b": b["judgment"]["reason"] if lb else None,
                        "invalid_1b": b is not None and lb is None,
                        "class": f"targeted_{lb}" if lb in FOUND else "not_found"})
            if not ret.get("top"):
                row["note"] = "no passage retrieved" if ret else "not reached (cost cap)"
        rows.append(row)
        by_type.setdefault(obj["type"], Counter())[row["class"]] += 1
    counts = Counter(r["class"] for r in rows)
    rng = random.Random(seed)
    examples = {}
    for group, classes in AUDIT_GROUPS.items():
        members = sorted((r for r in rows if r["class"] in classes), key=lambda r: r["object"])
        chosen = rng.sample(members, min(5, len(members)))
        examples[group] = [{k: r.get(k) for k in ("object", "type", "item_text", "class", "passage_ids",
                                                    "overlap_with_Eq", "label_1a", "reason_1a", "label_1b",
                                                    "reason_1b") if k in r} for r in chosen]
    audit = {"kind": "posthoc_item1_source_audit", "exploratory": True, "run_id": manifest["run_id"],
             "objects": len(rows),
             "counts": {k: counts.get(k, 0) for k in AUDIT_CLASSES},
             "groups": {g: sum(counts.get(c, 0) for c in cs) for g, cs in AUDIT_GROUPS.items()},
             "by_relation_type": {t: {k: c.get(k, 0) for k in AUDIT_CLASSES} for t, c in sorted(by_type.items())},
             "invalid": {"1a": sum(r["invalid_1a"] for r in rows), "1b": sum(r.get("invalid_1b", False) for r in rows)},
             "retrieval_overlap_with_Eq": dict(sorted(Counter(r["overlap_with_Eq"] for r in rows
                                                              if r.get("overlap_with_Eq") is not None).items())),
             "examples_seed": seed, "examples": examples, "rows": rows}

    graphs = []
    for g in manifest["item2_graphs"]:
        if g.get("missing"):
            graphs.append({"condition": g["condition"], "question_id": g["question_id"], "masked": "missing_graph",
                           "unmasked": "missing_graph"})
            continue
        masked = records.get(("2", g["masked_input_sha256"]))
        best = label_of(masked, "best_supported_option")
        cls = None if best is None else "none" if best == "none" else "selected" if best == g["system_answer"] else "other"
        graphs.append({"condition": g["condition"], "question_id": g["question_id"], "masked": cls,
                       "unmasked": g["unmasked_class"]})
    by_cond = {}
    for cond in CONDITIONS:
        sub = [x for x in graphs if x["condition"] == cond]
        by_cond[cond] = {"graphs": sum(x["masked"] != "missing_graph" for x in sub),
                         "missing_graphs": sum(x["masked"] == "missing_graph" for x in sub),
                         "masked": {k: sum(x["masked"] == k for x in sub)
                                                        for k in ("selected", "other", "none", None)},
                         "unmasked": {k: sum(x["unmasked"] == k for x in sub) for k in ("selected", "other", "none")}}
        by_cond[cond]["masked"]["invalid_or_missing"] = by_cond[cond]["masked"].pop(None)
    total = {k: sum(by_cond[c]["masked"][k] for c in CONDITIONS) for k in ("selected", "other", "none",
                                                                            "invalid_or_missing")}
    masked = {"kind": "posthoc_item2_masked_path", "exploratory": True, "run_id": manifest["run_id"],
              "mask": MASK, "graphs": sum(by_cond[c]["graphs"] for c in CONDITIONS),
              "unique_judge_inputs": manifest["item2_unique_inputs"],
              "by_condition": by_cond, "total_masked": total,
              "total_unmasked": {k: sum(by_cond[c]["unmasked"][k] for c in CONDITIONS)
                                 for k in ("selected", "other", "none")},
              "changed_graphs": [{k: x[k] for k in ("condition", "question_id", "masked", "unmasked")}
                                 for x in graphs if x["masked"] != x["unmasked"]]}
    cost = {"calls": complete["calls"], "invalid": complete["invalid"], "cost_usd": complete["cost_usd"],
            "stopped_at_cost_cap": complete["stopped_at_cost_cap"], "estimate": manifest["estimate"]}
    audit["cost_of_run"] = masked["cost_of_run"] = cost
    _write(out_dir / "posthoc_1_source_audit", audit, format_audit(audit))
    _write(out_dir / "posthoc_2_masked_path", masked, format_masked(masked))
    return {"audit": audit, "masked": masked}


def _write(stem: Path, payload: dict[str, Any], markdown: str) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    payload = {**payload, "git": git_info(ROOT)}
    with stem.with_suffix(".json").open("x", encoding="utf-8") as handle:  # written once
        handle.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    with stem.with_suffix(".md").open("x", encoding="utf-8") as handle:
        handle.write(markdown + "\n")


def format_audit(a: dict[str, Any]) -> str:
    out = ["# Post hoc item 1: evidence sources of the unsourced C4 path relations (exploratory)", "",
           f"Run `{a['run_id']}`; {a['objects']} relations (C4 support paths, grounding none).", "",
           "| Class | Relations |", "|---|---:|"]
    out += [f"| {k} | {v} |" for k, v in a["counts"].items()]
    out += ["", "| Relation type | " + " | ".join(AUDIT_CLASSES) + " |", "|---|" + "---:|" * len(AUDIT_CLASSES)]
    out += [f"| {t} | " + " | ".join(str(c[k]) for k in AUDIT_CLASSES) + " |" for t, c in a["by_relation_type"].items()]
    out += ["", f"Invalid judge outputs: 1(a) {a['invalid']['1a']}, 1(b) {a['invalid']['1b']}. "
            f"Overlap of the targeted top 10 with E_q (passages: relations): {a['retrieval_overlap_with_Eq']}.", ""]
    for group, rows in a["examples"].items():
        out += [f"## Examples: {group} (seed {a['examples_seed']})", ""]
        for r in rows:
            label = r.get("label_1b") if r["class"].startswith(("targeted", "not_found")) else r.get("label_1a")
            reason = r.get("reason_1b") if r["class"].startswith(("targeted", "not_found")) else r.get("reason_1a")
            out += [f"- `{r['object']}` ({r['type']}): {r['item_text'].splitlines()[0]}", f"  - passages: "
                    f"{', '.join(r.get('passage_ids') or [])}" + (f" (overlap with E_q: {r['overlap_with_Eq']})"
                                                                  if r.get("overlap_with_Eq") is not None else ""),
                    f"  - label: {label}; reason: {reason}"]
        out.append("")
    return "\n".join(out)


def format_masked(m: dict[str, Any]) -> str:
    out = ["# Post hoc item 2: path judgment with the answer label masked (exploratory)", "",
           f"Run `{m['run_id']}`; {m['graphs']} graphs, {m['unique_judge_inputs']} distinct masked inputs; "
           f"mask `{m['mask']}`.", "",
           "| Condition | graphs | masked: system answer | masked: other | masked: none | invalid | "
           "unmasked: system answer |", "|---|---:|---:|---:|---:|---:|---:|"]
    for cond, c in m["by_condition"].items():
        out.append(f"| {cond} | {c['graphs']} | {c['masked']['selected']} | {c['masked']['other']} | "
                   f"{c['masked']['none']} | {c['masked']['invalid_or_missing']} | {c['unmasked']['selected']} |")
    t, u = m["total_masked"], m["total_unmasked"]
    out += [f"| total | {m['graphs']} | {t['selected']} | {t['other']} | {t['none']} | {t['invalid_or_missing']} | "
            f"{u['selected']} |", "", "Graphs whose result changed: "
            + (", ".join(f"{x['condition']} {x['question_id'][:15]} ({x['unmasked']} → {x['masked']})"
                         for x in m["changed_graphs"]) or "none") + "."]
    return "\n".join(out)


# --------------------------------------------------------------------------- subcommands

def cmd_numbers(ctx: Context, args) -> int:
    result = item0(ctx)
    diffs = compare_expected(result)
    payload = {"kind": "posthoc_item0_numbers", "exploratory": True, "judge_run": ctx.judge_manifest["run_id"],
               "runs": {c: {"run_id": ctx.runs[c][0].name, "view": ctx.runs[c][1]} for c in CONDITIONS},
               "stopwords": "src/evidence/bm25.py STOPWORDS", **result, "expected": EXPECTED,
               "differences_from_expected": diffs}
    a, b, c = result["a_support_path_grounding"], result["b_repair_counts"], result["c_literal_matching"]
    md = ["# Post hoc item 0: reproduced numbers (no API)", "",
          "| | C4 | C3 |", "|---|---:|---:|",
          "| support paths: all / partly / none grounded | " + " | ".join(
              f"{a[x]['questions']['all']} / {a[x]['questions']['partial']} / {a[x]['questions']['none']}"
              + (f" (+{a[x]['questions']['no_relations']} without relations)" if a[x]['questions']['no_relations']
                 else "") for x in PATH_CONDITIONS) + " |",
          "| path relations (grounding none) | " + " | ".join(
              f"{a[x]['path_relations']} ({a[x]['path_relations_grounding_none']})" for x in PATH_CONDITIONS) + " |",
          "| findings (round 0 / selected round) | " + " | ".join(str(b[x]["findings"]) for x in PATH_CONDITIONS) + " |",
          "| strictly grounded relations | " + " | ".join(str(b[x]["strict_relations"]) for x in PATH_CONDITIONS) + " |",
          "| relations with grounding none | " + " | ".join(f"{b[x]['none_relations']} of {b[x]['relations']}"
                                                            for x in PATH_CONDITIONS) + " |", "",
          f"Literal matching: {c['matches']}/{c['graphs']} graphs ("
          + ", ".join(f"{k} {v['matches']}/{v['graphs']}, no prediction {v['no_prediction']}"
                      for k, v in c["by_condition"].items()) + ").", "",
          "Differences from the expected numbers: " + ("; ".join(diffs) if diffs else "none") + "."]
    _write(args.out_dir / "posthoc_0_numbers", payload, "\n".join(md))
    print("\n".join(md))
    return 0


def _tracked(rel: str) -> bool:
    return subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=ROOT, capture_output=True).returncode == 0


def build_inputs(ctx: Context, config: JudgeConfig):
    tasks = {t: JudgeTask(t, config) for t in ("support", "path")}
    objects = audit_objects(ctx)
    wanted = {pid for ids in ctx.eq.values() for pid in ids}
    eq_texts = data.load_passage_texts(data.CORPUS_PASSAGES, wanted)
    jobs_1a, hash_1a = support_jobs(ctx, objects, tasks["support"], {o["object"]: ctx.eq[o["question_id"]]
                                                                     for o in objects}, eq_texts)
    jobs_2, graphs = masked_path_jobs(ctx, tasks["path"])
    return tasks, objects, eq_texts, jobs_1a, hash_1a, jobs_2, graphs


def cmd_estimate(ctx: Context, args) -> int:
    config = JudgeConfig.load(args.config)
    tasks, objects, _, jobs_1a, _, jobs_2, _ = build_inputs(ctx, config)
    est = estimate(ctx, tasks, config, jobs_1a, jobs_2, len(objects))
    print(json.dumps(est, indent=2))
    return 0


def cmd_judge(ctx: Context, args, client_factory: Callable[[], Any]) -> int:
    config = JudgeConfig.load(args.config)
    if not config.frozen:
        print("error: the judge config is not frozen", file=sys.stderr)
        return 2
    git = git_info(ROOT)
    if not args.allow_dirty and (git["dirty"] is not False or not _tracked(DECISION)):
        print(f"error: commit everything, including {DECISION}, before running", file=sys.stderr)
        return 2
    tasks, objects, eq_texts, jobs_1a, hash_1a, jobs_2, graphs = build_inputs(ctx, config)
    est = estimate(ctx, tasks, config, jobs_1a, jobs_2, len(objects))
    print(f"objects (item 1): {len(objects)}; item 2 graphs: {len(graphs)} ({len(jobs_2)} distinct inputs)")
    print(f"estimate: expected ${est['expected_usd']}, upper bound ${est['upper_bound_usd']} "
          f"(stop above ${args.stop_above_usd}, cap ${args.max_cost_usd})")
    if est["upper_bound_usd"] > args.stop_above_usd and not args.confirm_cost:
        print("error: the estimate exceeds the stop threshold; ask the author", file=sys.stderr)
        return 3

    unmasked = {}
    for g in graphs:
        if g.get("missing"):
            continue
        occ = ctx.occ[(g["condition"], g["question_id"], "path", "support_path")]
        judgment = (ctx.calls.get(occ["input_hash"]) or {}).get("judgment")
        best = judgment.get("best_supported_option") if judgment else None
        g["unmasked_class"] = (None if best is None else "none" if best == "none"
                               else "selected" if best == g["system_answer"] else "other")
        unmasked[g["condition"]] = unmasked.get(g["condition"], 0) + (g["unmasked_class"] == "selected")
    client = client_factory()
    started = datetime.now(timezone.utc)
    run_id = f"{started.strftime('%Y%m%dT%H%M%SZ')}_posthoc_{ctx.split}_{git['short']}"
    run_dir = args.posthoc_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    for obj in objects:
        obj["input_sha256_1a"] = hash_1a[obj["object"]]
    write_once_json(run_dir / "manifest.json", {
        "run_id": run_id, "kind": "posthoc_diagnostics", "decision_record": {"path": DECISION, "sha256":
                                                                               sha256_file(ROOT / DECISION)
                                                                               if (ROOT / DECISION).exists() else None},
        "started_at": started.isoformat(), "split": ctx.split, "judge_run": ctx.judge_manifest["run_id"],
        "judge": {"model": config.model, "frozen": config.frozen, "tasks": {t: jt.provenance() for t, jt in tasks.items()}},
        "runs": {c: {"run_id": ctx.runs[c][0].name, "view": ctx.runs[c][1]} for c in CONDITIONS},
        "item1_objects": [{k: o[k] for k in ("object", "question_id", "relation_id", "type", "item_text", "reading",
                                             "input_sha256_1a")} for o in objects],
        "eq": {o["question_id"]: ctx.eq[o["question_id"]] for o in objects},
        "item2_graphs": graphs, "item2_unique_inputs": len(jobs_2), "mask": MASK,
        "estimate": est, "cost_cap_usd": args.max_cost_usd, "workers": args.workers, "git": git,
        "not_stored": "prompts and passage text; runs of 12+ words of a cited passage in a judge output are "
                      "replaced by a marker",
    })
    gate = CostGate(args.max_cost_usd)
    results_1a, stopped_1a = run_phase("1a", jobs_1a, tasks, client, gate, run_dir, run_id, 0, args.workers)
    remaining = [o for o in objects if label_of(results_1a.get(hash_1a[o["object"]])) not in FOUND]
    retrieval, ids_by_object = {}, {}
    stopped_1b = False
    if remaining and not stopped_1a:
        retriever = Retriever(args.corpus, args.retrieval_manifest)
        for obj in remaining:
            top = retriever.search(obj["reading"])
            ids_by_object[obj["object"]] = [pid for pid, _ in top]
            retrieval[obj["object"]] = {"query": obj["reading"], "top": top,
                                        "overlap": len(set(ids_by_object[obj["object"]]) & set(ctx.eq[obj["question_id"]]))}
        jobs_1b, hash_1b = support_jobs(ctx, remaining, tasks["support"], ids_by_object, retriever.texts)
        for key, digest in hash_1b.items():
            retrieval[key]["input_sha256"] = digest
        write_once_json(run_dir / "retrieval.json", {"provenance": retriever.provenance, **retrieval})
        results_1b, stopped_1b = run_phase("1b", jobs_1b, tasks, client, gate, run_dir, run_id,
                                           len(results_1a), args.workers)
    else:
        results_1b = {}
    results_2, stopped_2 = run_phase("2", jobs_2, tasks, client, gate, run_dir, run_id,
                                     len(results_1a) + len(results_1b), args.workers)
    every = [*results_1a.values(), *results_1b.values(), *results_2.values()]
    write_once_json(run_dir / "complete.json", {
        "run_id": run_id, "finished_at": datetime.now(timezone.utc).isoformat(), "calls": len(every),
        "invalid": sum(not r["parse"]["valid"] for r in every), "cost_usd": round(gate.spent / 1e6, 4),
        "stopped_at_cost_cap": stopped_1a or stopped_1b or stopped_2,
        "calls_by_phase": {"1a": len(results_1a), "1b": len(results_1b), "2": len(results_2)}})
    print(f"written to {run_dir}; cost ${gate.spent / 1e6:.4f}")
    summarize(run_dir, args.out_dir, args.seed)
    return 0


def correctness(ctx: Context, dataset_dir: Path | None) -> dict[str, dict[str, bool]]:
    """Per-question correctness from score_run (in process, kept in memory only)."""
    import score_run

    specs = {"C2": (ctx.runs["C2"][0], None), "C4": (ctx.runs["C4"][0], 0), "C3": (ctx.runs["C3"][0], None)}
    out = {}
    for cond, (run_dir, round_) in specs.items():
        kwargs = {"dataset_dir": dataset_dir} if dataset_dir else {}
        full = score_run.score_run(run_dir, round_=round_, select="fewest", redact=False, **kwargs)
        out[cond] = {e["question_id"]: bool(e["correct"]) for e in full["per_question"]}
    return out


def cmd_split(ctx: Context, args) -> int:
    correct = correctness(ctx, args.dataset_dir)
    groups: dict[str, Any] = {}
    for cond in PATH_CONDITIONS:
        groups[cond] = {}
        for name, flag in (("correct", True), ("incorrect", False)):
            qids = [q for q in ctx.question_ids if correct[cond][q] is flag]
            classes, n_rel, n_none = Counter(), 0, 0
            for qid in qids:
                cls, n, none = path_grounding(ctx, cond, qid)
                classes[cls] += 1
                n_rel += n
                n_none += none
            groups[cond][name] = {"questions": len(qids), "classes": {c: classes.get(c, 0) for c in CLASSES},
                                  "path_relations": n_rel, "path_relations_grounding_none": n_none}
    cases = []
    for prefix in args.case_question or CASE_QUESTIONS:
        matches = [q for q in ctx.question_ids if q.startswith(prefix)]
        if len(matches) != 1:
            print(f"error: {prefix} matches {len(matches)} questions", file=sys.stderr)
            return 2
        cases.append({"question_id": matches[0], **{c: "correct" if correct[c][matches[0]] else "incorrect"
                                                    for c in CONDITIONS}})
    payload = {"kind": "posthoc_item3_by_correctness", "exploratory": True, "judge_run": ctx.judge_manifest["run_id"],
               "reference_answers": "read only by scripts/score_run.py (in process); no answer letter and no "
                                    "per-question correctness are written, except the author's exception below",
               "by_condition": groups,
               "author_exception": {"note": "the author's only exception (test phase over, configuration frozen; "
                                            "needed for the case analysis in Chapter 7): correct or incorrect only",
                                    "questions": cases}}
    md = ["# Post hoc item 3: support-path grounding by correctness (exploratory)", "",
          "| Condition | group | questions | all / partly / none grounded | path relations | of which grounding none |",
          "|---|---|---:|---|---:|---:|"]
    for cond, g in groups.items():
        for name, x in g.items():
            k = x["classes"]
            md.append(f"| {cond} | {name} | {x['questions']} | {k['all']} / {k['partial']} / {k['none']}"
                      + (f" (+{k['no_relations']} without relations)" if k["no_relations"] else "")
                      + f" | {x['path_relations']} | {x['path_relations_grounding_none']} |")
    md += ["", "Author's exception (correct / incorrect only):", "", "| Question | C2 | C4 | C3 |", "|---|---|---|---|"]
    md += [f"| {c['question_id'][:15]} | {c['C2']} | {c['C4']} | {c['C3']} |" for c in cases]
    _write(args.out_dir / "posthoc_3_by_correctness", payload, "\n".join(md))
    print("\n".join(md))
    return 0


def main(argv: list[str] | None = None, client_factory: Callable[[], Any] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("numbers", "estimate", "judge", "summarize", "split"))
    parser.add_argument("--judge-run", type=Path, default=JUDGE_RUN)
    parser.add_argument("--runs-dir", type=Path, action="append")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/judge.json")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--posthoc-dir", type=Path, default=POSTHOC_DIR)
    parser.add_argument("--corpus", type=Path, default=CORPUS_DIR)
    parser.add_argument("--retrieval-manifest", type=Path, default=RETRIEVAL_MANIFEST)
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--run", type=Path, help="summarize: the posthoc run directory")
    parser.add_argument("--case-question", action="append", help="split: question id prefix (default: the two)")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--max-cost-usd", type=float, default=10.0)
    parser.add_argument("--stop-above-usd", type=float, default=8.0)
    parser.add_argument("--confirm-cost", action="store_true", help="the author approved an estimate above the stop")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "summarize":
        if not args.run:
            parser.error("summarize needs --run")
        summarize(args.run, args.out_dir, args.seed)
        return 0
    ctx = load_context(args.judge_run, args.runs_dir or [RUNS_DIR])
    if args.command == "numbers":
        return cmd_numbers(ctx, args)
    if args.command == "estimate":
        return cmd_estimate(ctx, args)
    if args.command == "split":
        return cmd_split(ctx, args)
    if client_factory is None:
        from llm.client import OpenAIResponsesClient
        client_factory = OpenAIResponsesClient
    return cmd_judge(ctx, args, client_factory)


if __name__ == "__main__":
    raise SystemExit(main())
