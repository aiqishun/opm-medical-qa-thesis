"""Collect judge items from frozen run outputs; deduplicate by content; shuffle reproducibly.

An *occurrence* is one item of one condition's output (a sentence, element,
relation, support path, or a (key finding, output) pair). A *task* is one judge
call. Occurrences whose complete judge input is identical (content hash of the
rendered prompt) share one task: C3 and C4 have many identical items. Tasks
contain only content (question, options, item text, cited passage text, key
finding). They never contain a condition name, run id, reasoning trace or
reference answer.

Restatement tasks get the whole stem plus the quoted span (for locating only).
Path tasks get the question, the options and the path, but not the option the
system selected; agreement with the selection is computed by the scorer.

Items with grounding "none" are not sent and count as unsupported by
definition. A "passages" item that cites nothing, or cites a passage outside
E_q, is not sent and counts as not_supported (``auto_label``).
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agents.base import format_options
from agents.c3 import select_final_round
from evidence_graph.grounding import quote_in_stem
from experiment.inputs import Question
from judge.caller import JudgeTask
from judge.render import GraphText, explanation_text

VIEWS = ("final", "fewest", "last", "round0")


@dataclass
class RunSpec:
    label: str          # condition label used only in the evaluator's records, never in judge input
    run_dir: Path
    view: str = "final"  # final (stored prediction), fewest / last (C3 selection rule), round0 (C4)


@dataclass
class Collected:
    occurrences: list[dict[str, Any]] = field(default_factory=list)
    tasks: dict[str, dict[str, Any]] = field(default_factory=dict)  # input hash -> {task, values, question_id}


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def output_for_view(prediction: dict[str, Any], view: str) -> dict[str, Any] | None:
    """The output of a prediction under a view (C3 rounds are stored in extra.rounds)."""
    rounds = prediction.get("extra", {}).get("rounds")
    if rounds is None and view != "final":
        raise ValueError(f"view {view!r} needs a C3 run")
    if view == "final":
        return prediction.get("output") if prediction.get("validity") == "valid" else None
    valid = [r for r in rounds if r.get("reasoning_valid")]
    if not valid:
        return None
    if view == "round0":
        return valid[0]["output"] if valid[0]["round"] == 0 else None
    if view == "last":
        return valid[-1]["output"]
    if view == "fewest":
        return select_final_round(rounds)["output"]
    raise ValueError(view)


def _sentence_text(sentence: dict[str, Any]) -> str:
    return f"Sentence: “{sentence['sentence']}”"


def sample_questions(question_ids: list[str], n: int, seed: int) -> list[str]:
    """A reproducible sample of question ids (independent of input order), returned sorted."""
    if n >= len(question_ids):
        return sorted(question_ids)
    return sorted(random.Random(seed).sample(sorted(question_ids), n))


def collect(specs: list[RunSpec], questions: dict[str, Question], passage_texts: dict[str, str],
            key_findings: dict[str, list[dict[str, Any]]] | None, tasks: dict[str, JudgeTask],
            only_questions: set[str] | None = None) -> Collected:
    out = Collected()

    def add_task(task: str, values: dict[str, str], qid: str) -> str:
        digest = tasks[task].input_hash(values)
        out.tasks.setdefault(digest, {"task": task, "values": values, "question_id": qid})
        return digest

    for spec in specs:
        manifest = _read(spec.run_dir / "manifest.json")
        eq_by_question = manifest["passage_ids"]
        for path in sorted((spec.run_dir / "predictions").glob("*.json")):
            prediction = _read(path)
            qid = prediction["question_id"]
            if only_questions is not None and qid not in only_questions:
                continue
            output = output_for_view(prediction, spec.view)
            base = {"condition": spec.label, "question_id": qid}
            if output is None:
                out.occurrences.append({**base, "unit": "output", "missing_output": True})
                continue
            q = questions[qid]
            context = {"question": q.question, "options": format_options(q)}
            eq = set(eq_by_question[qid])
            graph = GraphText(output["graph"]) if "graph" in output else None

            units: list[tuple[str, str, dict[str, Any], str]] = [
                ("sentence", f"explanation:{i}", s, _sentence_text(s)) for i, s in enumerate(output["explanation"])]
            if graph:
                for key in ("objects", "processes", "states"):
                    units += [("element", e["id"], e, graph.element_item(e["id"])) for e in output["graph"][key]]
                units += [("relation", r["id"], r, graph.relation_item(r)) for r in output["graph"]["relations"]]

            for unit, locator, item, text in units:
                occ = {**base, "unit": unit, "locator": locator, "grounding": item["grounding"], "item_text": text,
                       "passage_ids": list(item["passage_ids"]), "task": None, "input_hash": None}
                if item["grounding"] == "passages":
                    ids = item["passage_ids"]
                    if not ids or any(pid not in eq or pid not in passage_texts for pid in ids):
                        occ["auto_label"] = "not_supported"
                        occ["auto_reason"] = "no citation" if not ids else "citation outside E_q"
                    else:
                        passages = "\n\n".join(f"[{pid}]\n{passage_texts[pid]}" for pid in ids)
                        occ["task"] = "support"
                        occ["input_hash"] = add_task("support", {**context, "item": text, "passages": passages}, qid)
                elif item["grounding"] == "question":
                    quote = item["question_quote"] or ""
                    occ["question_quote"] = quote
                    occ["quote_verbatim"] = bool(quote) and quote_in_stem(quote, q.question)
                    occ["task"] = "restatement"
                    occ["input_hash"] = add_task("restatement", {"question": q.question, "item": text, "quote": quote}, qid)
                out.occurrences.append(occ)

            if graph and output["answer"] != "abstain" and output["graph"]["support_path"]:
                answer = output["answer"]
                path = output["graph"]["support_path"]
                path_text = graph.path(path, output["graph"]["answer_element_id"])
                path_passages = list(dict.fromkeys(pid for _, locator, item, _ in units if locator in path
                                                   for pid in item["passage_ids"]))
                values = {**context, "path": path_text}  # the selected option is not shown to the judge
                out.occurrences.append({**base, "unit": "path", "locator": "support_path", "selected": answer,
                                        "item_text": path_text, "passage_ids": path_passages,
                                        "task": "path", "input_hash": add_task("path", values, qid)})

            output_passages = list(dict.fromkeys(pid for _, _, item, _ in units for pid in item["passage_ids"]))
            for finding in (key_findings or {}).get(qid, []):
                finding_text = f"{finding['finding']} (question text: “{finding['question_quote']}”)"
                values = {"finding": finding_text, "explanation": explanation_text(output)}
                out.occurrences.append({**base, "unit": "coverage", "locator": finding["id"],
                                        "item_text": finding_text, "passage_ids": output_passages,
                                        "finding": finding["finding"], "task": "coverage",
                                        "input_hash": add_task("coverage", values, qid)})
    return out


def shuffled_hashes(tasks: dict[str, dict[str, Any]], seed: int) -> list[str]:
    """Judge order: sorted by hash, then shuffled with a fixed seed (reproducible, independent of collection order)."""
    order = sorted(tasks)
    random.Random(seed).shuffle(order)
    return order
