#!/usr/bin/env python3
"""Diagnostic: run the C3 Verification Agent again on stored round-0 outputs with identical input.

    python3 scripts/rerun_verifier.py experiments/runs/<C3 run> [--limit N]

For every question of a C3 run, the round-0 Reasoning output and the round-0
Evidence output are read from the run directory. The Verification Agent's
request is rebuilt exactly as the controller built it: same prompt files,
schema, model settings, validator results and recommended passages. The rebuilt
user prompt must have the same sha256 as the original call's, otherwise the
question is skipped and reported. The verifier is then called once more. Its
findings are compared with the original round-0 verifier findings using the
content-based matcher (``evidence_graph.finding_match``):
identical = matched; only_original / only_rerun = unmatched; pending = near pairs.

This measures how stable the verifier is on identical input. It shows how much
of the "new findings after repair" may come from verifier variation rather than
from the repair. Nothing in the source run is changed. Output goes to a new run
directory ``<UTC time>_C3-verifier-rerun_<split>_<commit>/``, write-once, with the
same call-record format. Pilot only; the test split is refused.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from agents.base import ModelConfig  # noqa: E402
from agents.c3 import C3Agent  # noqa: E402
from evidence_graph.finding_match import RULES as MATCH_RULES, compare_rounds  # noqa: E402
from experiment import inputs as data  # noqa: E402
from experiment.records import git_info, safe_component, write_once_json  # noqa: E402
from llm.client import LLMClient, OpenAIResponsesClient  # noqa: E402


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None, client_factory: Callable[[], LLMClient] = OpenAIResponsesClient,
         root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source_run", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "experiments/runs")
    args = parser.parse_args(argv)

    manifest = read_json(args.source_run / "manifest.json")
    if manifest["condition"] != "C3":
        parser.error("source run must be a C3 run")
    if manifest["split"] != "pilot":
        parser.error("diagnostic runs are allowed on the pilot split only")
    git = git_info(root)
    if git["dirty"] and not args.allow_dirty:
        print("error: working tree is dirty; commit first (or --allow-dirty for development)", file=sys.stderr)
        return 2

    mc = manifest["model_config"]
    config = ModelConfig(model=mc["model"], reasoning_effort=mc["reasoning_effort"],
                         max_output_tokens=mc["max_output_tokens"], options=mc.get("options", {}))
    client = client_factory()
    agent = C3Agent(config, client)
    current = agent.verification.provenance()
    original = manifest["agents"]["verification"]
    if current != original:
        print("error: the Verification Agent's prompts or schema differ from the source run "
              f"(current {current}, source {original})", file=sys.stderr)
        return 2

    questions = {q.id: q for q in data.load_questions(data.question_file(manifest["split"]))}
    question_ids = manifest["question_ids"][:args.limit] if args.limit else manifest["question_ids"]
    retrieval = data.load_retrieval(data.RETRIEVAL_DIR / f"{manifest['split']}.jsonl")
    evidence_sets = data.build_evidence(retrieval, [questions[q] for q in question_ids], data.CORPUS_PASSAGES)
    calls = [read_json(p) for p in sorted((args.source_run / "calls").glob("*.json"))]
    predictions = {read_json(p)["question_id"]: read_json(p) for p in (args.source_run / "predictions").glob("*.json")}

    started = datetime.now(timezone.utc)
    run_id = "_".join([started.strftime("%Y%m%dT%H%M%SZ"), "C3-verifier-rerun", manifest["split"], git["short"]])
    run_dir = args.runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    write_once_json(run_dir / "manifest.json", {
        "run_id": run_id, "kind": "diagnostic: Verification Agent re-run on identical round-0 input",
        "source_run": manifest["run_id"], "split": manifest["split"], "round": 0,
        "started_at": started.isoformat(), "model_config": mc, "verification_agent": current,
        "question_ids": question_ids, "git": git, "matching_rules": MATCH_RULES,
    })

    seq = 0

    def on_call(record: dict[str, Any]) -> None:
        nonlocal seq
        seq += 1
        record = {"run_id": run_id, "call_index": seq, "source_run": manifest["run_id"], **record}
        write_once_json(run_dir / "calls" / f"{seq:04d}_{safe_component(record['question_id'])}_r0.json", record)

    per_question, totals, only_rerun_by_check, only_original_by_check = [], Counter(), Counter(), Counter()
    for index, qid in enumerate(question_ids, 1):
        pred = predictions[qid]
        round0 = next((r for r in pred["extra"]["rounds"] if r["round"] == 0 and r.get("reasoning_valid")), None)
        if round0 is None or not round0["verifier_valid"]:
            per_question.append({"question_id": qid, "skipped": "no valid round-0 output or verifier output"})
            continue
        ev_call = next(c for c in calls if c["question_id"] == qid and c["agent"] == "evidence" and c["round"] == 0)
        rs_call = next(c for c in calls if c["question_id"] == qid and c["agent"] == "reasoning" and c["round"] == 0)
        # The prediction file stores outputs with sorted keys; the original verifier prompt
        # contained the Reasoning output in the model's key order, so rebuild it from raw_text.
        output0 = json.loads(rs_call["raw_text"])
        orig_ver = next(c for c in calls if c["question_id"] == qid and c["agent"] == "verification" and c["round"] == 0)
        evidence = json.loads(ev_call["raw_text"])
        passages = evidence_sets[qid]
        recommended = agent._recommended(evidence, [p.passage_id for p in passages])
        before = seq
        check = agent._check(questions[qid], output0, passages, recommended, round_=0, on_call=on_call)
        new_call = read_json(sorted((run_dir / "calls").glob(f"{before + 1:04d}_*.json"))[0])
        identical_input = (new_call["rendered_prompt_sha256"] == orig_ver["rendered_prompt_sha256"])
        original = [f for f in round0["findings"] if f["source"] == "verifier"]
        rerun = [f for f in check["findings"] if f["source"] == "verifier"]
        entry: dict[str, Any] = {"question_id": qid, "input_identical": identical_input,
                                 "rerun_verifier_valid": check["verifier_valid"],
                                 "n_original": len(original), "n_rerun": len(rerun)}
        if check["verifier_valid"]:
            cmp = compare_rounds(output0, original, output0, rerun)
            counts = {k: cmp["counts"]["graph"][k] + cmp["counts"]["explanation"][k]
                      for k in ("persisted", "resolved", "new", "pending")}
            entry.update(identical=counts["persisted"], only_original=counts["resolved"], only_rerun=counts["new"],
                         pending=counts["pending"], only_rerun_findings=cmp["new"],
                         only_original_findings=cmp["resolved"], pending_review=cmp["pending_review"])
            totals.update({"identical": counts["persisted"], "only_original": counts["resolved"],
                           "only_rerun": counts["new"], "pending": counts["pending"],
                           "original": len(original), "rerun": len(rerun)})
            only_rerun_by_check.update(f["check"] for f in cmp["new"])
            only_original_by_check.update(f["check"] for f in cmp["resolved"])
        per_question.append(entry)
        print(f"[{index}/{len(question_ids)}] {qid[:15]}… original {len(original)}, rerun {len(rerun)}"
              + (f", identical {entry.get('identical')}" if "identical" in entry else "")
              + ("" if identical_input else "  (INPUT DIFFERS)"), flush=True)

    write_once_json(run_dir / "analysis.json", {
        "run_id": run_id, "source_run": manifest["run_id"], "finished_at": datetime.now(timezone.utc).isoformat(),
        "totals": dict(totals), "only_rerun_by_check": dict(only_rerun_by_check),
        "only_original_by_check": dict(only_original_by_check),
        "questions_with_identical_input": sum(1 for e in per_question if e.get("input_identical")),
        "per_question": per_question, "matching_rules": MATCH_RULES,
    })
    print(f"identical {totals['identical']}, only original {totals['only_original']}, only re-run "
          f"{totals['only_rerun']}, pending {totals['pending']} (original {totals['original']}, re-run "
          f"{totals['rerun']}); written to {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
