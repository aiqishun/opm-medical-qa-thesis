#!/usr/bin/env python3
"""Run one experimental condition on one split and freeze the raw outputs.

    python3 scripts/run_condition.py --condition C1 --split pilot [--limit 2]

Model settings come from ``configs/<condition>.json`` (or ``--config``) and can
be overridden on the command line. The runner reads only answer-free inputs;
scoring is done separately by ``scripts/score_run.py``.

Outputs go to ``experiments/runs/<run_id>/`` with
``run_id = <UTC timestamp>_<condition>_<split>_<git short hash>``:

    manifest.json              configuration and provenance (written at start)
    calls/<nnn>_<qid>_r<k>.json one record per model call (written when the call returns)
    predictions/<qid>.json     final prediction per question
    complete.json              end-of-run counts (absent if the run was interrupted)

Every file is created once and never modified. Passage text is never written;
only passage identifiers are stored.

API failures: if any call of a question still fails after the retry policy
(``api_ok`` false), no prediction is written for that question; the failure is
recorded in ``api_failures/<qid>__<attempt>.json``. ``--resume RUN_DIR`` runs
only the questions of that run that have no prediction yet, with the same
commit, configuration, prompts and input hashes, and appends new files only
(``resumes/<nn>.json`` records what was attempted and filled). Questions that
already have a prediction are never re-run.

Held-out splits (``test`` and the extension ``test_ext``): only with
``--i-confirm-config-frozen``, a clean working tree, HEAD exactly at a git tag
and ``--max-cost-usd``.

Cost cap: ``--max-cost-usd`` (required for the held-out splits). Before each
question, a reservation of max_calls_per_question x (RESERVE_INPUT_TOKENS input
+ max_output_tokens output) at the model's prices is checked against the cap,
so the cap is not exceeded unless a call uses more than RESERVE_INPUT_TOKENS
input tokens. A run stopped at the cap can be completed with ``--resume``.

E_q: by default the BM25 retrieval of the split (``retrieval_dir`` in
``src/experiment/inputs.py``: ``RETRIEVAL_DIR``, or ``EXT_RETRIEVAL_DIR`` for
``test_ext``), as before. ``--retrieval-dir DIR`` takes E_q from
``DIR/<split>.jsonl`` instead; no prompt, schema or config changes. With the
option, the runner refuses to start, before any call, unless the corpus sha256
recorded in ``DIR/manifest.json`` matches the current passage file and corpus
manifest, and every question of the split (not only the first ``--limit``) has
a non-empty retrieval record. The run manifest records the path and sha256 of
the retrieval file and of its manifest, as before. ``--resume`` must use the
same retrieval file as the run.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agents import get_condition  # noqa: E402
from agents.base import ModelConfig  # noqa: E402
from experiment import inputs as data  # noqa: E402
from experiment.records import CODE_DIRS, git_info, safe_component, sha256_file, write_once_json  # noqa: E402
from llm.client import LLMClient, OpenAIResponsesClient  # noqa: E402

RUNS_DIR = ROOT / "experiments/runs"
CONFIGS_DIR = ROOT / "configs"
PRICES_USD_PER_MILLION = {"gpt-6.2-sol": {"input": 2.0, "output": 10.0}}  # same as scripts/score_run.py
RESERVE_INPUT_TOKENS = 40_000  # largest pilot call: about 10,000 input tokens


def max_calls_per_question(agent: Any) -> int:
    """C1/C2: one call. C3: Evidence once, then Reasoning + Verification for rounds 0..budget."""
    budget = getattr(agent, "budget", None)
    return 1 if budget is None else 1 + 2 * (budget + 1)


def call_cost(record: dict[str, Any], prices: dict[str, float]) -> float:
    usage = record.get("usage") or {}
    return ((usage.get("input_tokens") or 0) * prices["input"]
            + (usage.get("output_tokens") or 0) * prices["output"]) / 1e6


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(data.ROOT))
    except ValueError:
        return str(path)


def passages_match(corpus_manifest: Path, retrieval_manifest: Path) -> bool:
    """Check the local, untracked text against each available passage checksum."""
    expected = {
        json.loads(corpus_manifest.read_text(encoding="utf-8")).get("passages_sha256"),
        json.loads(retrieval_manifest.read_text(encoding="utf-8")).get("corpus_passages_sha256"),
    } - {None}
    return not expected or expected == {sha256_file(data.CORPUS_PASSAGES)}


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--split", required=True, choices=sorted(data.SPLIT_FILES))
    parser.add_argument("--config", type=Path, help="JSON config (default: configs/<condition>.json)")
    parser.add_argument("--model")
    parser.add_argument("--reasoning-effort")
    parser.add_argument("--max-output-tokens", type=int)
    parser.add_argument("--limit", type=int, help="run only the first N questions of the split (file order)")
    parser.add_argument("--i-confirm-config-frozen", action="store_true",
                        help="required for --split test and test_ext: the configuration is frozen and tagged in git")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="allow running with uncommitted changes to tracked files (development only)")
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--max-cost-usd", type=float, help="hard cost cap (required for --split test and test_ext)")
    parser.add_argument("--resume", type=Path, metavar="RUN_DIR",
                        help="run only the questions of RUN_DIR that have no prediction (same commit and config)")
    parser.add_argument("--note", default="", help="free-text note stored in the resume record")
    parser.add_argument("--retrieval-dir", type=Path,
                        help="take E_q from this directory (default: the split's BM25 E_q); checked before any call")
    return parser.parse_args(argv)


def retrieval_problem(retrieval_dir: Path, split: str, question_path: Path, corpus_passages: Path) -> str | None:
    """Why ``--retrieval-dir`` cannot be used for this split (None if it can)."""
    manifest_path = retrieval_dir / "manifest.json"
    retrieval_path = retrieval_dir / f"{split}.jsonl"
    for path in (manifest_path, retrieval_path):
        if not path.is_file():
            return f"{path} does not exist"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    corpus_manifest_path = corpus_passages.parent / "manifest.json"
    corpus_manifest = json.loads(corpus_manifest_path.read_text(encoding="utf-8"))
    recorded = manifest.get("corpus_passages_sha256")
    if not recorded:
        return f"{manifest_path} records no corpus_passages_sha256"
    if recorded != sha256_file(corpus_passages):
        return f"{retrieval_dir} was retrieved from another passage file than {rel(corpus_passages)}"
    if recorded != corpus_manifest.get("passages_sha256"):
        return f"the corpus manifest {rel(corpus_manifest_path)} names other passages than {retrieval_dir} used"
    if "corpus_manifest_sha256" in manifest and manifest["corpus_manifest_sha256"] != sha256_file(corpus_manifest_path):
        return f"{retrieval_dir} records another corpus manifest than {rel(corpus_manifest_path)}"
    retrieval = data.load_retrieval(retrieval_path)
    lacking = [q.id for q in data.load_questions(question_path) if not retrieval.get(q.id)]
    if lacking:
        return (f"{len(lacking)} question(s) of the {split} split have no or an empty retrieval record "
                f"in {retrieval_path}, e.g. {lacking[:3]}")
    return None


def resolve_config(args: argparse.Namespace) -> ModelConfig:
    path = args.config or CONFIGS_DIR / f"{args.condition.lower()}.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("condition", args.condition) != args.condition:
        raise SystemExit(f"error: {path} is for condition {config['condition']}, not {args.condition}")
    values = {
        "model": args.model or config.get("model"),
        "reasoning_effort": args.reasoning_effort or config.get("reasoning_effort"),
        "max_output_tokens": args.max_output_tokens or config.get("max_output_tokens"),
    }
    missing = [key for key, value in values.items() if not value]
    if missing:
        raise SystemExit(f"error: missing model settings {missing} (config {path} or command line)")
    options = {k: v for k, v in config.items() if k not in {"condition", "model", "reasoning_effort",
                                                           "max_output_tokens"}}
    return ModelConfig(model=values["model"], reasoning_effort=values["reasoning_effort"],
                       max_output_tokens=int(values["max_output_tokens"]), options=options)


def main(argv: list[str] | None = None,
         client_factory: Callable[[], LLMClient] = OpenAIResponsesClient,
         root: Path = ROOT) -> int:
    args = parse_args(argv)

    held_out = data.is_held_out(args.split)
    if held_out and not args.i_confirm_config_frozen:
        print(f"error: --split {args.split} requires --i-confirm-config-frozen. Run a held-out split only after C1-C3 "
              "are implemented, the configuration is frozen and a git tag has been created.", file=sys.stderr)
        return 2

    git = git_info(root)
    if held_out:
        if git["dirty"] is not False:
            print(f"error: the {args.split} split may not be run from a dirty working tree.", file=sys.stderr)
            return 2
        if not git["tag"]:
            print(f"error: --split {args.split} requires HEAD to be exactly at a git tag "
                  "(git describe --exact-match --tags HEAD). Tag the frozen configuration first.", file=sys.stderr)
            return 2
    if git["dirty"] and not args.allow_dirty:
        print("error: uncommitted changes to tracked files or untracked files under "
              f"{', '.join(CODE_DIRS)}: {(git['modified_tracked'] + git['untracked_code_files'])[:5]}. "
              "Commit first so the run is tied to a commit (or pass --allow-dirty for development).",
              file=sys.stderr)
        return 2

    if held_out and args.max_cost_usd is None:
        print(f"error: --split {args.split} requires --max-cost-usd", file=sys.stderr)
        return 2
    if args.max_cost_usd is not None and (not math.isfinite(args.max_cost_usd) or args.max_cost_usd < 0):
        print("error: --max-cost-usd must be finite and non-negative", file=sys.stderr)
        return 2

    condition_cls = get_condition(args.condition)
    config = resolve_config(args)
    prices = PRICES_USD_PER_MILLION.get(config.model)
    if args.max_cost_usd is not None and prices is None:
        print(f"error: no prices for model {config.model}; cannot enforce --max-cost-usd", file=sys.stderr)
        return 2

    question_path = data.question_file(args.split)
    retrieval_dir = data.retrieval_dir(args.split) if args.retrieval_dir is None else args.retrieval_dir
    retrieval_path = retrieval_dir / f"{args.split}.jsonl"
    retrieval_manifest = retrieval_dir / "manifest.json"
    corpus_manifest = data.CORPUS_PASSAGES.parent / "manifest.json"
    if args.retrieval_dir is not None:
        problem = retrieval_problem(args.retrieval_dir, args.split, question_path, data.CORPUS_PASSAGES)
        if problem:
            print(f"error: --retrieval-dir: {problem}", file=sys.stderr)
            return 2
    if not passages_match(corpus_manifest, retrieval_manifest):
        print("error: passages.jsonl does not match the corpus or retrieval manifest", file=sys.stderr)
        return 2
    model_config = {**asdict(config), "sampling_parameters": "none (not sent)"}
    inputs = {
        "questions": {"path": rel(question_path), "sha256": sha256_file(question_path)},
        "retrieval": {"path": rel(retrieval_path), "sha256": sha256_file(retrieval_path),
                      "manifest_sha256": sha256_file(retrieval_manifest)},
        "corpus_manifest_sha256": sha256_file(corpus_manifest),
    }
    questions = data.load_questions(question_path)
    if args.limit is not None and args.resume is None:
        questions = questions[:args.limit]

    client = client_factory()
    agent = condition_cls(config, client)
    import openai  # only for the version string

    if args.resume is not None:
        run_dir = args.resume
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        problems = []
        if (manifest["condition"], manifest["split"]) != (args.condition, args.split):
            problems.append(f"run is {manifest['condition']}/{manifest['split']}")
        if manifest["git"]["commit"] != git["commit"]:
            problems.append(f"run was made at commit {manifest['git']['commit'][:7]}, HEAD is {git['short']}")
        for key, value in agent.provenance().items():
            if manifest.get(key) != json.loads(json.dumps(value)):
                problems.append(f"provenance {key!r} differs")
        if manifest.get("model_config") != model_config:
            problems.append("model configuration differs")
        recorded = manifest.get("inputs", {})
        for name in ("questions", "retrieval"):
            for key, digest in inputs[name].items():
                if key != "path" and recorded.get(name, {}).get(key) != digest:
                    problems.append(f"{name} {key} differs")
        recorded_retrieval = recorded.get("retrieval", {}).get("path")
        if any(p.startswith("retrieval ") for p in problems) and recorded_retrieval != rel(retrieval_path):
            problems.append(f"run used the retrieval {recorded_retrieval}, "
                            f"not {rel(retrieval_path)} (see --retrieval-dir)")
        if recorded.get("corpus_manifest_sha256") != inputs["corpus_manifest_sha256"]:
            problems.append("corpus manifest differs")
        if problems:
            print("error: cannot resume: " + "; ".join(problems), file=sys.stderr)
            return 2
        run_id = manifest["run_id"]
        by_id = {q.id: q for q in questions}
        done = {p.stem for p in (run_dir / "predictions").glob("*.json")} if (run_dir / "predictions").exists() else set()
        questions = [by_id[qid] for qid in manifest["question_ids"] if safe_component(qid) not in done]
        existing = sorted((run_dir / "resumes").glob("*.json")) if (run_dir / "resumes").exists() else []
        attempt = f"resume{len(existing) + 1:02d}"
        call_seq = max((int(p.name.split("_")[0]) for p in (run_dir / "calls").glob("*.json")), default=0)
        print(f"resuming {run_id}: {len(questions)} question(s) without a prediction")
    else:
        attempt = "initial"
        call_seq = 0

    retrieval = data.load_retrieval(retrieval_path)
    evidence = data.build_evidence(retrieval, questions, data.CORPUS_PASSAGES)
    started = datetime.now(timezone.utc)

    if args.resume is None:
        run_id = "_".join([started.strftime("%Y%m%dT%H%M%SZ"), args.condition, args.split, git["short"]])
        run_dir = args.runs_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        manifest: dict[str, Any] = {
            "run_id": run_id,
            "condition": args.condition,
            "split": args.split,
            "started_at": started.isoformat(),
            "model_config": model_config,
            "config_file": rel(args.config or CONFIGS_DIR / f"{args.condition.lower()}.json"),
            "retry_policy": "at most 1 retry, only on network or rate-limit errors; SDK auto-retry disabled",
            **agent.provenance(),
            "inputs": inputs,
            "limit": args.limit,
            "question_ids": [q.id for q in questions],
            "passage_ids": {q.id: [p.passage_id for p in evidence[q.id]] for q in questions},
            "git": git,
            "git_tag": git["tag"],
            "allow_dirty": args.allow_dirty,
            "max_cost_usd": args.max_cost_usd,
            "software": {"python": platform.python_version(), "openai": openai.__version__},
        }
        write_once_json(run_dir / "manifest.json", manifest)
    elif any([p.passage_id for p in evidence[q.id]] != manifest["passage_ids"][q.id] for q in questions):
        print("error: cannot resume: E_q differs from the run manifest", file=sys.stderr)
        return 2

    reserve = (max_calls_per_question(agent) * (RESERVE_INPUT_TOKENS * prices["input"]
                                                + config.max_output_tokens * prices["output"]) / 1e6
               if prices else 0.0)
    counts = {"questions": 0, "valid": 0, "invalid": 0, "abstain": 0, "calls": 0, "api_failed": 0}
    spent = 0.0
    question_calls: list[dict[str, Any]] = []
    filled, failed, not_started = [], [], []

    def on_call(record: dict[str, Any]) -> None:
        nonlocal call_seq
        call_seq += 1
        record = {"run_id": run_id, "call_index": call_seq, **record}
        name = f"{call_seq:04d}_{safe_component(record['question_id'])}_r{record['round']}.json"
        write_once_json(run_dir / "calls" / name, record)
        question_calls.append(record)

    for index, question in enumerate(questions, 1):
        if args.max_cost_usd is not None and spent + reserve > args.max_cost_usd:
            not_started = [q.id for q in questions[index - 1:]]
            print(f"stopping at the cost cap: spent ${spent:.4f}, next question reserves ${reserve:.2f}, "
                  f"cap ${args.max_cost_usd:.2f}; {len(not_started)} question(s) not started", flush=True)
            break
        question_calls.clear()
        result = agent.run_question(question, evidence[question.id], on_call)
        spent += sum(call_cost(r, prices) for r in question_calls) if prices else 0.0
        counts["calls"] += result.n_calls
        errors = [r for r in question_calls if r.get("api_ok") is False]
        if errors:
            counts["api_failed"] += 1
            failed.append(question.id)
            write_once_json(run_dir / "api_failures" / f"{safe_component(question.id)}__{attempt}.json", {
                "run_id": run_id, "question_id": question.id, "attempt": attempt,
                "failed_calls": [{"call_index": r["call_index"], "agent": r.get("agent"), "round": r.get("round"),
                                  "error": r.get("error"), "attempt_errors": r.get("attempt_errors")}
                                 for r in errors],
                "note": "no prediction written; the question can be filled with --resume"})
            print(f"[{index}/{len(questions)}] {question.id[:15]}… API failure; no prediction written", flush=True)
            continue
        write_once_json(run_dir / "predictions" / f"{safe_component(question.id)}.json",
                        {"run_id": run_id, "condition": args.condition, **result.to_dict()})
        filled.append(question.id)
        counts["questions"] += 1
        counts[result.validity] += 1
        counts["abstain"] += result.answer == "abstain"
        print(f"[{index}/{len(questions)}] {question.id[:15]}… answer={result.answer} {result.validity}"
              + (f" ({result.invalid_reason})" if result.invalid_reason else "")
              + (f" · ${spent:.4f}" if prices else ""), flush=True)

    finished = datetime.now(timezone.utc).isoformat()
    summary = {"run_id": run_id, "attempt": attempt, "started_at": started.isoformat(), "finished_at": finished,
               "counts": counts, "cost_usd": round(spent, 4), "max_cost_usd": args.max_cost_usd,
               "reserve_per_question_usd": round(reserve, 4), "stopped_at_cost_cap": bool(not_started),
               "api_failed_questions": failed, "not_started_questions": not_started}
    if args.resume is not None:
        write_once_json(run_dir / "resumes" / f"{attempt[-2:]}.json",
                        {**summary, "git": git, "attempted_questions": [q.id for q in questions],
                         "filled_questions": filled, "note": args.note})
        all_done = all((run_dir / "predictions" / f"{safe_component(q)}.json").exists()
                       for q in manifest["question_ids"])
        if not (run_dir / "complete.json").exists() and all_done:
            write_once_json(run_dir / "complete.json", {**summary, "completed_by": attempt})
    else:
        write_once_json(run_dir / "complete.json", summary)
    print(f"run written to {run_dir} (cost ${spent:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
