#!/usr/bin/env python3
"""Retrieval v2, step 1: plan the search queries of each question of a split.

    python3 scripts/plan_retrieval_queries.py --estimate
    python3 scripts/plan_retrieval_queries.py --max-cost-usd 1
    python3 scripts/plan_retrieval_queries.py --split test --i-confirm-config-frozen --max-cost-usd 2

Decided in docs/decisions/2026-12-09_retrieval_v2_development.md. Retrieval v2
was developed on the pilot split only. Experiment 2
(docs/decisions/2026-12-21_experiment2.md) plans the evaluation splits
``test`` and ``test_ext`` with the same code, under the safeguards of
scripts/run_condition.py: ``--i-confirm-config-frozen``, a clean working tree
and HEAD exactly at a git tag, checked before the question file is read (also
for ``--estimate``). One call per question, with the settings of
configs/retrieval_query_plan.json (the model and settings of C1-C3), the
prompts in prompts/retrieval_query_plan/ and the schema
schemas/retrieval_query_plan.json. Only ``id``, ``question`` and ``options``
of a question are read.

Outputs go to ``experiments/retrieval_plans/<run_id>/`` with
``run_id = <UTC timestamp>_plan_<split>_<git short hash>``:

    manifest.json              configuration and provenance (written at start)
    calls/<nnnn>_<qid>.json    one record per call (written when the call returns)
    plans/<qid>.json           the plan of each question that got a response, valid or not
    complete.json              counts and cost at the end of the initial run

Every file is created once and never modified. A call that still fails after
the client's retry policy (``api_ok`` false) leaves its question without a
plan; the failure is recorded in ``api_failures/<qid>__<attempt>.json``.
``--resume RUN_DIR`` plans only the questions of that run that have no plan,
at the same commit and with the same configuration, prompts, schema and
questions, and records the attempt in ``resumes/<nn>.json``. A plan whose
content is invalid is never planned again.

``--limit N`` plans only the first N questions now. The run still covers the
whole split (``question_ids`` in the manifest) and ``--resume`` plans the
others, so a first call can show that the API accepts the schema before the
rest is sent; every question is still planned once.

Cost cap (``--max-cost-usd``, required): before each call, RESERVE_INPUT_TOKENS
input tokens plus max_output_tokens output tokens at the model's prices must
fit under the cap minus the cost of every call of the run so far, earlier
attempts included. The cap is not exceeded unless a call uses more than
RESERVE_INPUT_TOKENS input tokens.

``--estimate`` renders every prompt and prints the number of calls, the input
size and the cost for several output sizes. It creates no client, makes no
call and writes nothing.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from agents.base import call_record  # noqa: E402
from evidence.query_plan import CONFIG_PATH, PlannerConfig, QueryPlanner, plan_diagnostics  # noqa: E402
from experiment import inputs as data  # noqa: E402
from experiment.guards import CONFIRM_FLAG, held_out_problem  # noqa: E402
from experiment.records import CODE_DIRS, git_info, safe_component, sha256_file, write_once_json  # noqa: E402
from llm.client import LLMClient, OpenAIResponsesClient  # noqa: E402
from run_condition import PRICES_USD_PER_MILLION, call_cost, rel  # noqa: E402

PLANS_DIR = ROOT / "experiments/retrieval_plans"
ALLOWED_SPLITS = ("pilot", "test", "test_ext")  # the evaluation splits only under the held-out safeguards
RESERVE_INPUT_TOKENS = 10_000  # a planning prompt is about 1,000 tokens
ESTIMATE_OUTPUT_TOKENS = (500, 1_000, 2_500)
CHARS_PER_TOKEN = 4  # rough size of an English token, for --estimate only


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="pilot", choices=ALLOWED_SPLITS)
    parser.add_argument("--limit", type=int,
                        help="plan only the first N questions now (file order); --resume plans the rest of the split")
    parser.add_argument("--estimate", action="store_true", help="print the number of calls and the cost; no call")
    parser.add_argument("--max-cost-usd", type=float, help="hard cost cap for the whole run (required)")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="allow running with uncommitted changes (development only)")
    parser.add_argument(CONFIRM_FLAG, action="store_true",
                        help="required for the evaluation splits: the configuration is frozen and tagged in git")
    parser.add_argument("--plans-dir", type=Path, default=PLANS_DIR)
    parser.add_argument("--resume", type=Path, metavar="RUN_DIR",
                        help="plan only the questions of RUN_DIR without a plan (same commit and configuration)")
    parser.add_argument("--note", default="", help="free-text note stored in the resume record")
    return parser.parse_args(argv)


def reserve_per_call(config: PlannerConfig, prices: dict[str, float]) -> float:
    return (RESERVE_INPUT_TOKENS * prices["input"] + config.max_output_tokens * prices["output"]) / 1e6


def print_estimate(planner: QueryPlanner, questions: list[data.Question], prices: dict[str, float],
                   split: str, split_size: int) -> None:
    schema_text = json.dumps(planner.schema)
    sizes = []
    for question in questions:
        request = planner.build_request(question)
        text = request.system_prompt + request.user_prompt + schema_text
        sizes.append((len(text), len(text.encode("utf-8"))))
    n = len(questions)
    input_tokens = sum(chars for chars, _ in sizes) / CHARS_PER_TOKEN
    config = planner.config
    print(f"{n} call(s), one per question ({n} of {split_size} {split} questions); {config.model}, "
          f"reasoning effort {config.reasoning_effort}; --estimate makes no call")
    print(f"input: about {input_tokens:,.0f} tokens in all (characters / {CHARS_PER_TOKEN}, schema included); "
          f"largest prompt {max(b for _, b in sizes):,} UTF-8 bytes")
    for output_tokens in ESTIMATE_OUTPUT_TOKENS:
        cost = (input_tokens * prices["input"] + n * output_tokens * prices["output"]) / 1e6
        print(f"  if every call returns {output_tokens:,} output tokens (reasoning included): ${cost:.3f}")
    reserve = reserve_per_call(config, prices)
    print(f"reservation per call: ${reserve:.3f} ({RESERVE_INPUT_TOKENS:,} input + {config.max_output_tokens:,} "
          f"output tokens at ${prices['input']}/${prices['output']} per million)")
    print(f"a run stops before a call once the cost so far plus ${reserve:.3f} would exceed --max-cost-usd")


def check_resume(manifest: dict[str, Any], planner: QueryPlanner, git: dict[str, Any], split: str,
                 question_sha: str) -> list[str]:
    problems = []
    if manifest["split"] != split:
        problems.append(f"run is for split {manifest['split']}")
    if manifest["git"]["commit"] != git["commit"]:
        problems.append(f"run was made at commit {(manifest['git']['commit'] or '')[:7]}, HEAD is {git['short']}")
    for key, value in planner.provenance().items():
        if manifest.get(key) != json.loads(json.dumps(value)):
            problems.append(f"provenance {key!r} differs")
    if manifest["config_file"]["sha256"] != sha256_file(CONFIG_PATH):
        problems.append("configuration differs")
    if manifest["inputs"]["questions"]["sha256"] != question_sha:
        problems.append("question file differs")
    return problems


def main(argv: list[str] | None = None,
         client_factory: Callable[[], LLMClient] = OpenAIResponsesClient,
         root: Path = ROOT) -> int:
    args = parse_args(argv)  # an argparse error exits with status 2 before anything is read
    if data.is_held_out(args.split):
        problem = held_out_problem(args.split, git_info(root), args.i_confirm_config_frozen)
        if problem:
            print(f"error: {problem}", file=sys.stderr)
            return 2
    config = PlannerConfig.load(CONFIG_PATH)
    planner = QueryPlanner.load(config)
    prices = PRICES_USD_PER_MILLION.get(config.model)
    if prices is None:
        print(f"error: no prices for model {config.model}; cannot enforce a cost cap", file=sys.stderr)
        return 2
    question_path = data.question_file(args.split)
    questions = data.load_questions(question_path)
    split_ids = [q.id for q in questions]  # a run always covers the whole split; --limit only defers questions
    if args.limit is not None and args.resume is None:
        questions = questions[:args.limit]
    deferred = split_ids[len(questions):]

    if args.estimate:
        print_estimate(planner, questions, prices, args.split, len(split_ids))
        return 0
    if args.max_cost_usd is None:
        print("error: --max-cost-usd is required", file=sys.stderr)
        return 2
    git = git_info(root)
    if git["dirty"] and not args.allow_dirty:
        print("error: uncommitted changes to tracked files or untracked files under "
              f"{', '.join(CODE_DIRS)}: {(git['modified_tracked'] + git['untracked_code_files'])[:5]}. "
              "Commit first so the run is tied to a commit (or pass --allow-dirty for development).",
              file=sys.stderr)
        return 2

    question_sha = sha256_file(question_path)
    previous_calls: list[dict[str, Any]] = []
    if args.resume is not None:
        run_dir = args.resume
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        problems = check_resume(manifest, planner, git, args.split, question_sha)
        if problems:
            print("error: cannot resume: " + "; ".join(problems), file=sys.stderr)
            return 2
        run_id = manifest["run_id"]
        by_id = {q.id: q for q in questions}
        planned = {p.stem for p in (run_dir / "plans").glob("*.json")}
        questions = [by_id[qid] for qid in manifest["question_ids"] if safe_component(qid) not in planned]
        existing = sorted((run_dir / "resumes").glob("*.json"))
        attempt = f"resume{len(existing) + 1:02d}"
        previous_calls = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((run_dir / "calls").glob("*.json"))]
        print(f"resuming {run_id}: {len(questions)} question(s) without a plan")

    client = client_factory()
    import openai  # only for the version string

    started = datetime.now(timezone.utc)
    reserve = reserve_per_call(config, prices)
    if args.resume is None:
        attempt = "initial"
        run_id = "_".join([started.strftime("%Y%m%dT%H%M%SZ"), "plan", args.split, git["short"]])
        run_dir = args.plans_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        write_once_json(run_dir / "manifest.json", {
            "run_id": run_id,
            "purpose": ("retrieval v2, step 1: query planning (docs/decisions/2026-12-09_retrieval_v2_development.md)"
                        if not data.is_held_out(args.split) else
                        "experiment 2: query planning of an evaluation split "
                        "(docs/decisions/2026-12-21_experiment2.md)"),
            "split": args.split,
            "started_at": started.isoformat(),
            "model_config": {"model": config.model, "reasoning_effort": config.reasoning_effort,
                             "max_output_tokens": config.max_output_tokens, "sampling_parameters": "none (not sent)"},
            "config_file": {"path": rel(CONFIG_PATH), "sha256": sha256_file(CONFIG_PATH)},
            "validity": {"max_words_per_query": config.max_words_per_query,
                         "rule": "completed call; JSON output matching the schema; tested concept not blank; "
                                 "every query 1 to max_words_per_query whitespace-separated words. "
                                 "Invalid plans are neither retried nor repaired."},
            "retry_policy": "at most 1 retry, only on network or rate-limit errors; SDK auto-retry disabled",
            **planner.provenance(),
            "inputs": {"questions": {"path": rel(question_path), "sha256": question_sha}},
            "limit": args.limit,
            "question_ids": split_ids,
            "git": git,
            "allow_dirty": args.allow_dirty,
            "max_cost_usd": args.max_cost_usd,
            "cost": {"prices_usd_per_million": prices, "reserve_input_tokens": RESERVE_INPUT_TOKENS,
                     "reserve_per_call_usd": round(reserve, 6)},
            "software": {"python": platform.python_version(), "openai": openai.__version__},
        })

    call_seq = max((int(p.name.split("_")[0]) for p in (run_dir / "calls").glob("*.json")), default=0)
    spent_before = sum(call_cost(r, prices) for r in previous_calls)
    spent = spent_before
    counts = {"calls": 0, "planned": 0, "valid": 0, "invalid": 0, "api_failed": 0, "singles_out_option": 0}
    filled, failed, not_started = [], [], []
    for index, question in enumerate(questions, 1):
        if spent + reserve > args.max_cost_usd:
            not_started = [q.id for q in questions[index - 1:]]
            print(f"stopping at the cost cap: spent ${spent:.4f}, next call reserves ${reserve:.3f}, "
                  f"cap ${args.max_cost_usd:.2f}; {len(not_started)} question(s) not started", flush=True)
            break
        request = planner.build_request(question)
        response = client.complete(request)
        check = planner.check(response)
        call_seq += 1
        record = {"run_id": run_id, "call_index": call_seq, "attempt": attempt,
                  **call_record(condition="retrieval_query_plan", question_id=question.id, round_=0,
                                agent="query_planner", request=request, response=response,
                                prompt_files=planner.prompts, schema_sha256=planner.schema_sha256, parse=check)}
        cost = call_cost(record, prices)
        record["cost_usd"] = round(cost, 6)
        write_once_json(run_dir / "calls" / f"{call_seq:04d}_{safe_component(question.id)}.json", record)
        spent += cost
        counts["calls"] += 1
        if not response.ok:
            counts["api_failed"] += 1
            failed.append(question.id)
            write_once_json(run_dir / "api_failures" / f"{safe_component(question.id)}__{attempt}.json", {
                "run_id": run_id, "question_id": question.id, "attempt": attempt, "call_index": call_seq,
                "error": response.error, "attempt_errors": response.attempt_errors,
                "note": "no plan written; the question can be planned with --resume"})
            print(f"[{index}/{len(questions)}] {question.id[:15]}… API failure; no plan written", flush=True)
            continue
        diagnostics = plan_diagnostics(check["output"], question.options, config.max_words_per_query)
        write_once_json(run_dir / "plans" / f"{safe_component(question.id)}.json", {
            "run_id": run_id, "question_id": question.id, "call_index": call_seq, "attempt": attempt,
            "valid": check["valid"], "invalid_reason": check["reason"], "output": check["output"],
            "diagnostics": diagnostics})
        filled.append(question.id)
        counts["planned"] += 1
        counts["valid" if check["valid"] else "invalid"] += 1
        counts["singles_out_option"] += bool(diagnostics and diagnostics["singles_out_option"])
        print(f"[{index}/{len(questions)}] {question.id[:15]}… "
              + ("valid" if check["valid"] else f"invalid ({check['reason']})") + f" · ${spent:.4f}", flush=True)

    summary = {"run_id": run_id, "attempt": attempt, "started_at": started.isoformat(),
               "finished_at": datetime.now(timezone.utc).isoformat(), "counts": counts,
               "cost_usd": round(spent - spent_before, 6), "run_cost_usd": round(spent, 6),
               "max_cost_usd": args.max_cost_usd, "reserve_per_call_usd": round(reserve, 6),
               "stopped_at_cost_cap": bool(not_started), "api_failed_questions": failed,
               "not_started_questions": not_started, "deferred_questions": deferred}
    if args.resume is not None:
        write_once_json(run_dir / "resumes" / f"{attempt[-2:]}.json",
                        {**summary, "git": git, "attempted_questions": [q.id for q in questions],
                         "filled_questions": filled, "note": args.note})
    else:
        write_once_json(run_dir / "complete.json", summary)
    print(f"plans written to {run_dir} (this attempt ${spent - spent_before:.4f}, run ${spent:.4f})")
    if deferred:
        print(f"{len(deferred)} question(s) deferred by --limit; plan them with --resume {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
