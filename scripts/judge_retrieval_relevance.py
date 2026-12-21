#!/usr/bin/env python3
"""Retrieval v2, step 4: judge the relevance of the passages retrieved for a split.

    python3 scripts/judge_retrieval_relevance.py --estimate
    python3 scripts/judge_retrieval_relevance.py --max-cost-usd 15 [--limit N]
    python3 scripts/judge_retrieval_relevance.py --max-cost-usd 15 --resume experiments/retrieval_relevance/<run_id>

Decided in docs/decisions/2026-12-09_retrieval_v2_development.md ("Relevance
judge" and the entry of 2026-12-10 16:05 JST). One call per (question, passage)
pair in the union of the top 10 of the retrievals, in an order shuffled with
the configuration's seed:
- pilot: the 13 retrievals (the BM25 E_q and the 12 v2 variants);
- the evaluation splits ``test`` and ``test_ext`` (experiment 2,
  docs/decisions/2026-12-21_experiment2.md): 2 retrievals, the split's BM25
  E_q and the selected variant kc30-noorig-concept as copied into the
  repository by scripts/copy_selected_retrieval.py. Only under the safeguards
  of scripts/run_condition.py (``--i-confirm-config-frozen``, a clean working
  tree, HEAD exactly at a git tag), checked before the question file is read
  (also for ``--estimate``). Settings: configs/retrieval_relevance_judge.json (the
frozen judge's model, settings and prices); prompts in
prompts/retrieval_relevance_judge/; schema schemas/retrieval_relevance_judge.json.
The judge never sees an answer: only ``id``, ``question`` and ``options`` of a
question are read, and nothing tells it which retrievals returned a passage.

Committed outputs go to ``experiments/retrieval_relevance/<run_id>/`` with
``run_id = <UTC timestamp>_relevance_<split>_<git short hash>``:

    pairs.json              the pairs in the order of the calls (written at start)
    manifest.json           configuration and provenance (written at start)
    judgments/<nnnn>.json   one per call: ids, validity, label, supports_options, tokens, cost, hashes
    complete.json           counts and cost at the end of the initial run
    resumes/<nn>.json       one per --resume

They hold no passage text, no reason and no error message, since those can
quote the passage. The full record of each call, with the raw output, goes to
the gitignored ``data/corpus/<corpus>/relevance_judge/<run_id>/calls/<nnnn>.json``.
Every file is created once and never modified.

A call that still fails after the client's retry policy (``api_ok`` false)
leaves its pair without a judgment. ``--resume RUN_DIR`` judges only the pairs
of that run without a judgment, at the same commit and with the same
configuration, prompts, schema and inputs. An invalid output is never judged
again: it counts as ``irrelevant`` with no supported option.

``--limit N`` judges only the first N pairs of the order now; ``--resume``
judges the rest. Each pair is judged once.

Cost cap (``--max-cost-usd``, required): before each call, RESERVE_INPUT_TOKENS
input tokens plus max_output_tokens output tokens at the model's prices must
fit under the cap minus the cost of every call of the run so far, earlier
attempts included.

``--estimate`` renders every prompt and prints the number of calls, the input
tokens and the cost for several output sizes. It creates no client, makes no
call and writes nothing. Input tokens are estimated as TOKEN_INTERCEPT plus
characters / CHARS_PER_TOKEN, fitted on the 20 calls of the final step-1
planning run (gpt-6.2-sol; the same tokenizer is assumed for gpt-6.2-astra).
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from agents.base import call_record  # noqa: E402
from evidence import hybrid  # noqa: E402
from evidence import relevance  # noqa: E402
from evidence.relevance import CONFIG_PATH, JudgeConfig, RelevanceJudge  # noqa: E402
from experiment import inputs as data  # noqa: E402
from experiment.guards import CONFIRM_FLAG, held_out_problem  # noqa: E402
from experiment.records import CODE_DIRS, git_info, sha256_file, sha256_text, write_once_json  # noqa: E402
from llm.client import LLMClient, OpenAIResponsesClient  # noqa: E402
from run_condition import call_cost, rel  # noqa: E402

OUT_ROOT = ROOT / "experiments/retrieval_relevance"
ALLOWED_SPLITS = ("pilot", "test", "test_ext")  # the evaluation splits only under the held-out safeguards
RESERVE_INPUT_TOKENS = 10_000  # a judge prompt is about 1,000 tokens
TOKEN_INTERCEPT = 98.3  # step-1 calls: input tokens = 98.3 + characters / 4.444 (largest residual 46 tokens)
CHARS_PER_TOKEN = 4.444
ESTIMATE_OUTPUT_TOKENS = (70, 300, 1_000)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="pilot", choices=ALLOWED_SPLITS)
    parser.add_argument("--limit", type=int,
                        help="judge only the first N pairs of the order now; --resume judges the rest")
    parser.add_argument("--estimate", action="store_true", help="print the number of calls and the cost; no call")
    parser.add_argument("--max-cost-usd", type=float, help="hard cost cap for the whole run (required)")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="allow running with uncommitted changes (development only)")
    parser.add_argument("--resume", type=Path, metavar="RUN_DIR",
                        help="judge only the pairs of RUN_DIR without a judgment (same commit and configuration)")
    parser.add_argument("--note", default="", help="free-text note stored in the resume record")
    parser.add_argument("--passages", type=Path, default=data.CORPUS_PASSAGES)
    parser.add_argument("--retrieval-root", type=Path, default=relevance.RETRIEVAL_ROOT)
    parser.add_argument("--bm25-dir", type=Path, help="default: the BM25 directory of the split")
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT)
    parser.add_argument("--raw-root", type=Path,
                        help="local, gitignored records (default: relevance_judge/ next to the passage file)")
    parser.add_argument(CONFIRM_FLAG, action="store_true",
                        help="required for the evaluation splits: the configuration is frozen and tagged in git")
    args = parser.parse_args(argv)
    if args.bm25_dir is None:
        args.bm25_dir = data.retrieval_dir(args.split)
    return args


def reserve_per_call(config: JudgeConfig) -> float:
    prices = config.prices_usd_per_million
    return (RESERVE_INPUT_TOKENS * prices["input"] + config.max_output_tokens * prices["output"]) / 1e6


def estimated_input_tokens(request: Any) -> float:
    return TOKEN_INTERCEPT + (len(request.system_prompt) + len(request.user_prompt)) / CHARS_PER_TOKEN


def print_estimate(judge: RelevanceJudge, order: list[tuple[str, str]], questions: dict[str, data.Question],
                   texts: dict[str, str], split: str, n_retrievals: int = 13) -> None:
    config, prices = judge.config, judge.config.prices_usd_per_million
    tokens = [estimated_input_tokens(judge.build_request(questions[qid], pid, texts[pid])) for qid, pid in order]
    per_question = Counter(qid for qid, _ in order)
    n = len(order)
    print(f"{n} call(s), one per (question, passage) pair in the top 10 of the {n_retrievals} retrievals of the "
          f"{split} split "
          f"({len(per_question)} questions; per question {min(per_question.values())}-"
          f"{max(per_question.values())}, median {statistics.median(per_question.values()):g}); "
          f"{config.model}, reasoning effort {config.reasoning_effort}; --estimate makes no call")
    print(f"input: about {sum(tokens):,.0f} tokens in all, {sum(tokens) / n:,.0f} per call on average, at most "
          f"{max(tokens):,.0f} ({TOKEN_INTERCEPT:g} + characters / {CHARS_PER_TOKEN:g}, fitted on the step-1 calls)")
    for output_tokens in ESTIMATE_OUTPUT_TOKENS:
        cost = (sum(tokens) * prices["input"] + n * output_tokens * prices["output"]) / 1e6
        print(f"  if every call returns {output_tokens:,} output tokens (reasoning included): ${cost:.2f}")
    reserve = reserve_per_call(config)
    print(f"reservation per call: ${reserve:.3f} ({RESERVE_INPUT_TOKENS:,} input + {config.max_output_tokens:,} "
          f"output tokens at ${prices['input']}/${prices['output']} per million)")
    print(f"a run stops before a call once the cost so far plus ${reserve:.3f} would exceed --max-cost-usd")


def ignored_by_git(root: Path, path: Path) -> bool:
    """True if ``path`` lies outside ``root`` or git ignores it there."""
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return True
    probe = subprocess.run(["git", "-C", str(root), "check-ignore", "-q", str(path.resolve() / "probe")],
                           capture_output=True)
    return probe.returncode == 0


def input_provenance(question_path: Path, questions_sha: str, passages: Path, passages_sha: str,
                     retrievals: list[relevance.Retrieval]) -> dict[str, Any]:
    return {"questions": {"path": rel(question_path), "sha256": questions_sha},
            "passages": {"path": rel(passages), "sha256": passages_sha},
            "retrievals": {r.name: {"dir": rel(r.directory), "records_sha256": r.records_sha256,
                                    "manifest_sha256": r.manifest_sha256} for r in retrievals}}


def check_resume(manifest: dict[str, Any], pairs_file: dict[str, Any], judge: RelevanceJudge, git: dict[str, Any],
                 split: str, inputs: dict[str, Any], order: list[tuple[str, str]]) -> list[str]:
    problems = []
    if manifest["split"] != split:
        problems.append(f"run is for split {manifest['split']}")
    if manifest["git"]["commit"] != git["commit"]:
        problems.append(f"run was made at commit {(manifest['git']['commit'] or '')[:7]}, HEAD is {git['short']}")
    for key, value in judge.provenance().items():
        if manifest.get(key) != json.loads(json.dumps(value)):
            problems.append(f"provenance {key!r} differs")
    if manifest["config_file"]["sha256"] != sha256_file(CONFIG_PATH):
        problems.append("configuration differs")
    if manifest["inputs"] != json.loads(json.dumps(inputs)):
        problems.append("inputs differ")
    if [(p["question_id"], p["passage_id"]) for p in pairs_file["pairs"]] != order:
        problems.append("pairs differ")
    return problems


def redacted(full: dict[str, Any], local_path: Path, check: dict[str, Any]) -> dict[str, Any]:
    """The committed judgment: no raw output, no reason and no error message."""
    error = full["error"]
    count = relevance.counted(check)
    return {
        **{key: full[key] for key in ("run_id", "call_index", "attempt", "order_index", "question_id", "passage_id",
                                      "model_requested", "model_returned", "response_id", "api_ok", "status",
                                      "incomplete_reason")},
        "api_error": {key: error[key] for key in ("type", "status_code") if key in error} if error else None,
        "valid": check["valid"],
        "invalid_kind": relevance.invalid_kind(check["reason"]),
        "label": count["label"] if check["valid"] else None,
        "supports_options": count["supports_options"] if check["valid"] else None,
        "repeated_letter": relevance.repeated_letter(check),
        "counted_as": count if full["api_ok"] else None,
        **{key: full[key] for key in ("usage", "cost_usd", "latency_s", "rendered_prompt_sha256")},
        "raw_text_sha256": sha256_text(full["raw_text"]) if full["raw_text"] is not None else None,
        "local_record": {"path": rel(local_path), "sha256": sha256_file(local_path)},
    }


def main(argv: list[str] | None = None,
         client_factory: Callable[[], LLMClient] = OpenAIResponsesClient,
         root: Path = ROOT) -> int:
    args = parse_args(argv)  # an argparse error exits with status 2 before anything is read

    def fail(message: str) -> int:
        print(f"error: {message}", file=sys.stderr)
        return 2

    held_out = data.is_held_out(args.split)
    if held_out:
        problem = held_out_problem(args.split, git_info(root), args.i_confirm_config_frozen)
        if problem:
            return fail(problem)

    config = JudgeConfig.load(CONFIG_PATH)
    judge = RelevanceJudge.load(config)
    prices = config.prices_usd_per_million
    question_path = data.question_file(args.split)
    question_list = data.load_questions(question_path)
    questions = {q.id: q for q in question_list}
    question_ids = [q.id for q in question_list]

    corpus_manifest_path = args.passages.parent / "manifest.json"
    corpus_manifest = json.loads(corpus_manifest_path.read_text(encoding="utf-8"))
    passages_sha = sha256_file(args.passages)
    if passages_sha != corpus_manifest["passages_sha256"]:
        return fail(f"{args.passages} does not match the sha256 in {corpus_manifest_path}")
    top_k = hybrid.load_config(relevance.HYBRID_CONFIG)["top_k"]
    dirs = (relevance.evaluation_retrieval_dirs(corpus_manifest["corpus_version"], args.split, args.retrieval_root,
                                                 args.bm25_dir) if held_out else
            relevance.retrieval_dirs(corpus_manifest["corpus_version"], args.retrieval_root, args.bm25_dir))
    try:
        retrievals = [relevance.load_retrieval(name, directory, args.split, question_ids, top_k)
                      for name, directory in dirs.items()]
    except (OSError, ValueError, KeyError) as exc:
        return fail(str(exc))
    other_corpus = [r.name for r in retrievals if r.corpus_passages_sha256 != passages_sha]
    if other_corpus:
        return fail(f"retrieved from another passage file: {other_corpus}")
    order = relevance.call_order(relevance.judge_pairs(retrievals), config.shuffle_seed)
    order_index = {pair: index for index, pair in enumerate(order)}
    texts = data.load_passage_texts(args.passages, {pid for _, pid in order})

    if args.estimate:
        print_estimate(judge, order, questions, texts, args.split, len(retrievals))
        return 0
    if args.max_cost_usd is None:
        return fail("--max-cost-usd is required")
    git = git_info(root)
    if git["dirty"] and not args.allow_dirty:
        return fail(f"uncommitted changes to tracked files or untracked files under {', '.join(CODE_DIRS)}: "
                    f"{(git['modified_tracked'] + git['untracked_code_files'])[:5]}. Commit first so the run is "
                    "tied to a commit (or pass --allow-dirty for development).")
    raw_root = args.raw_root or args.passages.parent / "relevance_judge"
    if not ignored_by_git(root, raw_root):
        return fail(f"{raw_root} must be ignored by git: its records hold the raw outputs")

    questions_sha = sha256_file(question_path)
    inputs = input_provenance(question_path, questions_sha, args.passages, passages_sha, retrievals)
    previous_calls: list[dict[str, Any]] = []
    if args.resume is not None:
        run_dir = args.resume
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        pairs_file = json.loads((run_dir / "pairs.json").read_text(encoding="utf-8"))
        problems = check_resume(manifest, pairs_file, judge, git, args.split, inputs, order)
        if problems:
            return fail("cannot resume: " + "; ".join(problems))
        run_id = manifest["run_id"]
        raw_dir = raw_root / run_id
        judged = relevance.read_judgments(run_dir)
        todo = [pair for pair in order if pair not in judged]
        attempt = f"resume{len(list((run_dir / 'resumes').glob('*.json'))) + 1:02d}"
        previous_calls = [json.loads(p.read_text(encoding="utf-8"))
                          for p in sorted((run_dir / "judgments").glob("*.json"))]
        print(f"resuming {run_id}: {len(todo)} pair(s) without a judgment")
    else:
        todo = order[:args.limit] if args.limit is not None else list(order)

    client = client_factory()
    import openai  # only for the version string

    started = datetime.now(timezone.utc)
    reserve = reserve_per_call(config)
    deferred = 0
    if args.resume is None:
        attempt = "initial"
        run_id = "_".join([started.strftime("%Y%m%dT%H%M%SZ"), "relevance", args.split, git["short"]])
        run_dir, raw_dir = args.out_root / run_id, raw_root / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        raw_dir.mkdir(parents=True, exist_ok=False)
        deferred = len(order) - len(todo)
        write_once_json(run_dir / "pairs.json", {
            "run_id": run_id, "seed": config.shuffle_seed,
            "order": f"the distinct (question id, passage id) pairs in the top 10 of the {len(retrievals)} "
                     "retrievals, sorted, then random.Random(seed).shuffle",
            "pairs": [{"order_index": i, "question_id": qid, "passage_id": pid} for i, (qid, pid) in enumerate(order)]})
        per_question = Counter(qid for qid, _ in order)
        write_once_json(run_dir / "manifest.json", {
            "run_id": run_id,
            "purpose": ("retrieval v2, step 4: relevance judge (docs/decisions/2026-12-09_retrieval_v2_development.md)"
                        if not held_out else "experiment 2: relevance judge of an evaluation split "
                                             "(docs/decisions/2026-12-21_experiment2.md)"),
            "split": args.split,
            "started_at": started.isoformat(),
            "model_config": {"model": config.model, "reasoning_effort": config.reasoning_effort,
                             "max_output_tokens": config.max_output_tokens, "sampling_parameters": "none (not sent)"},
            "config_file": {"path": rel(CONFIG_PATH), "sha256": sha256_file(CONFIG_PATH)},
            "frozen_judge_config": {"path": rel(relevance.FROZEN_JUDGE_CONFIG),
                                    "sha256": sha256_file(relevance.FROZEN_JUDGE_CONFIG),
                                    "equal_settings": list(relevance.SETTINGS_OF_THE_FROZEN_JUDGE)},
            **judge.provenance(),
            "input_format": {"question": "the stem", "options": "one per line, 'A. <text>' (format_options)",
                             "passage": "'[<passage id>]' and the text on the next line (format_passages)"},
            "validity": "completed call; JSON output matching the schema. Invalid outputs are neither retried nor "
                        "repaired; they count as irrelevant with no supported option. supports_options is read as "
                        "a set (a repeated letter counts once).",
            "retry_policy": "at most 1 retry, only on network or rate-limit errors; SDK auto-retry disabled",
            "inputs": inputs,
            "pairs": {"count": len(order), "questions": len(per_question),
                      "per_question": dict(sorted(per_question.items())),
                      "file_sha256": sha256_file(run_dir / "pairs.json"), "seed": config.shuffle_seed},
            "limit": args.limit,
            "git": git,
            "allow_dirty": args.allow_dirty,
            "max_cost_usd": args.max_cost_usd,
            "cost": {"prices_usd_per_million": prices, "pricing_source": config.pricing_source,
                     "reserve_input_tokens": RESERVE_INPUT_TOKENS, "reserve_per_call_usd": round(reserve, 6)},
            "local_records": {"dir": rel(raw_dir),
                              "note": "gitignored; the full call records with the raw output (reasons included)"},
            "software": {"python": platform.python_version(), "openai": openai.__version__},
        })

    call_seq = max((int(p.stem) for p in (run_dir / "judgments").glob("*.json")), default=0)
    spent_before = sum(call_cost(r, prices) for r in previous_calls)
    spent = spent_before
    counts: Counter[str] = Counter()
    labels: Counter[str] = Counter()
    invalid_kinds: Counter[str] = Counter()
    not_started: list[dict[str, str]] = []
    for index, (qid, pid) in enumerate(todo, 1):
        if spent + reserve > args.max_cost_usd:
            not_started = [{"question_id": q, "passage_id": p} for q, p in todo[index - 1:]]
            print(f"stopping at the cost cap: spent ${spent:.4f}, next call reserves ${reserve:.3f}, "
                  f"cap ${args.max_cost_usd:.2f}; {len(not_started)} pair(s) not started", flush=True)
            break
        request = judge.build_request(questions[qid], pid, texts[pid])
        response = client.complete(request)
        check = judge.check(response)
        call_seq += 1
        full = {"run_id": run_id, "call_index": call_seq, "attempt": attempt, "order_index": order_index[(qid, pid)],
                "passage_id": pid,
                **call_record(condition="retrieval_relevance_judge", question_id=qid, round_=0,
                              agent="relevance_judge", request=request, response=response,
                              prompt_files=judge.prompts, schema_sha256=judge.schema_sha256, parse=check)}
        cost = call_cost(full, prices)
        full["cost_usd"] = round(cost, 6)
        local_path = raw_dir / "calls" / f"{call_seq:04d}.json"
        write_once_json(local_path, full)
        write_once_json(run_dir / "judgments" / f"{call_seq:04d}.json", redacted(full, local_path, check))
        spent += cost
        counts["calls"] += 1
        if not response.ok:
            counts["api_failed"] += 1
            print(f"[{index}/{len(todo)}] API failure; no judgment", flush=True)
            continue
        counts["judged"] += 1
        counts["valid" if check["valid"] else "invalid"] += 1
        if not check["valid"]:
            invalid_kinds[relevance.invalid_kind(check["reason"])] += 1
        count = relevance.counted(check)
        labels[count["label"]] += 1
        counts["supports_some_option"] += bool(count["supports_options"])
        counts["repeated_letter"] += relevance.repeated_letter(check)
        print(f"[{index}/{len(todo)}] " + ("valid" if check["valid"] else "invalid") + f" · ${spent:.4f}", flush=True)

    summary = {"run_id": run_id, "attempt": attempt, "started_at": started.isoformat(),
               "finished_at": datetime.now(timezone.utc).isoformat(), "counts": dict(counts),
               "counted_labels": dict(labels), "invalid_kinds": dict(invalid_kinds),
               "cost_usd": round(spent - spent_before, 6), "run_cost_usd": round(spent, 6),
               "max_cost_usd": args.max_cost_usd, "reserve_per_call_usd": round(reserve, 6),
               "stopped_at_cost_cap": bool(not_started), "not_started": not_started,
               "pairs_without_judgment": len(order) - len(relevance.read_judgments(run_dir)),
               "deferred_by_limit": deferred}
    if args.resume is not None:
        write_once_json(run_dir / "resumes" / f"{attempt[-2:]}.json", {**summary, "git": git, "note": args.note})
    else:
        write_once_json(run_dir / "complete.json", summary)
    print(f"judgments written to {run_dir} (this attempt ${spent - spent_before:.4f}, run ${spent:.4f}); "
          f"{summary['pairs_without_judgment']} pair(s) without a judgment")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
