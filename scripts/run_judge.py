#!/usr/bin/env python3
"""Run the LLM judge on frozen run outputs (blind, deduplicated, shuffled).

    python3 scripts/run_judge.py --run C1=experiments/runs/<C1 run> \
        --run C2=experiments/runs/<C2 run> --run C3=experiments/runs/<C3 run>:fewest \
        --run C4=experiments/runs/<C3 run>:round0 --key-findings data/judge/key_findings/<v>/key_findings.json \
        [--dry-run] [--confirm-cost]

Views: ``final`` (stored prediction; default), ``fewest`` / ``last`` (C3 selection rule),
``round0`` (C4). The labels before ``=`` are kept only in the evaluator's
records, never in the judge input.

Before any call, the number of tasks and an estimated cost are printed. If the
estimate exceeds the configured limit (configs/judge.json), the script stops
unless ``--confirm-cost`` is given. ``--dry-run`` stops after the estimate.

Output (write-once): ``experiments/judge/<UTC time>_judge_<split>_<commit>/``

    manifest.json   judged runs (ids, views, manifest sha256), model, prices, prompt/schema hashes per task,
                    seed, key-findings file and its sha256
    items.json      every occurrence (condition, question, unit, locator, grounding, item text, passage ids,
                    task, input hash). No passage text.
    calls/<nnnn>_<task>_<hash12>.json   one record per judge call (input hash, raw output, tokens, cost, latency)
    complete.json   counts and total cost

Question sample: ``--sample-questions N`` judges only N pilot questions, drawn
with ``--sample-seed`` (default: the config's shuffle seed). The seed and the
sampled ids are recorded in the manifest.

Cost cap: ``--max-cost-usd`` (default: the config's limit). Without
``--confirm-cost``, the run is refused if the estimate exceeds the cap. With it,
the run starts within the same cap. Before dispatching each call, reserve
its maximum configured output cost and a conservative input cost. Release
the reservation on completion and charge the recorded token usage instead.
``--workers`` permits concurrent calls under the same shared cap.

Test split: allowed only with ``--i-confirm-judge-frozen``, a clean working
tree, a frozen judge config (prompt and schema sha256 checked on load), the
frozen key findings (sha256 checked), and judge code, prompts, schemas,
configs and key findings identical to the most recent tag (JUDGE_FROZEN_PATHS).
Runs of different splits never mix.

Extension split (``test_ext``): the same safeguards. The judge config must be
the one pinned in ``configs/judge_ext.json``, which also pins the key findings
(v1.1), and ``--max-cost-usd`` is required.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from experiment import inputs as data  # noqa: E402
from experiment.records import changed_since, git_info, latest_tag, sha256_file, write_once_json  # noqa: E402
from judge.caller import TASKS, JudgeConfig, JudgeTask  # noqa: E402
from judge.items import VIEWS, RunSpec, collect, sample_questions, shuffled_hashes  # noqa: E402
from llm.client import LLMClient, OpenAIResponsesClient  # noqa: E402

OUT_DIR = ROOT / "experiments/judge"
EXT_CONFIG = ROOT / "configs/judge_ext.json"
JUDGE_FROZEN_PATHS = ["src", "prompts", "schemas", "configs", "scripts/run_judge.py", "data/judge/key_findings/v1"]
EXT_FROZEN_PATHS = [*JUDGE_FROZEN_PATHS, "data/judge/key_findings/v1.1"]
CHARS_PER_TOKEN = 4.0


def parse_run(text: str) -> RunSpec:
    label, _, rest = text.partition("=")
    if not label or not rest:
        raise argparse.ArgumentTypeError(f"expected LABEL=RUN_DIR[:view], got {text!r}")
    path, _, view = rest.partition(":")
    view = view or "final"
    if view not in VIEWS:
        raise argparse.ArgumentTypeError(f"unknown view {view!r}; choose from {VIEWS}")
    return RunSpec(label=label, run_dir=Path(path), view=view)


def load_key_findings(path: Path | None) -> tuple[dict[str, list[dict[str, Any]]] | None, dict[str, Any] | None]:
    if path is None:
        return None, None
    content = json.loads(path.read_text(encoding="utf-8"))
    findings = {qid: q["findings"] for qid, q in content["questions"].items() if q.get("valid", True)}
    return findings, {"path": str(path), "sha256": sha256_file(path), "status": content.get("status")}


def estimate(tasks: dict[str, dict[str, Any]], judge_tasks: dict[str, JudgeTask], config: JudgeConfig,
             output_tokens: int) -> dict[str, Any]:
    per_task: dict[str, dict[str, float]] = {}
    for item in tasks.values():
        request = judge_tasks[item["task"]].request(item["values"])
        tokens_in = (len(request.system_prompt) + len(request.user_prompt)) / CHARS_PER_TOKEN
        entry = per_task.setdefault(item["task"], {"tasks": 0, "input_tokens": 0.0})
        entry["tasks"] += 1
        entry["input_tokens"] += tokens_in
    total = 0.0
    for task, entry in per_task.items():
        entry["output_tokens"] = entry["tasks"] * output_tokens
        entry["cost_usd"] = round(config.cost(int(entry["input_tokens"]), 0, int(entry["output_tokens"])), 2)
        entry["input_tokens"] = int(entry["input_tokens"])
        total += entry["cost_usd"]
    return {"per_task": per_task, "total_usd": round(total, 2),
            "assumptions": f"input = prompt characters / {CHARS_PER_TOKEN}; output (incl. reasoning) = "
                           f"{output_tokens} tokens per call"}


def reserve_cost(task: JudgeTask, values: dict[str, str]) -> int:
    """Reserve microdollars for uncached input and the maximum response size."""
    request = task.request(values)
    # A text token consumes at least one UTF-8 byte. Count the schema too and
    # allow extra space for the structured-output and message wrappers.
    source = request.system_prompt + request.user_prompt + json.dumps(request.schema)
    input_bound = len(source.encode("utf-8")) + 2048
    return math.ceil(task.config.cost(input_bound, 0, request.max_output_tokens) * 1_000_000)


def run_calls(run_dir, run_id, order, tasks, judge_tasks, client, cap, workers):
    cap_units = math.floor(cap * 1_000_000)
    total = reserved = done = invalid = next_index = 0
    pending = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while next_index < len(order) or pending:
            while next_index < len(order) and len(pending) < workers:
                digest = order[next_index]
                item = tasks[digest]
                task = judge_tasks[item["task"]]
                allowance = reserve_cost(task, item["values"])
                if total + reserved + allowance > cap_units:
                    break
                next_index += 1
                meta = {"run_id": run_id, "call_index": next_index, "question_id": item["question_id"]}
                future = pool.submit(task.call, client, item["values"], meta)
                pending[future] = (next_index, digest, item["task"], allowance)
                reserved += allowance
            if not pending:
                break
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                index, digest, task_name, allowance = pending.pop(future)
                record = future.result()
                assert record["input_sha256"] == digest
                write_once_json(run_dir / "calls" / f"{index:04d}_{task_name}_{digest[:12]}.json", record)
                reserved -= allowance
                total += round(record["cost_usd"] * 1_000_000)
                done += 1
                invalid += not record["parse"]["valid"]
                if done % 25 == 0 or done == len(order):
                    print(f"[{done}/{len(order)}] cost so far ${total / 1_000_000:.4f}, invalid {invalid}", flush=True)
    stopped = done < len(order)
    if stopped:
        print(f"stopping at the cost cap: spent ${total / 1_000_000:.4f} of ${cap:.2f} after {done} calls", flush=True)
    return {"calls": done, "planned_calls": len(order), "invalid": invalid, "cost_usd": round(total / 1_000_000, 4),
            "cost_cap_usd": cap, "stopped_at_cost_cap": stopped}


def main(argv: list[str] | None = None, client_factory: Callable[[], LLMClient] = OpenAIResponsesClient,
         root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", dest="runs", action="append", type=parse_run, required=True)
    parser.add_argument("--key-findings", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/judge.json")
    parser.add_argument("--estimate-output-tokens", type=int, default=400)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--confirm-cost", action="store_true")
    parser.add_argument("--limit-tasks", type=int, help="judge only the first N shuffled tasks (development)")
    parser.add_argument("--sample-questions", type=int, help="judge only N pilot questions (seeded sample)")
    parser.add_argument("--sample-seed", type=int, help="seed for --sample-questions (default: config shuffle seed)")
    parser.add_argument("--max-cost-usd", type=float, help="hard cost cap (default: config limit)")
    parser.add_argument("--workers", type=int, default=1, help="concurrent calls sharing the cost cap (default: 1)")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--i-confirm-judge-frozen", action="store_true",
                        help="required for the held-out splits: the judge is frozen and tagged")
    args = parser.parse_args(argv)

    manifests = {spec.label: json.loads((spec.run_dir / "manifest.json").read_text()) for spec in args.runs}
    splits = {m["split"] for m in manifests.values()}
    if len(splits) != 1 or not splits <= set(data.SPLIT_FILES):
        print(f"error: all judged runs must be from one split, {', '.join(data.SPLIT_FILES)} (got {sorted(splits)})",
              file=sys.stderr)
        return 2
    [split] = splits
    git = git_info(root)
    config = JudgeConfig.load(args.config)
    frozen_tag, ext = None, None
    if data.is_held_out(split):
        if not args.i_confirm_judge_frozen:
            print(f"error: the {split} split requires --i-confirm-judge-frozen", file=sys.stderr)
            return 2
        if git["dirty"] is not False or args.allow_dirty:
            print(f"error: the {split} split may not be judged from a dirty working tree", file=sys.stderr)
            return 2
        if not config.frozen:
            print("error: the judge config has no frozen block", file=sys.stderr)
            return 2
        pinned, frozen_paths = config.frozen["key_findings"], JUDGE_FROZEN_PATHS
        if split in data.EXT_SPLITS:
            ext = json.loads(EXT_CONFIG.read_text(encoding="utf-8"))
            if sha256_file(args.config) != ext["base_config"]["sha256"]:
                print(f"error: {args.config} is not the judge config pinned in {EXT_CONFIG.name}", file=sys.stderr)
                return 2
            if args.max_cost_usd is None:
                print(f"error: the {split} split requires --max-cost-usd", file=sys.stderr)
                return 2
            pinned, frozen_paths = ext["key_findings"], EXT_FROZEN_PATHS
        if args.key_findings is None or sha256_file(args.key_findings) != pinned["sha256"]:
            print(f"error: the {split} split requires the frozen key findings ({pinned['path']})", file=sys.stderr)
            return 2
        frozen_tag = latest_tag(root)
        changed = changed_since(root, frozen_tag, frozen_paths) if frozen_tag else ["(no tag)"]
        if changed:
            print(f"error: judge files differ from tag {frozen_tag}: {changed[:5]}", file=sys.stderr)
            return 2
    elif git["dirty"] and not args.allow_dirty and not args.dry_run:
        print("error: working tree is dirty; commit first", file=sys.stderr)
        return 2

    judge_tasks = {t: JudgeTask(t, config) for t in TASKS if t != "key_findings"}
    questions = {q.id: q for q in data.load_questions(data.question_file(split))}
    wanted = {pid for m in manifests.values() for ids in m["passage_ids"].values() for pid in ids}
    passage_texts = data.load_passage_texts(data.CORPUS_PASSAGES, wanted)
    key_findings, kf_meta = load_key_findings(args.key_findings)

    cap = args.max_cost_usd if args.max_cost_usd is not None else config.max_cost
    if args.workers < 1 or not math.isfinite(cap) or cap <= 0:
        parser.error("--workers and the cost cap must be positive")
    sample_seed = args.sample_seed if args.sample_seed is not None else config.shuffle_seed
    run_questions = sorted({qid for m in manifests.values() for qid in m["question_ids"]})
    sampled = (sample_questions(run_questions, args.sample_questions, sample_seed)
               if args.sample_questions else None)
    if sampled:
        print(f"question sample (seed {sample_seed}): {len(sampled)} of {len(run_questions)}: "
              + ", ".join(q[:15] for q in sampled))
    collected = collect(args.runs, questions, passage_texts, key_findings, judge_tasks,
                        set(sampled) if sampled else None)
    order = shuffled_hashes(collected.tasks, config.shuffle_seed)
    if args.limit_tasks:
        order = order[:args.limit_tasks]
    occ_tasks = Counter(o["task"] for o in collected.occurrences if o.get("task"))
    unique_tasks = Counter(collected.tasks[h]["task"] for h in collected.tasks)
    est = estimate({h: collected.tasks[h] for h in order}, judge_tasks, config, args.estimate_output_tokens)
    print(f"occurrences by task: {dict(occ_tasks)}; unique tasks: {dict(unique_tasks)}; to judge now: {len(order)}")
    print(f"estimated cost ${est['total_usd']:.2f} ({est['assumptions']})")
    for task, entry in est["per_task"].items():
        print(f"  {task:<12} {entry['tasks']:>4} calls, ~{entry['input_tokens']} input tokens, ~${entry['cost_usd']}")
    if args.dry_run:
        return 0
    if est["total_usd"] > cap and not args.confirm_cost:
        print(f"error: estimate exceeds ${cap:.2f}; rerun with --confirm-cost after approval", file=sys.stderr)
        return 3

    client = client_factory()
    started = datetime.now(timezone.utc)
    run_id = f"{started.strftime('%Y%m%dT%H%M%SZ')}_judge_{split}_{git['short']}"
    run_dir = args.out_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    write_once_json(run_dir / "manifest.json", {
        "run_id": run_id, "split": split, "frozen_tag": frozen_tag, "judge_frozen": config.frozen,
        "started_at": started.isoformat(),
        "judged_runs": [{"label": s.label, "run_id": manifests[s.label]["run_id"], "view": s.view,
                         "manifest_sha256": sha256_file(s.run_dir / "manifest.json")} for s in args.runs],
        "model": config.model, "reasoning_effort": config.reasoning_effort,
        "max_output_tokens": config.max_output_tokens, "prices_usd_per_million": config.prices,
        "pricing_source": config.pricing_source, "shuffle_seed": config.shuffle_seed,
        "tasks": {t: jt.provenance() for t, jt in judge_tasks.items()},
        "key_findings": kf_meta, "estimate": est, "limit_tasks": args.limit_tasks, "git": git,
        "question_sample": ({"n": args.sample_questions, "seed": sample_seed, "question_ids": sampled}
                            if sampled else None),
        "cost_cap_usd": cap, "workers": args.workers, **({"extension_config": ext} if ext else {}),
        "blinding": "judge input contains only question, options, item content and cited passage text; "
                    "no condition label, run id, reasoning trace or reference answer",
    })
    write_once_json(run_dir / "items.json", {
        "occurrences": collected.occurrences,
        "tasks": {h: {"task": t["task"], "question_id": t["question_id"]} for h, t in collected.tasks.items()},
        "order": order,
    })

    completed = run_calls(run_dir, run_id, order, collected.tasks, judge_tasks, client, cap, args.workers)
    write_once_json(run_dir / "complete.json", {"run_id": run_id, "finished_at": datetime.now(timezone.utc).isoformat(),
                                                **completed})
    print(f"written to {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
