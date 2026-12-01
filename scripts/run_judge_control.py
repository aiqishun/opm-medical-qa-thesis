#!/usr/bin/env python3
"""Negative control for the support judgment: real items, passages of another question.

    python3 scripts/run_judge_control.py --trial experiments/judge/<judge run> \
        [--n 30] [--seed S] [--max-cost-usd X] [--confirm-cost] [--dry-run]

From the support items of a pilot judge run (distinct by question, item text
and cited passages), ``--n`` items are drawn with a fixed seed. For each item,
another pilot question (the donor) is drawn with the same seeded generator,
and the item's cited passages are replaced by as many passages from the
donor's E_q. Passages that are also in the item's own E_q are excluded; if a
donor has too few remaining passages, the next donor in the seeded order is
used. Question, options and item text are unchanged. The current support
prompt judges every item once.

A judge that reads the passages should label almost all of these items
not_supported. The run is written once to its own directory, separate from the
judge runs: ``experiments/judge_controls/<UTC time>_judge_control_pilot_<commit>/``

    manifest.json   source judge run (and its items.json sha256), seed, n, prompt/schema hashes, cost cap
    items.json      per item: question, item text, original and replacement passage ids, donor question,
                    input hash. No passage text.
    calls/          one record per judge call
    complete.json   counts and total cost

Pilot only. Cost cap as in run_judge.py (reservations before every call).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from agents.base import format_options  # noqa: E402
from experiment import inputs as data  # noqa: E402
from experiment.records import git_info, sha256_file, write_once_json  # noqa: E402
from judge.caller import JudgeConfig, JudgeTask  # noqa: E402
from judge.items import shuffled_hashes  # noqa: E402
from llm.client import LLMClient, OpenAIResponsesClient  # noqa: E402
from run_judge import estimate, run_calls  # noqa: E402

OUT_DIR = ROOT / "experiments/judge_controls"


def find_run(run_id: str, runs_dirs: list[Path]) -> Path:
    for base in runs_dirs:
        if (base / run_id / "manifest.json").exists():
            return base / run_id
    raise FileNotFoundError(f"run {run_id} not found in {[str(d) for d in runs_dirs]}")


def support_items(items: dict[str, Any]) -> list[dict[str, Any]]:
    """Distinct support items of a judge run, sorted (question, item text, cited passages)."""
    unique = {}
    for o in items["occurrences"]:
        if o.get("task") == "support":
            unique.setdefault((o["question_id"], o["item_text"], tuple(o["passage_ids"])), o)
    return [unique[k] for k in sorted(unique)]


def draw_controls(items: list[dict[str, Any]], eq: dict[str, list[str]], n: int, seed: int) -> list[dict[str, Any]]:
    """Seeded sample of items, each with replacement passages from another question's E_q."""
    rng = random.Random(seed)
    chosen = sorted(rng.sample(range(len(items)), min(n, len(items))))
    controls = []
    for index in chosen:
        item = items[index]
        qid, k = item["question_id"], len(item["passage_ids"])
        own = set(eq[qid])
        donors = sorted(q for q in eq if q != qid)
        rng.shuffle(donors)
        for donor in donors:
            pool = sorted(set(eq[donor]) - own)
            if len(pool) >= k:
                controls.append({"question_id": qid, "item_text": item["item_text"], "unit": item["unit"],
                                 "original_passage_ids": list(item["passage_ids"]), "donor_question_id": donor,
                                 "passage_ids": rng.sample(pool, k)})
                break
        else:
            raise ValueError(f"no donor question has {k} passages outside the E_q of {qid}")
    return controls


def main(argv: list[str] | None = None, client_factory: Callable[[], LLMClient] = OpenAIResponsesClient,
         root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trial", type=Path, required=True, help="the pilot judge run whose support items are used")
    parser.add_argument("--runs-dir", dest="runs_dirs", type=Path, action="append",
                        help="where the judged system runs are (default: experiments/runs)")
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--seed", type=int, help="default: the config's shuffle seed")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/judge.json")
    parser.add_argument("--estimate-output-tokens", type=int, default=400)
    parser.add_argument("--max-cost-usd", type=float, help="hard cost cap (default: config limit)")
    parser.add_argument("--confirm-cost", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args(argv)

    trial_manifest = json.loads((args.trial / "manifest.json").read_text(encoding="utf-8"))
    runs_dirs = args.runs_dirs or [ROOT / "experiments/runs"]
    eq: dict[str, list[str]] = {}
    for judged in trial_manifest["judged_runs"]:
        run_dir = find_run(judged["run_id"], runs_dirs)
        if sha256_file(run_dir / "manifest.json") != judged["manifest_sha256"]:
            print(f"error: manifest of {judged['run_id']} changed since the judge run", file=sys.stderr)
            return 2
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        if manifest["split"] != "pilot":
            print("error: the judge may only be run on the pilot split", file=sys.stderr)
            return 2
        for qid, ids in manifest["passage_ids"].items():
            if eq.setdefault(qid, list(ids)) != list(ids):
                print(f"error: E_q of {qid} differs between runs", file=sys.stderr)
                return 2
    git = git_info(root)
    if git["dirty"] and not args.allow_dirty and not args.dry_run:
        print("error: working tree is dirty; commit first", file=sys.stderr)
        return 2

    config = JudgeConfig.load(args.config)
    seed = args.seed if args.seed is not None else config.shuffle_seed
    cap = args.max_cost_usd if args.max_cost_usd is not None else config.max_cost
    if args.workers < 1 or not math.isfinite(cap) or cap <= 0:
        parser.error("--workers and the cost cap must be positive")
    task = JudgeTask("support", config)
    questions = {q.id: q for q in data.load_questions(data.question_file("pilot"))}
    items_path = args.trial / "items.json"
    controls = draw_controls(support_items(json.loads(items_path.read_text(encoding="utf-8"))), eq, args.n, seed)
    passage_texts = data.load_passage_texts(data.CORPUS_PASSAGES, {p for c in controls for p in c["passage_ids"]})

    tasks: dict[str, dict[str, Any]] = {}
    for c in controls:
        q = questions[c["question_id"]]
        values = {"question": q.question, "options": format_options(q), "item": c["item_text"],
                  "passages": "\n\n".join(f"[{pid}]\n{passage_texts[pid]}" for pid in c["passage_ids"])}
        c["input_hash"] = task.input_hash(values)
        tasks.setdefault(c["input_hash"], {"task": "support", "values": values, "question_id": c["question_id"]})
    order = shuffled_hashes(tasks, seed)
    est = estimate(tasks, {"support": task}, config, args.estimate_output_tokens)
    print(f"negative control: {len(controls)} items from {args.trial.name} (seed {seed}), {len(order)} calls, "
          f"estimated ${est['total_usd']:.2f}")
    for c in controls:
        print(f"  {c['question_id'][:15]} {c['unit']:<9} {c['original_passage_ids']} -> "
              f"{c['donor_question_id'][:15]} {c['passage_ids']}")
    if args.dry_run:
        return 0
    if est["total_usd"] > cap and not args.confirm_cost:
        print(f"error: estimate exceeds ${cap:.2f}; rerun with --confirm-cost after approval", file=sys.stderr)
        return 3

    client = client_factory()
    started = datetime.now(timezone.utc)
    run_id = f"{started.strftime('%Y%m%dT%H%M%SZ')}_judge_control_pilot_{git['short']}"
    run_dir = args.out_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    write_once_json(run_dir / "manifest.json", {
        "run_id": run_id, "kind": "negative_control", "started_at": started.isoformat(),
        "source_judge_run": {"run_id": trial_manifest["run_id"], "items_sha256": sha256_file(items_path)},
        "judged_runs": trial_manifest["judged_runs"], "n": args.n, "seed": seed,
        "replacement": "cited passages replaced by as many passages from the E_q of another pilot question "
                       "(seeded donor; passages in the item's own E_q excluded)",
        "model": config.model, "reasoning_effort": config.reasoning_effort,
        "max_output_tokens": config.max_output_tokens, "prices_usd_per_million": config.prices,
        "pricing_source": config.pricing_source, "tasks": {"support": task.provenance()}, "estimate": est,
        "cost_cap_usd": cap, "workers": args.workers, "git": git,
    })
    write_once_json(run_dir / "items.json", {"items": controls, "order": order})
    completed = run_calls(run_dir, run_id, order, tasks, {"support": task}, client, cap, args.workers)
    write_once_json(run_dir / "complete.json", {"run_id": run_id, "finished_at": datetime.now(timezone.utc).isoformat(),
                                                **completed})
    print(f"written to {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
