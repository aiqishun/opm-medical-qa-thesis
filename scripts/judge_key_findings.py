#!/usr/bin/env python3
"""Extract the key findings of each question once, with the judge model (Chapter 5, finding coverage).

    python3 scripts/judge_key_findings.py [--splits pilot test] [--limit N]

Only the question stem and the options are given to the judge, never the
answer. Questions are read from the dataset's ``inputs/`` directory only.
The result is a draft for the author's review and is frozen afterwards; it is
written once to ``data/judge/key_findings/<UTC time>_draft_<commit>/``:

    manifest.json        model, prompt/schema hashes, question files and their sha256
    calls/<nnn>_<qid>.json  one record per call (input hash, raw output, tokens, cost)
    key_findings.json    per question: split, findings, and whether each quote is verbatim in the stem
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from agents.base import format_options  # noqa: E402
from evidence_graph.grounding import quote_in_stem  # noqa: E402
from experiment import inputs as data  # noqa: E402
from experiment.records import git_info, safe_component, sha256_file, write_once_json  # noqa: E402
from judge.caller import JudgeConfig, JudgeTask  # noqa: E402
from llm.client import LLMClient, OpenAIResponsesClient  # noqa: E402

OUT_DIR = ROOT / "data/judge/key_findings"


def main(argv: list[str] | None = None, client_factory: Callable[[], LLMClient] = OpenAIResponsesClient,
         root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--splits", nargs="+", default=["pilot", "test"], choices=sorted(data.SPLIT_FILES))
    parser.add_argument("--config", type=Path, default=ROOT / "configs/judge.json")
    parser.add_argument("--limit", type=int, help="first N questions per split (development)")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args(argv)

    git = git_info(root)
    if git["dirty"] and not args.allow_dirty:
        print("error: working tree is dirty; commit first", file=sys.stderr)
        return 2
    config = JudgeConfig.load(args.config)
    task = JudgeTask("key_findings", config)

    questions = []
    files = {}
    for split in args.splits:
        path = data.question_file(split)
        files[split] = {"path": str(path.relative_to(data.ROOT)) if data.ROOT in path.parents else str(path),
                        "sha256": sha256_file(path)}
        loaded = data.load_questions(path)
        questions += [(split, q) for q in (loaded[:args.limit] if args.limit else loaded)]

    client = client_factory()
    started = datetime.now(timezone.utc)
    run_id = f"{started.strftime('%Y%m%dT%H%M%SZ')}_draft_{git['short']}"
    run_dir = args.out_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    write_once_json(run_dir / "manifest.json", {
        "run_id": run_id, "kind": "key-finding extraction (draft, for the author's review)",
        "started_at": started.isoformat(), "model": config.model, "reasoning_effort": config.reasoning_effort,
        "max_output_tokens": config.max_output_tokens, "prices_usd_per_million": config.prices,
        "pricing_source": config.pricing_source, **task.provenance(), "question_files": files,
        "input": "question stem and options only (no answer)", "git": git,
    })

    results: dict[str, Any] = {}
    total_cost = 0.0
    for index, (split, q) in enumerate(questions, 1):
        values = {"question": q.question, "options": format_options(q)}
        record = task.call(client, values, {"run_id": run_id, "question_id": q.id, "split": split,
                                            "call_index": index})
        write_once_json(run_dir / "calls" / f"{index:04d}_{safe_component(q.id)}.json", record)
        total_cost += record["cost_usd"]
        findings = record["judgment"]["findings"] if record["judgment"] else None
        results[q.id] = {
            "split": split,
            "valid": findings is not None,
            "invalid_reason": record["parse"]["reason"],
            "findings": [{**f, "quote_verbatim": quote_in_stem(f["question_quote"], q.question)}
                         for f in findings or []],
        }
        n = len(findings or [])
        bad = sum(1 for f in results[q.id]["findings"] if not f["quote_verbatim"])
        print(f"[{index}/{len(questions)}] {split} {q.id[:15]}… {n} findings"
              + (f", {bad} quote(s) not verbatim" if bad else "")
              + ("" if findings is not None else f" INVALID ({record['parse']['reason']})"), flush=True)

    write_once_json(run_dir / "key_findings.json", {
        "run_id": run_id, "status": "draft — not frozen; awaiting the author's review",
        "finished_at": datetime.now(timezone.utc).isoformat(), "cost_usd": round(total_cost, 4),
        "questions": results,
    })
    print(f"cost ${total_cost:.4f}; written to {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
