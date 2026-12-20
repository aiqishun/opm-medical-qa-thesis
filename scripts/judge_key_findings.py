#!/usr/bin/env python3
"""Extract the key findings of each question once, with the judge model (Chapter 5, finding coverage).

    python3 scripts/judge_key_findings.py [--splits pilot test] [--limit N] [--max-cost-usd USD]
    python3 scripts/judge_key_findings.py --splits test_ext --max-cost-usd 3

Only the question stem and the options are given to the judge, never the
answer. Questions are read from the dataset's ``inputs/`` directory only.
The result is a draft for the author's review and is frozen afterwards; it is
written once to ``data/judge/key_findings/<UTC time>_draft_<commit>/``:

    manifest.json        model, prompt/schema hashes, question files and their sha256
    calls/<nnn>_<qid>.json  one record per call (input hash, raw output, tokens, cost)
    key_findings.json    per question: split, findings, and whether each quote is verbatim in the stem
    review.md            every question with its stem and findings, for the author's review

Extraction rules (in the prompt; checked where possible): one clinical
observation per finding (a group of normal results reported together in one
sentence may be one finding); negative or normal results only if they help to
distinguish the options; at most 10 findings per question (checked); quotes
verbatim in the stem (checked).

Cost cap: ``--max-cost-usd`` is a hard cap, required for ``test_ext``. Before
each call, the cost of the largest possible response plus a conservative input
bound is reserved (``run_judge.reserve_cost``); if the spending so far plus this
reservation exceeds the cap, the run stops. Questions that were not reached are
listed in ``key_findings.json`` (``not_started``) and in ``review.md``. The
extension questions are never read from a dirty working tree.
"""

from __future__ import annotations

import argparse
import math
import statistics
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
from run_judge import reserve_cost  # noqa: E402

OUT_DIR = ROOT / "data/judge/key_findings"
MAX_FINDINGS = 10


def review_markdown(run_id: str, results: dict[str, Any], stems: dict[str, str],
                    not_started: list[str] | None = None) -> str:
    counts = [len(v["findings"]) for v in results.values()]
    not_verbatim = sum(1 for v in results.values() for f in v["findings"] if not f["quote_verbatim"])
    over = [qid for qid, v in results.items() if len(v["findings"]) > MAX_FINDINGS]
    invalid = [qid for qid, v in results.items() if not v["valid"]]
    lines = ["# Key findings — draft for review", "",
             f"Run `{run_id}` · input: question stem and options only (no answer). Status: **draft, not frozen**.", "",
             f"{len(results)} questions, {sum(counts)} findings (per question {min(counts, default=0)}–"
             f"{max(counts, default=0)}, median {statistics.median(counts) if counts else 0}); quotes not verbatim: "
             f"{not_verbatim}; questions over {MAX_FINDINGS} findings: {len(over)}; invalid outputs: {len(invalid)}.",
             ""]
    if not_started:
        lines += [f"**Stopped at the cost cap: {len(not_started)} question(s) not extracted:** "
                  + ", ".join(qid[:15] for qid in not_started), ""]
    for split in sorted({v["split"] for v in results.values()}, key=lambda s: (s != "pilot", s)):
        lines += [f"## {split}", ""]
        for qid, v in results.items():
            if v["split"] != split:
                continue
            lines += [f"### {qid[:15]}", "", f"> {stems[qid]}", ""]
            if not v["valid"]:
                lines += [f"Invalid output: {v['invalid_reason']}", ""]
                continue
            lines += ["| id | finding | quote | verbatim |", "|---|---|---|---|"]
            lines += [f"| {f['id']} | {f['finding']} | \u201c{f['question_quote']}\u201d | "
                      f"{'✓' if f['quote_verbatim'] else '✗'} |" for f in v["findings"]]
            if len(v["findings"]) > MAX_FINDINGS:
                lines.append(f"\n**{len(v['findings'])} findings: over the limit of {MAX_FINDINGS}.**")
            lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None, client_factory: Callable[[], LLMClient] = OpenAIResponsesClient,
         root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--splits", nargs="+", default=["pilot", "test"], choices=sorted(data.SPLIT_FILES))
    parser.add_argument("--config", type=Path, default=ROOT / "configs/judge.json")
    parser.add_argument("--limit", type=int, help="first N questions per split (development)")
    parser.add_argument("--max-cost-usd", type=float, help="hard cost cap (required for test_ext)")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args(argv)

    git = git_info(root)
    extension = sorted(set(args.splits) & data.EXT_SPLITS)
    if extension and git["dirty"] is not False:
        print(f"error: {extension[0]} may not be read from a dirty working tree; commit first", file=sys.stderr)
        return 2
    if extension and args.max_cost_usd is None:
        print(f"error: {extension[0]} requires --max-cost-usd", file=sys.stderr)
        return 2
    cap = args.max_cost_usd
    if cap is not None and (not math.isfinite(cap) or cap <= 0):
        print("error: --max-cost-usd must be finite and positive", file=sys.stderr)
        return 2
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
        "input": "question stem and options only (no answer)", "git": git, "max_cost_usd": cap,
    })

    results: dict[str, Any] = {}
    total_cost = 0.0
    not_started: list[str] = []
    for index, (split, q) in enumerate(questions, 1):
        values = {"question": q.question, "options": format_options(q)}
        reserve = reserve_cost(task, values) / 1e6
        if cap is not None and total_cost + reserve > cap:
            not_started = [other.id for _, other in questions[index - 1:]]
            print(f"stopping at the cost cap: spent ${total_cost:.4f}, next call reserves ${reserve:.2f}, "
                  f"cap ${cap:.2f}; {len(not_started)} question(s) not started", flush=True)
            break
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
            "over_limit": len(findings or []) > MAX_FINDINGS,
        }
        n = len(findings or [])
        bad = sum(1 for f in results[q.id]["findings"] if not f["quote_verbatim"])
        print(f"[{index}/{len(questions)}] {split} {q.id[:15]}… {n} findings"
              + (f", {bad} quote(s) not verbatim" if bad else "")
              + ("" if findings is not None else f" INVALID ({record['parse']['reason']})"), flush=True)

    write_once_json(run_dir / "key_findings.json", {
        "run_id": run_id, "status": "draft — not frozen; awaiting the author's review",
        "finished_at": datetime.now(timezone.utc).isoformat(), "cost_usd": round(total_cost, 4),
        "max_cost_usd": cap, "stopped_at_cost_cap": bool(not_started), "not_started": not_started,
        "questions": results,
    })
    review = run_dir / "review.md"
    with review.open("x", encoding="utf-8") as handle:
        handle.write(review_markdown(run_id, results, {q.id: q.question for _, q in questions}, not_started))
    print(f"cost ${total_cost:.4f}; written to {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
