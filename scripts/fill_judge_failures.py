#!/usr/bin/env python3
"""Send again the judge calls of a finished held-out judge run that failed with HTTP 503.

    python3 scripts/fill_judge_failures.py experiments/judge/<run_id> --max-cost-usd 2 \
        --decision-record docs/decisions/<record>.md [--dry-run]

Why: the frozen client (``src/llm/client.py``) retries a call once after a
network or rate-limit error, but never after a server error. A judge call that
got HTTP 503 (``server_is_overloaded``) has no judgment, and scoring counts it
as ``judge_invalid``. This script sends exactly those inputs again. It works
like ``run_condition.py --resume`` and ``run_judge_crosscheck.py --resume``: it
calls only what has no model output. It changes no frozen file and nothing that
exists.

Which inputs: those whose latest call record failed with HTTP 503. An input with
a judgment, an invalid output or another error is never sent again.

Same input: the judged runs, questions, passages and key findings named in the
run's manifest are loaded again, and items.json is rebuilt. Its occurrences,
tasks and call order must equal the recorded items.json. Every input sent again
must have the recorded input sha256, request parameters, prompt files and
schema. Before any call: a clean working tree; judge code, prompts, schemas,
configs and key findings identical to the run's commit and to its tag (the
paths run_judge.py checks); the judge config pinned for the split, with the
model, prices and settings in the run's manifest; the judged runs' manifests
unchanged.

Retries: after a 503, an input is sent again at most three more times, after
waits of 30, 60 and 120 seconds. If it still fails, the failure stays.

Model: the model name in every response must equal the one in the run's valid
records. A response that names another model is kept under
``fills/<nn>_model_mismatch/``, never under calls/, so scoring does not use it.
The script then stops without further calls. It also stops after an API error
other than 503.

Cost: a hard cap for this fill (``--max-cost-usd``, required). Before each call,
the reservation that run_judge.py uses must fit under the cap.

Records (write-once, added to the judge run's directory):

    calls/<nnnn>_<task>_<hash12>.json   one record per call, numbered after the run's
                    last call, with ``fill`` (fill number, attempt, the failed call's file).
                    score_judge.py reads call files in name order and keeps the last record
                    per input, so a new record takes the place of the failed one in scoring.
                    The failed record stays.
    fills/<nn>.json what was sent and why, the outcome per input, cost, the API failures
                    that remain, git state, the decision record and its sha256

manifest.json, items.json, complete.json and existing call records are not changed.

Exit codes: 0 done (failures that remain after the retries are reported, not an
error); 2 refused before any call; 4 stopped early (model mismatch, another API
error or the cost cap).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import run_judge  # noqa: E402
from experiment import inputs as data  # noqa: E402
from experiment.records import changed_since, git_info, sha256_file, write_once_json  # noqa: E402
from judge.caller import TASKS, JudgeConfig, JudgeTask  # noqa: E402
from judge.items import RunSpec, collect, shuffled_hashes  # noqa: E402
from llm.client import LLMClient, OpenAIResponsesClient  # noqa: E402
from score_judge import _read_calls  # noqa: E402

RETRY_STATUS = 503
RETRY_WAITS_S = (30, 60, 120)
MAX_CALL_INDEX = 9999  # four-digit file names keep name order equal to call order


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def call_records(run_dir: Path) -> list[tuple[str, dict[str, Any]]]:
    return [(p.name, read_json(p)) for p in sorted((run_dir / "calls").glob("*.json"))]


def latest_by_hash(records: list[tuple[str, dict[str, Any]]]) -> dict[str, tuple[str, dict[str, Any]]]:
    """The last record per input in file-name order: the one score_judge.py uses."""
    latest: dict[str, tuple[str, dict[str, Any]]] = {}
    for name, record in records:
        latest[record["input_sha256"]] = (name, record)
    return latest


def status_code(record: dict[str, Any]) -> int | None:
    return (record.get("error") or {}).get("status_code")


def is_server_overload(record: dict[str, Any]) -> bool:
    return not record["api_ok"] and status_code(record) == RETRY_STATUS


def _rel(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)


def check_run(args, root: Path, manifest: dict[str, Any], complete: dict[str, Any] | None,
              config: JudgeConfig, git: dict[str, Any]) -> tuple[list[str], Path | None]:
    """Problems that refuse the fill before anything is loaded or sent; and the key-findings file."""
    split = manifest.get("split")
    if not data.is_held_out(split):
        return [f"only runs of a held-out split can be filled (got {split!r})"], None
    problems = []
    if complete is None:
        problems.append("the judge run has no complete.json")
    elif complete["stopped_at_cost_cap"] or complete["calls"] != complete["planned_calls"]:
        problems.append("the judge run stopped before its planned calls; this script fills failures only")
    if manifest.get("limit_tasks") or manifest.get("question_sample"):
        problems.append("the judge run covers a sample; this script fills complete runs only")
    if git["dirty"] is not False:
        problems.append(f"dirty working tree: {git['modified_tracked'] + git['untracked_code_files']}")
    if not args.decision_record.is_file():
        problems.append(f"decision record {args.decision_record} not found")
    if not config.frozen:
        return [*problems, "the judge config has no frozen block"], None
    pinned, frozen_paths = config.frozen["key_findings"], run_judge.JUDGE_FROZEN_PATHS
    if split in data.EXT_SPLITS:
        ext = read_json(run_judge.EXT_CONFIG)
        if sha256_file(args.config) != ext["base_config"]["sha256"]:
            problems.append(f"{args.config} is not the judge config pinned in {run_judge.EXT_CONFIG.name}")
        if manifest.get("extension_config") != ext:
            problems.append(f"{run_judge.EXT_CONFIG.name} differs from the one recorded in the run")
        pinned, frozen_paths = ext["key_findings"], run_judge.EXT_FROZEN_PATHS
    for ref in (manifest["git"]["commit"], manifest.get("frozen_tag")):
        changed = changed_since(root, ref, frozen_paths) if ref else ["(no commit or tag recorded)"]
        if changed:
            problems.append(f"judge files differ from {ref}: {changed[:5]}")
    settings = {"model": config.model, "reasoning_effort": config.reasoning_effort,
                "max_output_tokens": config.max_output_tokens, "prices_usd_per_million": config.prices,
                "shuffle_seed": config.shuffle_seed, "judge_frozen": config.frozen}
    for key, value in settings.items():
        if manifest.get(key) != value:
            problems.append(f"the judge config's {key} differs from the run's manifest")
    kf_path = Path(manifest["key_findings"]["path"])
    kf_path = kf_path if kf_path.is_absolute() else root / kf_path
    if not kf_path.is_file() or sha256_file(kf_path) != manifest["key_findings"]["sha256"] \
            or manifest["key_findings"]["sha256"] != pinned["sha256"]:
        problems.append(f"the key findings ({kf_path}) are not the frozen ones the run used")
    return problems, kf_path


def rebuild(args, manifest, items, config, kf_path) -> tuple[list[str], dict[str, JudgeTask], Any]:
    """Load the run's inputs again and compare the rebuilt items with items.json."""
    try:
        judge_tasks = {t: JudgeTask(t, config) for t in TASKS if t != "key_findings"}
    except ValueError as exc:
        return [str(exc)], {}, None
    problems = []
    if {t: jt.provenance() for t, jt in judge_tasks.items()} != manifest["tasks"]:
        problems.append("judge prompt or schema files differ from the run's manifest")
    specs = []
    for entry in manifest["judged_runs"]:
        run_path = args.runs_dir / entry["run_id"]
        if not (run_path / "manifest.json").is_file() \
                or sha256_file(run_path / "manifest.json") != entry["manifest_sha256"]:
            problems.append(f"judged run {entry['label']} ({run_path}) is missing or its manifest changed")
        specs.append(RunSpec(label=entry["label"], run_dir=run_path, view=entry["view"]))
    if problems:
        return problems, judge_tasks, None
    questions = {q.id: q for q in data.load_questions(data.question_file(manifest["split"]))}
    wanted = {pid for s in specs for ids in read_json(s.run_dir / "manifest.json")["passage_ids"].values()
              for pid in ids}
    passage_texts = data.load_passage_texts(data.CORPUS_PASSAGES, wanted)
    key_findings, _ = run_judge.load_key_findings(kf_path)
    collected = collect(specs, questions, passage_texts, key_findings, judge_tasks)
    rebuilt = {"occurrences": collected.occurrences,
               "tasks": {h: {"task": t["task"], "question_id": t["question_id"]} for h, t in collected.tasks.items()},
               "order": shuffled_hashes(collected.tasks, config.shuffle_seed)}
    if json.loads(json.dumps(rebuilt)) != items:
        problems.append("the rebuilt judge items differ from items.json")
    return problems, judge_tasks, collected


def check_targets(targets, latest, collected, judge_tasks) -> list[str]:
    """Every input to send again must be the recorded one, with the recorded request."""
    problems = []
    for digest in targets:
        name, failed = latest[digest]
        item = collected.tasks[digest]
        task = judge_tasks[item["task"]]
        provenance = task.provenance()
        if (failed["task"], failed["question_id"]) != (item["task"], item["question_id"]) \
                or task.input_hash(item["values"]) != digest \
                or task.request(item["values"]).api_parameters() != failed["parameters"] \
                or failed["prompt_files"] != provenance["prompt_files"] or failed["schema"] != provenance["schema"]:
            problems.append(f"{name}: the rebuilt request differs from the recorded one")
    return problems


def _call_summary(path: str, attempt: int, record: dict[str, Any]) -> dict[str, Any]:
    return {"file": path, "attempt": attempt, "api_ok": record["api_ok"], "status_code": status_code(record),
            "error_code": _error_code(record), "model_returned": record["model_returned"],
            "parse_valid": record["parse"]["valid"], "cost_usd": record["cost_usd"]}


def _error_code(record: dict[str, Any]) -> str | None:
    message = (record.get("error") or {}).get("message") or ""
    return "server_is_overloaded" if "server_is_overloaded" in message else None


def send(run_dir, manifest, fill_no, start_index, targets, latest, collected, judge_tasks, client, cap,
         expected_model, sleep) -> dict[str, Any]:
    cap_units = math.floor(cap * 1_000_000)
    spent = calls = 0
    index = start_index
    outcomes: list[dict[str, Any]] = []
    stopped = None
    for digest in targets:
        if stopped:
            break
        failed_name, _ = latest[digest]
        item = collected.tasks[digest]
        task = judge_tasks[item["task"]]
        outcome = {"input_sha256": digest, "task": item["task"], "question_id": item["question_id"],
                   "failed_call": f"calls/{failed_name}", "calls": []}
        outcomes.append(outcome)
        for attempt in range(1, len(RETRY_WAITS_S) + 2):
            allowance = run_judge.reserve_cost(task, item["values"])
            if spent + allowance > cap_units:
                stopped = f"cost cap: spent ${spent / 1e6:.4f} of ${cap:.2f}; the next reservation does not fit"
                break
            index += 1
            meta = {"run_id": manifest["run_id"], "call_index": index, "question_id": item["question_id"],
                    "fill": {"number": fill_no, "attempt": attempt, "failed_call": f"calls/{failed_name}"}}
            record = task.call(client, item["values"], meta)
            assert record["input_sha256"] == digest
            spent += round(record["cost_usd"] * 1_000_000)
            calls += 1
            name = f"{index:04d}_{item['task']}_{digest[:12]}.json"
            if record["api_ok"] and record["model_returned"] != expected_model:
                path = f"fills/{fill_no:02d}_model_mismatch/{name}"
                write_once_json(run_dir / path, record)
                outcome["calls"].append(_call_summary(path, attempt, record))
                stopped = (f"model mismatch: {failed_name} was answered by {record['model_returned']!r}, "
                           f"the run's valid records by {expected_model!r}")
                break
            write_once_json(run_dir / "calls" / name, record)
            outcome["calls"].append(_call_summary(f"calls/{name}", attempt, record))
            print(f"{failed_name} attempt {attempt}: "
                  + ("judged" if record["parse"]["valid"] else
                     f"HTTP {status_code(record)}" if not record["api_ok"] else "invalid output"), flush=True)
            if is_server_overload(record) and attempt <= len(RETRY_WAITS_S):
                sleep(RETRY_WAITS_S[attempt - 1])
                continue
            if not record["api_ok"] and not is_server_overload(record):
                stopped = f"API error other than {RETRY_STATUS} on {name}: HTTP {status_code(record)}"
            break
    return {"outcomes": outcomes, "calls": calls, "cost_usd": round(spent / 1e6, 6), "stopped": stopped,
            "last_index": index}


def main(argv: list[str] | None = None, client_factory: Callable[[], LLMClient] = OpenAIResponsesClient,
         root: Path = ROOT, sleep: Callable[[float], None] = time.sleep) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("judge_run", type=Path)
    parser.add_argument("--max-cost-usd", type=float, required=True, help="hard cost cap of this fill")
    parser.add_argument("--decision-record", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/judge.json")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "experiments/runs")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not math.isfinite(args.max_cost_usd) or args.max_cost_usd <= 0:
        parser.error("--max-cost-usd must be positive")

    run_dir = args.judge_run
    manifest = read_json(run_dir / "manifest.json")
    items = read_json(run_dir / "items.json")
    complete = read_json(run_dir / "complete.json") if (run_dir / "complete.json").exists() else None
    config = JudgeConfig.load(args.config)
    git = git_info(root)

    def refuse(problems: list[str]) -> int:
        print("error: cannot fill:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 2

    problems, kf_path = check_run(args, root, manifest, complete, config, git)
    if problems:
        return refuse(problems)
    records = call_records(run_dir)
    if {r["input_sha256"] for _, r in records} != set(items["order"]):
        return refuse(["the call records do not match the planned inputs in items.json"])
    latest = latest_by_hash(records)
    models = {r["model_returned"] for _, r in records if r["api_ok"] and r["parse"]["valid"]}
    if len(models) != 1:
        return refuse([f"the run's valid records name {len(models)} models: {sorted(map(str, models))}"])
    [expected_model] = models
    targets = sorted((h for h, (_, r) in latest.items() if is_server_overload(r)), key=lambda h: latest[h][0])
    other = [name for name, r in latest.values() if not r["api_ok"] and not is_server_overload(r)]
    print(f"{len(targets)} inputs whose latest call failed with HTTP {RETRY_STATUS}; "
          f"{len(other)} other API failures (not sent again); model of the valid records: {expected_model}")
    if not targets:
        print("nothing to fill")
        return 0

    problems, judge_tasks, collected = rebuild(args, manifest, items, config, kf_path)
    problems = problems or check_targets(targets, latest, collected, judge_tasks)
    start_index = max(r["call_index"] for _, r in records)
    if start_index + len(targets) * (len(RETRY_WAITS_S) + 1) > MAX_CALL_INDEX:
        problems.append("call numbers would exceed four digits")
    allowances = {h: run_judge.reserve_cost(judge_tasks[collected.tasks[h]["task"]], collected.tasks[h]["values"])
                  for h in targets} if not problems else {}
    if allowances and max(allowances.values()) > math.floor(args.max_cost_usd * 1_000_000):
        problems.append(f"the cap ${args.max_cost_usd:.2f} is below the reservation of one call "
                        f"(${max(allowances.values()) / 1e6:.2f})")
    if problems:
        return refuse(problems)
    for h in targets:
        print(f"  {latest[h][0]}  {collected.tasks[h]['question_id'][:15]}  reservation "
              f"${allowances[h] / 1e6:.2f}")
    print(f"inputs identical to the recorded ones (items.json rebuilt, hashes and request parameters checked); "
          f"cap ${args.max_cost_usd:.2f}; retries after HTTP {RETRY_STATUS}: waits {list(RETRY_WAITS_S)} s")
    if args.dry_run:
        return 0

    fills_dir = run_dir / "fills"
    fill_no = len(list(fills_dir.glob("[0-9][0-9].json"))) + 1 if fills_dir.exists() else 1
    client = client_factory()
    started = datetime.now(timezone.utc)
    sent = send(run_dir, manifest, fill_no, start_index, targets, latest, collected, judge_tasks, client,
                args.max_cost_usd, expected_model, sleep)

    after = _read_calls(run_dir)
    for outcome in sent["outcomes"]:
        final = after[outcome["input_sha256"]]
        written = [c for c in outcome["calls"] if c["file"].startswith("calls/")]
        if written:
            assert final["call_index"] == int(written[-1]["file"][len("calls/"):].split("_")[0])
        outcome["result"] = ("judged" if final["parse"]["valid"] else
                             f"failed (HTTP {status_code(final)})" if not final["api_ok"] else "invalid output")
    remaining = sorted(h for h, r in after.items() if not r["api_ok"])
    write_once_json(fills_dir / f"{fill_no:02d}.json", {
        "run_id": manifest["run_id"], "fill": fill_no, "started_at": started.isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(), "git": git,
        "decision_record": {"path": _rel(args.decision_record, root), "sha256": sha256_file(args.decision_record)},
        "reason": f"judge calls that failed with HTTP {RETRY_STATUS}, which the frozen client does not retry",
        "selection": f"inputs whose latest call record failed with HTTP {RETRY_STATUS}; no other input was sent",
        "input_check": "items.json rebuilt from the judged runs, questions, passages and key findings and found "
                       "identical; each input's sha256, request parameters, prompt files and schema equal the "
                       "failed record's",
        "retry_policy": {"status_code": RETRY_STATUS, "max_retries": len(RETRY_WAITS_S),
                         "waits_s": list(RETRY_WAITS_S)},
        "expected_model": expected_model,
        "model_check": "every response must name the model of the run's valid records; otherwise the record is "
                       "kept under fills/<nn>_model_mismatch/ and the fill stops",
        "cost_cap_usd": args.max_cost_usd, "cost_usd": sent["cost_usd"], "calls": sent["calls"],
        "judge_run_cost_usd": complete["cost_usd"], "stopped": sent["stopped"],
        "inputs": sent["outcomes"],
        "remaining_api_failures": {"count": len(remaining),
                                   "inputs": [{"input_sha256": h, "task": after[h]["task"],
                                               "status_code": status_code(after[h])} for h in remaining]},
    })
    judged = sum(o.get("result") == "judged" for o in sent["outcomes"])
    print(f"fill {fill_no}: {sent['calls']} calls, ${sent['cost_usd']:.4f}; {judged} of {len(targets)} inputs judged; "
          f"API failures remaining in the run: {len(remaining)}")
    if sent["stopped"]:
        print(f"stopped: {sent['stopped']}", file=sys.stderr)
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
