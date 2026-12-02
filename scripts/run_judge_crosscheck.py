#!/usr/bin/env python3
"""Cross-check the frozen judge with a non-OpenAI model (DeepSeek) on the manual-evaluation sample.

    python3 scripts/run_judge_crosscheck.py [--dry-run]
        [--key experiments/manual_eval_keys/test_v1.json] [--config configs/judge_crosscheck_deepseek.json]

A post hoc check of the judge's validity: does the judgment depend on the
model vendor? Decision record: docs/decisions/2026-12-02_judge_crosscheck_deepseek.md.
No frozen configuration or result is changed.

Inputs: the support and restatement rows of the manual-evaluation key,
rendered with the frozen judge's code (``judge.items.collect`` and
``JudgeTask`` with the frozen judge config). Each rendered input must reproduce
the row's judge input sha256 (task name + frozen system prompt + user prompt),
so the stem, options, item and passages are byte-identical to what the frozen
judge received. No evaluator_only file is read.

Prompt: the frozen system prompt, plus one appended paragraph at its end (the
config's ``appendix_template``, with the task's frozen schema file inserted
verbatim). DeepSeek's JSON mode needs the prompt to ask for JSON, and without a
schema-enforcing API the "response schema" that the frozen prompt refers to
has to be stated in the prompt. The appended text and the modified system
prompt must match the sha256 values in the config before any call; both are
recorded in the manifest. The user prompt is unchanged.

Request: model, the two messages and ``response_format`` {"type": "json_object"}.
Nothing else is sent: no ``thinking`` or ``reasoning_effort`` (API default:
thinking enabled), no ``max_tokens`` (API default), no sampling parameters.
The API key is read from the environment variable named in the config and is
never printed, logged or written.

Validation: the returned content is validated locally against the frozen
schema (``parse_structured_output``). Empty content, non-JSON, a schema
violation or a finish reason other than "stop" is invalid. Content problems
are never retried; a call is retried at most once, and only after a network
or rate-limit error. A call that still fails is recorded as invalid
(api_error). Nothing is re-run.

Safeguards that make no judgment call: before the run, the model must be
listed by GET /models (if the listing works); and if the API rejects a request
itself (HTTP 400, 401, 402, 403, 404, 422: configuration or account), no
further calls are started and complete.json records the run as aborted.

Records (write-once): ``experiments/judge_crosscheck/<run_id>/``

    manifest.json   model, endpoint, parameters sent and not sent, prompt provenance (frozen prompt and schema
                    sha256, the appended text and its sha256, the modified system prompt's sha256), key, rows
                    (row id, task, input sha256), call order, prices, cost cap
    calls/<nnnn>_<task>_<hash12>.json   one record per call: returned model name, finish reason, usage (cache
                    hit / miss, reasoning tokens), cost, latency, returned content and parsed judgment
    complete.json   counts, invalid reasons, returned model names, cost, balance difference

No textbook text is stored: prompts only as hashes; the reasoning text
(``reasoning_content``) not at all (only its length and token count); and any
run of ``redact_ngram`` or more consecutive words of a cited passage in the
returned content is replaced by a marker.

Cost: a hard cap (``max_cost_usd``). Before each call, a reservation at peak
prices (input: UTF-8 bytes of the prompts + 2048; output: ``reserve_output_tokens``)
must fit under the cap. Each call's cost is recorded at the price in force when
its request started (peak / off-peak schedule) and at peak prices (upper
bound). The account balance is read before and after the run; only the
difference is recorded. The run refuses to start in peak hours unless
``--allow-peak`` is given.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from agents.single_call import parse_structured_output  # noqa: E402
from experiment import inputs as data  # noqa: E402
from experiment.records import git_info, sha256_file, sha256_text, write_once_json  # noqa: E402
from judge.caller import JudgeConfig, JudgeTask  # noqa: E402
from judge.items import RunSpec, collect, shuffled_hashes  # noqa: E402
from llm.client import LLMResponse  # noqa: E402

OUT_DIR = ROOT / "experiments/judge_crosscheck"
TASKS = ("support", "restatement")
COLLECT_TASKS = ("support", "restatement", "path", "coverage")  # collect() builds path tasks too (never called)
JST = timezone(timedelta(hours=9))
REDACTED = "[passage text removed]"
ABORT_STATUS = {400, 401, 402, 403, 404, 422}  # the request itself is rejected: no judgment was made
_WORD = re.compile(r"\S+")
_EDGE = ".,;:!?\"'()[]{}“”‘’"


# --------------------------------------------------------------------------- prompts and inputs

def appended_text(config: dict[str, Any], task: str, root: Path = ROOT) -> str:
    schema_text = (root / f"schemas/judge_{task}.schema.json").read_text(encoding="utf-8")
    return config["appendix_template"].replace("{{schema}}", schema_text)


def prompt_plan(config: dict[str, Any], judge_tasks: dict[str, JudgeTask]) -> dict[str, dict[str, Any]]:
    """Per task: the frozen system prompt + the appended text, with hashes and provenance."""
    plan = {}
    for task in TASKS:
        jt = judge_tasks[task]
        frozen = jt.system.render({})
        appendix = appended_text(config, task)
        system = frozen + appendix
        plan[task] = {"appended_text": appendix, "appended_text_sha256": sha256_text(appendix),
                      "system_prompt": system, "system_prompt_sha256": sha256_text(system),
                      "frozen_system_prompt_sha256": sha256_text(frozen), **jt.provenance()}
    return plan


def check_plan(config: dict[str, Any], plan: dict[str, dict[str, Any]]) -> list[str]:
    problems = []
    for task, p in plan.items():
        expected = config["expected_sha256"][task]
        if expected["appended_text"] != p["appended_text_sha256"]:
            problems.append(f"{task}: appended text sha256 {p['appended_text_sha256']} != config")
        if expected["system_prompt"] != p["system_prompt_sha256"]:
            problems.append(f"{task}: system prompt sha256 {p['system_prompt_sha256']} != config")
        if "json" not in p["appended_text"].lower():
            problems.append(f"{task}: the appended text must ask for JSON")
    return problems


def find_run_dir(run_id: str, bases: list[Path]) -> Path:
    for base in bases:
        if (base / run_id / "manifest.json").exists():
            return base / run_id
    raise FileNotFoundError(f"run {run_id} not found under {[str(b) for b in bases]}")


def load_rows(key: dict[str, Any], judge_config: JudgeConfig, run_bases: list[Path]):
    """The key's rows with their frozen judge inputs, re-rendered and checked against the recorded hashes."""
    specs = [RunSpec(label=r["label"], run_dir=find_run_dir(r["run_id"], run_bases), view=r["view"])
             for r in key["runs"]]
    questions = {q.id: q for q in data.load_questions(data.question_file(key["split"]))}
    manifests = [json.loads((s.run_dir / "manifest.json").read_text(encoding="utf-8")) for s in specs]
    wanted = {pid for m in manifests for ids in m["passage_ids"].values() for pid in ids}
    passage_texts = data.load_passage_texts(data.CORPUS_PASSAGES, wanted)
    judge_tasks = {t: JudgeTask(t, judge_config) for t in COLLECT_TASKS}
    collected = collect(specs, questions, passage_texts, None, judge_tasks, set(key["sampled_question_ids"]))
    rows, problems = [], []
    for r in key["rows"]:
        digest = r["judge_input_sha256"]
        item = collected.tasks.get(digest)
        if item is None or item["task"] not in TASKS:
            problems.append(f"{r['row']}: the frozen judge input {digest[:12]} is not reproduced")
            continue
        if judge_tasks[item["task"]].input_hash(item["values"]) != digest:
            problems.append(f"{r['row']}: input hash differs")
            continue
        rows.append({"row": r["row"], "task": item["task"], "question_id": item["question_id"],
                     "input_sha256": digest, "values": item["values"], "passage_ids": list(r.get("passage_ids", []))})
    return rows, judge_tasks, passage_texts, problems


# --------------------------------------------------------------------------- redaction, prices

def _norm(word: str) -> str:
    return word.strip(_EDGE).lower()


def redact_passage_text(text: str | None, passages: list[str], n: int) -> tuple[str | None, int]:
    """Replace every run of >= n consecutive words of any passage (case and edge punctuation ignored)."""
    if not text or not passages or n < 1:
        return text, 0
    grams: set[tuple[str, ...]] = set()
    for passage in passages:
        words = [w for w in (_norm(m.group()) for m in _WORD.finditer(passage)) if w]
        grams.update(tuple(words[i:i + n]) for i in range(len(words) - n + 1))
    tokens = [(w, m.start(), m.end()) for m in _WORD.finditer(text) if (w := _norm(m.group()))]
    marked = [False] * len(tokens)
    for i in range(len(tokens) - n + 1):
        if tuple(t[0] for t in tokens[i:i + n]) in grams:
            marked[i:i + n] = [True] * n
    spans, i = [], 0
    while i < len(tokens):
        if marked[i]:
            j = i
            while j + 1 < len(tokens) and marked[j + 1]:
                j += 1
            spans.append((tokens[i][1], tokens[j][2]))
            i = j + 1
        else:
            i += 1
    if not spans:
        return text, 0
    out, last = [], 0
    for start, end in spans:
        out += [text[last:start], REDACTED]
        last = end
    out.append(text[last:])
    return "".join(out), len(spans)


def price_period(config: dict[str, Any], when: datetime) -> str:
    t = when.astimezone(timezone.utc)
    peak = config["peak_hours_utc"]
    in_hours = any(a <= t.hour < b for a, b in peak["hours"])
    return "peak" if t.weekday() in peak["weekdays"] and in_hours else "off_peak"


def call_cost(config: dict[str, Any], period: str, usage: dict[str, int | None]) -> float:
    prompt = usage.get("prompt_tokens") or 0
    hit = usage.get("prompt_cache_hit_tokens") or 0
    miss = usage.get("prompt_cache_miss_tokens")
    miss = prompt - hit if miss is None else miss
    p = config["prices_usd_per_million"][period]
    return (hit * p["input_cache_hit"] + miss * p["input_cache_miss"]
            + (usage.get("completion_tokens") or 0) * p["output"]) / 1e6


def reserve_units(config: dict[str, Any], system: str, user: str) -> int:
    """Microdollars reserved before a call (peak prices; output at the reservation bound)."""
    input_bound = len((system + user).encode("utf-8")) + 2048
    p = config["prices_usd_per_million"]["peak"]
    # tokens x USD per million tokens = microdollars
    return math.ceil(input_bound * p["input_cache_miss"] + config["reserve_output_tokens"] * p["output"])


# --------------------------------------------------------------------------- client

@dataclass
class ChatResult:
    ok: bool
    content: str | None
    reasoning_chars: int | None
    model: str | None
    response_id: str | None
    system_fingerprint: str | None
    finish_reason: str | None
    usage: dict[str, int | None]
    started_at: str
    latency_s: float
    total_latency_s: float
    attempts: int
    error: dict[str, Any] | None = None
    attempt_errors: list[dict[str, Any]] = field(default_factory=list)


def _attr(obj: Any, name: str) -> Any:
    return getattr(obj, name, None) if obj is not None else None


class DeepSeekChatClient:
    """Chat Completions on DeepSeek's OpenAI-compatible endpoint.

    Sends only model, messages and response_format. At most one retry, only
    after a network or rate-limit error; the SDK's own retries are disabled.
    The key is held only by the SDK client and is scrubbed from error text.
    """

    MAX_ATTEMPTS = 2

    def __init__(self, config: dict[str, Any], *, sdk_client: Any = None, secret: str | None = None) -> None:
        import openai

        self._openai = openai
        self._secret = secret
        if sdk_client is None:
            if not secret:
                raise RuntimeError(f"{config['api_key_env']} is not set in the environment")
            sdk_client = openai.OpenAI(api_key=secret, base_url=config["base_url"], max_retries=0,
                                       timeout=float(config["timeout_s"]))
        self._client = sdk_client
        self._config = config
        self._retry_wait_s = float(config["retry_wait_s"])
        self._retryable = (openai.APIConnectionError, openai.RateLimitError)  # APITimeoutError ⊂ APIConnectionError

    def available_models(self) -> list[str] | None:
        """Model ids from GET /models (no judgment call); None if the listing fails."""
        try:
            return [m.id for m in self._client.models.list()]
        except Exception:  # noqa: BLE001  (the chat calls report their own errors)
            return None

    def scrub(self, text: str) -> str:
        if self._secret:
            text = text.replace(self._secret, "[redacted]")
        text = re.sub(r"sk-[A-Za-z0-9*_\-]{4,}", "[redacted]", text)
        return re.sub(r"(?i)(api[ _-]?key\W{0,3})\S+", r"\1[redacted]", text)

    def _error(self, exc: BaseException) -> dict[str, Any]:
        info: dict[str, Any] = {"type": type(exc).__name__, "message": self.scrub(str(exc))[:2000]}
        status = getattr(exc, "status_code", None)
        if status is not None:
            info["status_code"] = status
        return info

    def complete(self, model: str, system: str, user: str) -> ChatResult:
        attempt_errors: list[dict[str, Any]] = []
        started_all = time.monotonic()
        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            started, started_at = time.monotonic(), datetime.now(timezone.utc).isoformat()
            try:
                response = self._client.chat.completions.create(
                    model=model,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                    response_format=self._config["request"]["response_format"],
                )
            except self._retryable as exc:
                attempt_errors.append({"attempt": attempt, **self._error(exc)})
                if attempt < self.MAX_ATTEMPTS:
                    time.sleep(self._retry_wait_s)
                    continue
                return self._failed(exc, started, started_at, started_all, attempt, attempt_errors)
            except self._openai.APIError as exc:  # not retryable: bad request, auth, balance, server error
                attempt_errors.append({"attempt": attempt, **self._error(exc)})
                return self._failed(exc, started, started_at, started_all, attempt, attempt_errors)
            now = time.monotonic()
            choice = response.choices[0] if response.choices else None
            message = _attr(choice, "message")
            usage = _attr(response, "usage")
            reasoning = _attr(message, "reasoning_content")
            return ChatResult(
                ok=True, content=_attr(message, "content"),
                reasoning_chars=len(reasoning) if isinstance(reasoning, str) else None,
                model=_attr(response, "model"), response_id=_attr(response, "id"),
                system_fingerprint=_attr(response, "system_fingerprint"),
                finish_reason=_attr(choice, "finish_reason"),
                usage={"prompt_tokens": _attr(usage, "prompt_tokens"),
                       "prompt_cache_hit_tokens": _attr(usage, "prompt_cache_hit_tokens"),
                       "prompt_cache_miss_tokens": _attr(usage, "prompt_cache_miss_tokens"),
                       "completion_tokens": _attr(usage, "completion_tokens"),
                       "reasoning_tokens": _attr(_attr(usage, "completion_tokens_details"), "reasoning_tokens")},
                started_at=started_at, latency_s=now - started, total_latency_s=now - started_all,
                attempts=attempt, attempt_errors=attempt_errors)
        raise AssertionError("unreachable")

    def _failed(self, exc, started, started_at, started_all, attempt, attempt_errors) -> ChatResult:
        now = time.monotonic()
        return ChatResult(ok=False, content=None, reasoning_chars=None, model=None, response_id=None,
                          system_fingerprint=None, finish_reason=None, usage={}, started_at=started_at,
                          latency_s=now - started, total_latency_s=now - started_all, attempts=attempt,
                          error=self._error(exc), attempt_errors=attempt_errors)


def read_balance(base_url: str, secret: str) -> dict[str, Any] | None:
    """GET /user/balance: {"is_available": bool, "total": {currency: Decimal}}; None if it fails."""
    import httpx

    try:
        response = httpx.get(base_url.rstrip("/") + "/user/balance", timeout=30,
                             headers={"Authorization": f"Bearer {secret}", "Accept": "application/json"})
        response.raise_for_status()
        body = response.json()
        return {"is_available": bool(body.get("is_available")),
                "total": {i["currency"]: Decimal(str(i["total_balance"])) for i in body.get("balance_infos", [])}}
    except Exception:  # noqa: BLE001  (the balance is informative only)
        return None


# --------------------------------------------------------------------------- calls

def as_llm_response(result: ChatResult) -> LLMResponse:
    """The fields ``parse_structured_output`` needs; finish_reason "stop" is a completed response."""
    content = result.content if result.content and result.content.strip() else None
    return LLMResponse(ok=result.ok, raw_text=content, response_model=result.model,
                       response_id=result.response_id,
                       status=("completed" if result.finish_reason == "stop" else "incomplete") if result.ok else None,
                       incomplete_reason=None if result.finish_reason == "stop" else result.finish_reason,
                       input_tokens=result.usage.get("prompt_tokens"),
                       output_tokens=result.usage.get("completion_tokens"),
                       reasoning_tokens=result.usage.get("reasoning_tokens"),
                       cached_input_tokens=result.usage.get("prompt_cache_hit_tokens"),
                       latency_s=result.latency_s, total_latency_s=result.total_latency_s,
                       attempts=result.attempts, error=result.error, attempt_errors=result.attempt_errors)


def call_record(client, config, row, system, user, plan_entry, schema, passages, meta) -> dict[str, Any]:
    result = client.complete(config["model"], system, user)
    parsed = parse_structured_output(as_llm_response(result), schema)
    n = int(config["redact_ngram"])
    raw_text, raw_spans = redact_passage_text(result.content, passages, n)
    judgment = dict(parsed["output"]) if parsed["valid"] else None
    reason_spans = 0
    if judgment is not None:
        judgment["reason"], reason_spans = redact_passage_text(judgment["reason"], passages, n)
    period = price_period(config, datetime.fromisoformat(result.started_at))
    return {
        **meta,
        "row": row["row"], "task": row["task"], "question_id": row["question_id"],
        "input_sha256": row["input_sha256"],
        "system_prompt_sha256": plan_entry["system_prompt_sha256"],
        "appended_text_sha256": plan_entry["appended_text_sha256"],
        "user_prompt_sha256": sha256_text(user),
        "model_requested": config["model"], "model_returned": result.model,
        "system_fingerprint": result.system_fingerprint, "response_id": result.response_id,
        "parameters_sent": {"model": config["model"], "response_format": config["request"]["response_format"],
                            "messages": "system + user (stored as sha256 only)"},
        "api_ok": result.ok, "finish_reason": result.finish_reason, "error": result.error,
        "attempts": result.attempts, "attempt_errors": result.attempt_errors,
        "request_started_at": result.started_at, "price_period": period,
        "usage": result.usage,
        "reasoning": {"returned": result.reasoning_chars is not None, "chars": result.reasoning_chars,
                      "stored": False},
        "cost_usd": round(call_cost(config, period, result.usage), 6),
        "cost_usd_at_peak": round(call_cost(config, "peak", result.usage), 6),
        "latency_s": round(result.latency_s, 3), "total_latency_s": round(result.total_latency_s, 3),
        "raw_text": raw_text,
        "redacted_passage_spans": {"raw_text": raw_spans, "reason": reason_spans},
        "parse": {"valid": parsed["valid"], "reason": parsed["reason"]},
        "judgment": judgment,
    }


def run_calls(run_dir, run_id, order, rows, plan, judge_tasks, passage_texts, client, config, cap, workers):
    by_hash = {r["input_sha256"]: r for r in rows}
    cap_units = math.floor(cap * 1_000_000)
    total = total_peak = reserved = done = next_index = 0
    invalid: Counter = Counter()
    aborted: str | None = None
    pending: dict[Any, tuple[int, dict[str, Any], int]] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while (next_index < len(order) and not aborted) or pending:
            while not aborted and next_index < len(order) and len(pending) < workers:
                row = by_hash[order[next_index]]
                system = plan[row["task"]]["system_prompt"]
                user = judge_tasks[row["task"]].request(row["values"]).user_prompt
                allowance = reserve_units(config, system, user)
                if total + reserved + allowance > cap_units:
                    break
                next_index += 1
                passages = [passage_texts[p] for p in row["passage_ids"]]
                meta = {"run_id": run_id, "call_index": next_index}
                future = pool.submit(call_record, client, config, row, system, user, plan[row["task"]],
                                     judge_tasks[row["task"]].schema, passages, meta)
                pending[future] = (next_index, row, allowance)
                reserved += allowance
            if not pending:
                break
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                index, row, allowance = pending.pop(future)
                record = future.result()
                write_once_json(run_dir / "calls" / f"{index:04d}_{row['task']}_{row['input_sha256'][:12]}.json",
                                record)
                reserved -= allowance
                total += round(record["cost_usd"] * 1_000_000)
                total_peak += round(record["cost_usd_at_peak"] * 1_000_000)
                done += 1
                if not record["parse"]["valid"]:
                    invalid[record["parse"]["reason"].split(":")[0]] += 1
                status = (record["error"] or {}).get("status_code")
                if not record["api_ok"] and status in ABORT_STATUS and not aborted:
                    aborted = (f"HTTP {status} ({record['error']['type']}) on call {index}: the request itself was "
                               "rejected (configuration or account), so no further calls were started")
                    print(f"aborting: {aborted}", flush=True)
                if done % 20 == 0 or done == len(order):
                    print(f"[{done}/{len(order)}] cost ${total / 1e6:.4f}, invalid {sum(invalid.values())}",
                          flush=True)
    stopped = done < len(order) and not aborted
    if stopped:
        print(f"stopping at the cost cap: ${total / 1e6:.4f} of ${cap:.2f} after {done} calls", flush=True)
    return {"calls": done, "planned_calls": len(order), "invalid": sum(invalid.values()),
            "invalid_reasons": dict(invalid), "cost_usd": round(total / 1e6, 4),
            "cost_usd_at_peak": round(total_peak / 1e6, 4), "cost_cap_usd": cap, "stopped_at_cost_cap": stopped,
            "aborted": aborted}


def summarize_calls(run_dir: Path) -> dict[str, Any]:
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((run_dir / "calls").glob("*.json"))]
    return {"models_returned": dict(Counter(r["model_returned"] for r in records)),
            "finish_reasons": dict(Counter(r["finish_reason"] for r in records)),
            "price_periods": dict(Counter(r["price_period"] for r in records)),
            "reasoning_returned": sum(1 for r in records if r["reasoning"]["returned"]),
            "retried_calls": sum(1 for r in records if r["attempts"] > 1),
            "api_errors": sum(1 for r in records if not r["api_ok"]),
            "redacted_passage_spans": sum(r["redacted_passage_spans"]["raw_text"]
                                          + r["redacted_passage_spans"]["reason"] for r in records),
            "tokens": {k: sum((r["usage"].get(k) or 0) for r in records)
                       for k in ("prompt_tokens", "prompt_cache_hit_tokens", "prompt_cache_miss_tokens",
                                 "completion_tokens", "reasoning_tokens")}}


def balance_difference(before: dict[str, Any] | None, after: dict[str, Any] | None) -> dict[str, Any]:
    if not before or not after:
        return {"available": False, "note": "the balance could not be read before or after the run"}
    return {"available": True, "spent": {c: str(before["total"][c] - after["total"].get(c, Decimal(0)))
                                         for c in before["total"]},
            "note": "total_balance before the first call minus total_balance after the last call"}


# --------------------------------------------------------------------------- main

def _tracked(root: Path, rel: str) -> bool:
    return subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=root, capture_output=True).returncode == 0


def main(argv: list[str] | None = None, client_factory: Callable[[dict[str, Any], str | None], Any] | None = None,
         balance_reader: Callable[[dict[str, Any], str | None], dict[str, Any] | None] | None = None,
         now: Callable[[], datetime] = lambda: datetime.now(timezone.utc), root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--key", type=Path, default=ROOT / "experiments/manual_eval_keys/test_v1.json")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/judge_crosscheck_deepseek.json")
    parser.add_argument("--judge-config", type=Path, default=ROOT / "configs/judge.json")
    parser.add_argument("--runs-dir", type=Path, action="append",
                        help="where the judged system runs are (default: experiments/runs)")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--dry-run", action="store_true", help="render and check the inputs; no API call")
    parser.add_argument("--allow-peak", action="store_true", help="start even in DeepSeek's peak hours")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args(argv)

    config = json.loads(args.config.read_text(encoding="utf-8"))
    judge_config = JudgeConfig.load(args.judge_config)
    if not judge_config.frozen:
        print("error: the judge config has no frozen block", file=sys.stderr)
        return 2
    key = json.loads(args.key.read_text(encoding="utf-8"))
    rows, judge_tasks, passage_texts, problems = load_rows(key, judge_config,
                                                           args.runs_dir or [ROOT / "experiments/runs"])
    plan = prompt_plan(config, judge_tasks)
    problems += check_plan(config, plan)
    counts = Counter(r["task"] for r in rows)
    print(f"rows: {len(rows)} of {len(key['rows'])} reproduced the frozen judge input ({dict(counts)})")
    for task, p in plan.items():
        print(f"  {task}: appended text sha256 {p['appended_text_sha256']}, "
              f"system prompt sha256 {p['system_prompt_sha256']}")
    if problems:
        print("error:\n  " + "\n  ".join(problems[:20]), file=sys.stderr)
        return 2
    started = now()
    period = price_period(config, started)
    print(f"now {started.astimezone(JST).strftime('%Y-%m-%d %H:%M JST')}: {period.replace('_', '-')} prices")
    if args.dry_run:
        return 0

    git = git_info(root)
    decision = config["decision_record"]
    if not args.allow_dirty and (git["dirty"] is not False or not _tracked(root, decision)):
        print(f"error: commit everything, including {decision}, before running", file=sys.stderr)
        return 2
    if period == "peak" and not args.allow_peak:
        print("error: DeepSeek peak hours (10:00-13:00 and 15:00-19:00 JST on weekdays); "
              "run later or pass --allow-peak", file=sys.stderr)
        return 2
    secret = os.environ.get(config["api_key_env"])
    if client_factory is None and not secret:
        print(f"error: {config['api_key_env']} is not set in the environment", file=sys.stderr)
        return 2
    client = (client_factory or (lambda c, s: DeepSeekChatClient(c, secret=s)))(config, secret)
    listed = client.available_models()
    if listed is not None and config["model"] not in listed:
        print(f"error: {config['model']} is not among the models the API lists: {listed}", file=sys.stderr)
        return 2
    reader = balance_reader or (lambda c, s: read_balance(c["base_url"], s) if s else None)
    before = reader(config, secret)
    if before is not None and not before["is_available"]:
        print("error: the DeepSeek balance is not sufficient for API calls", file=sys.stderr)
        return 2

    run_id = f"{started.strftime('%Y%m%dT%H%M%SZ')}_crosscheck_{config['model']}_{git['short']}"
    run_dir = args.out_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    order = shuffled_hashes({r["input_sha256"]: r for r in rows}, judge_config.shuffle_seed)
    write_once_json(run_dir / "manifest.json", {
        "run_id": run_id, "kind": "judge_crosscheck", "purpose": config["purpose"],
        "started_at": started.isoformat(), "started_at_jst": started.astimezone(JST).isoformat(),
        "price_period_at_start": period,
        "decision_record": {"path": decision, "sha256": sha256_file(root / decision) if (root / decision).exists()
                            else None},
        "config": {"path": str(args.config.relative_to(ROOT)) if ROOT in args.config.parents else str(args.config),
                   "sha256": sha256_file(args.config), "content": config},
        "provider": config["provider"], "base_url": config["base_url"], "endpoint": "POST /chat/completions",
        "model": config["model"], "model_listed_by_api": None if listed is None else config["model"] in listed,
        "parameters_sent": ["model", "messages", "response_format"],
        "response_format": config["request"]["response_format"], "not_sent": config["not_sent"],
        "api_key": f"read from the environment variable {config['api_key_env']}; never stored",
        "prompts": {t: {k: v for k, v in p.items() if k != "system_prompt"} for t, p in plan.items()},
        "user_prompt": "the frozen user prompt, unchanged (rendered by the frozen judge code)",
        "frozen_judge": {"config": str(args.judge_config.relative_to(ROOT)) if ROOT in args.judge_config.parents
                         else str(args.judge_config), "model": judge_config.model,
                         "frozen_on": judge_config.frozen.get("date")},
        "key": {"path": str(args.key.relative_to(ROOT)) if ROOT in args.key.parents else str(args.key),
                "sha256": sha256_file(args.key), "split": key["split"], "seed": key["seed"]},
        "rows": [{"row": r["row"], "task": r["task"], "input_sha256": r["input_sha256"]} for r in rows],
        "input_check": "every row's rendered input reproduces its frozen judge input sha256 "
                       "(task + frozen system prompt + user prompt)",
        "order": order, "order_seed": judge_config.shuffle_seed,
        "validation": "local jsonschema validation against the frozen schema; no retry for content; at most one "
                      "retry after a network or rate-limit error; failed calls are invalid (api_error)",
        "not_stored": "prompts (hashes only), reasoning_content (length only), passage text (runs of "
                      f"{config['redact_ngram']}+ words of a cited passage are replaced by '{REDACTED}')",
        "prices_usd_per_million": config["prices_usd_per_million"], "peak_hours_utc": config["peak_hours_utc"],
        "pricing_source": config["pricing_source"], "cost_cap_usd": config["max_cost_usd"],
        "workers": config["workers"], "git": git,
    })
    completed = run_calls(run_dir, run_id, order, rows, plan, judge_tasks, passage_texts, client, config,
                          float(config["max_cost_usd"]), int(config["workers"]))
    if before is not None:
        time.sleep(float(config["balance_wait_s"]))
    after = reader(config, secret) if before is not None else None
    finished = datetime.now(timezone.utc)
    write_once_json(run_dir / "complete.json", {
        "run_id": run_id, "finished_at": finished.isoformat(), "finished_at_jst": finished.astimezone(JST).isoformat(),
        **completed, **summarize_calls(run_dir), "balance": balance_difference(before, after)})
    print(f"written to {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
