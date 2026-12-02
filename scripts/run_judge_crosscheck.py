#!/usr/bin/env python3
"""Cross-check the frozen judge with non-OpenAI models on the manual-evaluation sample.

    python3 scripts/run_judge_crosscheck.py --config configs/judge_crosscheck_<judge>.json [--dry-run]
        [--key experiments/manual_eval_keys/test_v1.json] [--resume experiments/judge_crosscheck/<run_id>]

One experiment, two non-OpenAI judges (decision record:
docs/decisions/2026-12-02_judge_crosscheck_deepseek.md): DeepSeek
(``deepseek-v4-pro``, OpenAI-compatible Chat Completions) and Gemini
(``gemini-3.8-flash``, official google-genai SDK). It is a post hoc check of the
judge's validity: do the judgments depend on the model vendor? No frozen
configuration or result is changed.

Inputs: the support and restatement rows of the manual-evaluation key,
rendered with the frozen judge's code (``judge.items.collect`` and
``JudgeTask`` with the frozen judge config). Each rendered input must reproduce
the row's judge input sha256 (task name + frozen system prompt + user prompt),
so the stem, options, item and passages are byte-identical to what the frozen
judge received. No evaluator_only file is read.

Prompt (identical for both judges): the frozen system prompt plus one
appended paragraph (the config's ``appendix_template`` with the task's frozen
schema file inserted verbatim). It asks for JSON and states the response
schema that the frozen prompt refers to. The appended text and the modified
system prompt must match the sha256 values in the config before any call. The
user prompt is unchanged.

Requests (nothing else is sent; no sampling parameters, no output-length limit):
- DeepSeek: model, the two messages, response_format {"type": "json_object"}.
  Thinking stays at the API default (enabled).
- Gemini: model, contents (the user prompt) and config: system_instruction
  (the system prompt), thinking_config {"thinking_level": <config>},
  response_mime_type "application/json" and, in json_schema mode,
  response_json_schema = the frozen schema of the task. Mode rule: json_schema if
  the API accepts the frozen schemas in a probe request that contains no
  evaluation item (checked before the run), otherwise json. The SDK's own
  retries are disabled (HttpRetryOptions attempts=1).

Validation: the returned content is validated locally against the frozen
schema (``parse_structured_output``) in every mode. Empty content, non-JSON, a
schema violation or a finish reason other than "stop" is invalid. Content
problems are never retried; a call is retried at most once, and only after a
network error or a rate-limit error (HTTP 429). A call that still fails is
recorded as invalid (api_error).

Safeguards that make no judgment call: the model must be available (model
list / model lookup) before the run; if the API rejects a request itself
(HTTP 400, 401, 402, 403, 404, 422) or a rate or quota limit persists after the
retry (HTTP 429), no further calls are started and the run is recorded as
aborted. ``--resume RUN_DIR`` then calls only the rows without any model output
(never a row that has one), at the same commit and configuration; it adds call
records and ``resumes/<nn>.json`` and changes nothing that exists.

Records (write-once): ``experiments/judge_crosscheck/<run_id>/``

    manifest.json   model, SDK, parameters sent and not sent, output mode (and the probe), prompt provenance
                    (frozen prompt and schema sha256, the appended text and its sha256, the modified system
                    prompt's sha256), key, rows (row id, task, input sha256), call order, prices, cost cap
    calls/<nnnn>_<task>_<hash12>.json   one record per call: returned model name, finish reason, usage, cost,
                    latency, returned content and parsed judgment
    complete.json   counts, invalid reasons, returned model names, cost (DeepSeek: balance difference)

No textbook text is stored: prompts only as hashes; reasoning or thought text
not at all (only lengths and token counts); and any run of ``redact_ngram`` or
more consecutive words of a cited passage in the returned content is replaced
by a marker. API keys are read from the environment variable named in the
config and are never printed, logged or written.

Cost: a hard cap (``max_cost_usd``). Before each call, a reservation (input:
UTF-8 bytes of the prompts + 2048; output: ``reserve_output_tokens``; DeepSeek
at peak prices) must fit under the cap. DeepSeek costs are recorded at the
price in force when each request started (peak / off-peak) and at peak prices;
the run refuses to start in DeepSeek's peak hours unless ``--allow-peak``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import threading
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
# The request itself was rejected (configuration or account), or a rate / quota limit persisted after the retry.
ABORT_STATUS = {400, 401, 402, 403, 404, 422, 429}
PROBE_SYSTEM = "This is a check of the response format configuration, not an evaluation. Reply with one JSON object."
PROBE_USER = 'Return a JSON object whose "reason" is "configuration check".'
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
    """DeepSeek's peak / off-peak schedule; "standard" for a provider without one."""
    peak = config.get("peak_hours_utc")
    if not peak:
        return "standard"
    t = when.astimezone(timezone.utc)
    in_hours = any(a <= t.hour < b for a, b in peak["hours"])
    return "peak" if t.weekday() in peak["weekdays"] and in_hours else "off_peak"


def call_cost(config: dict[str, Any], period: str, usage: dict[str, int | None]) -> float:
    """USD for one call's usage (DeepSeek: cache hit / miss and period; Gemini: cached input, output + thinking)."""
    p = config["prices_usd_per_million"]
    prompt = usage.get("prompt_tokens") or 0
    if config["provider"] == "DeepSeek":
        hit = usage.get("prompt_cache_hit_tokens") or 0
        miss = usage.get("prompt_cache_miss_tokens")
        miss = prompt - hit if miss is None else miss
        q = p[period]
        return (hit * q["input_cache_hit"] + miss * q["input_cache_miss"]
                + (usage.get("completion_tokens") or 0) * q["output"]) / 1e6
    cached = usage.get("cached_tokens") or 0
    out = (usage.get("output_tokens") or 0) + (usage.get("thinking_tokens") or 0)
    return ((prompt - cached) * p["input"] + cached * p["cached_input"] + out * p["output"]) / 1e6


def reserve_units(config: dict[str, Any], system: str, user: str) -> int:
    """Microdollars reserved before a call (DeepSeek at peak prices; output at the reservation bound)."""
    input_bound = len((system + user).encode("utf-8")) + 2048
    p = config["prices_usd_per_million"]
    inp, out = (p["peak"]["input_cache_miss"], p["peak"]["output"]) if "peak" in p else (p["input"], p["output"])
    # tokens x USD per million tokens = microdollars
    return math.ceil(input_bound * inp + config["reserve_output_tokens"] * out)


# --------------------------------------------------------------------------- clients

@dataclass
class ChatResult:
    ok: bool
    content: str | None
    reasoning: dict[str, Any]   # lengths and token counts only; the text is never kept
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


class _BaseClient:
    """Pacing, retry bookkeeping and error scrubbing shared by both providers."""

    MAX_ATTEMPTS = 2  # first try + at most one retry, only after a network or rate-limit error

    def __init__(self, config: dict[str, Any], secret: str | None) -> None:
        self._config = config
        self._secret = secret
        self._retry_wait_s = float(config["retry_wait_s"])
        self._min_interval_s = float(config.get("min_interval_s", 0))
        self._lock = threading.Lock()
        self._last_start = float("-inf")

    def _pace(self) -> None:
        """Space request starts by at least ``min_interval_s`` (across worker threads)."""
        with self._lock:
            wait_s = self._last_start + self._min_interval_s - time.monotonic()
            if wait_s > 0:
                time.sleep(wait_s)
            self._last_start = time.monotonic()

    def scrub(self, text: str) -> str:
        if self._secret:
            text = text.replace(self._secret, "[redacted]")
        text = re.sub(r"sk-[A-Za-z0-9*_\-]{4,}", "[redacted]", text)
        text = re.sub(r"AIza[0-9A-Za-z_\-]{20,}", "[redacted]", text)
        return re.sub(r"(?i)(api[ _-]?key\W{0,3})\S+", r"\1[redacted]", text)

    def _error(self, exc: BaseException) -> dict[str, Any]:
        info: dict[str, Any] = {"type": type(exc).__name__, "message": self.scrub(str(exc))[:2000]}
        status = getattr(exc, "status_code", None)
        if status is None and isinstance(getattr(exc, "code", None), int):
            status = exc.code
        if status is not None:
            info["status_code"] = status
        return info

    def _failed(self, exc, started, started_at, started_all, attempt, attempt_errors) -> ChatResult:
        now = time.monotonic()
        return ChatResult(ok=False, content=None, reasoning={"stored": False}, model=None, response_id=None,
                          system_fingerprint=None, finish_reason=None, usage={}, started_at=started_at,
                          latency_s=now - started, total_latency_s=now - started_all, attempts=attempt,
                          error=self._error(exc), attempt_errors=attempt_errors)

    def _attempts(self, send: Callable[[], Any], retryable: Callable[[BaseException], bool],
                  api_error: type[BaseException], parse: Callable[..., ChatResult]) -> ChatResult:
        attempt_errors: list[dict[str, Any]] = []
        started_all = time.monotonic()
        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            self._pace()
            started, started_at = time.monotonic(), datetime.now(timezone.utc).isoformat()
            try:
                response = send()
            except Exception as exc:  # noqa: BLE001  (classified below; anything unexpected is re-raised)
                if not (retryable(exc) or isinstance(exc, api_error)):
                    raise
                attempt_errors.append({"attempt": attempt, **self._error(exc)})
                if retryable(exc) and attempt < self.MAX_ATTEMPTS:
                    time.sleep(self._retry_wait_s)
                    continue
                return self._failed(exc, started, started_at, started_all, attempt, attempt_errors)
            now = time.monotonic()
            return parse(response, started_at, now - started, now - started_all, attempt, attempt_errors)
        raise AssertionError("unreachable")


class DeepSeekChatClient(_BaseClient):
    """Chat Completions on DeepSeek's OpenAI-compatible endpoint: model, messages and response_format only."""

    output_mode = "json_object"

    def __init__(self, config: dict[str, Any], *, sdk_client: Any = None, secret: str | None = None) -> None:
        import openai

        super().__init__(config, secret)
        self._openai = openai
        if sdk_client is None:
            if not secret:
                raise RuntimeError(f"{config['api_key_env']} is not set in the environment")
            sdk_client = openai.OpenAI(api_key=secret, base_url=config["base_url"], max_retries=0,
                                       timeout=float(config["timeout_s"]))
        self._client = sdk_client

    def sdk(self) -> dict[str, str]:
        return {"name": "openai", "version": self._openai.__version__}

    def available_models(self) -> list[str] | None:
        """Model ids from GET /models (no judgment call); None if the listing fails."""
        try:
            return [m.id for m in self._client.models.list()]
        except Exception:  # noqa: BLE001  (the chat calls report their own errors)
            return None

    def parameters_sent(self, schema_included: bool = False) -> dict[str, Any]:
        return {"model": self._config["model"], "response_format": self._config["request"]["response_format"],
                "messages": "system + user (stored as sha256 only)"}

    def complete(self, model: str, system: str, user: str, schema: dict[str, Any] | None = None) -> ChatResult:
        retryable = (self._openai.APIConnectionError, self._openai.RateLimitError)  # timeout ⊂ connection error

        def send():
            return self._client.chat.completions.create(
                model=model, messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                response_format=self._config["request"]["response_format"])

        def parse(response, started_at, latency, total, attempt, attempt_errors) -> ChatResult:
            choice = response.choices[0] if response.choices else None
            message = _attr(choice, "message")
            usage = _attr(response, "usage")
            reasoning = _attr(message, "reasoning_content")
            return ChatResult(
                ok=True, content=_attr(message, "content"),
                reasoning={"returned": isinstance(reasoning, str),
                           "chars": len(reasoning) if isinstance(reasoning, str) else None, "stored": False},
                model=_attr(response, "model"), response_id=_attr(response, "id"),
                system_fingerprint=_attr(response, "system_fingerprint"), finish_reason=_attr(choice, "finish_reason"),
                usage={"prompt_tokens": _attr(usage, "prompt_tokens"),
                       "prompt_cache_hit_tokens": _attr(usage, "prompt_cache_hit_tokens"),
                       "prompt_cache_miss_tokens": _attr(usage, "prompt_cache_miss_tokens"),
                       "completion_tokens": _attr(usage, "completion_tokens"),
                       "reasoning_tokens": _attr(_attr(usage, "completion_tokens_details"), "reasoning_tokens")},
                started_at=started_at, latency_s=latency, total_latency_s=total, attempts=attempt,
                attempt_errors=attempt_errors)

        return self._attempts(send, lambda e: isinstance(e, retryable), self._openai.APIError, parse)


class GeminiClient(_BaseClient):
    """generateContent with the official google-genai SDK; the SDK's own retries are disabled."""

    def __init__(self, config: dict[str, Any], *, sdk_client: Any = None, secret: str | None = None) -> None:
        import httpx
        from google import genai
        from google.genai import errors

        super().__init__(config, secret)
        self._genai, self._errors, self._httpx = genai, errors, httpx
        if sdk_client is None:
            from google.genai import types

            if not secret:
                raise RuntimeError(f"{config['api_key_env']} is not set in the environment")
            sdk_client = genai.Client(api_key=secret, http_options=types.HttpOptions(
                timeout=int(float(config["timeout_s"]) * 1000), retry_options=types.HttpRetryOptions(attempts=1)))
        self._client = sdk_client
        self.output_mode: str | None = None  # "json_schema" or "json": set by choose_output_mode (or a resume)

    def sdk(self) -> dict[str, str]:
        return {"name": "google-genai", "version": self._genai.__version__}

    def available_models(self) -> list[str] | None:
        """The configured model if the API knows it (GET models/<model>, no judgment call); [] if not found."""
        model = self._config["model"]
        try:
            name = _attr(self._client.models.get(model=model), "name") or ""
            return [model] if name in (model, f"models/{model}") else [name]
        except self._errors.ClientError as exc:
            return [] if exc.code == 404 else None
        except Exception:  # noqa: BLE001
            return None

    def generation_config(self, system: str, schema: dict[str, Any] | None) -> dict[str, Any]:
        config: dict[str, Any] = {"system_instruction": system,
                                  "thinking_config": {"thinking_level": self._config["thinking_level"]},
                                  "response_mime_type": "application/json"}
        if self.output_mode == "json_schema":
            config["response_json_schema"] = schema
        return config

    def parameters_sent(self, schema_included: bool = False) -> dict[str, Any]:
        sent: dict[str, Any] = {"model": self._config["model"], "contents": "the user prompt (stored as sha256 only)",
                                "config": {"system_instruction": "the system prompt (stored as sha256 only)",
                                           "thinking_config": {"thinking_level": self._config["thinking_level"]},
                                           "response_mime_type": "application/json"}}
        if schema_included:
            sent["config"]["response_json_schema"] = "the frozen schema of the task (schemas/judge_<task>.schema.json)"
        return sent

    def complete(self, model: str, system: str, user: str, schema: dict[str, Any] | None = None) -> ChatResult:
        def retryable(exc: BaseException) -> bool:
            return isinstance(exc, self._httpx.TransportError) or (
                isinstance(exc, self._errors.ClientError) and exc.code == 429)

        def send():
            return self._client.models.generate_content(model=model, contents=user,
                                                        config=self.generation_config(system, schema))

        def parse(response, started_at, latency, total, attempt, attempt_errors) -> ChatResult:
            candidates = _attr(response, "candidates") or []
            candidate = candidates[0] if candidates else None
            parts = _attr(_attr(candidate, "content"), "parts") or []
            texts = [p.text for p in parts if _attr(p, "text") is not None and not _attr(p, "thought")]
            thought_chars = sum(len(p.text or "") for p in parts if _attr(p, "thought"))
            finish = _attr(candidate, "finish_reason")
            finish = str(getattr(finish, "value", finish)).lower() if finish is not None else None
            if candidate is None:
                block = _attr(_attr(response, "prompt_feedback"), "block_reason")
                finish = f"blocked:{getattr(block, 'value', block)}" if block is not None else "no_candidate"
            usage = _attr(response, "usage_metadata")
            return ChatResult(
                ok=True, content="".join(texts) if texts else None,
                reasoning={"returned": thought_chars > 0, "chars": thought_chars or None,
                           "thinking_tokens": _attr(usage, "thoughts_token_count"), "stored": False},
                model=_attr(response, "model_version"), response_id=_attr(response, "response_id"),
                system_fingerprint=None, finish_reason=finish,
                usage={"prompt_tokens": _attr(usage, "prompt_token_count"),
                       "cached_tokens": _attr(usage, "cached_content_token_count"),
                       "output_tokens": _attr(usage, "candidates_token_count"),
                       "thinking_tokens": _attr(usage, "thoughts_token_count"),
                       "total_tokens": _attr(usage, "total_token_count")},
                started_at=started_at, latency_s=latency, total_latency_s=total, attempts=attempt,
                attempt_errors=attempt_errors)

        return self._attempts(send, retryable, self._errors.APIError, parse)

    def choose_output_mode(self, model: str, schemas: dict[str, dict[str, Any]]) -> tuple[str | None, list[dict]]:
        """json_schema if the API accepts the frozen schemas (probe without any evaluation item), else json."""
        probes: list[dict[str, Any]] = []
        for mode in ("json_schema", "json"):
            self.output_mode = mode
            rejected = False
            for task, schema in schemas.items():
                result = self.complete(model, PROBE_SYSTEM, PROBE_USER, schema)
                status = (result.error or {}).get("status_code")
                probes.append({"mode": mode, "task": task, "accepted": result.ok, "status_code": status,
                               "error_type": (result.error or {}).get("type"), "model_returned": result.model,
                               "finish_reason": result.finish_reason, "attempts": result.attempts,
                               "cost_usd": round(call_cost(self._config, "standard", result.usage), 6)})
                if not result.ok:
                    if status != 400:  # not a rejection of the request format: cannot decide
                        self.output_mode = None
                        return None, probes
                    rejected = True
                    break
            if not rejected:
                return mode, probes
        self.output_mode = None
        return None, probes


def default_client(config: dict[str, Any], secret: str | None):
    if config["provider"] == "DeepSeek":
        return DeepSeekChatClient(config, secret=secret)
    if config["provider"] == "Google":
        return GeminiClient(config, secret=secret)
    raise ValueError(f"unknown provider {config['provider']!r}")


def read_balance(base_url: str, secret: str) -> dict[str, Any] | None:
    """DeepSeek GET /user/balance: {"is_available": bool, "total": {currency: Decimal}}; None if it fails."""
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
    """The fields ``parse_structured_output`` needs; finish reason "stop" is a completed response."""
    content = result.content if result.content and result.content.strip() else None
    return LLMResponse(ok=result.ok, raw_text=content, response_model=result.model,
                       response_id=result.response_id,
                       status=("completed" if result.finish_reason == "stop" else "incomplete") if result.ok else None,
                       incomplete_reason=None if result.finish_reason == "stop" else result.finish_reason,
                       input_tokens=result.usage.get("prompt_tokens"),
                       output_tokens=result.usage.get("completion_tokens", result.usage.get("output_tokens")),
                       reasoning_tokens=result.usage.get("reasoning_tokens", result.usage.get("thinking_tokens")),
                       cached_input_tokens=result.usage.get("prompt_cache_hit_tokens", result.usage.get("cached_tokens")),
                       latency_s=result.latency_s, total_latency_s=result.total_latency_s,
                       attempts=result.attempts, error=result.error, attempt_errors=result.attempt_errors)


def call_record(client, config, row, system, user, plan_entry, schema, passages, meta) -> dict[str, Any]:
    result = client.complete(config["model"], system, user, schema)
    parsed = parse_structured_output(as_llm_response(result), schema)
    n = int(config["redact_ngram"])
    raw_text, raw_spans = redact_passage_text(result.content, passages, n)
    judgment = dict(parsed["output"]) if parsed["valid"] else None
    reason_spans = 0
    if judgment is not None:
        judgment["reason"], reason_spans = redact_passage_text(judgment["reason"], passages, n)
    period = price_period(config, datetime.fromisoformat(result.started_at))
    peak_period = "peak" if "peak" in config["prices_usd_per_million"] else period
    return {
        **meta,
        "row": row["row"], "task": row["task"], "question_id": row["question_id"],
        "input_sha256": row["input_sha256"],
        "system_prompt_sha256": plan_entry["system_prompt_sha256"],
        "appended_text_sha256": plan_entry["appended_text_sha256"],
        "user_prompt_sha256": sha256_text(user),
        "model_requested": config["model"], "model_returned": result.model,
        "system_fingerprint": result.system_fingerprint, "response_id": result.response_id,
        "output_mode": client.output_mode,
        "parameters_sent": client.parameters_sent(client.output_mode == "json_schema"),
        "api_ok": result.ok, "finish_reason": result.finish_reason, "error": result.error,
        "attempts": result.attempts, "attempt_errors": result.attempt_errors,
        "request_started_at": result.started_at, "price_period": period,
        "usage": result.usage,
        "reasoning": result.reasoning,
        "cost_usd": round(call_cost(config, period, result.usage), 6),
        "cost_usd_at_peak": round(call_cost(config, peak_period, result.usage), 6),
        "latency_s": round(result.latency_s, 3), "total_latency_s": round(result.total_latency_s, 3),
        "raw_text": raw_text,
        "redacted_passage_spans": {"raw_text": raw_spans, "reason": reason_spans},
        "parse": {"valid": parsed["valid"], "reason": parsed["reason"]},
        "judgment": judgment,
    }


def run_calls(run_dir, run_id, order, rows, plan, judge_tasks, passage_texts, client, config, cap, workers,
              start_index: int = 0, extra_meta: dict[str, Any] | None = None):
    by_hash = {r["input_sha256"]: r for r in rows}
    cap_units = math.floor(cap * 1_000_000)
    total = total_peak = reserved = done = next_index = 0
    invalid: Counter = Counter()
    aborted: str | None = None
    records: list[dict[str, Any]] = []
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
                index = start_index + next_index
                passages = [passage_texts[p] for p in row["passage_ids"]]
                meta = {"run_id": run_id, "call_index": index, **(extra_meta or {})}
                future = pool.submit(call_record, client, config, row, system, user, plan[row["task"]],
                                     judge_tasks[row["task"]].schema, passages, meta)
                pending[future] = (index, row, allowance)
                reserved += allowance
            if not pending:
                break
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                index, row, allowance = pending.pop(future)
                record = future.result()
                write_once_json(run_dir / "calls" / f"{index:04d}_{row['task']}_{row['input_sha256'][:12]}.json",
                                record)
                records.append(record)
                reserved -= allowance
                total += round(record["cost_usd"] * 1_000_000)
                total_peak += round(record["cost_usd_at_peak"] * 1_000_000)
                done += 1
                if not record["parse"]["valid"]:
                    invalid[record["parse"]["reason"].split(":")[0]] += 1
                status = (record["error"] or {}).get("status_code")
                if not record["api_ok"] and status in ABORT_STATUS and not aborted:
                    aborted = (f"HTTP {status} ({record['error']['type']}) on call {index}: the request was rejected "
                               "or a rate/quota limit persisted after the retry, so no further calls were started")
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
            "aborted": aborted}, records


def _count(values) -> dict[str, int]:
    """Counter with a string key for missing values (failed calls have no model name or finish reason)."""
    return dict(Counter("(none)" if v is None else str(v) for v in values))


def summarize_calls(records: list[dict[str, Any]]) -> dict[str, Any]:
    keys = sorted({k for r in records for k in r["usage"]})
    return {"models_returned": _count(r["model_returned"] for r in records),
            "finish_reasons": _count(r["finish_reason"] for r in records),
            "price_periods": _count(r["price_period"] for r in records),
            "reasoning_returned": sum(1 for r in records if r["reasoning"].get("returned")),
            "thinking_used": sum(1 for r in records if r["reasoning"].get("returned")
                                 or (r["reasoning"].get("thinking_tokens") or 0) > 0),
            "retried_calls": sum(1 for r in records if r["attempts"] > 1),
            "api_errors": sum(1 for r in records if not r["api_ok"]),
            "redacted_passage_spans": sum(r["redacted_passage_spans"]["raw_text"]
                                          + r["redacted_passage_spans"]["reason"] for r in records),
            "tokens": {k: sum((r["usage"].get(k) or 0) for r in records) for k in keys}}


def balance_difference(before: dict[str, Any] | None, after: dict[str, Any] | None) -> dict[str, Any]:
    if not before or not after:
        return {"available": False, "note": "the balance could not be read before or after the run"}
    return {"available": True, "spent": {c: str(before["total"][c] - after["total"].get(c, Decimal(0)))
                                         for c in before["total"]},
            "note": "total_balance before the first call minus total_balance after the last call"}


# --------------------------------------------------------------------------- main

def _tracked(root: Path, rel: str) -> bool:
    return subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=root, capture_output=True).returncode == 0


def _rel(path: Path) -> str:
    return str(path.relative_to(ROOT)) if ROOT in path.resolve().parents else str(path)


def _resume_problems(manifest, config_path, plan, rows, git, allow_dirty) -> list[str]:
    problems = []
    if manifest["config"]["sha256"] != sha256_file(config_path):
        problems.append("the config differs from the run's config")
    if not allow_dirty and manifest["git"]["commit"] != git["commit"]:
        problems.append(f"HEAD {git['short']} is not the run's commit {manifest['git']['short']}")
    for task, p in plan.items():
        if manifest["prompts"][task]["system_prompt_sha256"] != p["system_prompt_sha256"]:
            problems.append(f"{task}: the system prompt differs from the run's")
    if [(r["row"], r["input_sha256"]) for r in rows] != [(r["row"], r["input_sha256"]) for r in manifest["rows"]]:
        problems.append("the rows differ from the run's")
    return problems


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
    parser.add_argument("--resume", type=Path, help="call only the rows of this run that have no model output")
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
    print(f"{config['model']}: {len(rows)} of {len(key['rows'])} rows reproduced the frozen judge input "
          f"({dict(counts)})")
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
    if config.get("status") == "not_run":
        print(f"error: {args.config} is marked not run: {config.get('status_note', '')}", file=sys.stderr)
        return 2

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
    client = (client_factory or default_client)(config, secret)
    listed = client.available_models()
    if listed is not None and config["model"] not in listed:
        print(f"error: {config['model']} is not available from the API: {listed}", file=sys.stderr)
        return 2
    reader = balance_reader or (lambda c, s: read_balance(c["base_url"], s)
                                if s and c["provider"] == "DeepSeek" else None)
    schemas = {t: judge_tasks[t].schema for t in TASKS}

    if args.resume:
        run_dir = args.resume
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        resume_problems = _resume_problems(manifest, args.config, plan, rows, git, args.allow_dirty)
        if resume_problems:
            print("error: cannot resume:\n  " + "\n  ".join(resume_problems), file=sys.stderr)
            return 2
        client.output_mode = manifest["output_mode"]
        previous = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((run_dir / "calls").glob("*.json"))]
        with_output = {r["input_sha256"] for r in previous if r["api_ok"]}
        order = [h for h in manifest["order"] if h not in with_output]
        spent = sum(r["cost_usd"] for r in previous) + sum(p.get("cost_usd") or 0
                                                           for p in manifest.get("output_mode_probe") or [])
        number = len(list((run_dir / "resumes").glob("*.json"))) + 1 if (run_dir / "resumes").exists() else 1
        print(f"resume {number}: {len(order)} rows without model output; spent so far ${spent:.4f}")
        completed, records = run_calls(run_dir, manifest["run_id"], order, rows, plan, judge_tasks, passage_texts,
                                       client, config, float(config["max_cost_usd"]) - spent, int(config["workers"]),
                                       start_index=max((r["call_index"] for r in previous), default=0),
                                       extra_meta={"resume": number})
        finished = datetime.now(timezone.utc)
        write_once_json(run_dir / "resumes" / f"{number:02d}.json", {
            "run_id": manifest["run_id"], "resume": number, "started_at": started.isoformat(),
            "finished_at": finished.isoformat(), "rows_called": order, "git": git, **completed,
            **summarize_calls(records)})
        print(f"written to {run_dir}")
        return 0

    output_mode, probes = client.output_mode, None
    if isinstance(client, GeminiClient) or hasattr(client, "choose_output_mode"):
        output_mode, probes = client.choose_output_mode(config["model"], schemas)
        if output_mode is None:
            print(f"error: the output-mode probe could not decide: {probes}", file=sys.stderr)
            return 2
        print(f"output mode: {output_mode} (probe: {[(p['mode'], p['task'], p['accepted']) for p in probes]})")
    before = reader(config, secret)
    if before is not None and not before["is_available"]:
        print("error: the DeepSeek balance is not sufficient for API calls", file=sys.stderr)
        return 2

    run_id = f"{started.strftime('%Y%m%dT%H%M%SZ')}_crosscheck_{config['model']}_{git['short']}"
    run_dir = args.out_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    order = shuffled_hashes({r["input_sha256"]: r for r in rows}, judge_config.shuffle_seed)
    probe_cost = round(sum(p.get("cost_usd") or 0 for p in probes or []), 6)
    write_once_json(run_dir / "manifest.json", {
        "run_id": run_id, "kind": "judge_crosscheck", "purpose": config["purpose"],
        "started_at": started.isoformat(), "started_at_jst": started.astimezone(JST).isoformat(),
        "price_period_at_start": period,
        "decision_record": {"path": decision, "sha256": sha256_file(root / decision) if (root / decision).exists()
                            else None},
        "config": {"path": _rel(args.config), "sha256": sha256_file(args.config), "content": config},
        "provider": config["provider"], "sdk": client.sdk(),
        "model": config["model"], "model_listed_by_api": None if listed is None else config["model"] in listed,
        "output_mode": output_mode, "output_mode_probe": probes,
        "parameters_sent": client.parameters_sent(output_mode == "json_schema"),
        "not_sent": config["not_sent"],
        "api_key": f"read from the environment variable {config['api_key_env']}; never stored",
        "prompts": {t: {k: v for k, v in p.items() if k != "system_prompt"} for t, p in plan.items()},
        "user_prompt": "the frozen user prompt, unchanged (rendered by the frozen judge code)",
        "frozen_judge": {"config": _rel(args.judge_config), "model": judge_config.model,
                         "frozen_on": judge_config.frozen.get("date")},
        "key": {"path": _rel(args.key), "sha256": sha256_file(args.key), "split": key["split"], "seed": key["seed"]},
        "rows": [{"row": r["row"], "task": r["task"], "input_sha256": r["input_sha256"]} for r in rows],
        "input_check": "every row's rendered input reproduces its frozen judge input sha256 "
                       "(task + frozen system prompt + user prompt)",
        "order": order, "order_seed": judge_config.shuffle_seed,
        "validation": "local jsonschema validation against the frozen schema in every output mode; no retry for "
                      "content; at most one retry after a network or rate-limit error; failed calls are invalid "
                      "(api_error)",
        "not_stored": "prompts (hashes only), reasoning / thought text (lengths and token counts only), passage text "
                      f"(runs of {config['redact_ngram']}+ words of a cited passage are replaced by '{REDACTED}')",
        "prices_usd_per_million": config["prices_usd_per_million"], "peak_hours_utc": config.get("peak_hours_utc"),
        "pricing_source": config["pricing_source"], "cost_cap_usd": config["max_cost_usd"],
        "workers": config["workers"], "min_interval_s": config.get("min_interval_s", 0), "git": git,
    })
    completed, records = run_calls(run_dir, run_id, order, rows, plan, judge_tasks, passage_texts, client, config,
                                   float(config["max_cost_usd"]) - probe_cost, int(config["workers"]))
    if before is not None:
        time.sleep(float(config.get("balance_wait_s", 0)))
    after = reader(config, secret) if before is not None else None
    finished = datetime.now(timezone.utc)
    write_once_json(run_dir / "complete.json", {
        "run_id": run_id, "finished_at": finished.isoformat(), "finished_at_jst": finished.astimezone(JST).isoformat(),
        **completed, "probe_cost_usd": probe_cost, **summarize_calls(records),
        "balance": balance_difference(before, after) if config["provider"] == "DeepSeek" else None})
    print(f"written to {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
