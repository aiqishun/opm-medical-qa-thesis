"""Structured-output calls for the judge, recorded like the system's calls.

The client, the retry policy (at most one retry, only after network or
rate-limit errors), strict schemas, reasoning effort and the absence of
sampling parameters are shared with the experiment runs (``llm.client``).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agents.base import PromptFile
from agents.single_call import parse_structured_output
from experiment.records import sha256_text
from llm.client import LLMClient, LLMRequest, LLMResponse

ROOT = Path(__file__).resolve().parents[2]
TASKS = ("key_findings", "support", "restatement", "path", "coverage")


@dataclass
class JudgeConfig:
    model: str
    reasoning_effort: str
    max_output_tokens: int
    prices: dict[str, float]
    pricing_source: str
    shuffle_seed: int
    max_cost: float
    frozen: dict[str, Any] | None = field(default=None)

    @classmethod
    def load(cls, path: Path) -> "JudgeConfig":
        c = json.loads(path.read_text(encoding="utf-8"))
        return cls(model=c["model"], reasoning_effort=c["reasoning_effort"],
                   max_output_tokens=int(c["max_output_tokens"]), prices=c["prices_usd_per_million"],
                   pricing_source=c["pricing_source"], shuffle_seed=int(c["shuffle_seed"]),
                   max_cost=float(c["max_cost_usd_without_confirmation"]), frozen=c.get("frozen"))

    def cost(self, input_tokens: int | None, cached: int | None, output_tokens: int | None) -> float:
        inp, cached, out = input_tokens or 0, cached or 0, output_tokens or 0
        return ((inp - cached) * self.prices["input"] + cached * self.prices["cached_input"]
                + out * self.prices["output"]) / 1e6


class JudgeTask:
    """One judge task: prompt files, schema, request building, call and record."""

    def __init__(self, task: str, config: JudgeConfig) -> None:
        if task not in TASKS:
            raise ValueError(task)
        self.task, self.config = task, config
        if config.frozen:
            for rel in (f"prompts/judge/{task}/system.md", f"prompts/judge/{task}/user.md",
                        f"schemas/judge_{task}.schema.json"):
                actual = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
                if config.frozen["files"].get(rel) != actual:
                    raise ValueError(f"judge is frozen but {rel} differs from its frozen sha256")
        self.system = PromptFile.load(ROOT / "prompts/judge" / task / "system.md")
        self.user = PromptFile.load(ROOT / "prompts/judge" / task / "user.md")
        schema_path = ROOT / "schemas" / f"judge_{task}.schema.json"
        text = schema_path.read_text(encoding="utf-8")
        self.schema, self.schema_sha256 = json.loads(text), sha256_text(text)

    def provenance(self) -> dict[str, Any]:
        return {"prompt_files": {"system": {"path": f"prompts/judge/{self.task}/system.md", "sha256": self.system.sha256},
                                 "user": {"path": f"prompts/judge/{self.task}/user.md", "sha256": self.user.sha256}},
                "schema": {"path": f"schemas/judge_{self.task}.schema.json", "sha256": self.schema_sha256}}

    def request(self, values: dict[str, str]) -> LLMRequest:
        return LLMRequest(model=self.config.model, reasoning_effort=self.config.reasoning_effort,
                          max_output_tokens=self.config.max_output_tokens, system_prompt=self.system.render({}),
                          user_prompt=self.user.render(values), schema_name=f"judge_{self.task}", schema=self.schema)

    def input_hash(self, values: dict[str, str]) -> str:
        """Content hash of the complete judge input; identical inputs are judged once."""
        request = self.request(values)
        return sha256_text(self.task + "\n" + request.system_prompt + "\n" + request.user_prompt)

    def call(self, client: LLMClient, values: dict[str, str], meta: dict[str, Any]) -> dict[str, Any]:
        request = self.request(values)
        response: LLMResponse = client.complete(request)
        parsed = parse_structured_output(response, self.schema)
        return {
            **meta,
            "task": self.task,
            "input_sha256": self.input_hash(values),
            "model_requested": request.model,
            "model_returned": response.response_model,
            "parameters": request.api_parameters(),
            **self.provenance(),
            "response_id": response.response_id,
            "api_ok": response.ok,
            "status": response.status,
            "error": response.error,
            "attempts": response.attempts,
            "attempt_errors": response.attempt_errors,
            "usage": {"input_tokens": response.input_tokens, "cached_input_tokens": response.cached_input_tokens,
                      "output_tokens": response.output_tokens, "reasoning_tokens": response.reasoning_tokens},
            "cost_usd": round(self.config.cost(response.input_tokens, response.cached_input_tokens,
                                               response.output_tokens), 6),
            "latency_s": round(response.latency_s, 3),
            "total_latency_s": round(response.total_latency_s, 3),
            "raw_text": response.raw_text,
            "parse": {"valid": parsed["valid"], "reason": parsed["reason"]},
            "judgment": parsed["output"] if parsed["valid"] else None,
        }
