"""Query planning for retrieval v2 (step 1 of docs/decisions/2026-12-09_retrieval_v2_development.md).

One structured-output call per question turns the answer-free question and its
four options into the concept the question tests and two to four short search
queries. This module builds the request and checks the output;
``scripts/plan_retrieval_queries.py`` makes the calls and writes the records.

A plan is valid if the call completed, its output is JSON that matches
``schemas/retrieval_query_plan.json`` (tested concept of at most 200
characters, two to four queries), the tested concept is not blank and every
query has 1 to ``max_words_per_query`` words (whitespace-separated). The word
limit is checked here, not in the schema. Invalid plans are neither retried nor
repaired.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agents.base import PROMPTS_DIR, ROOT, PromptFile, format_options, load_schema
from agents.single_call import parse_structured_output
from experiment.inputs import Question
from llm.client import LLMRequest, LLMResponse

PROMPT_DIR = PROMPTS_DIR / "retrieval_query_plan"
SCHEMA_FILE = "retrieval_query_plan.json"
SCHEMA_NAME = "retrieval_query_plan"
CONFIG_PATH = ROOT / "configs/retrieval_query_plan.json"


@dataclass(frozen=True)
class PlannerConfig:
    model: str
    reasoning_effort: str
    max_output_tokens: int
    max_words_per_query: int

    @classmethod
    def load(cls, path: Path = CONFIG_PATH) -> "PlannerConfig":
        return cls(**json.loads(path.read_text(encoding="utf-8")))  # a missing or unknown key raises TypeError


def word_count(text: str) -> int:
    return len(text.split())


@dataclass(frozen=True)
class QueryPlanner:
    config: PlannerConfig
    prompts: dict[str, PromptFile]
    schema: dict[str, Any]
    schema_sha256: str

    @classmethod
    def load(cls, config: PlannerConfig) -> "QueryPlanner":
        prompts = {role: PromptFile.load(PROMPT_DIR / f"{role}.md") for role in ("system", "user")}
        schema, schema_sha256 = load_schema(SCHEMA_FILE)
        return cls(config=config, prompts=prompts, schema=schema, schema_sha256=schema_sha256)

    def provenance(self) -> dict[str, Any]:
        """Prompt and schema hashes for the run manifest."""
        return {
            "prompt_files": {role: {"path": str(pf.path.relative_to(ROOT)), "sha256": pf.sha256}
                             for role, pf in self.prompts.items()},
            "schema": {"path": f"schemas/{SCHEMA_FILE}", "name": SCHEMA_NAME, "sha256": self.schema_sha256},
        }

    def build_request(self, question: Question) -> LLMRequest:
        """The question stem and the four options; nothing else about the question is sent."""
        return LLMRequest(
            model=self.config.model,
            reasoning_effort=self.config.reasoning_effort,
            max_output_tokens=self.config.max_output_tokens,
            system_prompt=self.prompts["system"].render({}),
            user_prompt=self.prompts["user"].render({"question": question.question,
                                                     "options": format_options(question)}),
            schema_name=SCHEMA_NAME,
            schema=self.schema,
        )

    def check(self, response: LLMResponse) -> dict[str, Any]:
        """``{"valid", "reason", "output"}``: the schema check of every condition, then the local checks."""
        parse = parse_structured_output(response, self.schema)
        if not parse["valid"]:
            return parse
        output = parse["output"]
        if not output["tested_concept"].strip():
            return {"valid": False, "reason": "blank_tested_concept", "output": output}
        counts = [word_count(query) for query in output["queries"]]
        limit = self.config.max_words_per_query
        if any(not 1 <= n <= limit for n in counts):
            return {"valid": False, "reason": f"query_word_limit: words per query {counts}, allowed 1-{limit}",
                    "output": output}
        return parse


def _option_pattern(text: str) -> re.Pattern[str] | None:
    words = text.lower().split()
    if not words:
        return None
    return re.compile(r"(?<!\w)" + r"\s+".join(re.escape(w) for w in words) + r"(?!\w)")


def option_mentions(queries: list[str], options: dict[str, str]) -> list[list[str]]:
    """For each query, the labels of the options whose whole text occurs in it.

    Case and spacing are ignored and matches must start and end at word
    boundaries. A diagnostic for the rule that no option is singled out; it
    does not affect validity, and it misses paraphrases of an option.
    """
    patterns = {label: _option_pattern(text) for label, text in sorted(options.items())}
    return [[label for label, pattern in patterns.items() if pattern and pattern.search(query.lower())]
            for query in queries]


def singles_out_option(mentions: list[list[str]], n_options: int = 4) -> bool:
    """True if some query contains the text of at least one option but not of all of them."""
    return any(0 < len(labels) < n_options for labels in mentions)


def plan_diagnostics(output: Any, options: dict[str, str], max_words: int) -> dict[str, Any] | None:
    """Word counts and option mentions of whatever queries the output has (None if it has no list of strings)."""
    queries = output.get("queries") if isinstance(output, dict) else None
    if not isinstance(queries, list) or not all(isinstance(q, str) for q in queries):
        return None
    mentions = option_mentions(queries, options)
    return {"words_per_query": [word_count(q) for q in queries], "max_words_per_query": max_words,
            "option_mentions": mentions, "singles_out_option": singles_out_option(mentions, len(options))}
