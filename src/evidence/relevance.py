"""Relevance judge for retrieval v2 (step 4 of docs/decisions/2026-12-09_retrieval_v2_development.md).

One structured-output call per (question, passage) pair. The judge receives the
answer-free question, its options A-D and one passage, in the form in which
C1-C3 receive them, and returns:

- ``label``: ``mechanism``, ``topical`` or ``irrelevant``;
- ``supports_options``: the letters of the options that the passage directly
  supports or explains, possibly none and possibly several, read as a set;
- ``reason``: at most 200 characters. It can quote the passage, so it is kept
  only in the local, gitignored call records.

The pairs are the union of the top 10 of the 13 retrievals of the pilot (the
BM25 ``E_q`` and the 12 v2 variants), sorted by (question id, passage id) and
shuffled with the configuration's seed. On an evaluation split (experiment 2,
docs/decisions/2026-12-21_experiment2.md) they are the union of the top 10 of
two retrievals: the split's BM25 ``E_q`` and the selected variant
``kc30-noorig-concept`` (``evaluation_retrieval_dirs``).

A judgment is valid if the call completed and its output is JSON that matches
``schemas/retrieval_relevance_judge.json``. An invalid output is neither
retried nor repaired; it counts as ``irrelevant`` with no supported option.

This module builds the pairs, the requests and the checks;
``scripts/judge_retrieval_relevance.py`` makes the calls and
``scripts/score_retrieval.py`` scores the retrievals.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from agents.base import PROMPTS_DIR, ROOT, PromptFile, format_options, format_passages, load_schema
from agents.single_call import parse_structured_output
from evidence import hybrid
from evidence.medcpt import INCOMPLETE_SUFFIX
from experiment import inputs as data
from experiment.inputs import EvidencePassage, Question
from experiment.records import sha256_file
from llm.client import LLMRequest, LLMResponse

PROMPT_DIR = PROMPTS_DIR / "retrieval_relevance_judge"
SCHEMA_FILE = "retrieval_relevance_judge.json"
SCHEMA_NAME = "retrieval_relevance_judge"
CONFIG_PATH = ROOT / "configs/retrieval_relevance_judge.json"
FROZEN_JUDGE_CONFIG = ROOT / "configs/judge.json"
HYBRID_CONFIG = ROOT / "configs/retrieval_v2_hybrid.json"
RETRIEVAL_ROOT = ROOT / "experiments/retrieval"
BASELINE = "bm25"
SELECTED_VARIANT = "kc30-noorig-concept"  # retrieval v2, step 5 (2026-12-10 17:40 JST); used in experiment 2
LABELS = ("mechanism", "topical", "irrelevant")
NO_JUDGMENT = {"label": "irrelevant", "supports_options": []}  # what an invalid output counts as
SETTINGS_OF_THE_FROZEN_JUDGE = ("model", "reasoning_effort", "max_output_tokens", "prices_usd_per_million")


@dataclass(frozen=True)
class JudgeConfig:
    model: str
    reasoning_effort: str
    max_output_tokens: int
    prices_usd_per_million: dict[str, float]
    pricing_source: str
    shuffle_seed: int

    @classmethod
    def load(cls, path: Path = CONFIG_PATH, frozen_path: Path = FROZEN_JUDGE_CONFIG) -> "JudgeConfig":
        """The configuration; its model, settings and prices must equal the frozen judge's."""
        config = cls(**json.loads(path.read_text(encoding="utf-8")))  # a missing or unknown key raises TypeError
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        for key in SETTINGS_OF_THE_FROZEN_JUDGE:
            if getattr(config, key) != frozen[key]:
                raise ValueError(f"{path.name}: {key} differs from the frozen judge ({frozen_path.name})")
        return config


def passage_text(passage_id: str, text: str) -> str:
    """One passage exactly as C1-C3 receive it: ``[<passage id>]``, then the text."""
    return format_passages([EvidencePassage(passage_id=passage_id, rank=1, text=text)])


@dataclass(frozen=True)
class RelevanceJudge:
    config: JudgeConfig
    prompts: dict[str, PromptFile]
    schema: dict[str, Any]
    schema_sha256: str

    @classmethod
    def load(cls, config: JudgeConfig) -> "RelevanceJudge":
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

    def build_request(self, question: Question, passage_id: str, text: str) -> LLMRequest:
        """The question stem, the options and the passage; nothing else (no answer, no retrieval)."""
        return LLMRequest(
            model=self.config.model,
            reasoning_effort=self.config.reasoning_effort,
            max_output_tokens=self.config.max_output_tokens,
            system_prompt=self.prompts["system"].render({}),
            user_prompt=self.prompts["user"].render({"question": question.question,
                                                     "options": format_options(question),
                                                     "passage": passage_text(passage_id, text)}),
            schema_name=SCHEMA_NAME,
            schema=self.schema,
        )

    def check(self, response: LLMResponse) -> dict[str, Any]:
        """``{"valid", "reason", "output"}``: a completed call whose output is JSON matching the schema."""
        return parse_structured_output(response, self.schema)


def counted(check: Mapping[str, Any]) -> dict[str, Any]:
    """What a judgment counts as: the label and the set of supported options (sorted letters)."""
    if not check["valid"]:
        return dict(NO_JUDGMENT, supports_options=[])
    output = check["output"]
    return {"label": output["label"], "supports_options": sorted(set(output["supports_options"]))}


def repeated_letter(check: Mapping[str, Any]) -> bool:
    """True if a valid output lists a letter more than once (it counts once)."""
    letters = check["output"]["supports_options"] if check["valid"] else []
    return len(letters) != len(set(letters))


def invalid_kind(reason: str | None) -> str | None:
    """The kind of an invalid output, without text from the output (a schema message can quote it)."""
    if reason is None or reason.startswith("status_"):  # the API status and its incomplete reason only
        return reason
    return reason.split(":", 1)[0]


@dataclass(frozen=True)
class Retrieval:
    name: str                                   # "bm25" or a variant name such as "kc30-orig-max"
    directory: Path
    top: dict[str, tuple[str, ...]]             # question id -> passage ids, rank 1 first
    records_sha256: str
    manifest_sha256: str
    corpus_passages_sha256: str


def retrieval_dirs(corpus_version: str, retrieval_root: Path = RETRIEVAL_ROOT,
                   bm25_dir: Path = data.RETRIEVAL_DIR, hybrid_config: Path = HYBRID_CONFIG) -> dict[str, Path]:
    """The 13 retrievals: BM25, then the 12 variants in the order of the selection rule's tie-breaks."""
    config = hybrid.load_config(hybrid_config)
    dirs = {BASELINE: bm25_dir}
    for variant in hybrid.variants(config):
        dirs[variant.name] = retrieval_root / f"{corpus_version}__hybrid-v2-{variant.name}_k{config['top_k']}"
    return dirs


def selected_dir_name(corpus_version: str, split: str, top_k: int) -> str:
    """The committed directory of the selected variant's E_q for an evaluation split (experiment 2)."""
    return f"{corpus_version}__hybrid-v2-{SELECTED_VARIANT}_k{top_k}__{split}"


def evaluation_retrieval_dirs(corpus_version: str, split: str, retrieval_root: Path = RETRIEVAL_ROOT,
                              bm25_dir: Path | None = None, hybrid_config: Path = HYBRID_CONFIG) -> dict[str, Path]:
    """The 2 retrievals of an evaluation split: its BM25 E_q, then the selected variant."""
    top_k = hybrid.load_config(hybrid_config)["top_k"]
    return {BASELINE: bm25_dir if bm25_dir is not None else data.retrieval_dir(split),
            SELECTED_VARIANT: retrieval_root / selected_dir_name(corpus_version, split, top_k)}


def load_retrieval(name: str, directory: Path, split: str, question_ids: list[str], top_k: int) -> Retrieval:
    """The top ``top_k`` of every question of the split; ranks 1..top_k and distinct passages are required."""
    records, manifest = directory / f"{split}.jsonl", directory / "manifest.json"
    if directory.name.endswith(INCOMPLETE_SUFFIX) or not records.is_file() or not manifest.is_file():
        raise ValueError(f"{directory}: not a complete retrieval ({split}.jsonl and manifest.json are needed)")
    ranked = data.load_retrieval(records)
    if sorted(ranked) != sorted(question_ids):
        raise ValueError(f"{directory.name}: its questions differ from the {split} split")
    top = {}
    for question_id in question_ids:
        entries = ranked[question_id]
        passage_ids = tuple(passage_id for passage_id, _ in entries)
        if [rank for _, rank in entries] != list(range(1, top_k + 1)) or len(set(passage_ids)) != top_k:
            raise ValueError(f"{directory.name}: {question_id} has no top {top_k} of distinct passages")
        top[question_id] = passage_ids
    corpus_sha = json.loads(manifest.read_text(encoding="utf-8"))["corpus_passages_sha256"]
    return Retrieval(name=name, directory=directory, top=top, records_sha256=sha256_file(records),
                     manifest_sha256=sha256_file(manifest), corpus_passages_sha256=corpus_sha)


def judge_pairs(retrievals: Iterable[Retrieval]) -> list[tuple[str, str]]:
    """The distinct (question id, passage id) pairs in the top k of the retrievals, sorted."""
    return sorted({(question_id, passage_id) for retrieval in retrievals
                   for question_id, passage_ids in retrieval.top.items() for passage_id in passage_ids})


def call_order(pairs: Iterable[tuple[str, str]], seed: int) -> list[tuple[str, str]]:
    """The pairs sorted by (question id, passage id), then shuffled with ``random.Random(seed)``."""
    order = sorted(pairs)
    random.Random(seed).shuffle(order)
    return order


def read_judgments(run_dir: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """The committed judgment of each pair that got a response (``api_ok``); a pair judged twice is an error."""
    judged: dict[tuple[str, str], dict[str, Any]] = {}
    for path in sorted((run_dir / "judgments").glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if not record["api_ok"]:
            continue
        pair = (record["question_id"], record["passage_id"])
        if pair in judged:
            raise ValueError(f"{run_dir.name}: {pair} was judged twice")
        judged[pair] = record
    return judged
