"""Hybrid retrieval and reranking for retrieval v2 (step 3 of docs/decisions/2026-12-09_retrieval_v2_development.md).

For each question with a valid query plan:
- channels: the original query (BM25 only) and every planned query (BM25 and
  MedCPT inner product). A channel ranks the whole corpus, ties going to the
  lower corpus position, and keeps its top ``max(k_c)``; a variant uses the
  first ``k_c`` of them;
- fusion: reciprocal rank fusion, score = sum over the channels of
  1 / (rrf_k + rank), rank from 1, computed exactly with fractions;
- reranking: the Cross-Encoder scores every fused candidate. *max*: a
  passage's highest score over the planned queries; *concept*: its score for
  the tested concept. The ``top_k`` highest scores form E_q; ties go to the
  higher RRF score, then to the lower corpus position;
- copies: passages with the same book and text count as one passage. Walking
  down the reranked list, a copy of a passage already in E_q is skipped and
  E_q is filled from further down; the first copy (the lowest corpus
  position) is kept. The Cross-Encoder scores each content once, under the
  first copy's id, so copies have equal scores everywhere. The channels keep
  every copy at its own rank.

The MedCPT inner product is ``math.fsum`` over the products of the float32
values: each product is exact in double precision, so the score is the
correctly rounded inner product, the same on every platform and Python
version.

Standard library only. The models are loaded by the caller (``evidence.medcpt``,
``evidence.rerank``); the tests use fakes.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import math
import os
import sys
from array import array
from dataclasses import dataclass
from fractions import Fraction
from operator import mul
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from evidence.medcpt import INCOMPLETE_SUFFIX
from experiment.records import safe_component, sha256_file, sha256_text

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs/retrieval_v2_hybrid.json"
ORIGINAL_CHANNEL = "original:bm25"
SCORINGS = ("max", "concept")


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config["original_channel"] != ["kept", "dropped"] or config["reranker_scoring"] != list(SCORINGS):
        raise ValueError(f"{path}: original_channel must be [kept, dropped] and reranker_scoring [max, concept]")
    k_c = config["k_c"]
    if k_c != sorted(set(k_c)) or k_c[0] < config["top_k"]:
        raise ValueError(f"{path}: k_c must be increasing and at least top_k")
    return config


@dataclass(frozen=True)
class Variant:
    k_c: int
    original: bool  # the original channel is kept
    scoring: str    # "max" or "concept"

    @property
    def name(self) -> str:
        return f"kc{self.k_c}-{'orig' if self.original else 'noorig'}-{self.scoring}"

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "k_c": self.k_c, "original_channel": "kept" if self.original else "dropped",
                "reranker_scoring": self.scoring}


def variants(config: Mapping[str, Any]) -> list[Variant]:
    """The candidates, in the order of the selection rule's tie-breaks: smaller k_c, kept before dropped, max first."""
    return [Variant(k, original, scoring) for k in config["k_c"] for original in (True, False)
            for scoring in config["reranker_scoring"]]


@dataclass(frozen=True)
class Plan:
    tested_concept: str
    queries: tuple[str, ...]


@dataclass(frozen=True)
class Channel:
    name: str                            # "original:bm25", "q1:bm25", "q1:medcpt", ...
    hits: tuple[tuple[int, float], ...]  # (corpus position, score), best first


@dataclass(frozen=True)
class QuestionChannels:
    original: Channel
    planned: tuple[Channel, ...]  # q1:bm25, q1:medcpt, q2:bm25, q2:medcpt, ...

    def for_variant(self, variant: Variant) -> list[Channel]:
        return ([self.original] if variant.original else []) + list(self.planned)

    def all_positions(self) -> set[int]:
        """Every passage of every channel: the candidates of all variants together."""
        return {position for channel in (self.original, *self.planned) for position, _ in channel.hits}


# --------------------------------------------------------------------------- dense channel

class VectorIndex:
    """Corpus vectors (float32, row i = corpus position i), searched by exact inner product."""

    def __init__(self, values: array, dim: int) -> None:
        if values.typecode != "f" or len(values) % dim:
            raise ValueError(f"expected float32 values in whole rows of {dim}")
        self.values, self.dim, self.rows = values, dim, len(values) // dim

    @classmethod
    def load(cls, path: Path, dim: int) -> tuple["VectorIndex", str]:
        """The index and the sha256 of the file's bytes (little-endian float32, no header)."""
        values, digest = array("f"), hashlib.sha256()
        with path.open("rb") as handle:
            while chunk := handle.read(1 << 24):
                digest.update(chunk)
                values.frombytes(chunk)
        if sys.byteorder != "little":
            values.byteswap()
        return cls(values, dim), digest.hexdigest()

    def inner_products(self, query: Sequence[float]) -> list[float]:
        if len(query) != self.dim:
            raise ValueError(f"the query vector has {len(query)} values, the corpus vectors {self.dim}")
        q, values, dim, fsum = [float(x) for x in query], self.values, self.dim, math.fsum
        return [fsum(map(mul, q, values[start:start + dim])) for start in range(0, len(values), dim)]

    def top_k(self, query: Sequence[float], k: int) -> list[tuple[int, float]]:
        """The ``k`` best (corpus position, score) pairs; ties go to the lower position."""
        scores = self.inner_products(query)
        if not all(map(math.isfinite, scores)):
            raise ValueError("a non-finite inner product")
        return [(i, scores[i]) for i in heapq.nsmallest(k, range(len(scores)), key=lambda i: (-scores[i], i))]

    def row_bytes(self, position: int) -> bytes:
        return self.values[position * self.dim:(position + 1) * self.dim].tobytes()


# --------------------------------------------------------------------------- copies of identical passages

def content_groups(keys: Iterable[tuple[str, str]]) -> list[int]:
    """corpus position -> the lowest corpus position with the same (book, text).

    Passages with the same book and the same text are copies of one another. A
    group of copies is named by its first copy, which maps to itself.
    """
    first: dict[tuple[str, str], int] = {}
    return [first.setdefault(key, position) for position, key in enumerate(keys)]


def copies_with_other_vectors(index: VectorIndex, group: Sequence[int]) -> list[int]:
    """Later copies whose vector is not byte-identical to their first copy's (there should be none)."""
    return [position for position, first in enumerate(group)
            if first != position and index.row_bytes(position) != index.row_bytes(first)]


def first_distinct(order: Iterable[int], group: Sequence[int], top_k: int) -> tuple[list[int], list[tuple[int, int]]]:
    """The first ``top_k`` passages of ``order`` with distinct content, and the copies skipped on the way.

    A later copy whose first copy is already in the list is skipped, and the
    list is filled from further down. Copies have equal channel and reranker
    scores, and ties go to the lower corpus position, so a first copy always
    comes before its later copies; a later copy met before its first copy is
    an error. Returns the positions kept, best first, and (skipped position,
    kept position) pairs.
    """
    kept: list[int] = []
    skipped: list[tuple[int, int]] = []
    for position in order:
        if len(kept) == top_k:
            break
        first = group[position]
        if first == position:
            kept.append(position)
        elif first in kept:
            skipped.append((position, first))
        else:
            raise ValueError(f"corpus position {position} comes before the first copy of its content ({first})")
    if len(kept) < top_k:
        raise ValueError(f"only {len(kept)} distinct passages among the candidates; {top_k} are needed")
    return kept, skipped


def skipped_json(skipped: Iterable[tuple[int, int]], passage_ids: Sequence[str]) -> list[dict[str, str]]:
    return [{"passage_id": passage_ids[position], "same_as": passage_ids[first]} for position, first in skipped]


# --------------------------------------------------------------------------- fusion and reranking

def rrf_scores(channels: Iterable[Channel], k_c: int, rrf_k: int) -> dict[int, Fraction]:
    """Exact RRF score of every passage in the top ``k_c`` of at least one channel."""
    scores: dict[int, Fraction] = {}
    for channel in channels:
        for rank, (position, _) in enumerate(channel.hits[:k_c], 1):
            scores[position] = scores.get(position, Fraction(0)) + Fraction(1, rrf_k + rank)
    return scores


def channel_ranks(channels: Iterable[Channel], k_c: int) -> dict[int, dict[str, int]]:
    """corpus position -> {channel name: rank} over the top ``k_c`` of each channel."""
    ranks: dict[int, dict[str, int]] = {}
    for channel in channels:
        for rank, (position, _) in enumerate(channel.hits[:k_c], 1):
            ranks.setdefault(position, {})[channel.name] = rank
    return ranks


def rerank(fused: Mapping[int, Fraction], score: Callable[[int], float], top_k: int, group: Sequence[int]
           ) -> tuple[list[tuple[int, float]], list[tuple[int, int]]]:
    """The ``top_k`` candidates by reranker score, one per content (``first_distinct``).

    Order: higher reranker score, then higher RRF score, then lower corpus
    position. Returns the (corpus position, score) pairs kept, best first, and
    the copies skipped.
    """
    scored = {position: score(position) for position in fused}
    bad = [position for position, value in scored.items() if not math.isfinite(value)]
    if bad:
        raise ValueError(f"non-finite reranker scores for corpus positions {sorted(bad)[:5]}")
    order = sorted(fused, key=lambda position: (-scored[position], -fused[position], position))
    kept, skipped = first_distinct(order, group, top_k)
    return [(position, scored[position]) for position in kept], skipped


def needed_pairs(questions: Sequence[tuple[Plan, QuestionChannels]], group: Sequence[int]) -> list[tuple[str, int]]:
    """(query text, corpus position) pairs that some variant needs, each once.

    For each question: its planned queries, then its tested concept, each paired
    with every passage of every channel in corpus order. A copy is scored under
    its first copy (``group``), so each content is scored once. This covers the
    candidates of all variants (the largest k_c with the original channel kept).
    """
    seen: set[tuple[str, int]] = set()
    pairs: list[tuple[str, int]] = []
    for plan, channels in questions:
        positions = sorted({group[position] for position in channels.all_positions()})
        for text in (*plan.queries, plan.tested_concept):
            for position in positions:
                if (text, position) not in seen:
                    seen.add((text, position))
                    pairs.append((text, position))
    return pairs


def hybrid_record(question_id: str, plan: Plan, channels: QuestionChannels, variant: Variant,
                  cache: "ScoreCache", passage_ids: Sequence[str], group: Sequence[int], top_k: int,
                  rrf_k: int) -> dict[str, Any]:
    used = channels.for_variant(variant)
    fused = rrf_scores(used, variant.k_c, rrf_k)
    ranks = channel_ranks(used, variant.k_c)

    def cached(key: str, position: int) -> float:
        return cache.score(key, passage_ids[group[position]])  # a copy takes its first copy's score

    if variant.scoring == "max":
        keys = [sha256_text(query) for query in plan.queries]
        def score(position: int) -> float:
            return max(cached(key, position) for key in keys)
    else:
        concept_key = sha256_text(plan.tested_concept)
        def score(position: int) -> float:
            return cached(concept_key, position)
    best, skipped = rerank(fused, score, top_k, group)
    return {"id": question_id, "source": "hybrid-v2", "candidates": len(fused), "passages": [
        {"rank": rank, "passage_id": passage_ids[position], "score": round(value, 6),
         "rrf": round(float(fused[position]), 8), "channel_ranks": ranks[position]}
        for rank, (position, value) in enumerate(best, 1)], "skipped_duplicates": skipped_json(skipped, passage_ids)}


def fallback_record(question_id: str, original: Channel, passage_ids: Sequence[str], group: Sequence[int],
                    top_k: int, reason: str) -> dict[str, Any]:
    """A question without a valid plan keeps its BM25 ranking, one passage per content.

    The ranking is the original channel, whose top ``top_k`` is the v1 E_q; without
    a copy in that top ``top_k``, the record has exactly the passages of the v1 E_q.
    """
    scores = dict(original.hits)
    kept, skipped = first_distinct((position for position, _ in original.hits), group, top_k)
    return {"id": question_id, "source": "bm25-v1-fallback", "fallback_reason": reason,
            "passages": [{"rank": rank, "passage_id": passage_ids[position], "score": round(scores[position], 6)}
                         for rank, position in enumerate(kept, 1)],
            "skipped_duplicates": skipped_json(skipped, passage_ids)}


# --------------------------------------------------------------------------- score cache

class ScoreCache:
    """Cross-Encoder scores keyed by (sha256 of the query text, passage id), in an append-only JSON-lines file.

    The first line holds the setting the scores were computed with, and the file
    is used only with exactly that setting. Every further line is one score,
    written once and never changed.
    """

    def __init__(self, path: Path, setting: Mapping[str, Any]) -> None:
        self.path = path
        self.setting = json.loads(json.dumps(setting, sort_keys=True))
        self.scores: dict[tuple[str, str], float] = {}
        if path.exists():
            self._load()
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x", encoding="utf-8") as handle:
                handle.write(json.dumps({"setting": self.setting}, sort_keys=True) + "\n")
        self.loaded = len(self.scores)

    @staticmethod
    def file_name(setting: Mapping[str, Any]) -> str:
        return sha256_text(json.dumps(setting, sort_keys=True))[:16] + ".jsonl"

    def _load(self) -> None:
        text = self.path.read_text(encoding="utf-8")
        if not text.endswith("\n"):
            raise ValueError(f"{self.path}: the last line is incomplete (an interrupted write); "
                             "remove that line or the file before using the cache")
        lines = text.splitlines()
        if json.loads(lines[0]).get("setting") != self.setting:
            raise ValueError(f"{self.path}: the cache was made with another setting")
        for line_no, line in enumerate(lines[1:], 2):
            entry = json.loads(line)
            key, value = (entry["q"], entry["p"]), entry["s"]
            if key in self.scores and self.scores[key] != value:
                raise ValueError(f"{self.path}:{line_no}: a second, different score for {key}")
            self.scores[key] = value

    def __contains__(self, key: tuple[str, str]) -> bool:
        return key in self.scores

    def __len__(self) -> int:
        return len(self.scores)

    def score(self, query_sha256: str, passage_id: str) -> float:
        return self.scores[(query_sha256, passage_id)]

    def add(self, entries: Sequence[tuple[str, str, float]]) -> None:
        """Append new scores, then flush them to disk; a key that already has a score is refused."""
        new: dict[tuple[str, str], float] = {}
        for query_sha256, passage_id, value in entries:
            key, value = (query_sha256, passage_id), float(value)
            if not math.isfinite(value):
                raise ValueError(f"non-finite score for {key}")
            if key in self.scores or key in new:
                raise ValueError(f"{key} already has a score")
            new[key] = value
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write("".join(json.dumps({"p": p, "q": q, "s": s}, sort_keys=True) + "\n"
                                 for (q, p), s in new.items()))
            handle.flush()
            os.fsync(handle.fileno())
        self.scores.update(new)


# --------------------------------------------------------------------------- inputs

def load_plan_run(run_dir: Path, question_ids: list[str], questions_sha256: str, split: str = "pilot"
                  ) -> tuple[dict[str, Plan | None], dict[str, Any]]:
    """The plans of a complete, not superseded planning run of exactly these questions of ``split``.

    A question without a plan file (an API failure not filled by --resume) or
    with an invalid plan maps to None: it keeps the v1 E_q.
    """
    if (run_dir / "superseded.json").exists():
        raise ValueError(f"{run_dir.name} is superseded (superseded.json); use the run that replaced it")
    if not (run_dir / "complete.json").exists():
        raise ValueError(f"{run_dir.name} has no complete.json")
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["split"] != split:
        raise ValueError(f"{run_dir.name} planned the {manifest['split']!r} split, not {split!r}")
    if manifest["question_ids"] != question_ids:
        raise ValueError(f"{run_dir.name} planned other questions than the {split} file")
    if manifest["inputs"]["questions"]["sha256"] != questions_sha256:
        raise ValueError(f"{run_dir.name} was made from another version of the question file")
    plans: dict[str, Plan | None] = {}
    files, fallback = {}, {}
    for question_id in question_ids:
        path = run_dir / "plans" / f"{safe_component(question_id)}.json"
        if not path.exists():
            plans[question_id], fallback[question_id] = None, "no plan (API failure)"
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["question_id"] != question_id or record["run_id"] != run_dir.name:
            raise ValueError(f"{path}: belongs to another question or run")
        files[question_id] = sha256_file(path)
        if not record["valid"]:
            plans[question_id], fallback[question_id] = None, f"invalid plan: {record['invalid_reason']}"
            continue
        output = record["output"]
        plan = Plan(output["tested_concept"], tuple(output["queries"]))
        if not plan.tested_concept.strip() or not plan.queries or not all(q.strip() for q in plan.queries):
            raise ValueError(f"{path}: marked valid, but its concept or a query is blank")
        plans[question_id] = plan
    return plans, {"run_id": run_dir.name, "manifest_sha256": sha256_file(run_dir / "manifest.json"),
                   "complete_sha256": sha256_file(run_dir / "complete.json"), "plan_files_sha256": files,
                   "fallback_questions": fallback}


def resolve(path: str, root: Path) -> Path:
    return Path(path) if Path(path).is_absolute() else root / path


def load_vector_run(manifest_path: Path, passage_ids: list[str], passages_sha256: str, article_revision: str,
                    root: Path = ROOT) -> tuple[VectorIndex, dict[str, Any]]:
    """The corpus vectors of a complete, verified encoding run, found only through its committed manifest."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["mode"] != "all":
        raise ValueError(f"{manifest_path}: a {manifest['mode']} run, not an encoding of the whole corpus")
    if not manifest["verification"]["passed"]:
        raise ValueError(f"{manifest_path}: the run did not pass its checks")
    if manifest["corpus"]["passages_sha256"] != passages_sha256:
        raise ValueError(f"{manifest_path}: encoded from another passage file")
    if manifest["model"]["revision"] != article_revision:
        raise ValueError(f"{manifest_path}: another Article Encoder revision than the configuration")
    vectors_path = resolve(manifest["vectors"]["path"], root)
    ids_path = resolve(manifest["ids_file"]["path"], root)
    if any(part.endswith(INCOMPLETE_SUFFIX) for part in vectors_path.parts):
        raise ValueError(f"{vectors_path}: in an incomplete run directory")
    if not (vectors_path.parent / "complete.json").exists():
        raise ValueError(f"{vectors_path.parent}: no complete.json")
    if sha256_file(ids_path) != manifest["ids_file"]["sha256"]:
        raise ValueError(f"{ids_path}: does not match the sha256 in {manifest_path}")
    if json.loads(ids_path.read_text(encoding="utf-8")) != passage_ids:
        raise ValueError(f"{ids_path}: the rows are not the passages in corpus order")
    index, vectors_sha256 = VectorIndex.load(vectors_path, manifest["vectors"]["dim"])
    if vectors_sha256 != manifest["vectors"]["sha256"]:
        raise ValueError(f"{vectors_path}: does not match the sha256 in {manifest_path}")
    if index.rows != len(passage_ids):
        raise ValueError(f"{vectors_path}: {index.rows} rows for {len(passage_ids)} passages")
    return index, {"run_id": manifest["run_id"], "manifest_sha256": sha256_file(manifest_path),
                   "vectors_sha256": vectors_sha256, "ids_sha256": manifest["ids_file"]["sha256"],
                   "rows": index.rows, "dim": index.dim, "article_encoder": manifest["model"]}
