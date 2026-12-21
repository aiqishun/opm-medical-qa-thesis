#!/usr/bin/env python3
"""Retrieval v2, step 3: hybrid retrieval and Cross-Encoder reranking of the questions of a split.

    .venv-retrieval/bin/python scripts/retrieve_evidence_v2.py \\
        --plans-run experiments/retrieval_plans/20261209T133313Z_plan_pilot_7b9081a \\
        --vectors-manifest experiments/medcpt_encodings/<run_id>/manifest.json

Decided in docs/decisions/2026-12-09_retrieval_v2_development.md (section 3
and the step-3 entry); the method is in ``evidence.hybrid``. One run:
1. checks its inputs: the question file of the split; the corpus; the v1 E_q
   of the split (``--bm25-dir``, by default its BM25 directory); a
   complete, not superseded planning run of exactly these questions; and the
   corpus vectors, found only through the committed manifest of a verified
   encoding of the whole corpus (the sha256 of vectors and ids is checked
   again);
2. computes every channel of every question once (its top max(k_c)), and
   checks that the original channel's top 10 is the v1 E_q;
3. scores, with the Cross-Encoder, every needed (query text, passage) pair
   that is not in the score cache yet, in a fixed order; a copy of an
   identical passage (same book and text) is scored under its first copy;
4. writes the 12 variants, one passage per content in each E_q:

    experiments/retrieval/<corpus>__hybrid-v2-<variant>_k10/pilot.jsonl   ids, scores, RRF scores, channel ranks
    experiments/retrieval/<corpus>__hybrid-v2-<variant>_k10/manifest.json

Each directory is first written as ``<name>.incomplete`` and renamed after
all 12 are written; the run refuses to start if any of them exists. The
outputs contain no textbook text. The score cache is local, next to the corpus
vectors, and never committed.

Retrieval v2 was developed on the pilot split. Experiment 2
(docs/decisions/2026-12-21_experiment2.md) retrieves for the evaluation
splits ``test`` and ``test_ext`` with the same code, under the safeguards of
scripts/run_condition.py (``--i-confirm-config-frozen``, a clean working tree,
HEAD exactly at a git tag), checked before the question file is read. For an
evaluation split ``--output-root`` must lie outside the repository: only the
selected variant is committed, with scripts/copy_selected_retrieval.py; the
other 11 stay outside and are not read.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from evidence import hybrid, medcpt  # noqa: E402
from evidence.bm25 import BM25Index, tokenize  # noqa: E402
from evidence.corpus import load_passages  # noqa: E402
from evidence.hybrid import (ORIGINAL_CHANNEL, Channel, QuestionChannels, ScoreCache, fallback_record,  # noqa: E402
                             hybrid_record, load_plan_run, load_vector_run, needed_pairs, variants)
from evidence.medcpt import INCOMPLETE_SUFFIX, HFEncoder, model_spec  # noqa: E402
from evidence.rerank import HFCrossEncoder  # noqa: E402
from experiment import inputs as data  # noqa: E402
from experiment.guards import CONFIRM_FLAG, held_out_problem  # noqa: E402
from experiment.records import CODE_DIRS, git_info, sha256_file, sha256_text, write_once_json  # noqa: E402

ALLOWED_SPLITS = ("pilot", "test", "test_ext")  # the evaluation splits only under the held-out safeguards
HYBRID_CONFIG = hybrid.CONFIG_PATH
MEDCPT_CONFIG = medcpt.CONFIG_PATH
OUTPUT_ROOT = ROOT / "experiments/retrieval"
CODE_FILES = ("scripts/retrieve_evidence_v2.py", "src/evidence/hybrid.py", "src/evidence/rerank.py",
              "src/evidence/medcpt.py", "src/evidence/bm25.py", "src/evidence/corpus.py")


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def original_query(question: data.Question) -> str:
    """The query of the v1 E_q: the stem and the option texts A-D (``build_query`` of scripts/retrieve_evidence.py)."""
    options = " ".join(question.options[key] for key in sorted(question.options))
    return f"{question.question} {options}"


def query_token_lengths(encoder: Any, texts: Sequence[str]) -> list[int] | None:
    tokenizer = getattr(encoder, "tokenizer", None)
    if tokenizer is None:
        return None
    return [len(ids) for ids in tokenizer(list(texts), truncation=False)["input_ids"]]


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plans-run", type=Path, required=True, help="experiments/retrieval_plans/<run_id>")
    parser.add_argument("--vectors-manifest", type=Path, required=True,
                        help="experiments/medcpt_encodings/<run_id>/manifest.json of an encoding of all passages")
    parser.add_argument("--split", choices=ALLOWED_SPLITS, default="pilot")
    parser.add_argument("--passages", type=Path, default=data.CORPUS_PASSAGES)
    parser.add_argument("--bm25-dir", type=Path,
                        help="the v1 E_q (BM25 top 10); default: the BM25 directory of the split")
    parser.add_argument("--output-root", type=Path,
                        help=f"default for the pilot: {rel(OUTPUT_ROOT)}; an evaluation split needs a directory "
                             "outside the repository")
    parser.add_argument("--cache-dir", type=Path, help="default: medcpt/cross_scores/ next to the passage file")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="allow running with uncommitted changes (development only)")
    parser.add_argument(CONFIRM_FLAG, action="store_true",
                        help="required for the evaluation splits: the configuration is frozen and tagged in git")
    args = parser.parse_args(argv)
    if args.bm25_dir is None:
        args.bm25_dir = data.retrieval_dir(args.split)
    return args


def inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def main(argv: list[str] | None = None,
         query_encoder_factory: Callable[..., Any] = HFEncoder,
         cross_encoder_factory: Callable[..., Any] = HFCrossEncoder,
         root: Path = ROOT) -> int:
    args = parse_args(argv)
    started = datetime.now(timezone.utc)
    began = time.perf_counter()
    timing: dict[str, float] = {}

    def lap(name: str, since: float) -> None:
        timing[name] = round(time.perf_counter() - since, 3)

    def fail(message: str) -> int:
        print(f"error: {message}", file=sys.stderr)
        return 2

    if data.is_held_out(args.split):
        problem = held_out_problem(args.split, git_info(root), args.i_confirm_config_frozen)
        if problem:
            return fail(problem)
        if args.output_root is None or inside(args.output_root, root):
            return fail(f"for the {args.split} split --output-root must lie outside the repository: only the "
                        "selected variant is committed (scripts/copy_selected_retrieval.py)")
    elif args.output_root is None:
        args.output_root = OUTPUT_ROOT
    if query_encoder_factory is HFEncoder or cross_encoder_factory is HFCrossEncoder:
        problem = medcpt.offline_problem()  # before any work; the model loaders check again
        if problem:
            return fail(problem)
    config = hybrid.load_config(HYBRID_CONFIG)
    medcpt_config = medcpt.load_config(MEDCPT_CONFIG)
    git = git_info(root)
    if git["dirty"] and not args.allow_dirty:
        return fail(f"uncommitted changes to tracked files or untracked files under {', '.join(CODE_DIRS)}: "
                    f"{(git['modified_tracked'] + git['untracked_code_files'])[:5]}. Commit first so the run is "
                    "tied to a commit (or pass --allow-dirty for development).")

    question_path = data.question_file(args.split)
    questions = data.load_questions(question_path)
    question_ids = [q.id for q in questions]
    questions_sha = sha256_file(question_path)

    corpus_manifest_path = args.passages.parent / "manifest.json"
    corpus_manifest = json.loads(corpus_manifest_path.read_text(encoding="utf-8"))
    passages_sha = sha256_file(args.passages)
    if passages_sha != corpus_manifest["passages_sha256"]:
        return fail(f"{args.passages} does not match the sha256 in {corpus_manifest_path}")
    passages = load_passages(args.passages)
    passage_ids = [p.id for p in passages]
    group = hybrid.content_groups((p.book, p.text) for p in passages)
    later_copies = [position for position, first in enumerate(group) if first != position]

    run_id = "_".join([started.strftime("%Y%m%dT%H%M%SZ"), "hybrid-v2", args.split, git["short"]])
    all_variants = variants(config)
    top_k, max_kc = config["top_k"], config["k_c"][-1]
    targets = {v: args.output_root / f"{corpus_manifest['corpus_version']}__hybrid-v2-{v.name}_k{top_k}"
               for v in all_variants}
    existing = [p for t in targets.values() for p in (t, t.with_name(t.name + INCOMPLETE_SUFFIX)) if p.exists()]
    if existing:
        return fail(f"{len(existing)} output directories exist, e.g. {existing[0]}; outputs are written once")

    v1_manifest_path, v1_path = args.bm25_dir / "manifest.json", args.bm25_dir / f"{args.split}.jsonl"
    v1_manifest = json.loads(v1_manifest_path.read_text(encoding="utf-8"))
    if v1_manifest["corpus_passages_sha256"] != passages_sha:
        return fail(f"{args.bm25_dir} was retrieved from another passage file")
    if v1_manifest["retrieval"]["k"] != top_k:
        return fail(f"{args.bm25_dir} keeps {v1_manifest['retrieval']['k']} passages, the configuration {top_k}")
    v1 = {r["id"]: r for r in (json.loads(line) for line in v1_path.read_text(encoding="utf-8").splitlines()
                                if line.strip())}
    if any(qid not in v1 for qid in question_ids):
        return fail(f"{v1_path} lacks some {args.split} questions")

    try:
        plans, plan_info = load_plan_run(args.plans_run, question_ids, questions_sha, split=args.split)
        index, vector_info = load_vector_run(args.vectors_manifest, passage_ids, passages_sha,
                                             medcpt_config["article_encoder"]["revision"])
    except ValueError as error:
        return fail(str(error))
    differing = hybrid.copies_with_other_vectors(index, group)
    if differing:
        return fail(f"{len(differing)} copies of identical passages have another vector than their first copy, "
                    f"e.g. {passage_ids[differing[0]]}")
    planned = [q for q in questions if plans[q.id] is not None]
    print(f"{run_id}: {len(questions)} questions, {len(planned)} with a valid plan; "
          f"{len(passages):,} passages; indexing BM25 ...", flush=True)

    since = time.perf_counter()
    bm25 = BM25Index([tokenize(p.text) for p in passages], k1=config["bm25"]["k1"], b=config["bm25"]["b"])
    lap("bm25_index_s", since)

    since = time.perf_counter()
    original: dict[str, Channel] = {}
    differs = []
    for q in questions:
        hits = bm25.top_k(tokenize(original_query(q)), max(max_kc, top_k))
        original[q.id] = Channel(ORIGINAL_CHANNEL, tuple(hits[:max_kc]))
        top = [{"passage_id": passage_ids[pos], "rank": rank, "score": round(score, 6)}
               for rank, (pos, score) in enumerate(hits[:top_k], 1)]
        if top != sorted(v1[q.id]["passages"], key=lambda p: p["rank"]):
            differs.append(q.id)
    if differs:
        return fail(f"the original channel's top {top_k} differs from the v1 E_q for {len(differs)} question(s), "
                    f"e.g. {differs[0]}")

    texts = [query for q in planned for query in plans[q.id].queries]
    load_began = time.perf_counter()
    query_encoder = query_encoder_factory(model_spec(medcpt_config, "query_encoder"))
    lap("query_encoder_load_s", load_began)
    if query_encoder.dim != index.dim:
        return fail(f"query vectors have {query_encoder.dim} values, corpus vectors {index.dim}")
    batch_size = config["query_batch_size"]
    query_vectors = [v for start in range(0, len(texts), batch_size)
                     for v in query_encoder.encode(texts[start:start + batch_size])]
    query_lengths = query_token_lengths(query_encoder, texts)

    channels: dict[str, QuestionChannels] = {}
    cursor = 0
    for number, q in enumerate(planned, 1):
        found = []
        for i, query in enumerate(plans[q.id].queries, 1):
            found.append(Channel(f"q{i}:bm25", tuple(bm25.top_k(tokenize(query), max_kc))))
            found.append(Channel(f"q{i}:medcpt", tuple(index.top_k(query_vectors[cursor], max_kc))))
            cursor += 1
        channels[q.id] = QuestionChannels(original[q.id], tuple(found))
        print(f"  channels {number}/{len(planned)} ({(time.perf_counter() - began) / 60:.1f} min)", flush=True)
    lap("channels_s", since)

    load_began = time.perf_counter()
    cross = cross_encoder_factory(model_spec(medcpt_config, "cross_encoder"))
    lap("cross_encoder_load_s", load_began)
    passage_format = config["cross_encoder_passage_format"]
    setting = {"model": cross.provenance(), "passage_format": passage_format,
               "batch_size": config["cross_encoder_batch_size"], "corpus_passages_sha256": passages_sha,
               "key": "(sha256 of the query text, passage id of the first copy of the passage's content)"}
    cache_dir = args.cache_dir or args.passages.parent / "medcpt" / "cross_scores"
    cache = ScoreCache(cache_dir / ScoreCache.file_name(setting), setting)

    def passage_side(position: int) -> str:
        return passage_format.format(book=passages[position].book, text=passages[position].text)

    since = time.perf_counter()
    pairs = needed_pairs([(plans[q.id], channels[q.id]) for q in planned], group)
    keyed = [(sha256_text(text), passage_ids[pos], text, pos) for text, pos in pairs]
    missing = [item for item in keyed if (item[0], item[1]) not in cache]
    over_length = sum(n > cross.spec.max_length for start in range(0, len(pairs), 1024)
                      for n in cross.pair_lengths([(t, passage_side(p)) for t, p in pairs[start:start + 1024]]))
    print(f"cross-encoder: {len(pairs):,} pairs needed, {len(pairs) - len(missing):,} in the cache, "
          f"{len(missing):,} to score", flush=True)
    batch_size = config["cross_encoder_batch_size"]
    report_every, next_report = max(1, len(missing) // 20), max(1, len(missing) // 20)
    for start in range(0, len(missing), batch_size):
        batch = missing[start:start + batch_size]
        scores = cross.score([(text, passage_side(pos)) for _, _, text, pos in batch])
        if len(scores) != len(batch):
            raise ValueError(f"the cross-encoder returned {len(scores)} scores for {len(batch)} pairs")
        cache.add([(query_sha, pid, score) for (query_sha, pid, _, _), score in zip(batch, scores)])
        done = start + len(batch)
        if done >= next_report or done == len(missing):
            print(f"  {done:,}/{len(missing):,} pairs ({(time.perf_counter() - began) / 60:.1f} min)", flush=True)
            next_report = done + report_every
    lap("cross_encoder_s", since)

    finished = datetime.now(timezone.utc)
    timing["wall_clock_s"] = round(time.perf_counter() - began, 3)
    common = {
        "run_id": run_id,
        "purpose": ("retrieval v2, step 3: one of the 12 candidate variants of the hybrid retrieval "
                    "(docs/decisions/2026-12-09_retrieval_v2_development.md)" if not data.is_held_out(args.split) else
                    "experiment 2: one of the 12 variants of the hybrid retrieval of an evaluation split; only "
                    "kc30-noorig-concept is used (docs/decisions/2026-12-21_experiment2.md)"),
        "dataset_version": question_path.parent.parent.name,
        "question_files": {args.split: {"path": rel(question_path), "sha256": questions_sha,
                                        "questions": len(questions)}},
        "corpus_version": corpus_manifest["corpus_version"],
        "corpus_passages_sha256": passages_sha,
        "corpus_manifest_sha256": sha256_file(corpus_manifest_path),
        "method": {
            "channels": "original query (stem + option texts A-D, as the v1 E_q): BM25 only; each planned query: "
                        "BM25 and MedCPT inner product; each channel ranks the whole corpus, ties to the lower "
                        f"corpus position, and keeps its top {max_kc}; a variant uses its first k_c",
            "bm25": {"k1": config["bm25"]["k1"], "b": config["bm25"]["b"], "index": "passage text",
                     "tokenizer": "src/evidence/bm25.py tokenize (as the v1 E_q)"},
            "dense": "MedCPT Query Encoder [CLS] of the planned query against the Article Encoder vectors; "
                     "inner product = math.fsum of the float32 products (exact, correctly rounded)",
            "fusion": f"RRF: sum over the channels of 1 / ({config['rrf_k']} + rank), rank from 1, exact fractions",
            "rerank": "MedCPT Cross-Encoder logit for [query text, passage]; candidates: all fused passages; "
                      "max: highest score over the planned queries; concept: score for the tested concept",
            "cross_encoder_passage_format": passage_format,
            "top_k": top_k,
            "tie_breaks": "rerank: higher score, then higher RRF score, then lower corpus position",
            "duplicates": "passages with the same book and text count as one passage: walking down the reranked "
                          "list, a later copy of a passage already in E_q is skipped and E_q is filled from further "
                          "down; the first copy (lowest corpus position) is kept. The Cross-Encoder scores each "
                          "content once, under the first copy's id. Channels keep every copy at its own rank.",
            "fallback": "a question without a valid plan keeps its BM25 ranking (the original channel, whose top 10 "
                        "is the v1 E_q), one passage per content",
        },
        "corpus_copies": {"groups_with_copies": len({group[position] for position in later_copies}),
                          "later_copies": len(later_copies), "copies_have_identical_vectors": True},
        "config_files": {name: {"path": rel(path), "sha256": sha256_file(path)}
                         for name, path in (("hybrid", HYBRID_CONFIG), ("medcpt", MEDCPT_CONFIG))},
        "query_plans": {"path": rel(args.plans_run), **plan_info},
        "vectors": {"manifest": rel(args.vectors_manifest), **vector_info},
        "models": {"query_encoder": query_encoder.provenance(), "cross_encoder": cross.provenance()},
        "bm25_v1": {"path": rel(args.bm25_dir), "manifest_sha256": sha256_file(v1_manifest_path),
                    "records_sha256": sha256_file(v1_path), "original_channel_top_k_equal": True},
        "query_encoder_inputs": {"queries": len(texts), "max_length": query_encoder.spec.max_length,
                                 "over_max_length": (sum(n > query_encoder.spec.max_length for n in query_lengths)
                                                     if query_lengths is not None else None)},
        "score_cache": {"file": cache.path.name, "setting": setting, "pairs_needed": len(pairs),
                        "pairs_from_cache": len(pairs) - len(missing), "pairs_scored": len(missing),
                        "pairs_over_max_length": over_length},
        "timing": timing,
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "git": git,
        "allow_dirty": args.allow_dirty,
        "code_sha256": {name: sha256_file(ROOT / name) for name in CODE_FILES},
        "software": {"python": platform.python_version(), "platform": platform.platform()},
    }

    all_records = {variant: [hybrid_record(q.id, plans[q.id], channels[q.id], variant, cache, passage_ids, group,
                                           top_k, config["rrf_k"])
                             if plans[q.id] is not None else
                             fallback_record(q.id, original[q.id], passage_ids, group, top_k,
                                             plan_info["fallback_questions"][q.id])
                             for q in questions]
                   for variant in all_variants}  # every record before any directory, so an error leaves none
    work_dirs = {}
    for variant, records in all_records.items():
        work = targets[variant].with_name(targets[variant].name + INCOMPLETE_SUFFIX)
        work.mkdir(parents=True)
        with (work / f"{args.split}.jsonl").open("x", encoding="utf-8") as handle:
            handle.write("".join(json.dumps(r, sort_keys=True) + "\n" for r in records))
        candidates = [r["candidates"] for r in records if r["source"] == "hybrid-v2"]
        skipped = [len(r["skipped_duplicates"]) for r in records]
        write_once_json(work / "manifest.json", {
            "run": targets[variant].name, "variant": variant.describe(), **common,
            "records": {"path": f"{args.split}.jsonl", "sha256": sha256_file(work / f"{args.split}.jsonl")},
            "counts": {"questions": len(records), "hybrid": len(candidates), "fallback": len(records) - len(candidates),
                       "candidates": ({"min": min(candidates), "median": statistics.median(candidates),
                                       "max": max(candidates)} if candidates else None),
                       "skipped_duplicates": sum(skipped),
                       "questions_with_skipped_duplicates": sum(n > 0 for n in skipped)}})
        work_dirs[variant] = work
    for variant, work in work_dirs.items():
        os.rename(work, targets[variant])

    print(f"wrote {len(targets)} variants to {rel(args.output_root)}/ "
          f"({next(iter(targets.values())).name} ...); wall clock {timing['wall_clock_s'] / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
