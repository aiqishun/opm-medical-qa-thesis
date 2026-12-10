#!/usr/bin/env python3
"""Retrieval v2, step 2: encode corpus passages with the MedCPT Article Encoder.

    .venv-retrieval/bin/python scripts/encode_corpus_medcpt.py --trial 200
    .venv-retrieval/bin/python scripts/encode_corpus_medcpt.py --all

Decided in docs/decisions/2026-12-09_retrieval_v2_development.md (step 2). The
model and its revision come from configs/retrieval_v2_medcpt.json. Each passage
is encoded as the text pair [book, text]:
- max_length 512 with ``longest_first`` truncation;
- the [CLS] vector, fp32, eval mode, no gradients;
- MPS if available, otherwise CPU;
- batches of the configured size, in corpus order.

``--trial N`` encodes N passages drawn with the configured seed, in corpus
order, and estimates the time of ``--all``: model load time plus all passages
at the steady rate (every batch but the first). On a device other than the
CPU, its first batch is also encoded on the CPU, and the largest difference
between the two is recorded. ``--all`` encodes every passage in corpus order.

Outputs (``run_id = <UTC timestamp>_medcpt-article_<trialN|all>_<git short hash>``):

    data/corpus/<corpus>/medcpt/<run_id>/article_vectors.f32  derived from the text: gitignored
    data/corpus/<corpus>/medcpt/<run_id>/ids.json             gitignored
    data/corpus/<corpus>/medcpt/<run_id>/run.json, complete.json
    experiments/medcpt_encodings/<run_id>/manifest.json      no text, no vectors: committed

Completion is atomic. A run writes into ``<run_id>.incomplete/`` and, only
after encoding and every check have passed, renames it to ``<run_id>/`` in one
step; the committed manifest is written after that. A directory that still
ends in ``.incomplete`` is an unfinished or failed run, never a result; there
is no resume, a new run starts from the beginning. The checks
(``evidence.medcpt.verify_vectors``) are:
- the number of rows equals the number of passages encoded;
- no value is NaN or infinite;
- ``ids.json`` equals the passage ids of a fresh read of the passage file, in
  file order (the sampled positions for a trial), without duplicates;
- 20 rows drawn with the configured seed are encoded again, from that fresh
  read, with a freshly loaded model on the same device; the lowest cosine
  similarity to the stored rows must be at least 0.999.

If a check fails, ``verification_failed.json`` is written into the incomplete
directory and the exit status is 1. Every file is created once and never
modified. The passage file must match the sha256 in the corpus manifest.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from evidence.corpus import load_passages  # noqa: E402
from evidence.medcpt import (CONFIG_PATH, INCOMPLETE_SUFFIX, Encoder, HFEncoder, ModelSpec,  # noqa: E402
                             VectorWriter, article_pair, compare_vectors, encode_batches, load_config,
                             model_spec, offline_problem, trial_positions, verify_vectors)
from experiment import inputs as data  # noqa: E402
from experiment.records import CODE_DIRS, git_info, sha256_file, sha256_text, write_once_json  # noqa: E402

RECORDS_DIR = ROOT / "experiments/medcpt_encodings"


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--trial", type=int, metavar="N", help="encode N passages drawn with the configured seed")
    mode.add_argument("--all", action="store_true", help="encode every passage of the corpus")
    parser.add_argument("--batch-size", type=int, help="default: the configured batch size")
    parser.add_argument("--passages", type=Path, default=data.CORPUS_PASSAGES)
    parser.add_argument("--vectors-root", type=Path, help="default: medcpt/ next to the passage file")
    parser.add_argument("--records-dir", type=Path, default=RECORDS_DIR)
    parser.add_argument("--allow-dirty", action="store_true",
                        help="allow running with uncommitted changes (development only)")
    return parser.parse_args(argv)


def fresh_records(path: Path) -> list[dict[str, Any]]:
    """The passage file read again from disk, independently of the list that was encoded."""
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main(argv: list[str] | None = None,
         encoder_factory: Callable[..., Encoder] = HFEncoder,
         root: Path = ROOT) -> int:
    args = parse_args(argv)
    if encoder_factory is HFEncoder:
        problem = offline_problem()  # before any work; the model loader checks again
        if problem:
            print(f"error: {problem}", file=sys.stderr)
            return 2
    config = load_config(CONFIG_PATH)
    spec: ModelSpec = model_spec(config, "article_encoder")
    batch_size = args.batch_size or config["batch_size"]

    git = git_info(root)
    if git["dirty"] and not args.allow_dirty:
        print("error: uncommitted changes to tracked files or untracked files under "
              f"{', '.join(CODE_DIRS)}: {(git['modified_tracked'] + git['untracked_code_files'])[:5]}. "
              "Commit first so the run is tied to a commit (or pass --allow-dirty for development).",
              file=sys.stderr)
        return 2

    corpus_manifest_path = args.passages.parent / "manifest.json"
    corpus_manifest = json.loads(corpus_manifest_path.read_text(encoding="utf-8"))
    passages_sha = sha256_file(args.passages)
    if passages_sha != corpus_manifest["passages_sha256"]:
        print(f"error: {args.passages} does not match the sha256 in {corpus_manifest_path}", file=sys.stderr)
        return 2
    passages = load_passages(args.passages)
    if args.trial is not None:
        if not 0 < args.trial <= len(passages):
            print(f"error: --trial must be between 1 and {len(passages)}", file=sys.stderr)
            return 2
        positions = trial_positions(len(passages), args.trial, config["trial_seed"])
    else:
        positions = list(range(len(passages)))
    selected = [passages[i] for i in positions]
    ids = [p.id for p in selected]

    started = datetime.now(timezone.utc)
    label = f"trial{args.trial}" if args.trial is not None else "all"
    run_id = "_".join([started.strftime("%Y%m%dT%H%M%SZ"), "medcpt-article", label, git["short"]])
    vectors_root = args.vectors_root or args.passages.parent / "medcpt"
    final_dir = vectors_root / run_id
    work_dir = vectors_root / f"{run_id}{INCOMPLETE_SUFFIX}"
    if final_dir.exists():
        print(f"error: {final_dir} exists", file=sys.stderr)
        return 2
    work_dir.mkdir(parents=True, exist_ok=False)
    write_once_json(work_dir / "run.json", {
        "run_id": run_id, "started_at": started.isoformat(), "mode": label, "passages": len(selected),
        "model": {"repo": spec.repo, "revision": spec.revision}, "batch_size": batch_size, "git": git,
        "note": f"written into {run_id}{INCOMPLETE_SUFFIX}/ and renamed to {run_id}/ only after the run is complete "
                f"and verified; a directory that still ends in {INCOMPLETE_SUFFIX} is not a result"})
    print(f"{run_id}: {len(selected):,} passage(s), batch size {batch_size}", flush=True)

    load_began = datetime.now(timezone.utc)
    encoder = encoder_factory(spec)
    load_s = (datetime.now(timezone.utc) - load_began).total_seconds()
    print(f"model loaded in {load_s:.1f} s on {encoder.device}", flush=True)

    inputs = [article_pair(p) for p in selected]
    first_rows: list[list[float]] = []
    report_every = max(1, len(inputs) // 20)
    next_report = report_every

    def on_batch(start: int, rows: list[list[float]], seconds: float) -> None:
        nonlocal next_report
        if start == 0:
            first_rows.extend(rows)
        done = start + len(rows)
        if done >= next_report or done == len(inputs):
            print(f"  {done:,}/{len(inputs):,} passages "
                  f"({(datetime.now(timezone.utc) - started).total_seconds() / 60:.1f} min)", flush=True)
            next_report = done + report_every

    writer = VectorWriter(work_dir / "article_vectors.f32", encoder.dim)
    seconds = encode_batches(encoder, inputs, batch_size, writer, on_batch)
    vectors = writer.close()
    write_once_json(work_dir / "ids.json", ids)

    steady_rows = len(inputs) - min(batch_size, len(inputs))
    steady_rate = steady_rows / sum(seconds[1:]) if len(seconds) > 1 and sum(seconds[1:]) > 0 else None
    timing: dict[str, Any] = {"model_load_s": round(load_s, 3), "encode_s": round(sum(seconds), 3),
                              "first_batch_s": round(seconds[0], 3), "batches": len(seconds),
                              "steady_passages_per_s": round(steady_rate, 2) if steady_rate else None}
    estimate = None
    device_check = None
    if args.trial is not None:
        if steady_rate:
            estimate_s = load_s + len(passages) / steady_rate
            estimate = {"passages": len(passages), "seconds": round(estimate_s), "minutes": round(estimate_s / 60, 1),
                        "rule": "model load time + all passages / steady rate (every batch but the first)"}
        if encoder.device != "cpu":
            cpu_rows = encoder_factory(spec, device="cpu").encode(inputs[:len(first_rows)])
            diff = compare_vectors(first_rows, cpu_rows)
            device_check = {"devices": [encoder.device, "cpu"], "passages": len(first_rows),
                            "max_abs_difference": float(f"{diff['max_abs_difference']:.3g}"),
                            "min_cosine_similarity": round(diff["min_cosine_similarity"], 8)}

    print("verifying ...", flush=True)
    verify_began = datetime.now(timezone.utc)
    records = fresh_records(args.passages)
    expected = [records[i] for i in positions]

    def reencode(rows: list[int]) -> list[list[float]]:
        return encoder_factory(spec, device=encoder.device).encode(
            [(expected[r]["book"], expected[r]["text"]) for r in rows])

    verification = verify_vectors(work_dir / "article_vectors.f32", work_dir / "ids.json", encoder.dim,
                                  [r["id"] for r in expected], reencode, config["trial_seed"])
    timing["verify_s"] = round((datetime.now(timezone.utc) - verify_began).total_seconds(), 3)
    if not verification["passed"]:
        write_once_json(work_dir / "verification_failed.json", verification)
        failed = [name for name, ok in verification["checks"].items() if not ok]
        print(f"error: verification failed ({', '.join(failed)}); {work_dir} is not a result", file=sys.stderr)
        return 1

    ids_sha = sha256_file(work_dir / "ids.json")
    finished = datetime.now(timezone.utc)
    write_once_json(work_dir / "complete.json", {
        "run_id": run_id, "finished_at": finished.isoformat(), "verified": True,
        "vectors_sha256": vectors["sha256"], "ids_sha256": ids_sha, "rows": vectors["rows"]})
    os.rename(work_dir, final_dir)  # atomic on one file system; nothing under final_dir existed before
    vectors_path, ids_path = final_dir / "article_vectors.f32", final_dir / "ids.json"
    timing["wall_clock_s"] = round((finished - started).total_seconds(), 3)

    write_once_json(args.records_dir / run_id / "manifest.json", {
        "run_id": run_id,
        "purpose": "retrieval v2, step 2: MedCPT Article Encoder vectors "
                   "(docs/decisions/2026-12-09_retrieval_v2_development.md)",
        "mode": "trial" if args.trial is not None else "all",
        "trial": ({"size": args.trial, "seed": config["trial_seed"],
                   "rule": "random.Random(seed).sample(range(n_passages), size), in corpus order"}
                  if args.trial is not None else None),
        "passage_ids": ids if args.trial is not None else None,
        "passage_ids_sha256": sha256_text("\n".join(ids)),
        "passage_ids_sha256_rule": "sha256 of the ids in row order, joined by \\n (no trailing newline), UTF-8",
        "rows":"row i is the i-th id of ids.json" + ("" if args.trial is not None else ", which is corpus order"),
        "corpus": {"version": corpus_manifest.get("corpus_version"), "n_passages": len(passages),
                   "manifest_sha256": sha256_file(corpus_manifest_path), "passages_sha256": passages_sha},
        "config_file": {"path": rel(CONFIG_PATH), "sha256": sha256_file(CONFIG_PATH)},
        "model": encoder.provenance(),
        "input": "text pair [book, passage text]",
        "batch_size": batch_size,
        "vectors": {"path": rel(vectors_path), **vectors},
        "ids_file": {"path": rel(ids_path), "sha256": ids_sha},
        "completion": f"written into {run_id}{INCOMPLETE_SUFFIX}/, renamed to {run_id}/ after every check passed",
        "verification": verification,
        "timing": timing,
        "estimate_all": estimate,
        "device_check": device_check,
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "git": git,
        "allow_dirty": args.allow_dirty,
        "software": {"python": platform.python_version(), "platform": platform.platform()},
    })
    print(f"{vectors['rows']:,} vectors ({vectors['dim']}-dim) in {timing['encode_s']:.1f} s; "
          f"steady rate {timing['steady_passages_per_s']} passages/s; wall clock {timing['wall_clock_s'] / 60:.1f} min")
    reenc = verification["reencode"]
    print(f"verified: {', '.join(verification['checks'])}; re-encoded {len(reenc['rows'])} rows: min cosine "
          f"{reenc['min_cosine_similarity']}, max |diff| {reenc['max_abs_difference']}")
    if estimate:
        print(f"estimated time for all {len(passages):,} passages: {estimate['minutes']} min")
    if device_check:
        print(f"{encoder.device} vs cpu on {device_check['passages']} passages: max |diff| "
              f"{device_check['max_abs_difference']}, min cosine {device_check['min_cosine_similarity']}")
    print(f"vectors: {rel(final_dir)}/  manifest: {rel(args.records_dir / run_id / 'manifest.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
