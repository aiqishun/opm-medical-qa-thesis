#!/usr/bin/env python3
"""Experiment 2: copy the selected variant's E_q of an evaluation split into the repository.

    python3 scripts/copy_selected_retrieval.py --split test --from <output root of retrieve_evidence_v2.py>

Decided in docs/decisions/2026-12-21_experiment2.md (decision 8 and proposal 4).
On an evaluation split, ``scripts/retrieve_evidence_v2.py`` writes its 12
variants to a directory outside the repository. This script copies only the
directory of ``kc30-noorig-concept`` (``manifest.json`` and ``<split>.jsonl``:
passage ids, scores and ranks, no text), byte for byte, to

    experiments/retrieval/<corpus>__hybrid-v2-kc30-noorig-concept_k10__<split>/

where the v2 runs read it with ``--retrieval-dir``. It reads nothing of the
other 11 variants. It refuses unless the source is a complete retrieval of
exactly the current question file and passage file, made from a clean working
tree at a git tag, and unless the destination does not exist yet.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from evidence import hybrid, relevance  # noqa: E402
from evidence.medcpt import INCOMPLETE_SUFFIX  # noqa: E402
from experiment import inputs as data  # noqa: E402
from experiment.records import sha256_file  # noqa: E402


def source_problem(source: Path, split: str, question_path: Path, passages: Path, top_k: int) -> str | None:
    """Why ``source`` cannot be copied (None if it can)."""
    if source.name.endswith(INCOMPLETE_SUFFIX) or not source.is_dir():
        return f"{source} is not a complete retrieval directory"
    files = sorted(p.name for p in source.iterdir())
    if files != sorted(["manifest.json", f"{split}.jsonl"]):
        return f"{source} holds {files}, not manifest.json and {split}.jsonl only"
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("variant", {}).get("name") != relevance.SELECTED_VARIANT:
        return f"{source} is not the variant {relevance.SELECTED_VARIANT}"
    if manifest.get("records") != {"path": f"{split}.jsonl", "sha256": sha256_file(source / f"{split}.jsonl")}:
        return f"{source}/{split}.jsonl does not match its manifest"
    if manifest.get("question_files", {}).get(split, {}).get("sha256") != sha256_file(question_path):
        return f"{source} was not retrieved for the current {split} question file"
    corpus_manifest = json.loads((passages.parent / "manifest.json").read_text(encoding="utf-8"))
    if not manifest.get("corpus_passages_sha256") or \
            manifest["corpus_passages_sha256"] != sha256_file(passages) or \
            manifest["corpus_passages_sha256"] != corpus_manifest.get("passages_sha256"):
        return f"{source} was retrieved from another passage file"
    git = manifest.get("git", {})
    if git.get("dirty") is not False or not git.get("tag"):
        return f"{source} was not made from a clean working tree at a git tag"
    question_ids = [q.id for q in data.load_questions(question_path)]
    try:
        relevance.load_retrieval(relevance.SELECTED_VARIANT, source, split, question_ids, top_k)
    except ValueError as exc:
        return str(exc)
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", required=True, choices=sorted(data.HELD_OUT_SPLITS))
    parser.add_argument("--from", dest="source_root", type=Path, required=True,
                        help="the --output-root of retrieve_evidence_v2.py")
    parser.add_argument("--passages", type=Path, default=data.CORPUS_PASSAGES)
    parser.add_argument("--retrieval-root", type=Path, default=relevance.RETRIEVAL_ROOT)
    args = parser.parse_args(argv)

    corpus_version = json.loads((args.passages.parent / "manifest.json").read_text(encoding="utf-8"))["corpus_version"]
    top_k = hybrid.load_config(relevance.HYBRID_CONFIG)["top_k"]
    source = args.source_root / f"{corpus_version}__hybrid-v2-{relevance.SELECTED_VARIANT}_k{top_k}"
    target = args.retrieval_root / relevance.selected_dir_name(corpus_version, args.split, top_k)
    work = target.with_name(target.name + INCOMPLETE_SUFFIX)
    if target.exists() or work.exists():
        print(f"error: {target} exists; it is written once", file=sys.stderr)
        return 2
    problem = source_problem(source, args.split, data.question_file(args.split), args.passages, top_k)
    if problem:
        print(f"error: {problem}", file=sys.stderr)
        return 2
    work.mkdir(parents=True)
    for name in ("manifest.json", f"{args.split}.jsonl"):
        shutil.copyfile(source / name, work / name)
        if sha256_file(work / name) != sha256_file(source / name):
            print(f"error: the copy of {name} differs from its source; {work} is left incomplete", file=sys.stderr)
            return 2
    work.rename(target)
    print(f"copied {source.name} ({args.split}) to {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
