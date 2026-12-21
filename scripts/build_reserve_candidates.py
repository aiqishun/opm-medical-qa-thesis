#!/usr/bin/env python3
"""Regenerate the source-training reserve of thesis-v0.1 as a ranked review queue.

The thesis-v0.1 screening is repeated unchanged: the same raw file, the same
question-only terms and the same exposure exclusions (stems of the inherited
candidate lists and of the earlier graph annotations, including option
variants of those stems). The functions of scripts/build_thesis_dataset.py are
reused; that file is not modified.

Only the question, the options and the source split of each record are read.
Every record is reduced to these three fields as soon as its line is parsed,
so no answer field (answer, answer_idx, explanations) is ever accessed.

Two checks must pass before anything is written:
- the source-training partition gives exactly the thesis-v0.1 number of
  reserve candidates (prospective_train_candidates in its manifest);
- the source-test partition gives exactly the thesis-v0.1 test candidate ids.

The training candidates are then ranked with the pilot-selection code
(choose_pilot, seed 20261208) and split into review batches of 100.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import build_thesis_dataset as v01

ROOT = Path(__file__).resolve().parents[1]
VERSION = "thesis-v0.3"
PARENT = "thesis-v0.1"
PARENT_DIR = f"data/versions/{PARENT}"
PARENT_TEST_INPUTS = "inputs/prospective_test_questions.jsonl"
REVIEW_SEED = 20261208
BATCH_SIZE = 100
READ_FIELDS = ("question", "options", "split")
EXPOSURE_FILES = ("annotations/manual_sanity_check_20.csv", "annotations/opm_extraction_gold_20.csv")
SCOPE_RULES = "data/review/thesis-v0.2/scope_rules.md"
DECISION_RECORD = "docs/decisions/2026-12-08_evaluation_extension.md"
OUTPUT = f"data/review/{VERSION}"
CANDIDATES = "reserve_candidates.jsonl"
MANIFEST = "manifest.json"
# Counts that must equal the thesis-v0.1 manifest (the two required checks are
# prospective_train_candidates and the test candidate id set).
PARENT_COUNTS = ("raw_rows", "raw_unique_cases", "raw_original_splits", "raw_repeated_stem_groups",
                 "raw_cross_split_stem_groups", "legacy_source_occurrences", "legacy_unique_candidates",
                 "prospective_test_candidates", "prospective_train_candidates")


class CheckError(v01.DatasetError):
    """The regenerated screening does not reproduce thesis-v0.1."""


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_question_only(path: Path) -> list[dict[str, Any]]:
    """Parse JSONL and keep only question, options and split of each record."""
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise v01.DatasetError(f"{path.name}:{number}: invalid JSON") from exc
        if not isinstance(record, dict):
            raise v01.DatasetError(f"{path.name}:{number}: expected an object")
        rows.append({field: record.get(field) for field in READ_FIELDS})
    return rows


def validate_question(row: dict[str, Any], location: str) -> None:
    """The checks of build_thesis_dataset.validate_mcq without its answer checks."""
    if not isinstance(row.get("question"), str) or not row["question"].strip():
        raise v01.DatasetError(f"{location}: missing question")
    options = row.get("options")
    if (not isinstance(options, dict) or len(options) < 2 or
            any(not isinstance(k, str) or not isinstance(v, str) or not v.strip() for k, v in options.items())):
        raise v01.DatasetError(f"{location}: invalid options")
    if row.get("split") not in {"train", "dev", "test"}:
        raise v01.DatasetError(f"{location}: unknown original split")


def read_inherited(project: Path) -> list[tuple[str, int, dict[str, Any]]]:
    """Every occurrence in the inherited candidate lists, question-only: (file, row index, record)."""
    occurrences = []
    for relative in v01.SOURCES.values():
        for index, row in enumerate(read_question_only(project / relative)):
            validate_question(row, f"{relative}:{index}")
            occurrences.append((relative, index, row))
    return occurrences


def inherited_pool(occurrences: list[tuple[str, int, dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    """The distinct inherited candidates keyed by case id (first occurrence)."""
    pool: dict[str, dict[str, Any]] = {}
    for _, _, row in occurrences:
        pool.setdefault(v01.case_id(row), row)
    return pool


def screen(project: Path, raw_path: Path) -> dict[str, Any]:
    """Repeat the thesis-v0.1 prospective screening from question, options and split only."""
    raw = read_question_only(raw_path)
    raw_index: dict[str, list[int]] = defaultdict(list)
    raw_stems: dict[str, set[str]] = defaultdict(set)
    representatives: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(raw):
        validate_question(row, f"raw:{index}")
        cid = v01.case_id(row)
        raw_index[cid].append(index)
        raw_stems[v01.stem_id(row["question"])].add(cid)
        representatives.setdefault(cid, row)
    split_sets = {cid: {raw[i]["split"] for i in indexes} for cid, indexes in raw_index.items()}
    cross_split_stems = {sid for sid, ids in raw_stems.items()
                         if len(set().union(*(split_sets[cid] for cid in ids))) > 1}

    occurrences = read_inherited(project)
    inherited: set[str] = set()
    for relative, index, row in occurrences:
        cid = v01.case_id(row)
        if cid not in raw_index:
            raise v01.DatasetError(f"{relative}:{index}: cannot trace record to raw source")
        if row["split"] not in split_sets[cid]:
            raise v01.DatasetError(f"{relative}:{index}: original split mismatch")
        inherited.add(cid)
    exposed = {v01.stem_id(representatives[cid]["question"]) for cid in inherited}
    for relative in EXPOSURE_FILES:
        with (project / relative).open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                exposed.add(v01.stem_id(row["question"]))

    prospective: dict[str, list[dict[str, Any]]] = {"train": [], "test": []}
    for cid, row in sorted(representatives.items()):
        sid = v01.stem_id(row["question"])
        if sid in exposed or sid in cross_split_stems:
            continue
        if len(split_sets[cid]) != 1 or row["split"] not in prospective:
            continue
        if v01.question_terms(row):
            prospective[row["split"]].append(row)

    counts = {"raw_rows": len(raw), "raw_unique_cases": len(raw_index),
              "raw_original_splits": dict(sorted(Counter(row["split"] for row in raw).items())),
              "raw_repeated_stem_groups": sum(len(ids) > 1 for ids in raw_stems.values()),
              "raw_cross_split_stem_groups": len(cross_split_stems),
              "legacy_source_occurrences": len(occurrences), "legacy_unique_candidates": len(inherited),
              "exposed_stems": len(exposed),
              "prospective_test_candidates": len(prospective["test"]),
              "prospective_train_candidates": len(prospective["train"])}
    return {"prospective": prospective, "counts": counts}


def check_against_parent(project: Path, result: dict[str, Any]) -> dict[str, Any]:
    """Compare with thesis-v0.1; raise CheckError listing every mismatch."""
    parent = project / PARENT_DIR
    listed = {}
    for line in (parent / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines():
        digest, relative = line.split("  ", 1)
        listed[relative] = digest
    for relative in ("manifest.json", PARENT_TEST_INPUTS):
        if sha256_file(parent / relative) != listed.get(relative):
            raise CheckError(f"{PARENT}/{relative} does not match its MANIFEST.sha256 entry")
    expected = json.loads((parent / "manifest.json").read_text(encoding="utf-8"))["counts"]
    parent_test_ids = {row["id"] for row in v01.read_jsonl(parent / PARENT_TEST_INPUTS)}
    found_test_ids = {v01.case_id(row) for row in result["prospective"]["test"]}
    problems = [f"{key}: thesis-v0.1 has {expected.get(key)!r}, regenerated {result['counts'][key]!r}"
                for key in PARENT_COUNTS if expected.get(key) != result["counts"][key]]
    if found_test_ids != parent_test_ids:
        problems.append(f"test candidate ids differ: {len(parent_test_ids - found_test_ids)} missing, "
                        f"{len(found_test_ids - parent_test_ids)} extra")
    if problems:
        raise CheckError("regenerated screening does not reproduce thesis-v0.1:\n  " + "\n  ".join(problems))
    return {"train_candidates_equal_parent_manifest": {
                "expected": expected["prospective_train_candidates"],
                "regenerated": result["counts"]["prospective_train_candidates"]},
            "test_candidate_ids_equal_parent": {"expected": len(parent_test_ids),
                                                "regenerated": len(found_test_ids), "identical": True},
            "other_counts_equal_parent_manifest": [key for key in PARENT_COUNTS
                                                   if key != "prospective_train_candidates"]}


def batch_of(rank: int) -> int:
    return (rank - 1) // BATCH_SIZE + 1


def rank_candidates(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order by SHA-256 of [seed, id], reusing the pilot-selection code unchanged."""
    ranked = v01.choose_pilot(rows, len(rows), REVIEW_SEED)
    return [{"id": v01.case_id(row), "question": row["question"], "options": row["options"],
             "review_rank": rank, "review_batch": batch_of(rank)} for rank, row in enumerate(ranked, 1)]


def render(project: Path, raw_path: Path) -> tuple[dict[str, str], dict[str, Any]]:
    """Build the output files in memory; nothing is written."""
    result = screen(project, raw_path)
    checks = check_against_parent(project, result)
    candidates = rank_candidates(result["prospective"]["train"])
    candidates_text = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in candidates)

    def source(path: Path, relative: str, role: str, read: list[str]) -> dict[str, Any]:
        return {"path": relative, "role": role, "fields_read": read,
                "bytes": path.stat().st_size, "sha256": sha256_file(path)}

    sources = [source(raw_path, "external_raw/" + raw_path.name, "local_raw_source_not_bundled", list(READ_FIELDS))]
    sources += [source(project / relative, relative, "inherited_processed_candidate_source", list(READ_FIELDS))
                for relative in sorted(v01.SOURCES.values())]
    sources += [source(project / relative, relative, "previous_graph_annotation_exposure", ["question"])
                for relative in EXPOSURE_FILES]
    sources += [source(project / PARENT_DIR / relative, f"{PARENT_DIR}/{relative}", "parent_version_check",
                       ["counts"] if relative == "manifest.json" else ["id"])
                for relative in ("manifest.json", PARENT_TEST_INPUTS)]
    batches = Counter(row["review_batch"] for row in candidates)
    manifest = {
        "version": VERSION,
        "stage": "reserve_candidates_pending_review",
        "parent_version": PARENT,
        "decision_record": DECISION_RECORD,
        "build_script_sha256": sha256_file(Path(__file__)),
        "shared_code_sha256": {"scripts/build_thesis_dataset.py": sha256_file(Path(v01.__file__)),
                               "scripts/prepare_medqa.py": sha256_file(Path(v01.__file__).with_name("prepare_medqa.py"))},
        "sources": sources,
        "fields_read_from_raw_records": list(READ_FIELDS),
        "candidate_screening_fields": ["question"],
        "question_only_screening_terms": list(v01.TERMS),
        "source_partition": "train",
        "source_partition_counts": {"train": len(candidates)},
        "review_order": {"seed": REVIEW_SEED,
                         "method": "ascending SHA-256 of the compact JSON array [seed, id]",
                         "code": "scripts/build_thesis_dataset.py: choose_pilot (unchanged)",
                         "batch_size": BATCH_SIZE,
                         "batch_sizes": {str(batch): batches[batch] for batch in sorted(batches)}},
        "scope_rules": {"path": SCOPE_RULES, "sha256": sha256_file(project / SCOPE_RULES)},
        "counts": result["counts"],
        "checks": checks,
        "files": {CANDIDATES: hashlib.sha256(candidates_text.encode("utf-8")).hexdigest()},
        "agent_input_fields": ["id", "question", "options"],
        "notes": [
            "Every raw and inherited record is reduced to question, options and split when parsed; no answer field is read.",
            "Screening reads the question stem only, with the thesis-v0.1 terms and exclusions.",
            "Every reserve candidate comes from the source training partition.",
            "review_rank and review_batch fix the review order; they do not depend on any label, answer or model output.",
        ],
    }
    manifest_text = json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    return {CANDIDATES: candidates_text, MANIFEST: manifest_text}, manifest


def build(project: Path, raw_path: Path, output: Path, *, check: bool = False) -> dict[str, Any]:
    files, manifest = render(project, raw_path)
    if check:
        differing = [name for name, text in files.items()
                     if not (output / name).is_file() or (output / name).read_text(encoding="utf-8") != text]
        if differing:
            raise CheckError(f"committed files differ from a rebuild: {', '.join(differing)}")
        return manifest
    existing = [name for name in files if (output / name).exists()]
    if existing:
        raise v01.DatasetError(f"refusing to overwrite {', '.join(existing)} in {output}")
    output.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (output / name).write_text(text, encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--raw-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / OUTPUT)
    parser.add_argument("--check", action="store_true", help="rebuild in memory and compare with the committed files")
    args = parser.parse_args()
    try:
        manifest = build(args.project_root.resolve(), args.raw_source.resolve(), args.output.resolve(),
                         check=args.check)
    except (v01.DatasetError, OSError) as exc:
        sys.exit(f"Reserve candidates failed: {exc}")
    print(json.dumps({"counts": manifest["counts"], "checks": manifest["checks"],
                      "batch_sizes": manifest["review_order"]["batch_sizes"],
                      "check_only": args.check}, indent=2))


if __name__ == "__main__":
    main()
