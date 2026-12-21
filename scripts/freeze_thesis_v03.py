#!/usr/bin/env python3
"""Freeze thesis-v0.3: the 28 thesis-v0.2 test questions plus the reviewed reserve questions.

Inputs:
- the frozen parent version data/versions/thesis-v0.2 (checked against its
  MANIFEST.sha256);
- the reserve review in data/review/thesis-v0.3: candidates, flags, the
  author's decisions, the draft agreement counts and the stopping point;
- the local raw MedQA file pinned in the reserve manifest.

Only the batches up to the recorded stopping point are used. The freeze
refuses to run if a batch up to the stopping point is missing or incomplete,
if a decision is unclear or invalid, if decisions exist beyond the stopping
point, or if any input differs from its recorded checksum.

This is the only step that reads reference answers of the new questions. They
are read from the raw file for the included ids only and written only to
evaluator_only/. The 28 original questions and their answers are copied
byte-for-byte from thesis-v0.2.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import build_thesis_dataset as v01
import reserve_review as rr

ROOT = Path(__file__).resolve().parents[1]
VERSION = "thesis-v0.3"
PARENT = "thesis-v0.2"
INPUT_FIELDS = ("id", "options", "question")
ANSWER_FIELDS = ("answer", "answer_idx", "id", "original_split")
ORIGINAL_INPUTS = "inputs/test_questions.jsonl"
ORIGINAL_ANSWERS = "evaluator_only/test_answers.jsonl"
CARRIED = (
    ORIGINAL_INPUTS,
    ORIGINAL_ANSWERS,
    "inputs/pilot_questions.jsonl",
    "inputs/reviewed_train_questions.jsonl",
    "evaluator_only/pilot_gold.jsonl",
    "evaluator_only/reviewed_train_gold.jsonl",
)
REVIEW_COPIES = (rr.DECISIONS, rr.AGREEMENT, rr.STOP)
NEAR_DUPLICATE_REASONS = ("near_duplicate", "near_duplicate_across_source_splits")


class FreezeError(ValueError):
    """A review decision, the stopping point or a checksum does not allow freezing."""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def listed_checksums(version_dir: Path) -> dict[str, str]:
    listed = {}
    for line in (version_dir / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines():
        digest, relative = line.split("  ", 1)
        listed[relative] = digest
    return listed


def verify_parent(parent: Path) -> None:
    for relative, digest in listed_checksums(parent).items():
        if sha256(parent / relative) != digest:
            raise FreezeError(f"parent checksum mismatch: {relative}")


def jsonl_text(rows: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)


def load_review(review: Path) -> dict[str, Any]:
    """Reserve candidates, flags, decisions, agreement and stopping point, all checked."""
    manifest = json.loads((review / rr.MANIFEST).read_text(encoding="utf-8"))
    if sha256(review / rr.CANDIDATES) != manifest["files"][rr.CANDIDATES]:
        raise FreezeError(f"{rr.CANDIDATES} does not match {rr.MANIFEST}")
    flags_manifest = json.loads((review / rr.FLAGS_MANIFEST).read_text(encoding="utf-8"))
    if sha256(review / rr.FLAGS) != flags_manifest["files"][rr.FLAGS]:
        raise FreezeError(f"{rr.FLAGS} does not match {rr.FLAGS_MANIFEST}")
    for name in REVIEW_COPIES:
        if not (review / name).is_file():
            raise FreezeError(f"{name} is missing" + (" (record the stopping point with reserve_review.py "
                                                      "record-stop)" if name == rr.STOP else ""))
    with (review / rr.DECISIONS).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != rr.DECISION_COLUMNS:
            raise FreezeError(f"{rr.DECISIONS} has unexpected columns")
        decisions = list(reader)
    with (review / rr.FLAGS).open(encoding="utf-8", newline="") as handle:
        flags = {row["id"]: row for row in csv.DictReader(handle)}
    return {"manifest": manifest, "flags_manifest": flags_manifest,
            "candidates": v01.read_jsonl(review / rr.CANDIDATES), "flags": flags, "decisions": decisions,
            "agreement": json.loads((review / rr.AGREEMENT).read_text(encoding="utf-8")),
            "stop": json.loads((review / rr.STOP).read_text(encoding="utf-8"))}


def select(data: dict[str, Any], parent_quarantine: set[str]) -> dict[str, Any]:
    """Apply the stopping point and validate every decision; return the included candidates."""
    stop = data["stop"]
    last = stop.get("stop_after_batch")
    if not isinstance(last, int) or last < rr.MIN_BATCHES:
        raise FreezeError(f"the stopping point must be after batch {rr.MIN_BATCHES} or later")
    batches = list(range(1, last + 1))
    if stop.get("completed_batches") != batches:
        raise FreezeError("stopping_point.json does not list batches 1 to its stopping point")
    candidates = {row["id"]: row for row in data["candidates"]}
    in_scope = [row for row in data["candidates"] if row["review_batch"] <= last]
    if not in_scope or max(row["review_batch"] for row in data["candidates"]) < last:
        raise FreezeError(f"batch {last} does not exist")
    decisions = data["decisions"]
    ids = [row["id"] for row in decisions]
    if len(ids) != len(set(ids)):
        raise FreezeError("duplicate ids in the decisions")
    unknown = [cid for cid in ids if cid not in candidates]
    if unknown:
        raise FreezeError(f"{len(unknown)} decision(s) for ids that are not reserve candidates")
    beyond = sorted({candidates[cid]["review_batch"] for cid in ids} - set(batches))
    if beyond:
        raise FreezeError(f"decisions exist for batch(es) {beyond} beyond the stopping point")
    decided = set(ids)
    missing = Counter(row["review_batch"] for row in in_scope if row["id"] not in decided)
    if missing:
        raise FreezeError("batches not completely imported: "
                          + ", ".join(f"batch {b} ({n} missing)" for b, n in sorted(missing.items())))
    if data["agreement"].get("completed_batches") != batches:
        raise FreezeError(f"{rr.AGREEMENT} does not cover exactly batches 1-{last}; run reserve_review.py agreement")

    problems = []
    for row in decisions:
        candidate, flag = candidates[row["id"]], data["flags"][row["id"]]
        where = f"rank {candidate['review_rank']} ({row['id'][:15]})"
        auto = rr.is_auto(flag)
        if (row["labeling_note"] == rr.AUTO_NOTE) != auto:
            problems.append(f"{where}: automatic exclusion does not match the flags")
        if (row["review_rank"], row["review_batch"], row["review_number"]) != (
                str(candidate["review_rank"]), str(candidate["review_batch"]), str(candidate["review_rank"])):
            problems.append(f"{where}: review_rank, review_batch or review_number differs from the candidates")
        if not row["reviewer"].strip() or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", row["review_date"]):
            problems.append(f"{where}: reviewer or review_date missing")
        final = {field: row[field] for field in rr.FINAL_FIELDS}
        problems += [f"{where}: {p}" for p in rr.decision_problems(final, candidate["options"], auto)]
    if problems:
        raise FreezeError(f"{len(problems)} invalid decision(s):\n  " + "\n  ".join(problems))

    included = sorted((candidates[row["id"]] for row in decisions if row["include_for_evaluation"] == "yes"),
                      key=lambda c: c["review_rank"])
    duplicates = {row["id"] for row in decisions if row["exclusion_reason"] in NEAR_DUPLICATE_REASONS}
    quarantine = parent_quarantine | duplicates
    leaked = quarantine & {c["id"] for c in included}
    if leaked:
        raise FreezeError(f"{len(leaked)} included item(s) are quarantined")
    return {"last": last, "batches": batches, "included": included, "decisions": decisions,
            "quarantine": quarantine, "new_quarantine": sorted(duplicates - parent_quarantine)}


def read_answers(raw_path: Path, included: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Answer references of the included ids only, checked against the raw record."""
    wanted = {row["id"]: row for row in included}
    found: dict[str, dict[str, Any]] = {}
    for number, line in enumerate(raw_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        cid = v01.case_id(record)
        if cid not in wanted:
            continue
        v01.validate_mcq(record, f"raw:{number}")
        if record["split"] != "train":
            raise FreezeError(f"raw:{number}: an extension question must come from the source training partition")
        if record["question"] != wanted[cid]["question"] or record["options"] != wanted[cid]["options"]:
            raise FreezeError(f"raw:{number}: question or options differ from the reserve candidate")
        if cid in found:
            raise FreezeError(f"raw:{number}: the same question appears twice in the raw file")
        found[cid] = {"id": cid, "answer_idx": record["answer_idx"], "answer": record["answer"],
                      "original_split": record["split"]}
    missing = [cid for cid in wanted if cid not in found]
    if missing:
        raise FreezeError(f"{len(missing)} included id(s) not found in the raw file")
    return [found[row["id"]] for row in included]


def freeze(parent: Path, review: Path, raw_path: Path, output: Path, *, frozen_on: str) -> dict[str, Any]:
    if output.exists():
        raise FreezeError(f"{output} already exists; dataset versions are immutable")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", frozen_on):
        raise FreezeError("--frozen-on must be YYYY-MM-DD")
    verify_parent(parent)
    parent_listing = listed_checksums(parent)
    for relative in CARRIED:
        if relative not in parent_listing:
            raise FreezeError(f"{PARENT} does not list {relative}")
    data = load_review(review)
    if sha256(parent / "review/scope_rules.md") != data["manifest"]["scope_rules"]["sha256"]:
        raise FreezeError("the scope rules of the parent differ from those used for the reserve review")
    raw_source = next((s for s in data["manifest"]["sources"] if s["role"] == "local_raw_source_not_bundled"), None)
    if raw_source is None or sha256(raw_path) != raw_source["sha256"]:
        raise FreezeError("the raw file differs from the one pinned in the reserve manifest")
    parent_manifest = json.loads((parent / "manifest.json").read_text(encoding="utf-8"))
    original_ids = [row["id"] for row in v01.read_jsonl(parent / ORIGINAL_INPUTS)]
    if parent_manifest.get("evaluation_ids") != original_ids:
        raise FreezeError("the parent manifest's evaluation ids differ from its test inputs")
    parent_quarantine = set(json.loads((parent / "quarantine/never_evaluate_ids.json").read_text(encoding="utf-8")))
    chosen = select(data, parent_quarantine)
    included = chosen["included"]
    overlap = set(original_ids) & {row["id"] for row in included}
    if overlap:
        raise FreezeError("an extension question is already in the thesis-v0.2 test set")
    answers = read_answers(raw_path, included)

    ext_inputs = jsonl_text([{key: row[key] for key in INPUT_FIELDS} for row in included])
    ext_answers = jsonl_text([{key: row[key] for key in ANSWER_FIELDS} for row in answers])
    original_inputs = (parent / ORIGINAL_INPUTS).read_text(encoding="utf-8")
    original_answers = (parent / ORIGINAL_ANSWERS).read_text(encoding="utf-8")
    decisions = chosen["decisions"]
    excluded = Counter(row["exclusion_reason"] for row in decisions if row["include_for_evaluation"] == "no")
    counts = {
        "original_test_questions": len(original_ids),
        "extension_questions": len(included),
        "all_test_questions": len(original_ids) + len(included),
        "source_partitions": {"test": len(original_ids), "train": len(included)},
        "reserve_candidates": len(data["candidates"]),
        "review_batches_completed": len(chosen["batches"]),
        "reserve_reviewed": len(decisions),
        "reserve_in_scope": sum(row["is_cardiology"] == "yes" for row in decisions),
        "reserve_excluded": dict(sorted(excluded.items())),
        "never_evaluate_ids": len(chosen["quarantine"]),
    }
    review_sha = {name: sha256(review / name) for name in REVIEW_COPIES}
    manifest = {
        "dataset_version": VERSION,
        "parent_version": PARENT,
        "parent_manifest_sha256": sha256(parent / "manifest.json"),
        "status": "evaluation_set_frozen",
        "test_frozen": True,
        "frozen_on": frozen_on,
        "agent_input_fields": list(INPUT_FIELDS),
        "freeze_script_sha256": sha256(Path(__file__)),
        "review_tool_sha256": sha256(Path(rr.__file__)),
        "decision_record": rr.DECISION_RECORD,
        "reserve_review_files": {
            **{name: sha256(review / name) for name in (rr.MANIFEST, rr.CANDIDATES, rr.FLAGS_MANIFEST, rr.FLAGS)},
            **review_sha},
        "raw_source_sha256": raw_source["sha256"],
        "stopping_point": data["stop"],
        "counts": counts,
        "evaluation_ids": {"original": original_ids, "extension": [row["id"] for row in included]},
        "new_never_evaluate_ids": chosen["new_quarantine"],
        "notes": [
            "inputs/test_questions.jsonl and evaluator_only/test_answers.jsonl are byte-identical to thesis-v0.2; "
            "results on these 28 questions are reported unchanged as Experiment 1.",
            "Extension questions come from the source training partition (reserve). They were screened from the "
            "question stem only and reviewed with the question and options only.",
            "The review order was fixed in advance (seed 20261208); review stopped at the recorded batch boundary "
            "before any model was run on the extension questions.",
            "Labels were drafted by ChatGPT, Gemini and Claude under the final scope rules and decided by the "
            "author; reserve items quarantined in thesis-v0.2 were excluded automatically.",
            "Reference answers of the extension questions were read only by this freeze script.",
            "The decision to extend was made after the results on the 28 test questions were known; selection did "
            "not depend on any system output.",
            "Development files are carried over unchanged from the parent version.",
            "Records listed in quarantine/never_evaluate_ids.json must not enter any evaluation set.",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".thesis-freeze-", dir=output.parent) as temporary:
        target = Path(temporary) / VERSION
        target.mkdir()

        def write(relative: str, text: str) -> None:
            path = target / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")

        for relative in CARRIED:
            (target / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(parent / relative, target / relative)
        write("inputs/test_ext_questions.jsonl", ext_inputs)
        write("inputs/test_all_questions.jsonl", original_inputs + ext_inputs)
        write("evaluator_only/test_ext_answers.jsonl", ext_answers)
        write("evaluator_only/test_all_answers.jsonl", original_answers + ext_answers)
        (target / "review").mkdir()
        shutil.copyfile(parent / "review/scope_rules.md", target / "review/scope_rules.md")
        for name in REVIEW_COPIES:
            shutil.copyfile(review / name, target / "review" / name)
        write("quarantine/never_evaluate_ids.json", json.dumps(sorted(chosen["quarantine"]), indent=2) + "\n")
        write("manifest.json", json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
        write("README.md", data_card(counts, frozen_on, chosen["last"]))
        for relative in (ORIGINAL_INPUTS, ORIGINAL_ANSWERS):
            if sha256(target / relative) != parent_listing[relative]:
                raise FreezeError(f"{relative} is not byte-identical to {PARENT}")
        listing = [sha256(path) + "  " + path.relative_to(target).as_posix()
                   for path in sorted(target.rglob("*")) if path.is_file()]
        write("MANIFEST.sha256", "\n".join(listing) + "\n")
        target.rename(output)
    return manifest


def data_card(counts: dict[str, Any], frozen_on: str, last: int) -> str:
    excluded = "\n".join(f"| Reserve excluded: {reason.replace('_', ' ')} | {n} |"
                         for reason, n in counts["reserve_excluded"].items())
    return f"""# Thesis dataset — {VERSION}

Status: **evaluation set frozen on {frozen_on}**. Parent version: `{PARENT}`.

| Item | Count |
| --- | ---: |
| Original test questions (thesis-v0.2, source test partition) | {counts['original_test_questions']} |
| Extension questions (reserve, source training partition) | {counts['extension_questions']} |
| All test questions | {counts['all_test_questions']} |
| Reserve candidates | {counts['reserve_candidates']} |
| Review batches completed (stopping point: after batch {last}) | {counts['review_batches_completed']} |
| Reserve candidates reviewed | {counts['reserve_reviewed']} |
| Reserve candidates in scope | {counts['reserve_in_scope']} |
{excluded}
| Never-evaluate ids | {counts['never_evaluate_ids']} |

## Files

- `inputs/test_questions.jsonl`: the 28 thesis-v0.2 questions, byte-identical. Results on them are reported unchanged as Experiment 1.
- `inputs/test_ext_questions.jsonl`: the extension questions, in review order. Each record has only `id`, `question`, `options`.
- `inputs/test_all_questions.jsonl`: the 28 questions followed by the extension questions.
- `evaluator_only/test_answers.jsonl`, `test_ext_answers.jsonl`, `test_all_answers.jsonl`: reference answers and each question's source partition (`original_split`). For scoring only. Never pass to an agent or index for retrieval.
- `inputs/pilot_questions.jsonl`, `inputs/reviewed_train_questions.jsonl` and their `evaluator_only/` references: unchanged development files.
- `review/`: the scope rules (identical to thesis-v0.2), every reserve decision with its reason, the LLM draft agreement counts and the stopping point.
- `quarantine/never_evaluate_ids.json`: records that must not enter any evaluation set (thesis-v0.2 list plus reserve near duplicates).

## Rules of use

1. Run the extension questions with the frozen configuration `thesis-test-v1`; score them with automatic metrics only.
2. Report the extension questions separately, combined with the 28 original questions, and by source partition.
3. Report every test item, including abstentions and invalid outputs.
4. Do not change this version. Any later change to the evaluation set creates a new version.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parent", type=Path, default=ROOT / "data/versions" / PARENT)
    parser.add_argument("--review", type=Path, default=ROOT / rr.REVIEW)
    parser.add_argument("--raw-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "data/versions" / VERSION)
    parser.add_argument("--frozen-on", required=True, help="freeze date, YYYY-MM-DD (recorded in the manifest)")
    args = parser.parse_args()
    try:
        manifest = freeze(args.parent, args.review, args.raw_source, args.output, frozen_on=args.frozen_on)
    except (FreezeError, v01.DatasetError, OSError, KeyError) as exc:
        sys.exit(f"Freeze failed: {exc}")
    print(json.dumps(manifest["counts"], indent=2))


if __name__ == "__main__":
    main()
