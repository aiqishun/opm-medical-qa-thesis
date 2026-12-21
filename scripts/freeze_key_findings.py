#!/usr/bin/env python3
"""Apply an author's manual edits and freeze a reviewed key-finding draft.

    python scripts/freeze_key_findings.py <draft dir> <edits.json> data/judge/key_findings/v1
    python scripts/freeze_key_findings.py <extension draft dir> <edits.json> data/judge/key_findings/v1.1 \\
        --base data/judge/key_findings/v1

Without ``--base`` the draft must cover the pilot and evaluation splits. With
``--base`` it must cover the extension split only; the questions of the base
version are copied unchanged, and the base files are only read (their hashes
are checked against the base manifest). An optional ``review_note`` in the edits
file is recorded in the manifest. Reference answers are never read.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from judge_key_findings import MAX_FINDINGS
from evidence_graph.grounding import quote_in_stem
from experiment import inputs as data
from experiment.records import sha256_file, write_once_json


def finding_number(finding_id: str) -> int:
    if not re.fullmatch(r"k[1-9][0-9]*", finding_id):
        raise ValueError(f"invalid finding id: {finding_id}")
    return int(finding_id[1:])


def apply_edits(draft: dict[str, Any], edits: list[dict[str, Any]],
                questions: dict[str, tuple[str, str]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    source = draft["questions"]
    if set(source) != set(questions):
        raise ValueError("the draft does not cover the recorded question files exactly")

    reviewed = {}
    next_number = {}
    for qid, original in source.items():
        split, stem = questions[qid]
        findings = original["findings"]
        if original["split"] != split or not original["valid"]:
            raise ValueError(f"{qid}: invalid draft result or wrong split")
        # The automatic extraction is still capped, even if manual edits would remove excess findings.
        if len(findings) > MAX_FINDINGS or original.get("over_limit"):
            raise ValueError(f"{qid}: automatic extraction exceeds {MAX_FINDINGS} findings")
        by_id = {f["id"]: f for f in findings}
        if len(by_id) != len(findings):
            raise ValueError(f"{qid}: duplicate draft finding ids")
        for f in findings:
            if not f["quote_verbatim"] or not quote_in_stem(f["question_quote"], stem):
                raise ValueError(f"{qid}/{f['id']}: draft quote does not match the stem")
        next_number[qid] = max((finding_number(fid) for fid in by_id), default=0) + 1
        reviewed[qid] = by_id

    audit = []
    seen = set()
    for edit in edits:
        qid, fid, action = edit["question_id"], edit["id"], edit["action"]
        if (qid, fid) in seen or not edit["reason"].strip():
            raise ValueError(f"{qid}/{fid}: duplicate manual edit or missing reason")
        seen.add((qid, fid))
        by_id = reviewed[qid]
        if action == "delete":
            finding = by_id.pop(fid)
        elif action == "add":
            if finding_number(fid) != next_number[qid]:
                raise ValueError(f"{qid}/{fid}: expected appended id k{next_number[qid]}")
            quote = edit["question_quote"]
            stem = questions[qid][1]
            if quote not in stem or not quote_in_stem(quote, stem):
                raise ValueError(f"{qid}/{fid}: manual quote is not verbatim in the stem")
            finding = {"id": fid, "finding": edit["finding"], "question_quote": quote, "quote_verbatim": True}
            by_id[fid] = finding
            next_number[qid] += 1
        else:
            raise ValueError(f"{qid}/{fid}: unknown manual action {action!r}")
        audit.append({"question_id": qid, "id": fid, "action": action, "reason": edit["reason"], "entry": finding})

    frozen = {}
    for qid, by_id in reviewed.items():
        entry = {k: v for k, v in source[qid].items() if k != "over_limit"}
        entry["findings"] = list(by_id.values())
        # Only reviewed manual additions may take an otherwise valid draft over the cap.
        if len(by_id) > MAX_FINDINGS:
            entry["manual_limit_exception"] = True
        frozen[qid] = entry
    return frozen, audit


def load_recorded_questions(question_files: dict[str, dict[str, str]]) -> dict[str, tuple[str, str]]:
    """Question id -> (split, stem), read from the question files a manifest records (hashes checked)."""
    questions = {}
    for split, file in question_files.items():
        question_file = data.question_file(split)
        if file["path"] != str(question_file.relative_to(data.ROOT)) or file["sha256"] != sha256_file(question_file):
            raise ValueError(f"{split}: question file does not match the recorded manifest")
        for question in data.load_questions(question_file):
            if question.id in questions:
                raise ValueError(f"duplicate question id: {question.id}")
            questions[question.id] = (split, question.question)
    return questions


def load_base(directory: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Questions, manifest and provenance of an earlier frozen version, which must be intact."""
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    for name, digest in manifest["files"].items():
        if sha256_file(directory / name) != digest:
            raise ValueError(f"{directory / name}: does not match the base manifest")
    content = json.loads((directory / "key_findings.json").read_text(encoding="utf-8"))
    if content["status"] != "frozen" or manifest["status"] != "frozen" or content["version"] != manifest["version"]:
        raise ValueError("the base version is not frozen")
    recorded = load_recorded_questions(manifest["question_files"])
    if {qid: q["split"] for qid, q in content["questions"].items()} != {qid: s for qid, (s, _) in recorded.items()}:
        raise ValueError("the base version does not cover its recorded question files exactly")
    origin = {"version": content["version"], "review_date": content["review_date"], "questions": len(content["questions"]),
              "findings": sum(len(q["findings"]) for q in content["questions"].values()),
              "files": {name: sha256_file(directory / name) for name in (*manifest["files"], "manifest.json")}}
    return content["questions"], manifest, origin


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("draft", type=Path)
    parser.add_argument("edits", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", type=Path, help="frozen version whose questions are copied unchanged")
    args = parser.parse_args()

    draft_file, metadata_file = (args.draft / name for name in ("key_findings.json", "manifest.json"))
    draft, metadata, manual = (json.loads(p.read_text(encoding="utf-8"))
                               for p in (draft_file, metadata_file, args.edits))
    if draft["run_id"] != metadata["run_id"] or not draft["status"].startswith("draft"):
        raise ValueError("draft data and manifest do not describe the same draft")
    expected = set(data.EXT_SPLITS) if args.base else set(data.SPLIT_FILES) - data.EXT_SPLITS
    if set(metadata["question_files"]) != expected:
        raise ValueError(f"the draft must cover exactly these splits: {', '.join(sorted(expected))}")
    reviewed, audit = apply_edits(draft, manual["edits"], load_recorded_questions(metadata["question_files"]))
    question_files, extra = metadata["question_files"], {}
    if args.base:
        base_questions, base_manifest, origin = load_base(args.base)
        if set(base_questions) & set(reviewed) or set(base_manifest["question_files"]) & set(question_files):
            raise ValueError("the draft and the base version overlap")
        question_files = {**base_manifest["question_files"], **question_files}
        extra["base"] = origin
        extra["reviewed_in_this_version"] = {
            "questions": len(reviewed), "findings_in_draft": sum(len(q["findings"]) for q in draft["questions"].values()),
            "deleted": sum(e["action"] == "delete" for e in audit), "added": sum(e["action"] == "add" for e in audit),
            "findings": sum(len(q["findings"]) for q in reviewed.values()),
            "without_findings": sorted(qid for qid, q in reviewed.items() if not q["findings"])}
        reviewed = {**base_questions, **reviewed}
    if manual.get("review_note"):
        extra["review_note"] = manual["review_note"]
    version = args.output.name
    review = {"review_date": manual["review_date"], "reviewer": manual["reviewer"]}
    args.output.mkdir(parents=True, exist_ok=False)
    findings_path = args.output / "key_findings.json"
    edits_path = args.output / "manual_edits.json"
    write_once_json(findings_path, {"version": version, "status": "frozen", "source_run_id": draft["run_id"],
                                    **review, **({"base_version": extra["base"]["version"]} if args.base else {}),
                                    "questions": reviewed})
    write_once_json(edits_path, {**review, "source_run_id": draft["run_id"], "edits": audit})
    write_once_json(args.output / "manifest.json", {
        "version": version, "status": "frozen", **review, "source_run_id": draft["run_id"],
        "source_files": {p.name: sha256_file(p) for p in (draft_file, metadata_file)},
        "question_files": question_files,
        "files": {p.name: sha256_file(p) for p in (findings_path, edits_path)},
        "automatic_limit": MAX_FINDINGS,
        "manual_limit_exceptions": {qid: len(q["findings"]) for qid, q in reviewed.items()
                                    if q.get("manual_limit_exception")},
        **extra,
    })
    print(f"{version}: {len(reviewed)} questions, {sum(len(q['findings']) for q in reviewed.values())} findings, "
          f"{len(audit)} edits. SHA-256 of key_findings.json: {sha256_file(findings_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
