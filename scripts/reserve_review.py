#!/usr/bin/env python3
"""Review tooling for the thesis-v0.3 reserve candidates.

Drafting packages, LLM drafts and adjudication sheets live in a work directory
outside the repository (--work-dir), because LLM drafts may mention answers.
Only the author's final decisions, agreement counts and the stopping point are
written to the repository (data/review/thesis-v0.3/).

Per batch N (two-digit tag bNN):
  make-drafting-packages --batch N   work-dir/packages/bNN_a.md and bNN_b.md
  import-drafts --batch N            validate work-dir/drafts/{chatgpt,gemini,claude}/bNN_{a,b}.csv
  make-adjudication-sheet --batch N  work-dir/adjudication_bNN.xlsx
  import-decisions --batch N         append the filled sheet to reserve_decisions.csv
Across batches:
  agreement                          draft_agreement.json (counts only)
  status                             completed batches and cumulative counts
  record-stop --after-batch N        stopping_point.json, after checking the stopping rule

No command reads an answer field. Free-text fields of drafts and decisions are
never printed; problems are reported by id and field.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
REVIEW = "data/review/thesis-v0.3"
SCOPE_RULES = "data/review/thesis-v0.2/scope_rules.md"
DECISION_RECORD = "docs/decisions/2026-12-08_evaluation_extension.md"
CANDIDATES = "reserve_candidates.jsonl"
FLAGS = "reserve_flags.csv"
FLAGS_MANIFEST = "flags_manifest.json"
MANIFEST = "manifest.json"
DECISIONS = "reserve_decisions.csv"
AGREEMENT = "draft_agreement.json"
STOP = "stopping_point.json"
MODELS = ("chatgpt", "gemini", "claude")
PARTS = ("a", "b")
DRAFT_FIELDS = ("id", "is_cardiology", "include_for_evaluation", "exclusion_reason", "rule_applied", "reason")
DRAFT_LABELS = ("yes", "no", "unclear")
DRAFT_REASONS = ("out_of_scope", "essential_missing_exhibit", "near_duplicate", "source_quality")
FINAL_LABELS = ("yes", "no")
FINAL_REASONS = ("out_of_scope", "essential_missing_exhibit", "near_duplicate",
                 "near_duplicate_across_source_splits", "source_quality", "unresolved_boundary_case")
FINAL_FIELDS = ("is_cardiology", "include_for_evaluation", "exclusion_reason", "rule_applied", "reason_and_evidence")
AGREEMENT_FIELDS = ("include_for_evaluation", "is_cardiology")
DECISION_COLUMNS = ["id", "review_number", "is_cardiology", "include_for_evaluation", "exclusion_reason",
                    "rule_applied", "reason_and_evidence", "reviewer", "review_date", "labeling_note",
                    "review_rank", "review_batch"]
REVIEWER = "SHUN QI"
LLM_NOTE = ("LLM-assisted: labels drafted by ChatGPT, Gemini and Claude under the final scope rules; "
            "final decisions by the author")
# How the reasons of a batch were written, appended to LLM_NOTE (decision record, addendum of 2026-12-20).
REASON_NOTES = {
    1: ("reasons written in Chinese by the author (28 of 100 polished with Gemini 4 Neon in Google Antigravity, "
        "ids in the decision record) and translated into English by Claude Code"),
    2: ("reasons written in Chinese by the author, polished with Gemini 4 Neon in Google Antigravity and "
        "translated into English by Claude Code"),
}
# Batch 1 records revised before they were committed (same addendum); appended to the batch's note.
DECISION_REVISED = (
    "mq_07a3876ab934a263e2522f882831e4c2c25e7de3c30ac73714dc14c35a62f022",  # rank 5
    "mq_f28959c82e9e1be8ce32800e213e02c1738fbd1c513f8b37e91287fd71e20394",  # rank 17
    "mq_42037fd3facc00c5a45602c2989e8c450a88e77c8c7e629eba4815bac0e9e7e6",  # rank 62
)
REASON_REVISED = (
    "mq_febd45a1e2489b67f9ae20e72436c09b33468fc8b42843a1c272ae354ed815a4",  # rank 3
    "mq_9f100dbc26a6c75e5d2b8fa62fc3673d63297e0ae58a064d1740e6f30aa6cd16",  # rank 9
    "mq_87102f9b12e834a6e26f510b22f2096cc4ca7189015a880d45911808f5be11ed",  # rank 34
    "mq_1bf695d6c5c94ec921d95df5cf25074dd7ffafe108caab62995e0628a00e4fd0",  # rank 84
)
RULE_REVISED = (
    "mq_4f8edb54545302e68492c6a1a6c70235fd7e0ff8de6f5b920dd29aac1eeef398",  # rank 80
)
ROW_NOTES = {
    **dict.fromkeys(DECISION_REVISED, "decision and reason revised after Claude (claude.ai) pointed out an "
                    "inconsistency with the scope rules; reason drafted by Claude; accepted by the author"),
    **dict.fromkeys(REASON_REVISED, "reason revised; drafted by Claude (claude.ai) and accepted by the author"),
    **dict.fromkeys(RULE_REVISED, "rule_applied revised after consultation with Claude (claude.ai); "
                    "accepted by the author"),
}
AUTO_NOTE = "Automatic: listed in thesis-v0.2 quarantine/never_evaluate_ids.json; not sent for review"
AUTO_DECISION = {
    "is_cardiology": "not_assessed",
    "include_for_evaluation": "no",
    "exclusion_reason": "near_duplicate_across_source_splits",
    "rule_applied": "Other boundary cases: duplicate",
    "reason_and_evidence": ("Listed in thesis-v0.2 quarantine/never_evaluate_ids.json as the same underlying "
                            "item as a source-test candidate; excluded automatically and not sent for review."),
}
REASON_MAX = 200
OVERLAP_WORDS = 4
MIN_BATCHES = 2
# Rule sections of the frozen scope rules and the short forms accepted in rule_applied.
SECTIONS = {
    "Core rule": ("core",),
    "Cardiovascular pharmacology": ("pharmacology",),
    "Calculations": ("calculation",),
    "Vascular disease": ("vascular",),
    "Pulmonary embolism": (),
    "Secondary neurological injury": ("neurological injury",),
    "Congenital heart disease in syndromes": ("congenital",),
    "Other boundary cases": ("other",),
}
NOT_A_RULE = ("Labeling protocol",)
ALIASES = {name.casefold(): name for name in SECTIONS} | {
    alias: name for name, aliases in SECTIONS.items() for alias in aliases}
FIXED_COLUMNS = ["review_rank", "id", "question", "options", "auto_flags", "agreement", "differs_on",
                 *(f"include_{m}" for m in MODELS), *(f"cardiology_{m}" for m in MODELS),
                 *(f"draft_{m}" for m in MODELS)]
SHEET = "adjudication"


class ReviewError(ValueError):
    """A review input is missing, malformed or would overwrite earlier work."""


# --------------------------------------------------------------------------- helpers

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def tag(batch: int) -> str:
    return f"b{batch:02d}"


def short(cid: str) -> str:
    return cid[:15]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def today_jst() -> str:
    return datetime.now(ZoneInfo("Asia/Tokyo")).date().isoformat()


def check_work_dir(project: Path, work: Path) -> Path:
    work = work.resolve()
    if work == project.resolve() or project.resolve() in work.parents:
        raise ReviewError("--work-dir must be outside the repository")
    return work


def load_candidates(project: Path) -> list[dict[str, Any]]:
    review = project / REVIEW
    manifest = json.loads((review / MANIFEST).read_text(encoding="utf-8"))
    if sha256_file(review / CANDIDATES) != manifest["files"][CANDIDATES]:
        raise ReviewError(f"{CANDIDATES} does not match {MANIFEST}")
    return read_jsonl(review / CANDIDATES)


def load_flags(project: Path) -> dict[str, dict[str, str]]:
    review = project / REVIEW
    manifest = json.loads((review / FLAGS_MANIFEST).read_text(encoding="utf-8"))
    if sha256_file(review / FLAGS) != manifest["files"][FLAGS]:
        raise ReviewError(f"{FLAGS} does not match {FLAGS_MANIFEST}")
    return {row["id"]: row for row in read_csv(review / FLAGS)}


def is_auto(flag: dict[str, str]) -> bool:
    return bool(flag.get("auto_exclusion"))


def labeling_note(cid: str, batch: int, auto: bool) -> str:
    if auto:
        return AUTO_NOTE
    return "; ".join(note for note in (LLM_NOTE, REASON_NOTES.get(batch), ROW_NOTES.get(cid)) if note)


def batch_rows(project: Path, batch: int) -> list[dict[str, Any]]:
    candidates = load_candidates(project)
    batches = sorted({row["review_batch"] for row in candidates})
    if batch not in batches:
        raise ReviewError(f"batch {batch} does not exist (batches {batches[0]}-{batches[-1]})")
    return [row for row in candidates if row["review_batch"] == batch]


def package_parts(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Split a batch in rank order: part a is the first half (rounded up), part b the rest."""
    half = (len(rows) + 1) // 2
    return {"a": rows[:half], "b": rows[half:]}


def load_scope_rules(project: Path) -> str:
    path = project / SCOPE_RULES
    manifest = json.loads((project / REVIEW / MANIFEST).read_text(encoding="utf-8"))
    if sha256_file(path) != manifest["scope_rules"]["sha256"]:
        raise ReviewError(f"{SCOPE_RULES} does not match the sha256 recorded in {REVIEW}/{MANIFEST}")
    text = path.read_text(encoding="utf-8")
    headings = [line[3:].strip() for line in text.splitlines() if line.startswith("## ")]
    if [h for h in headings if h not in NOT_A_RULE] != list(SECTIONS):
        raise ReviewError("the scope rule sections differ from the sections this tool expects")
    return text


def rule_problem(value: str) -> str | None:
    """None if every '; '-separated part starts with a scope-rule section (detail after ':')."""
    parts = [part.strip() for part in value.split(";")]
    if not value.strip() or not all(parts):
        return "is empty or has an empty part"
    if any(part.split(":", 1)[0].strip().casefold() not in ALIASES for part in parts):
        return "does not name a scope-rule section in every part"
    return None


def rule_sections(value: str) -> set[str]:
    return {ALIASES[part.split(":", 1)[0].strip().casefold()] for part in value.split(";")}


def option_overlap(text: str, options: dict[str, str], n: int = OVERLAP_WORDS) -> bool:
    """True if the text repeats n or more consecutive words of any option."""
    words = re.findall(r"\w+", text.casefold())
    grams = {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}
    for option in options.values():
        tokens = re.findall(r"\w+", option.casefold())
        if any(tuple(tokens[i:i + n]) in grams for i in range(len(tokens) - n + 1)):
            return True
    return False


def shown(value: str, limit: int = 30) -> str:
    """A short enumerated value for messages (free-text fields are never shown)."""
    return repr(value if len(value) <= limit else value[:limit] + "...")


# --------------------------------------------------------------------------- drafting packages

def render_package(rules: str, batch: int, part: str, rows: list[dict[str, Any]]) -> str:
    n = len(rows)
    sections = "; ".join(SECTIONS)
    lines = [
        f"# Drafting package {tag(batch)}_{part} (thesis-v0.3 reserve review)",
        "",
        f"Batch {batch}, part {part}: {n} questions.",
        "",
        "## Your task",
        "",
        "Each question below is a multiple-choice question from a medical licensing examination question bank. "
        "We are building a cardiology evaluation set. For each question, decide under the scope rules below "
        "whether it belongs in the set.",
        "",
        "- Judge each question only from its stem and options. Do not answer the question, and do not use or look "
        "up an answer key or explanation.",
        "- Apply the scope rules exactly as written. Do not add rules. If the rules do not settle a case, "
        "use `unclear`.",
        "- Judge each question on its own.",
        "",
        "## Scope rules (verbatim)",
        "",
        "````markdown",
        rules.rstrip("\n"),
        "````",
        "",
        "## Fields",
        "",
        "- `id`: copy the id exactly as given.",
        "- `is_cardiology`: `yes`, `no` or `unclear`. Is the main tested concept cardiovascular under the scope "
        "rules?",
        "- `include_for_evaluation`: `yes`, `no` or `unclear`. Should the question enter the evaluation set? "
        "Besides scope, this accounts for essential missing exhibits, duplicates and source quality.",
        "- `exclusion_reason`: `out_of_scope`, `essential_missing_exhibit`, `near_duplicate`, `source_quality`, "
        "or empty.",
        "  - Fill it in when `include_for_evaluation` is `no`. Leave it empty when it is `yes` or `unclear`.",
        "  - `out_of_scope`: the main tested concept is not cardiovascular.",
        "  - `essential_missing_exhibit`: the question needs an image, figure, tracing or other exhibit that is "
        "neither given nor described in the text.",
        "  - `near_duplicate`: the question is the same underlying item as another question in this package.",
        "  - `source_quality`: the item itself looks defective, for example the options do not fit the question.",
        f"- `rule_applied`: the section of the scope rules that the decision rests on, by its heading: {sections}. "
        "For several sections, separate them with \"; \". A short detail may follow a section after a colon, "
        "for example \"Cardiovascular pharmacology: drug selection\".",
        f"- `reason`: at most {REASON_MAX} characters. Name the tested concept only. Do not state the answer, do not "
        "say which option is correct, and do not copy wording from the options.",
        "",
        "If `include_for_evaluation` is `yes`, then `is_cardiology` is `yes` and `exclusion_reason` is empty.",
        "",
        "## Output format",
        "",
        "Reply with exactly one CSV code block.",
        "",
        "- The first line is the header `" + ",".join(DRAFT_FIELDS) + "`.",
        f"- Then one line per question, in the order given below: {n} lines.",
        "- Write the allowed values exactly as listed, in lowercase.",
        "- Put `rule_applied` and `reason` in double quotes. Inside them, write a double quote as two double "
        "quotes.",
        "",
        "Example of the format only (not one of the questions):",
        "",
        "```csv",
        ",".join(DRAFT_FIELDS),
        'mq_example,no,no,out_of_scope,"Core rule","Tests management of a renal condition; the murmur is '
        'incidental."',
        "```",
        "",
        "## Questions",
    ]
    for number, row in enumerate(rows, 1):
        lines += ["", f"### {number}. {row['id']}", "", row["question"].strip(), ""]
        lines += [f"- {key}. {row['options'][key]}" for key in sorted(row["options"])]
    return "\n".join(lines) + "\n"


def make_drafting_packages(project: Path, work: Path, batch: int) -> list[Path]:
    work = check_work_dir(project, work)
    rules = load_scope_rules(project)
    flags = load_flags(project)
    out = work / "packages"
    paths = {part: out / f"{tag(batch)}_{part}.md" for part in PARTS}
    existing = [p.name for p in paths.values() if p.exists()]
    if existing:
        raise ReviewError(f"refusing to overwrite {', '.join(existing)}")
    out.mkdir(parents=True, exist_ok=True)
    for part, rows in package_parts(batch_rows(project, batch)).items():
        reviewable = [row for row in rows if not is_auto(flags[row["id"]])]
        paths[part].write_text(render_package(rules, batch, part, reviewable), encoding="utf-8")
    return list(paths.values())


def package_ids(project: Path, batch: int) -> dict[str, list[dict[str, Any]]]:
    flags = load_flags(project)
    return {part: [row for row in rows if not is_auto(flags[row["id"]])]
            for part, rows in package_parts(batch_rows(project, batch)).items()}


# --------------------------------------------------------------------------- drafts

def parse_draft(path: Path, rows: list[dict[str, Any]]) -> tuple[dict[str, dict[str, str]], list[str], list[str]]:
    """Parse one saved draft. Returns (drafts by id, problems, warnings); the file is never changed."""
    problems: list[str] = []
    warnings: list[str] = []
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        return {}, ["file is not UTF-8 text"], []
    lines = text.splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    if lines and lines[0].strip().startswith("```"):
        lines.pop(0)
    if lines and lines[-1].strip() == "```":
        lines.pop()
    records = [record for record in csv.reader(io.StringIO("\n".join(lines)), skipinitialspace=True)
               if any(f.strip() for f in record)]
    if not records or [f.strip() for f in records[0]] != list(DRAFT_FIELDS):
        return {}, ["header must be exactly: " + ",".join(DRAFT_FIELDS)], []
    by_id: dict[str, dict[str, str]] = {}
    duplicates = set()
    for number, record in enumerate(records[1:], 2):
        if len(record) != len(DRAFT_FIELDS):
            problems.append(f"record {number}: {len(record)} fields instead of {len(DRAFT_FIELDS)} "
                            "(check the quotes around rule_applied and reason)")
            continue
        row = dict(zip(DRAFT_FIELDS, (field.strip() for field in record)))
        if row["id"] in by_id:
            duplicates.add(row["id"])
        by_id[row["id"]] = row
    expected = {row["id"]: row for row in rows}
    missing = [cid for cid in expected if cid not in by_id]
    extra = sorted(set(by_id) - set(expected))
    if duplicates:
        problems.append(f"duplicate ids: {', '.join(short(c) for c in sorted(duplicates))}")
    if missing:
        problems.append(f"{len(missing)} id(s) of the package missing: {', '.join(short(c) for c in missing[:5])}"
                        + (" ..." if len(missing) > 5 else ""))
    if extra:
        problems.append(f"{len(extra)} id(s) not in the package: {', '.join(shown(c, 20) for c in extra[:5])}")
    for cid, row in by_id.items():
        if cid not in expected:
            continue
        where = short(cid)
        for field in ("is_cardiology", "include_for_evaluation"):
            if row[field] not in DRAFT_LABELS:
                problems.append(f"{where}: {field} {shown(row[field])} is not one of {'/'.join(DRAFT_LABELS)}")
        if row["exclusion_reason"] not in (*DRAFT_REASONS, ""):
            problems.append(f"{where}: exclusion_reason {shown(row['exclusion_reason'])} is not allowed")
        include, reason = row["include_for_evaluation"], row["exclusion_reason"]
        if include == "no" and not reason:
            problems.append(f"{where}: include_for_evaluation is no but exclusion_reason is empty")
        if include in ("yes", "unclear") and reason:
            problems.append(f"{where}: exclusion_reason must be empty when include_for_evaluation is {include}")
        if include == "yes" and row["is_cardiology"] != "yes":
            problems.append(f"{where}: include_for_evaluation is yes but is_cardiology is not yes")
        problem = rule_problem(row["rule_applied"])
        if problem:
            problems.append(f"{where}: rule_applied {problem}")
        if not row["reason"]:
            problems.append(f"{where}: reason is empty")
        elif len(row["reason"]) > REASON_MAX:
            problems.append(f"{where}: reason has {len(row['reason'])} characters (limit {REASON_MAX})")
        if option_overlap(row["reason"], expected[cid]["options"]):
            warnings.append(f"{where}: reason repeats {OVERLAP_WORDS}+ consecutive words of an option "
                            "(may reveal the answer)")
    return by_id, problems, warnings


def agreement_counts(drafts: dict[str, dict[str, dict[str, str]]], ids: list[str]) -> dict[str, Any]:
    """Three-way and pairwise agreement counts on include_for_evaluation and is_cardiology."""
    result: dict[str, Any] = {"items": len(ids)}
    for field in AGREEMENT_FIELDS:
        values = {cid: [drafts[m][cid][field] for m in MODELS] for cid in ids}
        pairs = {f"{a}_{b}": sum(values[cid][i] == values[cid][j] for cid in ids)
                 for i, a in enumerate(MODELS) for j, b in enumerate(MODELS) if i < j}
        result[field] = {"all_three": sum(len(set(v)) == 1 for v in values.values()), "pairwise": pairs}
    return result


def with_rates(counts: dict[str, Any]) -> dict[str, Any]:
    n = counts["items"]
    rate = (lambda k: round(k / n, 4)) if n else (lambda k: None)
    out: dict[str, Any] = {"items": n}
    for field in AGREEMENT_FIELDS:
        c = counts[field]
        out[field] = {"all_three": c["all_three"], "all_three_rate": rate(c["all_three"]),
                      "pairwise": c["pairwise"], "pairwise_rate": {k: rate(v) for k, v in c["pairwise"].items()}}
    return out


def imported_drafts_path(work: Path, batch: int) -> Path:
    return work / "imported" / f"{tag(batch)}_drafts.json"


def import_drafts(project: Path, work: Path, batch: int) -> dict[str, Any]:
    work = check_work_dir(project, work)
    if batch in completed_batches(project):
        raise ReviewError(f"decisions of batch {batch} are already imported; its drafts can no longer change")
    sheet, _ = sheet_paths(work, batch)
    if sheet.exists():
        raise ReviewError(f"{sheet.name} was already made from the imported drafts; move it away before "
                          "importing changed drafts")
    parts = package_ids(project, batch)
    report: dict[str, Any] = {"batch": batch, "files": {}, "ok": True}
    drafts: dict[str, dict[str, dict[str, str]]] = {m: {} for m in MODELS}
    hashes: dict[str, str] = {}
    for model in MODELS:
        for part in PARTS:
            relative = f"drafts/{model}/{tag(batch)}_{part}.csv"
            path = work / relative
            if not path.is_file():
                report["files"][relative] = {"problems": ["file is missing"], "warnings": []}
                report["ok"] = False
                continue
            parsed, problems, warnings = parse_draft(path, parts[part])
            report["files"][relative] = {"problems": problems, "warnings": warnings}
            report["ok"] &= not problems
            hashes[relative] = sha256_file(path)
            drafts[model].update({cid: row for cid, row in parsed.items()})
    if report["ok"]:
        ids = [row["id"] for part in PARTS for row in parts[part]]
        target = imported_drafts_path(work, batch)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({"batch": batch, "draft_files_sha256": hashes, "ids": ids,
                                      "drafts": {m: {cid: drafts[m][cid] for cid in ids} for m in MODELS}},
                                     ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        report["agreement"] = with_rates(agreement_counts(drafts, ids))
    return report


def load_imported_drafts(work: Path, batch: int) -> dict[str, Any]:
    path = imported_drafts_path(work, batch)
    if not path.is_file():
        raise ReviewError(f"drafts of batch {batch} are not imported yet (run import-drafts --batch {batch})")
    data = json.loads(path.read_text(encoding="utf-8"))
    changed = [rel for rel, digest in data["draft_files_sha256"].items()
               if not (work / rel).is_file() or sha256_file(work / rel) != digest]
    if changed:
        raise ReviewError(f"draft files changed after import-drafts: {', '.join(changed)}; run import-drafts again")
    return data


# --------------------------------------------------------------------------- adjudication sheet

def flag_text(flag: dict[str, str], ranks: dict[str, int]) -> str:
    notes = []
    if flag["exhibit_flag"] == "yes":
        notes.append(f"exhibit: {flag['matched_terms']}")
    if flag["same_stem_as"]:
        notes.append(f"same stem as: {flag['same_stem_as']}")
    if flag["near_duplicate_of"]:
        partners = flag["near_duplicate_of"].split("; ")
        sets = flag["near_duplicate_sets"].split("; ")
        jaccard = flag["token_jaccard"].split("; ")
        similarity = flag["sequence_similarity"].split("; ")
        for cid, where, j, s in zip(partners, sets, jaccard, similarity):
            rank = f", rank {ranks[cid]}" if cid in ranks else ""
            notes.append(f"near duplicate of {cid} ({where}{rank}; Jaccard {j}, similarity {s})")
    if is_auto(flag):
        notes.append(f"AUTO-EXCLUDED ({flag['auto_exclusion']}): in thesis-v0.2 quarantine, not sent for review")
    return "\n".join(notes)


def options_text(options: dict[str, str]) -> str:
    return "\n".join(f"{key}. {options[key]}" for key in sorted(options))


def draft_text(row: dict[str, str]) -> str:
    return (f"exclusion: {row['exclusion_reason'] or '-'}\nrule: {row['rule_applied']}\n"
            f"reason: {row['reason']}")


def cell_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).replace("\r\n", "\n").strip()


def row_digest(values: list[Any]) -> str:
    return sha256_bytes(json.dumps([cell_text(v) for v in values], ensure_ascii=False).encode("utf-8"))


def sheet_paths(work: Path, batch: int) -> tuple[Path, Path]:
    return work / f"adjudication_{tag(batch)}.xlsx", work / "imported" / f"adjudication_{tag(batch)}_blank.json"


def adjudication_rows(project: Path, work: Path, batch: int) -> list[dict[str, Any]]:
    """Fixed and pre-filled values of every row of the batch, in rank order."""
    drafts = load_imported_drafts(work, batch)["drafts"]
    flags = load_flags(project)
    ranks = {row["id"]: row["review_rank"] for row in load_candidates(project)}
    rows = []
    for row in batch_rows(project, batch):
        cid, flag = row["id"], flags[row["id"]]
        fixed: dict[str, Any] = {"review_rank": row["review_rank"], "id": cid, "question": row["question"],
                                 "options": options_text(row["options"]), "auto_flags": flag_text(flag, ranks)}
        final = {field: "" for field in FINAL_FIELDS}
        if is_auto(flag):
            fixed.update({"agreement": "auto", "differs_on": ""})
            fixed.update({column: "" for column in FIXED_COLUMNS if column.startswith(("include_", "cardiology_",
                                                                                         "draft_"))})
            final = dict(AUTO_DECISION)
        else:
            model_rows = {m: drafts[m][cid] for m in MODELS}
            differs = [field for field in ("is_cardiology", "include_for_evaluation", "exclusion_reason")
                       if len({model_rows[m][field] for m in MODELS}) > 1]
            fixed.update({"agreement": "no" if differs else "yes", "differs_on": ", ".join(differs)})
            for m in MODELS:
                fixed[f"include_{m}"] = model_rows[m]["include_for_evaluation"]
                fixed[f"cardiology_{m}"] = model_rows[m]["is_cardiology"]
                fixed[f"draft_{m}"] = draft_text(model_rows[m])
        rows.append({"fixed": fixed, "final": final, "auto": is_auto(flag), "options": row["options"]})
    return rows


def fields_help() -> list[str]:
    names = "; ".join(f"{name}" + (f" (or: {', '.join(aliases)})" if aliases else "")
                      for name, aliases in SECTIONS.items())
    return [
        "Final columns: fill in every row except the AUTO rows, which are pre-filled.",
        "is_cardiology: yes / no.",
        "include_for_evaluation: yes / no.",
        "exclusion_reason: empty when include_for_evaluation = yes; otherwise one of " + ", ".join(FINAL_REASONS) + ".",
        "rule_applied: one or more scope-rule sections separated by '; ', each optionally followed by ': detail'. "
        "Sections: " + names + ".",
        "reason_and_evidence: the tested concept and the evidence for the decision. Do not state the answer. "
        f"It must not repeat {OVERLAP_WORDS} or more consecutive words of any option.",
        "",
        "Checked by import-decisions:",
        "- no field is 'unclear';",
        "- include_for_evaluation = yes requires is_cardiology = yes and an empty exclusion_reason;",
        "- include_for_evaluation = no requires an exclusion_reason;",
        "- out_of_scope requires is_cardiology = no; is_cardiology = no requires out_of_scope or "
        "unresolved_boundary_case;",
        "- unresolved_boundary_case (a new boundary case, see " + DECISION_RECORD + "): include_for_evaluation = no, "
        "rule_applied includes Other boundary cases, is_cardiology = your best judgment, and the reason states "
        "what is unresolved;",
        "- near_duplicate: the same underlying item as another reserve candidate; "
        "near_duplicate_across_source_splits: the same underlying item as a source-test question;",
        "- AUTO rows keep their pre-filled values;",
        "- the other columns and the row order are unchanged (do not insert, delete or sort rows in the file "
        "you import; filtering is fine).",
    ]


def make_adjudication_sheet(project: Path, work: Path, batch: int) -> Path:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    work = check_work_dir(project, work)
    if batch in completed_batches(project):
        raise ReviewError(f"decisions of batch {batch} are already imported")
    path, blank = sheet_paths(work, batch)
    if path.exists():
        raise ReviewError(f"refusing to overwrite {path.name}; move it away first if you want a new sheet")
    rules = load_scope_rules(project)
    rows = adjudication_rows(project, work, batch)

    wb = Workbook()
    ws = wb.active
    ws.title = SHEET
    header = FIXED_COLUMNS + list(FINAL_FIELDS)
    ws.append(header)
    for cell in ws[1]:
        cell.font = Font(bold=True)
    final_fill = PatternFill("solid", fgColor="FFF2CC")
    for r, row in enumerate(rows, 2):
        values = [row["fixed"][c] for c in FIXED_COLUMNS] + [row["final"][f] for f in FINAL_FIELDS]
        for c, value in enumerate(values, 1):
            cell = ws.cell(row=r, column=c, value=value)
            if isinstance(value, str) and value.startswith("="):
                cell.data_type = "s"
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            if c > len(FIXED_COLUMNS):
                cell.fill = final_fill
    widths = {"review_rank": 6, "id": 18, "question": 70, "options": 40, "auto_flags": 28, "agreement": 9,
              "differs_on": 14, "reason_and_evidence": 50, "rule_applied": 26, "exclusion_reason": 22}
    for c, name in enumerate(header, 1):
        letter = ws.cell(row=1, column=c).column_letter
        ws.column_dimensions[letter].width = widths.get(name, 34 if name.startswith("draft_") else 11)
    last = len(rows) + 1

    def validation(field: str, values: tuple[str, ...]) -> None:
        letter = ws.cell(row=1, column=header.index(field) + 1).column_letter
        dv = DataValidation(type="list", formula1='"' + ",".join(values) + '"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"{letter}2:{letter}{last}")

    validation("is_cardiology", FINAL_LABELS)
    validation("include_for_evaluation", FINAL_LABELS)
    validation("exclusion_reason", FINAL_REASONS)
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = f"A1:{ws.cell(row=1, column=len(header)).column_letter}{last}"

    help_sheet = wb.create_sheet("fields")
    help_sheet.column_dimensions["A"].width = 140
    for line in fields_help():
        help_sheet.append([line])
    rules_sheet = wb.create_sheet("scope_rules")
    rules_sheet.column_dimensions["A"].width = 140
    for line in rules.splitlines():
        rules_sheet.append([line])
    for sheet in (help_sheet, rules_sheet):
        for line_row in sheet.iter_rows():
            line_row[0].alignment = Alignment(wrap_text=True, vertical="top")

    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    blank.parent.mkdir(parents=True, exist_ok=True)
    blank.write_text(json.dumps({"batch": batch, "sheet": path.name, "header": header,
                                 "drafts_json_sha256": sha256_file(imported_drafts_path(work, batch)),
                                 "rows": [{"id": row["fixed"]["id"], "auto": row["auto"],
                                           "fixed_digest": row_digest([row["fixed"][c] for c in FIXED_COLUMNS])}
                                          for row in rows]},
                                indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


# --------------------------------------------------------------------------- decisions

def decision_problems(row: dict[str, str], options: dict[str, str], auto: bool) -> list[str]:
    """Problems of one final decision (values already stripped)."""
    if auto:
        changed = [field for field in FINAL_FIELDS if row[field] != AUTO_DECISION[field]]
        return [f"AUTO row: {', '.join(changed)} changed; keep the pre-filled values"] if changed else []
    problems = []
    unclear = [field for field in FINAL_FIELDS if row[field].casefold() == "unclear"]
    if unclear:
        problems.append(f"'unclear' in {', '.join(unclear)}")
    cardio, include, reason = row["is_cardiology"], row["include_for_evaluation"], row["exclusion_reason"]
    for field in ("is_cardiology", "include_for_evaluation"):
        if row[field] not in FINAL_LABELS and row[field].casefold() != "unclear":
            problems.append(f"{field} {shown(row[field])} is not yes/no")
    if reason not in (*FINAL_REASONS, ""):
        problems.append(f"exclusion_reason {shown(reason)} is not allowed")
    if include == "yes" and (cardio != "yes" or reason):
        problems.append("include_for_evaluation = yes requires is_cardiology = yes and an empty exclusion_reason")
    if include == "no" and not reason:
        problems.append("include_for_evaluation = no requires an exclusion_reason")
    if reason == "out_of_scope" and cardio != "no":
        problems.append("out_of_scope requires is_cardiology = no")
    if cardio == "no" and reason not in ("out_of_scope", "unresolved_boundary_case"):
        problems.append("is_cardiology = no requires out_of_scope or unresolved_boundary_case")
    problem = rule_problem(row["rule_applied"])
    if problem:
        problems.append(f"rule_applied {problem}")
    elif reason == "unresolved_boundary_case" and "Other boundary cases" not in rule_sections(row["rule_applied"]):
        problems.append("unresolved_boundary_case requires rule_applied to include Other boundary cases")
    if not row["reason_and_evidence"]:
        problems.append("reason_and_evidence is empty")
    elif option_overlap(row["reason_and_evidence"], options):
        problems.append(f"reason_and_evidence repeats {OVERLAP_WORDS}+ consecutive words of an option")
    return problems


def read_decisions(project: Path) -> list[dict[str, str]]:
    path = project / REVIEW / DECISIONS
    return read_csv(path) if path.is_file() else []


def completed_batches(project: Path) -> list[int]:
    """Batches whose decisions are imported; each must be complete."""
    decisions = read_decisions(project)
    if not decisions:
        return []
    by_batch = Counter(int(row["review_batch"]) for row in decisions)
    sizes = Counter(row["review_batch"] for row in load_candidates(project))
    incomplete = [b for b, n in by_batch.items() if n != sizes.get(b)]
    if incomplete:
        raise ReviewError(f"{DECISIONS} has incomplete batches: {incomplete}")
    return sorted(by_batch)


def import_decisions(project: Path, work: Path, batch: int, review_date: str) -> dict[str, Any]:
    from openpyxl import load_workbook

    work = check_work_dir(project, work)
    done = completed_batches(project)
    if batch in done:
        raise ReviewError(f"batch {batch} is already imported; imported batches are never overwritten")
    earlier = [b for b in range(1, batch) if b not in done]
    if earlier:
        raise ReviewError(f"import batches in order; batch(es) {earlier} are not imported yet")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", review_date):
        raise ReviewError("--review-date must be YYYY-MM-DD")
    path, blank_path = sheet_paths(work, batch)
    if not path.is_file() or not blank_path.is_file():
        raise ReviewError(f"{path.name} or its record is missing (run make-adjudication-sheet --batch {batch})")
    load_imported_drafts(work, batch)  # the draft files are unchanged since import-drafts
    blank = json.loads(blank_path.read_text(encoding="utf-8"))
    if sha256_file(imported_drafts_path(work, batch)) != blank["drafts_json_sha256"]:
        raise ReviewError("the drafts were imported again after the sheet was made; make a new sheet")
    ws = load_workbook(path, data_only=True)[SHEET]
    table = [list(values) for values in ws.iter_rows(values_only=True)]
    width = len(blank["header"])
    header = [cell_text(v) for v in table[0]][:width]
    if header != blank["header"]:
        raise ReviewError("the sheet's columns were changed; restore the original columns (extra columns may "
                          "only be added to the right)")
    body = [(row + [None] * width)[:width] for row in table[1:] if any(cell_text(v) for v in row[:width])]
    if [cell_text(row[header.index("id")]) for row in body] != [r["id"] for r in blank["rows"]]:
        raise ReviewError("the sheet's rows were inserted, deleted or reordered; restore the original order")
    candidates = {row["id"]: row for row in batch_rows(project, batch)}
    problems, decisions = [], []
    for record, meta in zip(body, blank["rows"]):
        cid = meta["id"]
        where = f"rank {candidates[cid]['review_rank']} ({short(cid)})"
        if row_digest(record[:len(FIXED_COLUMNS)]) != meta["fixed_digest"]:
            problems.append(f"{where}: a fixed column (question, options, flags or drafts) was edited")
        final = {field: cell_text(record[len(FIXED_COLUMNS) + i]) for i, field in enumerate(FINAL_FIELDS)}
        problems += [f"{where}: {p}" for p in decision_problems(final, candidates[cid]["options"], meta["auto"])]
        rank = candidates[cid]["review_rank"]
        decisions.append({"id": cid, "review_number": rank, **final, "reviewer": REVIEWER,
                          "review_date": review_date, "labeling_note": labeling_note(cid, batch, meta["auto"]),
                          "review_rank": rank, "review_batch": batch})
    if problems:
        raise ReviewError(f"{len(problems)} problem(s) in {path.name}; nothing imported:\n  " + "\n  ".join(problems))
    target = project / REVIEW / DECISIONS
    new_file = not target.exists()
    if not new_file and target.read_text(encoding="utf-8").splitlines()[0] != ",".join(DECISION_COLUMNS):
        raise ReviewError(f"{DECISIONS} has unexpected columns; nothing imported")
    with target.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=DECISION_COLUMNS, lineterminator="\n")
        if new_file:
            writer.writeheader()
        writer.writerows(decisions)
    return summarize(decisions)


def summarize(decisions: list[dict[str, Any]]) -> dict[str, Any]:
    excluded = Counter(row["exclusion_reason"] for row in decisions if row["include_for_evaluation"] == "no")
    return {"reviewed": len(decisions), "included": sum(row["include_for_evaluation"] == "yes" for row in decisions),
            "excluded": dict(sorted(excluded.items())),
            "in_scope": sum(row["is_cardiology"] == "yes" for row in decisions)}


# --------------------------------------------------------------------------- agreement, status, stop

def compute_agreement(project: Path, work: Path) -> dict[str, Any]:
    work = check_work_dir(project, work)
    batches = completed_batches(project)
    if not batches:
        raise ReviewError("no batch has imported decisions yet")
    decided = {row["id"] for row in read_decisions(project)}
    per_batch, totals, hashes = {}, None, {}
    for batch in batches:
        data = load_imported_drafts(work, batch)
        if not set(data["ids"]) <= decided:
            raise ReviewError(f"drafts of batch {batch} do not match its decisions")
        counts = agreement_counts(data["drafts"], data["ids"])
        per_batch[str(batch)] = with_rates(counts)
        hashes[tag(batch)] = data["draft_files_sha256"]
        if totals is None:
            totals = json.loads(json.dumps(counts))
        else:
            totals["items"] += counts["items"]
            for field in AGREEMENT_FIELDS:
                totals[field]["all_three"] += counts[field]["all_three"]
                for key, value in counts[field]["pairwise"].items():
                    totals[field]["pairwise"][key] += value
    result = {"version": "thesis-v0.3", "models": list(MODELS), "fields": list(AGREEMENT_FIELDS),
              "completed_batches": batches, "batches": per_batch, "cumulative": with_rates(totals),
              "draft_files_sha256": hashes,
              "notes": ["Counts of identical draft labels (yes/no/unclear) among the three LLM drafts; no draft text.",
                        "All drafts used the same package and the final scope rules; the drafts are not human "
                        "annotations, so these are not inter-annotator agreement figures.",
                        "Automatically excluded (quarantined) items were not drafted and are not counted."]}
    (project / REVIEW / AGREEMENT).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def status(project: Path) -> dict[str, Any]:
    candidates = load_candidates(project)
    sizes = Counter(row["review_batch"] for row in candidates)
    decisions = read_decisions(project)
    batches = completed_batches(project)
    per_batch = {str(b): summarize([r for r in decisions if int(r["review_batch"]) == b]) for b in batches}
    remaining = [b for b in sorted(sizes) if b not in batches]
    stop_path = project / REVIEW / STOP
    return {"completed_batches": batches, "per_batch": per_batch, "cumulative": summarize(decisions),
            "next_batch": remaining[0] if remaining else None,
            "may_stop_now": len(batches) >= MIN_BATCHES and not stop_path.exists(),
            "stopping_point": json.loads(stop_path.read_text(encoding="utf-8")) if stop_path.exists() else None}


def record_stop(project: Path, after_batch: int, decided_at: str) -> dict[str, Any]:
    path = project / REVIEW / STOP
    if path.exists():
        raise ReviewError(f"{STOP} already exists; the stopping point cannot be changed")
    if after_batch < MIN_BATCHES:
        raise ReviewError(f"the stopping rule requires at least {MIN_BATCHES} completed batches")
    batches = completed_batches(project)
    if batches != list(range(1, after_batch + 1)):
        raise ReviewError(f"completed batches are {batches}; stopping after batch {after_batch} requires exactly "
                          f"batches 1-{after_batch}")
    if not decided_at.strip():
        raise ReviewError("--decided-at is required")
    summary = summarize(read_decisions(project))
    record = {"stop_after_batch": after_batch, "completed_batches": batches, "decided_at": decided_at.strip(),
              "reviewed_candidates": summary["reviewed"], "included": summary["included"],
              "excluded": summary["excluded"], "decision_record": DECISION_RECORD,
              "rule": "At least batches 1-2; stop only at a batch boundary; decided before any model is run on "
                      "the new questions."}
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record


# --------------------------------------------------------------------------- command line

def print_draft_report(report: dict[str, Any]) -> None:
    for relative, result in report["files"].items():
        state = "OK" if not result["problems"] else f"{len(result['problems'])} problem(s)"
        print(f"{relative}: {state}" + (f", {len(result['warnings'])} warning(s)" if result["warnings"] else ""))
        for problem in result["problems"]:
            print(f"  problem: {problem}")
        for warning in result["warnings"]:
            print(f"  warning: {warning}")
    if report["ok"]:
        print("All drafts are valid; imported for make-adjudication-sheet.")
        print(json.dumps({"agreement": report["agreement"]}, indent=2))
    else:
        print("Nothing imported. Fix the files listed above (this tool never changes them) and run again.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("make-drafting-packages", "import-drafts", "make-adjudication-sheet", "import-decisions"):
        sub = commands.add_parser(name)
        sub.add_argument("--batch", type=int, required=True)
        sub.add_argument("--work-dir", type=Path, required=True)
        if name == "import-decisions":
            sub.add_argument("--review-date", default=today_jst(), help="YYYY-MM-DD (default: today, JST)")
    commands.add_parser("agreement").add_argument("--work-dir", type=Path, required=True)
    commands.add_parser("status")
    stop = commands.add_parser("record-stop")
    stop.add_argument("--after-batch", type=int, required=True)
    stop.add_argument("--decided-at", required=True, help='e.g. "2026-12-12 10:30 JST"')
    args = parser.parse_args(argv)
    project = args.project_root.resolve()
    try:
        if args.command == "make-drafting-packages":
            for path in make_drafting_packages(project, args.work_dir, args.batch):
                print(f"written: {path}")
        elif args.command == "import-drafts":
            report = import_drafts(project, args.work_dir, args.batch)
            print_draft_report(report)
            return 0 if report["ok"] else 1
        elif args.command == "make-adjudication-sheet":
            print(f"written: {make_adjudication_sheet(project, args.work_dir, args.batch)}")
        elif args.command == "import-decisions":
            summary = import_decisions(project, args.work_dir, args.batch, args.review_date)
            print(json.dumps({"imported_batch": args.batch, **summary}, indent=2))
        elif args.command == "agreement":
            result = compute_agreement(project, args.work_dir)
            print(json.dumps({"cumulative": result["cumulative"]}, indent=2))
        elif args.command == "status":
            print(json.dumps(status(project), indent=2))
        elif args.command == "record-stop":
            print(json.dumps(record_stop(project, args.after_batch, args.decided_at), indent=2))
    except ReviewError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
