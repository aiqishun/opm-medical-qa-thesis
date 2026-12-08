#!/usr/bin/env python3
"""Automatic flags for the reserve candidates: exhibit references, duplicates, quarantine.

A flag only prompts manual review and excludes nothing, with one exception:
a reserve candidate listed in the thesis-v0.2 quarantine
(quarantine/never_evaluate_ids.json) is excluded automatically as
near_duplicate_across_source_splits and is not sent for review.

- Exhibit flag: the thesis-v0.1 pattern with "picture" and the plural
  "figures" added. The 51 test candidates are re-checked with both patterns;
  the difference is only reported.
- Near duplicates: build_thesis_dataset.near_pairs, unchanged (length ratio
  >= 0.85, word-set Jaccard >= 0.90, sequence similarity >= 0.92). Pairs with
  an identical stem are reported by stem id instead. Every reserve candidate
  is compared with every other one and with the 51 test candidates, the 20
  pilot questions, the 167-question development pool and the 935 inherited
  candidates.

Only ids, questions, options and source splits are read; no answer field.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import build_reserve_candidates as reserve
import build_thesis_dataset as v01

ROOT = Path(__file__).resolve().parents[1]
REVIEW = reserve.OUTPUT
V01 = "data/versions/thesis-v0.1"
V02 = "data/versions/thesis-v0.2"
OLD_EXHIBIT = v01.VISUAL
NEW_EXHIBIT = re.compile(r"\b(?:figure|figures|image|photograph|diagram|radiograph|picture)\b"
                         r"|\bshown (?:above|below)\b", re.I)
QUARANTINE_REASON = "near_duplicate_across_source_splits"
FLAGS = "reserve_flags.csv"
PAIRS = "near_duplicate_pairs.csv"
FLAGS_MANIFEST = "flags_manifest.json"
FLAG_FIELDS = ["id", "review_rank", "review_batch", "exhibit_flag", "matched_terms", "screening_terms",
               "same_stem_as", "near_duplicate_of", "near_duplicate_sets", "length_ratio", "token_jaccard",
               "sequence_similarity", "quarantined", "auto_exclusion"]
PAIR_FIELDS = ["reserve_id", "reserve_rank", "reserve_batch", "other_id", "other_sets", "other_original_split",
               "other_review_rank", "length_ratio", "token_jaccard", "sequence_similarity",
               "reserve_question", "other_question", "reserve_options_json", "other_options_json"]
# Comparison sets: name -> (version directory, file inside it, count key in the v0.1 manifest).
LISTED_SETS = {"test_candidates": (V01, "inputs/prospective_test_questions.jsonl", "prospective_test_candidates"),
               "test_set_v0.2": (V02, "inputs/test_questions.jsonl", None),
               "pilot": (V02, "inputs/pilot_questions.jsonl", "pilot_cases"),
               "dev_pool": (V02, "inputs/reviewed_train_questions.jsonl", "reviewed_train_cases")}


class FlagError(ValueError):
    """An input does not match its recorded checksum or count."""


def check_listed(version_dir: Path, relatives: list[str]) -> None:
    """Every file used from a frozen version must match its MANIFEST.sha256 entry."""
    listed = {}
    for line in (version_dir / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines():
        digest, relative = line.split("  ", 1)
        listed[relative] = digest
    for relative in relatives:
        if reserve.sha256_file(version_dir / relative) != listed.get(relative):
            raise FlagError(f"{version_dir.name}/{relative} does not match its MANIFEST.sha256 entry")


def exhibit_terms(question: str, pattern: re.Pattern[str] = NEW_EXHIBIT) -> list[str]:
    return sorted({match.group(0).casefold() for match in pattern.finditer(question)})


def length_ratio(a: str, b: str) -> float:
    a, b = v01.normalize(a).casefold(), v01.normalize(b).casefold()
    return round(min(len(a), len(b)) / max(len(a), len(b)), 6)


def load_inputs(project: Path) -> dict[str, Any]:
    review = project / REVIEW
    review_manifest = json.loads((review / reserve.MANIFEST).read_text(encoding="utf-8"))
    if reserve.sha256_file(review / reserve.CANDIDATES) != review_manifest["files"][reserve.CANDIDATES]:
        raise FlagError(f"{reserve.CANDIDATES} does not match {reserve.MANIFEST}")
    candidates = v01.read_jsonl(review / reserve.CANDIDATES)

    check_listed(project / V01, ["manifest.json", LISTED_SETS["test_candidates"][1]])
    check_listed(project / V02, ["manifest.json", "quarantine/never_evaluate_ids.json"]
                 + [relative for name, (version, relative, _) in LISTED_SETS.items() if version == V02])
    v01_counts = json.loads((project / V01 / "manifest.json").read_text(encoding="utf-8"))["counts"]
    v02_manifest = json.loads((project / V02 / "manifest.json").read_text(encoding="utf-8"))
    sets: dict[str, dict[str, dict[str, Any]]] = {}
    for name, (version, relative, count_key) in LISTED_SETS.items():
        rows = v01.read_jsonl(project / version / relative)
        expected = v01_counts[count_key] if count_key else len(v02_manifest["evaluation_ids"])
        if len(rows) != expected:
            raise FlagError(f"{name}: {len(rows)} records, expected {expected}")
        sets[name] = {row["id"]: row for row in rows}
    occurrences = reserve.read_inherited(project)
    sets["inherited_pool"] = reserve.inherited_pool(occurrences)
    if len(sets["inherited_pool"]) != v01_counts["legacy_unique_candidates"]:
        raise FlagError("inherited pool size differs from the thesis-v0.1 manifest")
    quarantine = set(json.loads((project / V02 / "quarantine/never_evaluate_ids.json").read_text(encoding="utf-8")))
    return {"candidates": candidates, "sets": sets, "quarantine": quarantine,
            "visual_flags_v01": v01_counts["prospective_test_visual_reference_flags"]}


def compute(project: Path) -> dict[str, Any]:
    data = load_inputs(project)
    candidates, sets, quarantine = data["candidates"], data["sets"], data["quarantine"]
    reserve_rows = {row["id"]: row for row in candidates}
    rank = {row["id"]: row["review_rank"] for row in candidates}
    membership: dict[str, list[str]] = defaultdict(list)
    comparison: dict[str, dict[str, Any]] = {}
    for cid, row in reserve_rows.items():
        membership[cid].append("reserve")
        comparison[cid] = row
    for name in ("test_candidates", "test_set_v0.2", "pilot", "dev_pool", "inherited_pool"):
        for cid, row in sets[name].items():
            membership[cid].append(name)
            comparison.setdefault(cid, row)
    for cid in quarantine & set(membership):
        membership[cid].append("quarantine_v0.2")

    def original_split(cid: str) -> str:
        if cid in reserve_rows:
            return "train"
        if cid in sets["test_candidates"]:
            return "test"
        if cid in sets["inherited_pool"]:
            return sets["inherited_pool"][cid]["split"]
        return "train"  # pilot and development pool: source-training only by construction (thesis-v0.1)

    stems: dict[str, set[str]] = defaultdict(set)
    for cid, row in comparison.items():
        stems[v01.stem_id(row["question"])].add(cid)
    pairs = []
    for pair in v01.near_pairs(comparison, set(reserve_rows)):
        left, right = pair["left_id"], pair["right_id"]
        if right in rank and rank[right] < rank[left]:
            left, right = right, left  # a pair of reserve candidates is listed under the earlier rank
        pairs.append({"reserve_id": left, "other_id": right, "length_ratio":
                      length_ratio(comparison[left]["question"], comparison[right]["question"]),
                      "token_jaccard": pair["token_jaccard"], "sequence_similarity": pair["sequence_similarity"]})
    pairs.sort(key=lambda p: (rank[p["reserve_id"]], rank.get(p["other_id"], 10**6), p["other_id"]))
    by_reserve: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pair in pairs:
        by_reserve[pair["reserve_id"]].append({**pair, "partner": pair["other_id"]})
        if pair["other_id"] in reserve_rows:
            by_reserve[pair["other_id"]].append({**pair, "partner": pair["reserve_id"]})

    flags = []
    for row in candidates:
        cid = row["id"]
        terms = exhibit_terms(row["question"])
        partners = sorted(by_reserve[cid], key=lambda p: (rank.get(p["partner"], 10**6), p["partner"]))
        same_stem = sorted(stems[v01.stem_id(row["question"])] - {cid})
        flags.append({"id": cid, "review_rank": row["review_rank"], "review_batch": row["review_batch"],
                      "exhibit_flag": "yes" if terms else "no", "matched_terms": " | ".join(terms),
                      "screening_terms": " | ".join(v01.question_terms(row)),
                      "same_stem_as": "; ".join(same_stem),
                      "near_duplicate_of": "; ".join(p["partner"] for p in partners),
                      "near_duplicate_sets": "; ".join(",".join(membership[p["partner"]]) for p in partners),
                      "length_ratio": "; ".join(str(p["length_ratio"]) for p in partners),
                      "token_jaccard": "; ".join(str(p["token_jaccard"]) for p in partners),
                      "sequence_similarity": "; ".join(str(p["sequence_similarity"]) for p in partners),
                      "quarantined": "yes" if cid in quarantine else "no",
                      "auto_exclusion": QUARANTINE_REASON if cid in quarantine else ""})

    pair_rows = [{"reserve_id": p["reserve_id"], "reserve_rank": rank[p["reserve_id"]],
                  "reserve_batch": reserve.batch_of(rank[p["reserve_id"]]), "other_id": p["other_id"],
                  "other_sets": ",".join(membership[p["other_id"]]),
                  "other_original_split": original_split(p["other_id"]),
                  "other_review_rank": rank.get(p["other_id"], ""), "length_ratio": p["length_ratio"],
                  "token_jaccard": p["token_jaccard"], "sequence_similarity": p["sequence_similarity"],
                  "reserve_question": comparison[p["reserve_id"]]["question"],
                  "other_question": comparison[p["other_id"]]["question"],
                  "reserve_options_json": json.dumps(comparison[p["reserve_id"]]["options"], ensure_ascii=False,
                                                     sort_keys=True),
                  "other_options_json": json.dumps(comparison[p["other_id"]]["options"], ensure_ascii=False,
                                                   sort_keys=True)}
                 for p in pairs]

    test_rows = sets["test_candidates"]
    old = {cid for cid, row in test_rows.items() if OLD_EXHIBIT.search(row["question"])}
    new = {cid for cid, row in test_rows.items() if NEW_EXHIBIT.search(row["question"])}
    if len(old) != data["visual_flags_v01"]:
        raise FlagError(f"old pattern flags {len(old)} test candidates; thesis-v0.1 recorded {data['visual_flags_v01']}")
    recheck = {"old_pattern_flags": len(old), "new_pattern_flags": len(new),
               "flagged_only_by_new_pattern": [{"id": cid, "matched_terms": exhibit_terms(test_rows[cid]["question"])}
                                               for cid in sorted(new - old)],
               "flagged_only_by_old_pattern": sorted(old - new)}
    pair_sets = Counter(",".join(membership[p["other_id"]]) for p in pairs)
    counts = {"reserve_candidates": len(candidates),
              "comparison_set_sizes": {name: len(rows) for name, rows in sets.items()},
              "comparison_items_total": len(comparison),
              "exhibit_flags": sum(row["exhibit_flag"] == "yes" for row in flags),
              "exhibit_flags_old_pattern": sum(bool(OLD_EXHIBIT.search(row["question"])) for row in candidates),
              "exhibit_flags_by_batch": dict(sorted(Counter(str(row["review_batch"]) for row in flags
                                                            if row["exhibit_flag"] == "yes").items())),
              "near_duplicate_pairs": len(pairs),
              "near_duplicate_pairs_by_other_sets": dict(sorted(pair_sets.items())),
              "reserve_candidates_with_near_duplicate": sum(bool(row["near_duplicate_of"]) for row in flags),
              "reserve_candidates_with_same_stem": sum(bool(row["same_stem_as"]) for row in flags),
              "quarantined": [{"id": row["id"], "review_rank": row["review_rank"], "review_batch": row["review_batch"]}
                              for row in flags if row["quarantined"] == "yes"]}
    return {"flags": flags, "pairs": pair_rows, "counts": counts, "recheck": recheck}


def csv_text(rows: list[dict[str, Any]], fields: list[str]) -> str:
    handle = io.StringIO()
    writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return handle.getvalue()


def render(project: Path) -> tuple[dict[str, str], dict[str, Any]]:
    result = compute(project)
    files = {FLAGS: csv_text(result["flags"], FLAG_FIELDS), PAIRS: csv_text(result["pairs"], PAIR_FIELDS)}
    manifest = {
        "version": reserve.VERSION,
        "stage": "reserve_flags",
        "decision_record": reserve.DECISION_RECORD,
        "flag_script_sha256": reserve.sha256_file(Path(__file__)),
        "shared_code_sha256": {"scripts/build_thesis_dataset.py": reserve.sha256_file(Path(v01.__file__)),
                               "scripts/build_reserve_candidates.py": reserve.sha256_file(Path(reserve.__file__))},
        "inputs_sha256": {f"{REVIEW}/{reserve.CANDIDATES}": reserve.sha256_file(project / REVIEW / reserve.CANDIDATES),
                          **{f"{version}/{relative}": reserve.sha256_file(project / version / relative)
                             for version, relative, _ in LISTED_SETS.values()},
                          f"{V02}/quarantine/never_evaluate_ids.json":
                              reserve.sha256_file(project / V02 / "quarantine/never_evaluate_ids.json"),
                          **{relative: reserve.sha256_file(project / relative)
                             for relative in sorted(v01.SOURCES.values())}},
        "exhibit_pattern": {"old_thesis_v0_1": OLD_EXHIBIT.pattern, "new": NEW_EXHIBIT.pattern,
                            "flags": "case-insensitive", "use": "prompts manual inspection only"},
        "near_duplicate": {"code": "scripts/build_thesis_dataset.py: near_pairs (unchanged)",
                           "length_ratio_min": 0.85, "token_jaccard_min": 0.90, "sequence_similarity_min": 0.92,
                           "identical_stems": "reported in same_stem_as, not as near-duplicate pairs",
                           "use": "prompts manual review only"},
        "quarantine": {"source": f"{V02}/quarantine/never_evaluate_ids.json",
                       "auto_exclusion_reason": QUARANTINE_REASON, "sent_for_review": False},
        "counts": result["counts"],
        "test_candidate_exhibit_recheck": result["recheck"],
        "files": {name: hashlib.sha256(text.encode("utf-8")).hexdigest() for name, text in files.items()},
        "notes": ["No answer field is read; inherited records are reduced to question, options and split when parsed.",
                  "The recheck of the 51 test candidates is reported only; thesis-v0.2 is unchanged."],
    }
    files[FLAGS_MANIFEST] = json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    return files, manifest


def build(project: Path, *, check: bool = False) -> dict[str, Any]:
    files, manifest = render(project)
    output = project / REVIEW
    if check:
        differing = [name for name, text in files.items()
                     if not (output / name).is_file() or (output / name).read_text(encoding="utf-8") != text]
        if differing:
            raise FlagError(f"committed files differ from a rebuild: {', '.join(differing)}")
        return manifest
    existing = [name for name in files if (output / name).exists()]
    if existing:
        raise FlagError(f"refusing to overwrite {', '.join(existing)}")
    for name, text in files.items():
        (output / name).write_text(text, encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--check", action="store_true", help="recompute and compare with the committed files")
    args = parser.parse_args()
    try:
        manifest = build(args.project_root.resolve(), check=args.check)
    except (FlagError, v01.DatasetError, OSError, KeyError) as exc:
        sys.exit(f"Reserve flags failed: {exc}")
    print(json.dumps({"counts": manifest["counts"],
                      "test_candidate_exhibit_recheck": manifest["test_candidate_exhibit_recheck"],
                      "check_only": args.check}, indent=2))


if __name__ == "__main__":
    main()
