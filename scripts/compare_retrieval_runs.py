#!/usr/bin/env python3
"""Compare a re-run of the v2 retrieval with the step-3 outputs: the reproduction check of step 7.

    python3 scripts/compare_retrieval_runs.py \\
        --rerun-root ../opm-medical-qa-thesis-local/reproduction_check/outputs \\
        --rerun-cache ../opm-medical-qa-thesis-local/reproduction_check/cross_scores/<file>.jsonl \\
        --reference-cache data/corpus/medqa-textbooks-en-v1/medcpt/cross_scores/<file>.jsonl

Decided in docs/decisions/2026-12-09_retrieval_v2_development.md (2026-12-10 22:15 JST). Every
``*__hybrid-v2-*`` directory of the re-run is compared with the committed step-3 directory of the same
name, question by question:
- a question passes if the passage ids of E_q are identical, in order, and every stored score (the
  retrieval rounds it to 6 decimals) differs by at most one unit of the 6th decimal;
- only the selected variant decides whether the check passes; the other variants are reported;
- also reported: RRF scores, channel ranks, candidate counts and skipped duplicates, and, given both
  score caches, the raw Cross-Encoder scores of the pairs in both.
The output holds ids, counts, hashes and differences only (no text) and is written once. Exit code 0 if
the selected variant passes, 1 if not, 2 if the inputs do not fit.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from experiment.records import git_info, sha256_file, write_once_json  # noqa: E402

REFERENCE_ROOT = ROOT / "experiments/retrieval"
SELECTED = "kc30-noorig-concept"
OUT = ROOT / "experiments/retrieval_checks/reproduction_kc30-noorig-concept_pilot.json"
SPLIT = "pilot"
UNIT = 1_000_000  # one unit of the 6th decimal
CRITERION = ("the passage ids of E_q are identical, in order, and every stored score differs by at most one unit "
             "of the 6th decimal (the retrieval stores scores rounded to 6 decimals)")


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def read_records(path: Path) -> dict[str, dict[str, Any]]:
    return {r["id"]: r for r in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                                 if line.strip())}


def units(value: float) -> int:
    return round(value * UNIT)


def compare_record(ref: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    pairs = list(zip(ref["passages"], new["passages"]))
    same_ids = [p["passage_id"] for p in ref["passages"]] == [p["passage_id"] for p in new["passages"]]
    return {
        "ids_identical": same_ids,
        "max_score_difference_units": max((abs(units(a["score"]) - units(b["score"])) for a, b in pairs), default=0)
        if same_ids else None,
        "max_rrf_difference": max((abs(a["rrf"] - b["rrf"]) for a, b in pairs if "rrf" in a and "rrf" in b),
                                  default=0.0) if same_ids else None,
        "channel_ranks_identical": all(a.get("channel_ranks") == b.get("channel_ranks") for a, b in pairs)
        if same_ids else None,
        "candidates_identical": ref.get("candidates") == new.get("candidates"),
        "skipped_duplicates_identical": ref.get("skipped_duplicates") == new.get("skipped_duplicates"),
        "source_identical": ref.get("source") == new.get("source"),
    }


def passes(result: dict[str, Any]) -> bool:
    return result["ids_identical"] and result["max_score_difference_units"] <= 1


def compare_variant(ref_dir: Path, new_dir: Path) -> dict[str, Any]:
    ref, new = read_records(ref_dir / f"{SPLIT}.jsonl"), read_records(new_dir / f"{SPLIT}.jsonl")
    if list(ref) != list(new):
        raise ValueError(f"{new_dir.name}: the re-run holds other questions or another order")
    per_question = {qid: compare_record(ref[qid], new[qid]) for qid in ref}
    results = list(per_question.values())
    same = [r for r in results if r["ids_identical"]]
    return {
        "questions": len(results),
        "questions_passed": sum(passes(r) for r in results),
        "ids_identical": len(same),
        "max_score_difference_units": max((r["max_score_difference_units"] for r in same), default=None),
        "max_rrf_difference": max((r["max_rrf_difference"] for r in same), default=None),
        "channel_ranks_identical": sum(bool(r["channel_ranks_identical"]) for r in results),
        "candidates_identical": sum(r["candidates_identical"] for r in results),
        "skipped_duplicates_identical": sum(r["skipped_duplicates_identical"] for r in results),
        "per_question": per_question,
    }


def read_cache(path: Path) -> tuple[dict[str, Any], dict[tuple[str, str], float]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    scores = {}
    for line in lines[1:]:
        entry = json.loads(line)
        scores[(entry["q"], entry["p"])] = entry["s"]
    return json.loads(lines[0])["setting"], scores


def differing_keys(a: dict[str, Any], b: dict[str, Any], prefix: str = "") -> list[str]:
    out = []
    for key in sorted(set(a) | set(b)):
        if isinstance(a.get(key), dict) and isinstance(b.get(key), dict):
            out += differing_keys(a[key], b[key], f"{prefix}{key}.")
        elif a.get(key) != b.get(key):
            out.append(prefix + key)
    return out


def compare_caches(ref_path: Path, new_path: Path) -> dict[str, Any]:
    (ref_setting, ref), (new_setting, new) = read_cache(ref_path), read_cache(new_path)
    common = sorted(set(ref) & set(new))
    differences = [abs(ref[k] - new[k]) for k in common]
    return {
        "reference": {"file": rel(ref_path), "sha256": sha256_file(ref_path), "pairs": len(ref)},
        "rerun": {"file": rel(new_path), "sha256": sha256_file(new_path), "pairs": len(new)},
        "pairs_in_both": len(common),
        "pairs_identical": sum(d == 0 for d in differences),
        "max_abs_difference": max(differences, default=None),
        "setting_differs_in": differing_keys(ref_setting, new_setting),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rerun-root", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, default=REFERENCE_ROOT)
    parser.add_argument("--rerun-cache", type=Path)
    parser.add_argument("--reference-cache", type=Path)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)

    def fail(message: str) -> int:
        print(f"error: {message}", file=sys.stderr)
        return 2

    if args.out.exists():
        return fail(f"{args.out} exists; it is written once")
    if (args.rerun_cache is None) != (args.reference_cache is None):
        return fail("give both score caches or neither")
    names = sorted(p.name for p in args.rerun_root.iterdir() if p.is_dir() and "__hybrid-v2-" in p.name)
    reference_names = sorted(p.name for p in args.reference_root.iterdir() if p.is_dir() and "__hybrid-v2-" in p.name)
    if not names or names != reference_names:
        return fail(f"the re-run has the variants {names}, the reference {reference_names}")
    selected = [n for n in names if n.split("__hybrid-v2-", 1)[1].rsplit("_k", 1)[0] == SELECTED]
    if len(selected) != 1:
        return fail(f"no single directory of the variant {SELECTED} in {args.rerun_root}")
    try:
        variants = {n: compare_variant(args.reference_root / n, args.rerun_root / n) for n in names}
    except ValueError as error:
        return fail(str(error))

    selected_name = selected[0]
    result = variants[selected_name]
    passed = result["questions_passed"] == result["questions"]
    ref_manifest = json.loads((args.reference_root / selected_name / "manifest.json").read_text(encoding="utf-8"))
    new_manifest = json.loads((args.rerun_root / selected_name / "manifest.json").read_text(encoding="utf-8"))
    output = {
        "purpose": "retrieval v2, step 7: reproduction check of the selected variant "
                   "(docs/decisions/2026-12-09_retrieval_v2_development.md, 2026-12-10 22:15 JST)",
        "split": SPLIT,
        "selected": SELECTED,
        "criterion": CRITERION,
        "passed": passed,
        "reference": {"root": rel(args.reference_root), "run_id": ref_manifest["run_id"],
                      "commit": ref_manifest["git"]["short"], "score_cache": ref_manifest["score_cache"]},
        "rerun": {"root": rel(args.rerun_root), "run_id": new_manifest["run_id"], "commit": new_manifest["git"]["short"],
                  "dirty": new_manifest["git"]["dirty"], "score_cache": new_manifest["score_cache"],
                  "timing": new_manifest["timing"], "models": new_manifest["models"],
                  "code_sha256": new_manifest["code_sha256"],
                  "files": {f"{n}/{f}": sha256_file(args.rerun_root / n / f) for n in names
                            for f in (f"{SPLIT}.jsonl", "manifest.json")}},
        "selected_variant": result,
        "other_variants": {n.split("__hybrid-v2-", 1)[1]: {k: v for k, v in variants[n].items() if k != "per_question"}
                           for n in names if n != selected_name},
        "raw_cross_encoder_scores": compare_caches(args.reference_cache, args.rerun_cache)
        if args.rerun_cache is not None else None,
        "git": git_info(ROOT),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    write_once_json(args.out, output)
    print(f"{SELECTED}: {result['questions_passed']}/{result['questions']} questions pass "
          f"(ids identical {result['ids_identical']}, largest score difference "
          f"{result['max_score_difference_units']} unit(s) of 1e-6); "
          f"other variants passing all questions: "
          f"{sum(v['questions_passed'] == v['questions'] for n, v in variants.items() if n != selected_name)}"
          f"/{len(names) - 1}")
    print(f"written {rel(args.out)}; {'PASSED' if passed else 'NOT PASSED'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
