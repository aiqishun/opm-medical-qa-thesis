#!/usr/bin/env python3
"""Write (or check) configs/FROZEN_v2.json: the frozen configuration for experiment 2.

    python3 scripts/freeze_config_v2.py --write --date 2026-12-10
    python3 scripts/freeze_config_v2.py --check

Decided in docs/decisions/2026-12-09_retrieval_v2_development.md (2026-12-10 19:05 JST).

- ``v1``: the content of configs/FROZEN.json, unchanged: C1-C3 and the judge,
  key findings v1, the BM25 retrieval, the v0.2 question inputs and the corpus
  manifest. Its hashes must match the current files.
- ``v1_code``: paths whose code must not differ from the tag thesis-test-v1
  (agents, LLM client, validators, judge).
- ``retrieval_v2``: the query planning and the relevance judge (files and
  settings), the retrieval configuration and the selected variant, the
  selection, the pilot E_q, the MedCPT models, the vector and passage files
  (local, not committed) and the code of retrieval v2.
- ``evaluation_inputs_v0_3``: pending until the hashes of the v0.3 input files
  are added, before the tag thesis-test-v2.

``--write`` refuses unless every hash matches, and writes the file once.
``--check`` recomputes everything and exits 1 on any difference. The pending
v0.3 part is reported, not counted as a difference. scripts/freeze_config.py
and configs/FROZEN.json are not changed.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from evidence.medcpt import WEIGHTS  # noqa: E402
from experiment.records import sha256_file  # noqa: E402

OUT = "configs/FROZEN_v2.json"
V1 = "configs/FROZEN.json"
V1_TAG = "thesis-test-v1"
PLANNED_TAG = "thesis-test-v2"
RECORD = "docs/decisions/2026-12-09_retrieval_v2_development.md (2026-12-10 19:05 JST)"
V1_CODE = ["src/agents", "src/llm", "src/evidence_graph", "src/judge", "scripts/run_judge.py", "scripts/score_judge.py"]
QUERY_PLANNING = {"dirs": ["prompts/retrieval_query_plan"], "files": ["schemas/retrieval_query_plan.json"],
                  "config": "configs/retrieval_query_plan.json"}
RELEVANCE_JUDGE = {"dirs": ["prompts/retrieval_relevance_judge"], "files": ["schemas/retrieval_relevance_judge.json"],
                   "config": "configs/retrieval_relevance_judge.json"}
HYBRID_CONFIG = "configs/retrieval_v2_hybrid.json"
MEDCPT_CONFIG = "configs/retrieval_v2_medcpt.json"
SELECTED = "kc30-noorig-concept"
SELECTED_DIR = "experiments/retrieval/medqa-textbooks-en-v1__hybrid-v2-kc30-noorig-concept_k10"
SCORES = "experiments/retrieval_scores/20261210T072842Z_relevance_pilot_9e36ec8/scores.json"
WEIGHT_CHECK = "experiments/retrieval_checks/medcpt_weight_files.json"
ENCODING_MANIFEST = "experiments/medcpt_encodings/20261209T135712Z_medcpt-article_all_a96a1d8/manifest.json"
CORPUS_MANIFEST = "data/corpus/medqa-textbooks-en-v1/manifest.json"
PASSAGES = "data/corpus/medqa-textbooks-en-v1/passages.jsonl"
CODE = ["scripts/plan_retrieval_queries.py", "scripts/retrieve_evidence_v2.py", "scripts/judge_retrieval_relevance.py",
        "scripts/score_retrieval.py", "scripts/run_condition.py",
        *(f"src/evidence/{name}.py" for name in ("bm25", "corpus", "hybrid", "medcpt", "query_plan", "relevance",
                                                 "rerank"))]
PROMPT_FILES_OF_V1 = "prompt, schema and config files of C1-C3 and the judge"


class FreezeError(Exception):
    pass


def read_json(root: Path, rel: str) -> Any:
    return json.loads((root / rel).read_text(encoding="utf-8"))


def files_of(root: Path, spec: dict[str, Any]) -> list[str]:
    """The files of a prompt set: every file under its directories, then its schema and config."""
    out: list[str] = []
    for directory in spec["dirs"]:
        out += sorted(str(f.relative_to(root)) for f in (root / directory).rglob("*")
                      if f.is_file() and not f.name.startswith(".") and "__pycache__" not in f.parts)
    return out + list(spec["files"]) + [spec["config"]]


def hashes(root: Path, paths: list[str]) -> dict[str, str]:
    return {p: sha256_file(root / p) for p in paths}


def changed(root: Path, group: dict[str, str]) -> list[str]:
    return [p for p, digest in group.items() if not (root / p).is_file() or sha256_file(root / p) != digest]


def settings(config: dict[str, Any]) -> dict[str, Any]:
    return {"model": config["model"],
            "settings": {**{k: v for k, v in config.items() if k != "model"}, "sampling_parameters": "none (not sent)"}}


def v1_files(v1: dict[str, Any]) -> tuple[dict[str, str], dict[str, str]]:
    """(the C1-C3 and judge files, all files) of the v1 part, as recorded."""
    prompt_files: dict[str, str] = {}
    for condition in v1["conditions"].values():
        prompt_files.update(condition.get("files", {}))
    prompt_files.update(v1["judge"]["files"])
    every = dict(prompt_files)
    for group in v1["data"].values():
        every.update(group)
    return prompt_files, every


def code_differences(root: Path, tag: str, paths: list[str]) -> list[str]:
    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
    diff = git("diff", "--name-only", tag, "--", *paths)
    if diff.returncode != 0:
        return [f"git diff against {tag} failed: {diff.stderr.strip()}"]
    untracked = git("ls-files", "--others", "--exclude-standard", "--", *paths)
    return ([f"{p}: differs from {tag}" for p in diff.stdout.split()]
            + [f"{p}: untracked" for p in untracked.stdout.split()])


def build(root: Path, date: str) -> dict[str, Any]:
    hybrid = read_json(root, HYBRID_CONFIG)
    medcpt = read_json(root, MEDCPT_CONFIG)
    selected = read_json(root, f"{SELECTED_DIR}/manifest.json")
    scores = read_json(root, SCORES)
    encoding = read_json(root, ENCODING_MANIFEST)
    corpus = read_json(root, CORPUS_MANIFEST)
    vectors = encoding["vectors"]
    problems = []
    if selected["variant"]["name"] != SELECTED:
        problems.append(f"{SELECTED_DIR} holds the variant {selected['variant']['name']}, not {SELECTED}")
    if scores["selection"]["selected"] != SELECTED:
        problems.append(f"{SCORES} selected {scores['selection']['selected']}, not {SELECTED}")
    if selected["vectors"]["run_id"] != encoding["run_id"]:
        problems.append(f"{SELECTED_DIR} used the vectors of {selected['vectors']['run_id']}, not {encoding['run_id']}")
    if selected["corpus_passages_sha256"] != corpus["passages_sha256"]:
        problems.append(f"{SELECTED_DIR} was retrieved from other passages than {CORPUS_MANIFEST} names")
    if problems:
        raise FreezeError("; ".join(problems))
    return {
        "prepared_date": date,
        "tag": None,
        "planned_tag": PLANNED_TAG,
        "decision_record": RECORD,
        "v1": read_json(root, V1),
        "v1_code": {"unchanged_since_tag": V1_TAG, "paths": V1_CODE},
        "retrieval_v2": {
            "query_planning": {"files": hashes(root, files_of(root, QUERY_PLANNING)),
                               **settings(read_json(root, QUERY_PLANNING["config"]))},
            "relevance_judge": {"files": hashes(root, files_of(root, RELEVANCE_JUDGE)),
                                **settings(read_json(root, RELEVANCE_JUDGE["config"]))},
            "retrieval": {
                "config_files": hashes(root, [HYBRID_CONFIG, MEDCPT_CONFIG]),
                "selected_variant": {**selected["variant"], "rrf_k": hybrid["rrf_k"], "top_k": hybrid["top_k"],
                                     "bm25": hybrid["bm25"]},
                "selection": {"files": hashes(root, [SCORES]), "selected": scores["selection"]["selected"],
                              "rule": scores["selection"]["rule"], "judge_run": scores["judge_run"]["run_id"]},
                "pilot_e_q": {"files": hashes(root, [f"{SELECTED_DIR}/manifest.json", f"{SELECTED_DIR}/pilot.jsonl"]),
                              "run_id": selected["run_id"], "commit": selected["git"]["short"]},
            },
            "models": {
                "medcpt": {role: {"repo": spec["repo"], "revision": spec["revision"]}
                           for role, spec in medcpt.items() if isinstance(spec, dict) and "repo" in spec},
                "weights": dict(WEIGHTS),
                "files": hashes(root, [WEIGHT_CHECK]),
            },
            "data": {
                "files": hashes(root, [ENCODING_MANIFEST]),
                "local_files": {vectors["path"]: vectors["sha256"], PASSAGES: corpus["passages_sha256"]},
                "local_files_note": "not committed; --check reads them where they lie",
                "vectors": {"run_id": encoding["run_id"], "rows": vectors["rows"], "dim": vectors["dim"],
                            "dtype": vectors["dtype"]},
            },
            "code": hashes(root, CODE),
        },
        "evaluation_inputs_v0_3": {
            "status": "pending", "files": {},
            "note": "added after eval-ext-v0.3 and retrieval-v2 are merged into main, before the tag thesis-test-v2",
        },
    }


def check(root: Path, recorded: dict[str, Any]) -> tuple[list[str], list[str]]:
    """(problems, report lines). Every problem is a difference; the pending v0.3 part is not."""
    problems: list[str] = []
    lines: list[str] = []
    if recorded["v1"] == read_json(root, V1):
        lines.append(f"v1: identical to {V1}")
    else:
        problems.append(f"v1 differs from {V1}")
        lines.append(f"v1: DIFFERS from {V1}")
    prompt_files, every = v1_files(recorded["v1"])
    bad = changed(root, every)
    bad_prompts = [p for p in bad if p in prompt_files]
    lines.append(f"v1, {PROMPT_FILES_OF_V1}: {len(prompt_files)} files, "
                 + ("all hashes match" if not bad_prompts else f"changed or missing: {bad_prompts}"))
    lines.append(f"v1, all files: {len(every)}, " + ("all hashes match" if not bad else f"changed or missing: {bad}"))
    problems += [f"v1: {p}" for p in bad]

    code = recorded["v1_code"]
    differences = code_differences(root, code["unchanged_since_tag"], code["paths"])
    lines.append(f"v1_code ({', '.join(code['paths'])}): "
                 + (f"no difference from {code['unchanged_since_tag']}" if not differences else "; ".join(differences)))
    problems += [f"v1_code: {d}" for d in differences]

    r = recorded["retrieval_v2"]
    for name, spec, group in (("query planning", QUERY_PLANNING, r["query_planning"]["files"]),
                              ("relevance judge", RELEVANCE_JUDGE, r["relevance_judge"]["files"])):
        now = set(files_of(root, spec))
        if now != set(group):
            problems.append(f"retrieval_v2 {name}: files added or removed: {sorted(now ^ set(group))}")
    groups = {"query planning": r["query_planning"]["files"], "relevance judge": r["relevance_judge"]["files"],
              "retrieval configs": r["retrieval"]["config_files"], "selection": r["retrieval"]["selection"]["files"],
              "pilot E_q": r["retrieval"]["pilot_e_q"]["files"], "model check": r["models"]["files"],
              "encoding manifest": r["data"]["files"], "local data files": r["data"]["local_files"],
              "code": r["code"]}
    for name, group in groups.items():
        bad = changed(root, group)
        lines.append(f"retrieval_v2, {name}: {len(group)} files, "
                     + ("all hashes match" if not bad else f"changed or missing: {bad}"))
        problems += [f"retrieval_v2 {name}: {p}" for p in bad]

    pending = recorded["evaluation_inputs_v0_3"]
    if pending["status"] == "pending":
        lines.append("evaluation_inputs_v0_3: pending (added before the tag; not a difference)")
    else:
        bad = changed(root, pending["files"])
        lines.append(f"evaluation_inputs_v0_3: {len(pending['files'])} files, "
                     + ("all hashes match" if not bad else f"changed or missing: {bad}"))
        problems += [f"evaluation_inputs_v0_3: {p}" for p in bad]
    return problems, lines


def main(argv: list[str] | None = None, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    parser.add_argument("--date")
    args = parser.parse_args(argv)
    out = root / OUT
    if args.write:
        if not args.date:
            parser.error("--write needs --date")
        if out.exists():
            print(f"error: {OUT} exists; it is written once", file=sys.stderr)
            return 2
        try:
            frozen = build(root, args.date)
        except FreezeError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        problems, lines = check(root, frozen)
        if problems:
            print("error: not written; differences:\n  " + "\n  ".join(problems), file=sys.stderr)
            return 2
        with out.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(frozen, indent=2, ensure_ascii=False) + "\n")
        print("\n".join(lines))
        print(f"written {OUT}")
        return 0
    if not out.exists():
        print(f"error: {OUT} does not exist", file=sys.stderr)
        return 2
    problems, lines = check(root, read_json(root, OUT))
    print("\n".join(lines))
    if problems:
        print(f"FROZEN_v2.json: {len(problems)} difference(s):\n  " + "\n  ".join(problems))
        return 1
    print("FROZEN_v2.json: all hashes match")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
