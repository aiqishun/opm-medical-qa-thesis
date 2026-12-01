#!/usr/bin/env python3
"""Write (or check) configs/FROZEN.json: the frozen configuration for the test phase.

    python3 scripts/freeze_config.py --write --date 2026-12-01
    python3 scripts/freeze_config.py --check

Recorded: every prompt, schema and config file of C1, C2, C3 and the judge,
with its sha256; model names and parameters; the C3 final-output selection
rule and the C4 definition; key findings v1; the retrieval manifest and
retrieval files; the question inputs; the corpus manifest; and, for C1-C3, the
last commit that changed each file and the last pilot run of the condition.
``--check`` recomputes the hashes and exits 1 on any difference.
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

from agents.c3 import SELECTION_RULE  # noqa: E402
from experiment.records import sha256_file  # noqa: E402

OUT = ROOT / "configs/FROZEN.json"
CONDITIONS = {
    "C1": {"prompts": ["prompts/c1"], "schemas": ["schemas/c1_output.schema.json"], "config": "configs/c1.json",
           "last_pilot_run": "experiments/runs/20261128T150205Z_C1_pilot_97b571a"},
    "C2": {"prompts": ["prompts/c2"], "schemas": ["schemas/c2_output.schema.json"], "config": "configs/c2.json",
           "last_pilot_run": "experiments/runs/20261128T145539Z_C2_pilot_97b571a"},
    "C3": {"prompts": ["prompts/c3_evidence", "prompts/c3_reasoning", "prompts/c3_verification"],
           "schemas": ["schemas/c3_evidence.schema.json", "schemas/c3_reasoning.schema.json",
                       "schemas/c3_verification.schema.json"], "config": "configs/c3.json",
           "last_pilot_run": "experiments/runs/20261129T075234Z_C3_pilot_9a3e258"},
}
JUDGE = {"prompts": ["prompts/judge"], "schemas": sorted(str(p.relative_to(ROOT)) for p in
                                                         (ROOT / "schemas").glob("judge_*.schema.json")),
         "config": "configs/judge.json"}
DATA_FILES = {
    "key_findings_v1": ["data/judge/key_findings/v1/key_findings.json", "data/judge/key_findings/v1/manifest.json",
                        "data/judge/key_findings/v1/manual_edits.json"],
    "retrieval": ["experiments/retrieval/medqa-textbooks-en-v1__bm25_k10/manifest.json",
                  "experiments/retrieval/medqa-textbooks-en-v1__bm25_k10/pilot.jsonl",
                  "experiments/retrieval/medqa-textbooks-en-v1__bm25_k10/test.jsonl"],
    "question_inputs": ["data/versions/thesis-v0.2/inputs/pilot_questions.jsonl",
                        "data/versions/thesis-v0.2/inputs/test_questions.jsonl"],
    "corpus_manifest": ["data/corpus/medqa-textbooks-en-v1/manifest.json"],
}


def files_of(paths: list[str]) -> list[str]:
    out = []
    for p in paths:
        path = ROOT / p
        out += sorted(str(f.relative_to(ROOT)) for f in path.rglob("*") if f.is_file()) if path.is_dir() else [p]
    return out


def last_commit(path: str) -> str:
    return subprocess.run(["git", "log", "-1", "--format=%h %cs", "--", path], cwd=ROOT, capture_output=True,
                          text=True, check=True).stdout.strip()


def hashes(files: list[str]) -> dict[str, str]:
    return {f: sha256_file(ROOT / f) for f in files}


def build(date: str) -> dict[str, Any]:
    frozen: dict[str, Any] = {"frozen_date": date, "tag": "thesis-test-v1", "conditions": {}}
    for name, spec in CONDITIONS.items():
        files = files_of(spec["prompts"]) + spec["schemas"] + [spec["config"]]
        config = json.loads((ROOT / spec["config"]).read_text(encoding="utf-8"))
        run = json.loads((ROOT / spec["last_pilot_run"] / "manifest.json").read_text(encoding="utf-8"))
        frozen["conditions"][name] = {
            "files": hashes(files),
            "last_changed": {f: last_commit(f) for f in files},
            "model": config["model"],
            "parameters": {"reasoning_effort": config["reasoning_effort"],
                           "max_output_tokens": config["max_output_tokens"], "sampling_parameters": "none (not sent)",
                           **{k: v for k, v in config.items()
                              if k not in ("condition", "model", "reasoning_effort", "max_output_tokens")}},
            "last_pilot_run": {"run_id": run["run_id"], "commit": run["git"]["commit"][:7]},
        }
    frozen["conditions"]["C3"]["final_output_selection"] = {
        "rule": SELECTION_RULE,
        "description": "the valid round with the fewest validator and verifier findings; ties go to the earlier "
                       "round; rounds whose Verification Agent output was valid are preferred"}
    frozen["conditions"]["C4"] = {"definition": "C3 round 0 (Evidence + Reasoning + Verification, no repair), "
                                                "derived offline from the C3 run; no separate API calls"}
    judge_config = json.loads((ROOT / JUDGE["config"]).read_text(encoding="utf-8"))
    frozen["judge"] = {
        "files": hashes(files_of(JUDGE["prompts"]) + JUDGE["schemas"] + [JUDGE["config"]]),
        "model": judge_config["model"],
        "parameters": {"reasoning_effort": judge_config["reasoning_effort"],
                       "max_output_tokens": judge_config["max_output_tokens"],
                       "sampling_parameters": "none (not sent)", "shuffle_seed": judge_config["shuffle_seed"]},
        "frozen_on": judge_config["frozen"]["date"],
    }
    frozen["data"] = {k: hashes(v) for k, v in DATA_FILES.items()}
    frozen["retry_policy"] = "at most 1 retry, only on network or rate-limit errors; SDK auto-retry disabled"
    return frozen


def check(recorded: dict[str, Any]) -> list[str]:
    problems = []
    groups = [*(c["files"] for c in recorded["conditions"].values() if "files" in c), recorded["judge"]["files"],
              *recorded["data"].values()]
    for group in groups:
        for path, digest in group.items():
            if not (ROOT / path).exists() or sha256_file(ROOT / path) != digest:
                problems.append(path)
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    parser.add_argument("--date")
    args = parser.parse_args(argv)
    if args.write:
        if not args.date:
            parser.error("--write needs --date")
        with OUT.open("x", encoding="utf-8") as handle:  # written once
            handle.write(json.dumps(build(args.date), indent=2, ensure_ascii=False) + "\n")
        print(f"written {OUT.relative_to(ROOT)}")
        return 0
    problems = check(json.loads(OUT.read_text(encoding="utf-8")))
    print("FROZEN.json: all hashes match" if not problems else f"FROZEN.json: changed files: {problems}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
