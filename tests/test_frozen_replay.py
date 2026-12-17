"""Reproduce the archived evaluation offline, without the local textbooks or a model client."""

import json
from pathlib import Path

import freeze_config
import stats_test

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "experiments/scores/test_v1"


def test_frozen_inputs_match_recorded_hashes():
    assert freeze_config.main(["--check"]) == 0


def test_reproduce_test_v1(tmp_path, monkeypatch):
    # Use the run paths recorded relative to the repository root, even when pytest runs elsewhere.
    monkeypatch.chdir(ROOT)
    stats = json.loads((ARCHIVE / "stats.json").read_text(encoding="utf-8"))
    args = ["--judge", f"experiments/judge/{stats['judge_run']}", "--out-dir", str(tmp_path),
            "--boot", str(stats["bootstrap"]["replicates"]), "--seed", str(stats["bootstrap"]["seed"])]
    for label, path in stats["runs"].items():
        args.extend(["--run", f"{label}={path}"])
    assert stats_test.main(args) == 0

    for name in ("report.md", "stats.json", "judge_score.json", "score_C1.json", "score_C2.json",
                 "score_C3.json", "score_C4.json"):
        assert (tmp_path / name).read_bytes() == (ARCHIVE / name).read_bytes(), name
