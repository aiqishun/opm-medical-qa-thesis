"""Verify that all four columns in the test report use the runs evaluated by the judge."""

import json

import pytest

import stats_test
from experiment.records import sha256_file


@pytest.fixture
def stats_inputs(tmp_path):
    questions = tmp_path / "questions.jsonl"
    questions.write_text(json.dumps({"id": "q", "question": "Stem?"}))
    args = ["--judge", str(tmp_path / "judge"), "--out-dir", str(tmp_path / "out")]
    entries = []
    for label in ("C1", "C2", "C3"):
        run = tmp_path / label
        run.mkdir()
        args += ["--run", f"{label}={run}"]
        manifest = {"condition": label, "run_id": f"run-{label}", "split": "test", "question_ids": ["q"],
                    "passage_ids": {"q": []}, "inputs": {"questions": {"path": str(questions)}}}
        path = run / "manifest.json"
        path.write_text(json.dumps(manifest))
        entries.append({"label": label, "run_id": manifest["run_id"], "manifest_sha256": sha256_file(path),
                        "view": "fewest" if label == "C3" else "final"})
    entries.append({**entries[-1], "label": "C4", "view": "round0"})
    judge = tmp_path / "judge"
    judge.mkdir()
    (judge / "manifest.json").write_text(json.dumps({"run_id": "judge-id", "split": "test", "judged_runs": entries,
                                                    "frozen_tag": "example-tag"}))
    (judge / "items.json").write_text(json.dumps({"occurrences": []}))
    return args


def test_matching_runs_score_c4_from_c3(stats_inputs, tmp_path, monkeypatch):
    monkeypatch.setattr(stats_test.score_run, "load_gold", lambda split, dataset: {"q": "A"})
    assert stats_test.main([*stats_inputs, "--boot", "5"]) == 0
    out = tmp_path / "out"
    stats = json.loads((out / "stats.json").read_text())
    assert stats["judge_run"] == "judge-id" and stats["questions"] == 1
    assert "Frozen configuration `example-tag`" in (out / "report.md").read_text()
    c4 = json.loads((out / "score_C4.json").read_text())
    assert c4["run_id"] == "run-C3" and c4["scored_round"] == 0 and c4["answers_redacted"]


@pytest.mark.parametrize("target,field,value,error", [
    ("C2", "condition", "C1", "C2 test run"),
    ("C1", "split", "pilot", "C1 test run"),
    ("judge", "split", "pilot", "judge manifest"),
    ("judge", "run_id", "another-run", "judge entry C4"),
    ("judge", "manifest_sha256", "stale", "judge entry C4"),
    ("judge", "view", "fewest", "round0 view for C4"),
    ("judge", "label", "C3", "exactly one entry"),
])
def test_mismatched_manifests_fail_before_scoring(stats_inputs, tmp_path, capsys, target, field, value, error):
    path = tmp_path / target / "manifest.json"
    manifest = json.loads(path.read_text())
    entry = manifest["judged_runs"][-1] if target == "judge" and field != "split" else manifest
    entry[field] = value
    path.write_text(json.dumps(manifest))
    with pytest.raises(SystemExit) as exc:
        stats_test.main(stats_inputs)
    assert exc.value.code == 2 and error in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("change, error", [
    ("sample", "judge sample"),
    ("other_question", "outside the test runs"),
    ("missing_call", "missing judge call"),
])
def test_incomplete_judge_cannot_be_reported_as_full_test(stats_inputs, tmp_path, capsys, monkeypatch, change, error):
    monkeypatch.setattr(stats_test.score_run, "load_gold", lambda split, dataset: {"q": "A"})
    judge = tmp_path / "judge"
    if change == "sample":
        path = judge / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["question_sample"] = {"question_ids": ["other"]}
        path.write_text(json.dumps(manifest))
    else:
        item = {"condition": "C1", "question_id": "other" if change == "other_question" else "q",
                "unit": "sentence", "task": "support", "input_hash": "missing"}
        (judge / "items.json").write_text(json.dumps({"occurrences": [item]}))
    with pytest.raises(SystemExit) as exc:
        stats_test.main(stats_inputs)
    assert exc.value.code == 2 and error in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_sparse_metric_with_no_bootstrap_estimates():
    entry = {"estimate": 1.0, "ci95": stats_test.interval([])}
    assert stats_test._ci(entry) == "—"


@pytest.mark.parametrize("extra,error", [
    (["--boot", "0"], "--boot"),
    (["--boot", "-1"], "--boot"),
    (["--run", "C1=another-run"], "exactly once"),
])
def test_invalid_cli_rejected_before_scoring(stats_inputs, tmp_path, capsys, extra, error):
    with pytest.raises(SystemExit) as exc:
        stats_test.main([*stats_inputs, *extra])
    assert exc.value.code == 2 and error in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
