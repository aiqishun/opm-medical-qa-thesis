"""Runner for the test phase: cost cap, API failures leave questions missing, --resume fills only those."""

from __future__ import annotations

import json

import pytest

import run_condition
from tests.fakes import FakeClient, make_response
from tests.test_c1_condition import _fake_git, _run, _scripted_responder, fake_data  # noqa: F401  (fixture)


def _failing_on(stem: str):
    good = _scripted_responder()

    def respond(request):
        if stem in request.user_prompt:
            return make_response(None, ok=False, error={"type": "APIConnectionError", "message": "down"})
        return good(request)
    return respond


def _snapshot(run_dir):
    return {str(p.relative_to(run_dir)): p.read_bytes() for p in run_dir.rglob("*.json")}


def test_test_split_requires_a_cost_cap(fake_data, monkeypatch, capsys):  # noqa: F811
    monkeypatch.setattr(run_condition, "git_info", _fake_git(tag="v1"))
    code = run_condition.main(["--condition", "C1", "--split", "test", "--i-confirm-config-frozen",
                               "--runs-dir", str(fake_data / "runs")], client_factory=lambda: None)
    assert code == 2 and "--max-cost-usd" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "-0.01"])
def test_invalid_cost_cap_stops_before_creating_run(fake_data, capsys, value):  # noqa: F811
    code, client, runs = _run(fake_data, extra=[f"--max-cost-usd={value}"])
    assert code == 2 and "--max-cost-usd" in capsys.readouterr().err
    assert not client.requests and not runs.exists()


def test_zero_cost_cap_stops_without_a_call(fake_data):  # noqa: F811
    code, client, runs = _run(fake_data, extra=["--max-cost-usd", "0"])
    [run_dir] = list(runs.iterdir())
    complete = json.loads((run_dir / "complete.json").read_text())
    assert code == 0 and not client.requests and complete["stopped_at_cost_cap"]
    assert complete["not_started_questions"] == ["q0", "q1", "q2"]


def test_api_failure_leaves_the_question_missing_and_resume_fills_only_it(fake_data):  # noqa: F811
    code, client, runs = _run(fake_data, responder=_failing_on("Stem 1"))
    [run_dir] = list(runs.iterdir())
    assert code == 0 and not (run_dir / "predictions/q1.json").exists()
    assert (run_dir / "predictions/q0.json").exists() and (run_dir / "predictions/q2.json").exists()
    [failure] = list((run_dir / "api_failures").glob("*.json"))
    assert failure.name == "q1__initial.json"
    complete = json.loads((run_dir / "complete.json").read_text())
    assert complete["counts"]["api_failed"] == 1 and complete["api_failed_questions"] == ["q1"]
    before = _snapshot(run_dir)

    client2 = FakeClient(_scripted_responder())
    code = run_condition.main(["--condition", "C1", "--split", "pilot", "--allow-dirty", "--resume", str(run_dir),
                               "--note", "API error on q1"], client_factory=lambda: client2)
    assert code == 0 and len(client2.requests) == 1 and "Stem 1" in client2.requests[0].user_prompt
    after = _snapshot(run_dir)
    assert all(after[k] == v for k, v in before.items())  # nothing rewritten
    new = set(after) - set(before)
    assert "predictions/q1.json" in new and "resumes/01.json" in new
    resume = json.loads((run_dir / "resumes/01.json").read_text())
    assert resume["filled_questions"] == ["q1"] and resume["note"] == "API error on q1"
    indexes = sorted(int(p.name.split("_")[0]) for p in (run_dir / "calls").glob("*.json"))
    assert indexes == list(range(1, len(indexes) + 1))  # call numbering continues

    client3 = FakeClient(_scripted_responder())  # nothing left: no calls
    assert run_condition.main(["--condition", "C1", "--split", "pilot", "--allow-dirty", "--resume", str(run_dir)],
                              client_factory=lambda: client3) == 0
    assert client3.requests == []


def test_resume_refuses_another_commit(fake_data, monkeypatch, capsys):  # noqa: F811
    _, _, runs = _run(fake_data, responder=_failing_on("Stem 1"))
    [run_dir] = list(runs.iterdir())
    monkeypatch.setattr(run_condition, "git_info", _fake_git())
    code = run_condition.main(["--condition", "C1", "--split", "pilot", "--allow-dirty", "--resume", str(run_dir)],
                              client_factory=lambda: FakeClient(_scripted_responder()))
    assert code == 2 and "commit" in capsys.readouterr().err


@pytest.mark.parametrize("change, message", [
    ("reasoning_effort", "model configuration"),
    ("options", "model configuration"),
    ("dataset/inputs/pilot_questions.jsonl", "questions sha256"),
    ("retrieval/pilot.jsonl", "retrieval sha256"),
    ("retrieval/manifest.json", "retrieval manifest_sha256"),
    ("corpus/manifest.json", "corpus manifest"),
    ("corpus/passages.jsonl", "passages.jsonl"),
])
def test_resume_checks_configuration_and_inputs(fake_data, capsys, change, message):  # noqa: F811
    passages = fake_data / "corpus/passages.jsonl"
    digest = run_condition.sha256_file(passages)
    (fake_data / "corpus/manifest.json").write_text(json.dumps({"passages_sha256": digest}))
    (fake_data / "retrieval/manifest.json").write_text(json.dumps({"corpus_passages_sha256": digest}))
    _, _, runs = _run(fake_data, responder=_failing_on("Stem 1"))
    [run_dir] = list(runs.iterdir())
    before = _snapshot(run_dir)
    args = ["--condition", "C1", "--split", "pilot", "--allow-dirty", "--resume", str(run_dir)]
    if change == "reasoning_effort":
        args.extend(["--reasoning-effort", "high"])
    elif change == "options":
        config = json.loads((run_condition.CONFIGS_DIR / "c1.json").read_text())
        path = fake_data / "custom.json"
        path.write_text(json.dumps({**config, "extra_option": True}))
        args.extend(["--config", str(path)])
    else:
        # Keep the question and passage identifiers identical.
        path = fake_data / change
        text = path.read_text().replace("Stem 1", "Changed stem").replace('"score": 1.0', '"score": 2.0')
        path.write_text(text.replace("COPYRIGHTED-PASSAGE-TEXT", "Changed passage") + "\n")
    client = FakeClient(_scripted_responder())
    assert run_condition.main(args, client_factory=lambda: client) == 2
    assert message in capsys.readouterr().err
    assert not client.requests and _snapshot(run_dir) == before


def test_resume_allows_moved_inputs_with_same_contents(fake_data, monkeypatch):  # noqa: F811
    _, _, runs = _run(fake_data, responder=_failing_on("Stem 1"))
    [run_dir] = list(runs.iterdir())
    for name in ("INPUTS_DIR", "RETRIEVAL_DIR"):
        moved = getattr(run_condition.data, name).rename(fake_data / name)
        monkeypatch.setattr(run_condition.data, name, moved)
    client = FakeClient(_scripted_responder())
    code = run_condition.main(["--condition", "C1", "--split", "pilot", "--allow-dirty", "--resume", str(run_dir)],
                              client_factory=lambda: client)
    assert code == 0 and len(client.requests) == 1


@pytest.mark.parametrize("source, field", [("corpus", "passages_sha256"), ("retrieval", "corpus_passages_sha256")])
def test_run_checks_passage_text_before_first_call(fake_data, capsys, source, field):  # noqa: F811
    (fake_data / source / "manifest.json").write_text(json.dumps({field: "0" * 64}))
    code, client, runs = _run(fake_data)
    assert code == 2 and "passages.jsonl" in capsys.readouterr().err
    assert not client.requests and not runs.exists()


def test_cost_cap_stops_before_a_question_and_resume_completes(fake_data):  # noqa: F811
    # reserve per C1 question = 40,000 x $2/M + 16,000 x $10/M = $0.24; each fake call costs $0.005
    code, client, runs = _run(fake_data, extra=["--max-cost-usd", "0.244"])
    [run_dir] = list(runs.iterdir())
    complete = json.loads((run_dir / "complete.json").read_text())
    assert code == 0 and len(client.requests) == 1 and complete["stopped_at_cost_cap"]
    assert complete["not_started_questions"] == ["q1", "q2"] and complete["cost_usd"] <= 0.244
    client2 = FakeClient(_scripted_responder())
    assert run_condition.main(["--condition", "C1", "--split", "pilot", "--allow-dirty", "--resume", str(run_dir),
                               "--max-cost-usd", "5"], client_factory=lambda: client2) == 0
    assert len(client2.requests) == 2 and len(list((run_dir / "predictions").glob("*.json"))) == 3
