"""Runner for the test phase: cost cap, API failures leave questions missing, --resume fills only those."""

from __future__ import annotations

import json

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
