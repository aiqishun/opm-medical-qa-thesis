"""Experiment 2, decision 10: the model check around the API scripts — all offline."""

from __future__ import annotations

import dataclasses
import json

import pytest

import plan_retrieval_queries as prq
import run_judge
import run_with_model_check as rwm
from llm.client import LLMRequest
from tests.fakes import FakeClient, make_response
from tests.test_c1_condition import _scripted_responder, fake_data  # noqa: F401  (fixture)
from tests.test_plan_retrieval_queries import VALID, pilot  # noqa: F401  (fixture)

REQUEST = LLMRequest(model="gpt-6.2-sol", reasoning_effort="medium", max_output_tokens=16000,
                     system_prompt="s", user_prompt="u", schema_name="x", schema={})


def named(model: str | None, text: str = "{}"):
    return dataclasses.replace(make_response(text), response_model=model)


def test_the_expected_models_are_those_of_experiment_1():
    assert rwm.EXPECTED == {"plan_retrieval_queries.py": "gpt-6.2-sol", "run_condition.py": "gpt-6.2-sol",
                            "judge_retrieval_relevance.py": "gpt-6.2-astra", "run_judge.py": "gpt-6.2-astra"}


def test_the_client_passes_the_expected_model_and_stops_after_another():
    answers = iter([named("gpt-6.2-sol", "one"), make_response(None, ok=False, error={"type": "APIConnectionError"}),
                    named("gpt-6.2-sol-2027-01-01", "two"), named("gpt-6.2-sol", "three")])
    inner = FakeClient(lambda request: next(answers))
    client = rwm.ModelCheckingClient(inner, "gpt-6.2-sol")
    first = client.complete(REQUEST)
    assert first.ok and first.raw_text == "one"
    failed = client.complete(REQUEST)
    assert not failed.ok and failed.error["type"] == "APIConnectionError" and client.mismatch is None
    other = client.complete(REQUEST)
    assert not other.ok and other.error["type"] == "ModelMismatch"
    assert "gpt-6.2-sol-2027-01-01" in other.error["message"]
    assert (other.raw_text, other.response_model, other.input_tokens, other.output_tokens) == \
        ("two", "gpt-6.2-sol-2027-01-01", 1000, 300)  # kept for the record and the cost
    later = client.complete(REQUEST)
    assert not later.ok and later.error["type"] == "NotSentAfterModelMismatch" and later.input_tokens is None
    assert len(inner.requests) == 3 and client.checked == 2 and client.not_sent == 1
    assert client.mismatch == {"model": "gpt-6.2-sol-2027-01-01", "response_id": "resp_fake"}


def test_only_the_four_api_scripts_can_be_wrapped(capsys):
    for target in ("scripts/score_run.py", "scripts/stats_test.py", "/tmp/run_condition.py", "run_judge.py"):
        assert rwm.main([target, "--help"], client_factory=lambda: None) == 2
    assert capsys.readouterr().err.count("error: the target must be one of") == 4


def _plan_responder(model_by_stem: dict[str, str]):
    def respond(request):
        model = next((m for stem, m in model_by_stem.items() if stem in request.user_prompt), "gpt-6.2-sol")
        return named(model, json.dumps(VALID))
    return respond


def test_planning_stops_sending_after_a_response_of_another_model(pilot, capsys):  # noqa: F811
    inner = FakeClient(_plan_responder({"Stem one": "gpt-6.3-sol"}))
    code = rwm.main(["scripts/plan_retrieval_queries.py", "--max-cost-usd", "1",
                     "--plans-dir", str(pilot / "retrieval_plans")], client_factory=lambda: inner)
    assert code == rwm.STOPPED and len(inner.requests) == 2
    assert "STOPPED" in capsys.readouterr().err
    [run_dir] = list((pilot / "retrieval_plans").iterdir())
    assert [p.stem for p in (run_dir / "plans").glob("*.json")] == ["p0"]
    failures = {p.name: json.loads(p.read_text()) for p in (run_dir / "api_failures").glob("*.json")}
    assert {f["question_id"]: f["error"]["type"] for f in failures.values()} == {
        "p1": "ModelMismatch", "p2": "NotSentAfterModelMismatch"}
    calls = [json.loads(p.read_text()) for p in sorted((run_dir / "calls").glob("*.json"))]
    assert [c["model_returned"] for c in calls] == ["gpt-6.2-sol", "gpt-6.3-sol", None]
    assert calls[1]["cost_usd"] > 0 and calls[2]["cost_usd"] == 0
    # the run can be completed later with --resume, like any API failure
    resumed = FakeClient(_plan_responder({}))
    assert prq.main(["--max-cost-usd", "1", "--resume", str(run_dir)], client_factory=lambda: resumed) == 0
    assert sorted(p.stem for p in (run_dir / "plans").glob("*.json")) == ["p0", "p1", "p2"]


def test_planning_passes_when_every_response_names_the_expected_model(pilot, capsys):  # noqa: F811
    inner = FakeClient(_plan_responder({}))
    code = rwm.main(["scripts/plan_retrieval_queries.py", "--max-cost-usd", "1",
                     "--plans-dir", str(pilot / "retrieval_plans")], client_factory=lambda: inner)
    assert code == 0 and len(inner.requests) == 3
    assert "model check: 3 response(s), all named 'gpt-6.2-sol'" in capsys.readouterr().out


def test_a_condition_run_stops_sending_after_a_response_of_another_model(fake_data):  # noqa: F811
    scripted = _scripted_responder()

    def respond(request):
        response = scripted(request)
        return dataclasses.replace(response, response_model="gpt-6.2-sol-new" if "Stem 1" in request.user_prompt
                                   else "gpt-6.2-sol")
    inner = FakeClient(respond)
    runs = fake_data / "runs"
    code = rwm.main(["scripts/run_condition.py", "--condition", "C1", "--split", "pilot", "--allow-dirty",
                     "--runs-dir", str(runs)], client_factory=lambda: inner)
    assert code == rwm.STOPPED and len(inner.requests) == 2
    [run_dir] = list(runs.iterdir())
    assert sorted(p.stem for p in (run_dir / "predictions").glob("*.json")) == ["q0"]
    failures = {json.loads(p.read_text())["question_id"]: [c["error"]["type"] for c in
                                                            json.loads(p.read_text())["failed_calls"]]
                for p in (run_dir / "api_failures").glob("*.json")}
    assert failures == {"q1": ["ModelMismatch"], "q2": ["NotSentAfterModelMismatch"]}
    complete = json.loads((run_dir / "complete.json").read_text())
    assert complete["cost_usd"] == pytest.approx(2 * (1000 * 2.0 + 300 * 10.0) / 1e6)  # the mismatched call is paid


@pytest.mark.parametrize("models, code", [(["gpt-6.2-astra"] * 3, 7), (["gpt-6.2-astra", "other", "gpt-6.2-astra"], 4)])
def test_the_frozen_judge_gets_the_checking_client_unchanged(monkeypatch, models, code):
    seen = []

    def fake_main(argv, client_factory):
        client = client_factory()
        seen.extend([argv, type(client).__name__])
        for _ in models:
            client.complete(REQUEST)
        return 7

    answers = iter(models)
    monkeypatch.setattr(run_judge, "main", fake_main)
    inner = FakeClient(lambda request: named(next(answers)))
    assert rwm.main(["scripts/run_judge.py", "--x", "y"], client_factory=lambda: inner) == code
    assert seen == [["--x", "y"], "ModelCheckingClient"]
    assert len(inner.requests) == (3 if code == 7 else 2)
