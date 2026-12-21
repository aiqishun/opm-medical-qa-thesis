"""Sending again the judge calls that failed with HTTP 503 (offline, on fake extension runs)."""

from __future__ import annotations

import dataclasses
import json
import shutil
from collections import Counter
from pathlib import Path

import pytest

import fill_judge_failures as fill
import run_judge
from experiment.records import sha256_text
from score_judge import _read_calls
from tests.fakes import FakeClient, make_response
from tests.test_c1_condition import _fake_git, fake_data  # noqa: F401  (fixture)
from tests.test_ext_judge_stats import CONFIRM, held_out_runs  # noqa: F401  (fixture)
from tests.test_ext_split import ext_data  # noqa: F401  (fixture)
from tests.test_judge import _judge_responder


def _hash(request) -> str:
    """The judge input hash of a request (task + system prompt + user prompt)."""
    task = request.schema_name.removeprefix("judge_")
    return sha256_text(task + "\n" + request.system_prompt + "\n" + request.user_prompt)


def _api_error(code: int):
    message = f"Error code: {code} - {{'error': {{'code': 'server_is_overloaded'}}}}" if code == 503 \
        else f"Error code: {code}"
    return make_response(None, ok=False, error={"type": "APIStatusError", "message": message, "status_code": code})


def _snapshot(run: Path) -> dict[Path, bytes]:
    return {p.relative_to(run): p.read_bytes() for p in run.rglob("*") if p.is_file()}


@pytest.fixture
def failed_run(held_out_runs, monkeypatch):  # noqa: F811
    """An extension judge run in which two calls got HTTP 503 and one got HTTP 500."""
    plan = {"judge_coverage": [503, 500], "judge_support": [503]}
    failed = {}

    def responder(request):
        codes = plan.get(request.schema_name)
        if codes:
            failed[_hash(request)] = (codes[0], request)
            return _api_error(codes.pop(0))
        return _judge_responder(request)

    monkeypatch.setattr(run_judge, "git_info", _fake_git(tag=None))
    monkeypatch.setattr(run_judge, "changed_since", lambda root, ref, paths: [])
    runs, out = held_out_runs["runs"], held_out_runs["root"] / "judge"
    args = ["--run", f"C1={runs['test_ext', 'C1']}", "--run", f"C2={runs['test_ext', 'C2']}",
            "--run", f"C4={runs['test_ext', 'C3']}:round0", "--run", f"C3={runs['test_ext', 'C3']}:fewest",
            "--key-findings", str(held_out_runs["findings"]["test_ext"]), "--config", str(held_out_runs["config"]),
            "--confirm-cost", "--max-cost-usd", "50", "--out-dir", str(out), CONFIRM]
    assert run_judge.main(args, client_factory=lambda: FakeClient(responder)) == 0
    assert sorted(code for code, _ in failed.values()) == [500, 503, 503]
    [run] = out.iterdir()
    runs_dir = held_out_runs["root"] / "all_runs"  # the fill finds the judged runs by run id
    for cond in ("C1", "C2", "C3"):
        shutil.copytree(runs["test_ext", cond], runs_dir / runs["test_ext", cond].name)
    decision = held_out_runs["root"] / "decision.md"
    decision.write_text("# Decision record\n", encoding="utf-8")
    overloaded = {h: request for h, (code, request) in failed.items() if code == 503}
    return {**held_out_runs, "run": run, "runs_dir": runs_dir, "decision": decision, "overloaded": overloaded}


def _fill(env, monkeypatch, responder=None, *extra, dirty=False, changed=(), cap="2", config=None):
    seen, sleeps = [], []
    monkeypatch.setattr(fill, "git_info", _fake_git(tag=None, dirty=dirty))
    monkeypatch.setattr(fill, "changed_since", lambda root, ref, paths: seen.append((ref, paths)) or list(changed))
    client = FakeClient(responder or _judge_responder)
    args = [str(env["run"]), "--max-cost-usd", cap, "--decision-record", str(env["decision"]),
            "--config", str(config or env["config"]), "--runs-dir", str(env["runs_dir"]), *extra]
    code = fill.main(args, client_factory=lambda: client, sleep=sleeps.append)
    return code, client, sleeps, seen


def _summary(run: Path, number: int = 1) -> dict:
    return json.loads((run / "fills" / f"{number:02d}.json").read_text(encoding="utf-8"))


def test_only_the_503_failures_are_sent_again_with_the_recorded_inputs(failed_run, monkeypatch):
    run, overloaded = failed_run["run"], failed_run["overloaded"]
    before = _snapshot(run)
    last = max(int(p.name.split("_")[0]) for p in (run / "calls").glob("*.json"))
    code, client, sleeps, seen = _fill(failed_run, monkeypatch)
    assert code == 0 and sleeps == []
    assert {_hash(r): r for r in client.requests} == overloaded  # the same requests, byte for byte; not the 500
    after = _snapshot(run)
    assert {k: v for k, v in after.items() if k in before} == before  # nothing that existed changed
    new_calls = sorted(str(k) for k in set(after) - set(before) if k.parts[0] == "calls")
    assert set(after) - set(before) == {Path("fills/01.json"), *map(Path, new_calls)}
    assert [int(Path(n).name.split("_")[0]) for n in new_calls] == [last + 1, last + 2]
    calls = _read_calls(run)  # scoring now uses the new records
    for digest in overloaded:
        assert calls[digest]["parse"]["valid"] and calls[digest]["call_index"] > last
        assert calls[digest]["fill"]["number"] == 1 and calls[digest]["fill"]["attempt"] == 1
        assert (run / calls[digest]["fill"]["failed_call"]).exists()
    summary = _summary(run)
    assert summary["calls"] == 2 and summary["stopped"] is None and summary["expected_model"] == "fake-model-2026-01-01"
    assert [o["result"] for o in summary["inputs"]] == ["judged", "judged"]
    assert summary["remaining_api_failures"]["count"] == 1  # the HTTP 500 failure is left alone
    assert summary["retry_policy"] == {"status_code": 503, "max_retries": 3, "waits_s": [30, 60, 120]}
    assert summary["decision_record"]["sha256"] == sha256_text("# Decision record\n")
    assert {ref for ref, _ in seen} == {"c" * 40, "t1"}  # the run's commit and its tag
    assert all(paths == run_judge.EXT_FROZEN_PATHS for _, paths in seen)


def test_a_503_is_sent_again_at_most_three_more_times_with_growing_waits(failed_run, monkeypatch):
    run = failed_run["run"]
    persistent, recovers = sorted(failed_run["overloaded"])
    sends = Counter()

    def responder(request):
        digest = _hash(request)
        sends[digest] += 1
        if digest == persistent or (digest == recovers and sends[digest] <= 2):
            return _api_error(503)
        return _judge_responder(request)

    code, client, sleeps, _ = _fill(failed_run, monkeypatch, responder)
    assert code == 0 and sends == {persistent: 4, recovers: 3}
    assert sorted(sleeps) == [30, 30, 60, 60, 120]
    calls = _read_calls(run)
    assert not calls[persistent]["api_ok"] and calls[persistent]["fill"]["attempt"] == 4  # the failure stays
    assert calls[recovers]["parse"]["valid"] and calls[recovers]["fill"]["attempt"] == 3
    summary = _summary(run)
    assert summary["calls"] == 7 and summary["remaining_api_failures"]["count"] == 2
    results = {o["input_sha256"]: o["result"] for o in summary["inputs"]}
    assert results == {persistent: "failed (HTTP 503)", recovers: "judged"}

    # A later fill sends only the input that still fails, and numbers its calls after the last one.
    last = max(int(p.name.split("_")[0]) for p in (run / "calls").glob("*.json"))
    code, client, _, _ = _fill(failed_run, monkeypatch)
    assert code == 0 and [_hash(r) for r in client.requests] == [persistent]
    second = _summary(run, 2)
    assert second["inputs"][0]["failed_call"] == f"calls/{last:04d}_{calls[persistent]['task']}_{persistent[:12]}.json"
    assert second["remaining_api_failures"]["count"] == 1 and _read_calls(run)[persistent]["call_index"] == last + 1


def test_a_response_from_another_model_stops_the_fill_and_stays_out_of_scoring(failed_run, monkeypatch, capsys):
    run = failed_run["run"]
    before = _read_calls(run)
    code, client, _, _ = _fill(failed_run, monkeypatch,
                               lambda r: dataclasses.replace(_judge_responder(r), response_model="other-model"))
    assert code == 4 and len(client.requests) == 1 and "model mismatch" in capsys.readouterr().err
    [kept] = (run / "fills/01_model_mismatch").iterdir()
    assert json.loads(kept.read_text())["model_returned"] == "other-model"
    assert _read_calls(run) == before
    assert _summary(run)["stopped"].startswith("model mismatch")


def test_an_api_error_other_than_503_stops_the_fill(failed_run, monkeypatch, capsys):
    code, client, sleeps, _ = _fill(failed_run, monkeypatch, lambda r: _api_error(401))
    assert code == 4 and len(client.requests) == 1 and sleeps == []
    assert "other than 503" in capsys.readouterr().err
    assert _summary(failed_run["run"])["remaining_api_failures"]["count"] == 3


def test_the_fill_stops_when_the_next_reservation_does_not_fit_under_the_cap(failed_run, monkeypatch, capsys):
    monkeypatch.setattr(run_judge, "reserve_cost", lambda task, values: 600_000)  # $0.60 per call
    code, client, _, _ = _fill(failed_run, monkeypatch, cap="0.61")  # one fake call costs $0.02
    assert code == 4 and len(client.requests) == 1 and "cost cap" in capsys.readouterr().err
    summary = _summary(failed_run["run"])
    assert summary["cost_usd"] == pytest.approx(0.02) and summary["stopped"].startswith("cost cap")
    assert [o["result"] for o in summary["inputs"]] == ["judged", "failed (HTTP 503)"]
    assert summary["inputs"][1]["calls"] == []


def _tamper(env, change):
    if change == "key_findings":
        path = env["findings"]["test_ext"]
        path.write_text(path.read_text() + " ")
    elif change == "run_manifest":
        [c1] = env["runs_dir"].glob("*_C1_*")
        (c1 / "manifest.json").write_text((c1 / "manifest.json").read_text() + " ")
    elif change == "prediction":  # the judged outputs changed after judging (manifest untouched)
        [c1] = env["runs_dir"].glob("*_C1_*")
        path = sorted((c1 / "predictions").glob("*.json"))[0]
        text = path.read_text()
        assert "Sentence 0." in text
        path.write_text(text.replace("Sentence 0.", "Sentence zero."))
    elif change == "incomplete":
        (env["run"] / "complete.json").unlink()
    elif change == "failed_record":  # a recorded request that the rebuilt one does not match
        for path in sorted((env["run"] / "calls").glob("*.json")):
            record = json.loads(path.read_text())
            if record["input_sha256"] in env["overloaded"]:
                record["parameters"]["max_output_tokens"] += 1
                path.write_text(json.dumps(record))
                return


@pytest.mark.parametrize("change, options, message", [
    (None, {"dirty": True}, "dirty working tree"),
    (None, {"changed": ["prompts/judge/support/system.md"]}, "judge files differ from"),
    (None, {"config": "other"}, "not the judge config pinned"),
    (None, {"cap": "0.0001"}, "below the reservation of one call"),
    ("key_findings", {}, "are not the frozen ones the run used"),
    ("run_manifest", {}, "its manifest changed"),
    ("prediction", {}, "rebuilt judge items differ from items.json"),
    ("incomplete", {}, "no complete.json"),
    ("failed_record", {}, "the rebuilt request differs from the recorded one"),
])
def test_the_fill_is_refused_before_any_call(failed_run, monkeypatch, capsys, change, options, message):
    run = failed_run["run"]
    _tamper(failed_run, change)
    if options.get("config"):
        options = {**options, "config": failed_run["root"] / "other.json"}
        options["config"].write_text(failed_run["config"].read_text() + " ")
    before = _snapshot(run)
    code, client, _, _ = _fill(failed_run, monkeypatch, **options)
    assert code == 2 and message in capsys.readouterr().err
    assert client.requests == [] and _snapshot(run) == before


def test_a_dry_run_sends_nothing_and_a_filled_run_needs_no_fill(failed_run, monkeypatch, capsys):
    run = failed_run["run"]
    before = _snapshot(run)
    code, client, _, _ = _fill(failed_run, monkeypatch, None, "--dry-run")
    assert code == 0 and client.requests == [] and _snapshot(run) == before
    assert "2 inputs whose latest call failed with HTTP 503; 1 other API failures" in capsys.readouterr().out
    assert _fill(failed_run, monkeypatch)[0] == 0
    filled = _snapshot(run)
    code, client, _, _ = _fill(failed_run, monkeypatch)
    assert code == 0 and client.requests == [] and _snapshot(run) == filled
    assert "nothing to fill" in capsys.readouterr().out
