"""The extension split test_ext: own data paths, the safeguards of the test split, redaction, cost cap (offline)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import freeze_key_findings
import judge_key_findings
import run_condition
import run_judge
import score_run
from experiment import inputs as data
from tests.fakes import FakeClient, make_response
from tests.test_c1_condition import _fake_git, _scripted_responder, _write_jsonl, fake_data  # noqa: F401  (fixture)
from tests.test_judge import GOLD_SENTINEL, _judge_responder

ROOT = Path(__file__).resolve().parents[1]
CONFIRM = "--i-confirm-config-frozen"


@pytest.fixture
def ext_data(fake_data, monkeypatch):  # noqa: F811
    """Three extension questions in a dataset and a retrieval directory of their own."""
    dataset, retrieval = fake_data / "dataset_ext", fake_data / "retrieval_ext"
    _write_jsonl(dataset / "inputs/test_ext_questions.jsonl",
                 [{"id": f"e{i}", "question": f"Stem {i} with an extension case?",
                   "options": {"A": "a", "B": "b", "C": "c", "D": "d"}} for i in range(3)])
    _write_jsonl(retrieval / "test_ext.jsonl",
                 [{"id": f"e{i}", "passages": [{"passage_id": f"Book:{i:06d}{j}", "rank": j + 1, "score": 1.0}
                                               for j in range(5)]} for i in range(3)])
    (retrieval / "manifest.json").write_text("{}", encoding="utf-8")
    _write_jsonl(dataset / "evaluator_only/test_ext_answers.jsonl",
                 [{"id": f"e{i}", "answer_idx": "A", "answer": GOLD_SENTINEL} for i in range(3)])
    monkeypatch.setattr(data, "EXT_DATASET_DIR", dataset)
    monkeypatch.setattr(data, "EXT_INPUTS_DIR", dataset / "inputs")
    monkeypatch.setattr(data, "EXT_RETRIEVAL_DIR", retrieval)
    return fake_data


def _run_ext(ext_data, monkeypatch, *extra, split="test_ext", tag="v1", dirty=False):
    monkeypatch.setattr(run_condition, "git_info", _fake_git(tag=tag, dirty=dirty))
    client = FakeClient(_scripted_responder())
    runs = ext_data / "runs"
    code = run_condition.main(["--condition", "C1", "--split", split, "--runs-dir", str(runs), *extra],
                              client_factory=lambda: client)
    return code, client, runs


# --------------------------------------------------------------------------- data paths

def test_splits_point_at_their_own_dataset_version():
    v02, v03 = ROOT / "data/versions/thesis-v0.2/inputs", ROOT / "data/versions/thesis-v0.3/inputs"
    assert data.question_file("pilot") == v02 / "pilot_questions.jsonl"
    assert data.question_file("test") == v02 / "test_questions.jsonl"
    assert data.question_file("test_ext") == v03 / "test_ext_questions.jsonl"
    assert data.retrieval_dir("pilot") == data.retrieval_dir("test") == data.RETRIEVAL_DIR
    assert data.retrieval_dir("test_ext") != data.RETRIEVAL_DIR
    assert [s for s in sorted(data.SPLIT_FILES) if data.is_held_out(s)] == ["test", "test_ext"]
    extension = {q.id for q in data.load_questions(data.question_file("test_ext"))}
    original = {q.id for s in ("pilot", "test") for q in data.load_questions(data.question_file(s))}
    assert len(extension) == 95 and not extension & original


# --------------------------------------------------------------------------- safeguards of the runner

@pytest.mark.parametrize("split", ["test", "test_ext"])
@pytest.mark.parametrize("extra, tag, dirty, message", [
    (["--max-cost-usd", "5"], "v1", False, CONFIRM),
    ([CONFIRM, "--max-cost-usd", "5", "--allow-dirty"], "v1", True, "dirty working tree"),
    ([CONFIRM, "--max-cost-usd", "5", "--allow-dirty"], None, False, "git tag"),
    ([CONFIRM], "v1", False, "--max-cost-usd"),
])
def test_held_out_safeguards(ext_data, monkeypatch, capsys, split, extra, tag, dirty, message):
    code, client, runs = _run_ext(ext_data, monkeypatch, *extra, split=split, tag=tag, dirty=dirty)
    err = capsys.readouterr().err
    assert code == 2 and message in err and split in err
    assert client.requests == [] and not runs.exists()


def test_ext_run_uses_the_extension_inputs_and_its_scores_are_redacted(ext_data, monkeypatch, capsys):
    code, client, runs = _run_ext(ext_data, monkeypatch, CONFIRM, "--max-cost-usd", "5")
    assert code == 0 and len(client.requests) == 3
    [run] = list(runs.iterdir())
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["split"] == "test_ext" and manifest["git_tag"] == "v1" and "_C1_test_ext_" in run.name
    assert manifest["question_ids"] == ["e0", "e1", "e2"] and len(manifest["passage_ids"]["e0"]) == 5
    assert manifest["inputs"]["questions"]["path"].endswith("dataset_ext/inputs/test_ext_questions.jsonl")
    assert manifest["inputs"]["retrieval"]["path"].endswith("retrieval_ext/test_ext.jsonl")
    for request in client.requests:
        assert GOLD_SENTINEL not in request.system_prompt + request.user_prompt

    capsys.readouterr()
    out = ext_data / "score.json"
    assert score_run.main([str(run), "--out", str(out)]) == 0  # the dataset version follows from the split
    score, printed = json.loads(out.read_text()), capsys.readouterr().out
    assert score["answers_redacted"] and score["answers"]["n_questions"] == 3 and score["answers"]["correct"] == 1
    assert all("gold" not in e and "correct" not in e for e in score["per_question"])
    assert GOLD_SENTINEL not in out.read_text() + printed
    assert "held-out" in score["note"]


def test_the_judge_runner_still_refuses_the_extension_split(ext_data, monkeypatch, capsys):
    _, _, runs = _run_ext(ext_data, monkeypatch, CONFIRM, "--max-cost-usd", "5")
    [run] = list(runs.iterdir())
    assert run_judge.main(["--run", f"C1={run}", "--dry-run", "--allow-dirty"], client_factory=lambda: None) == 2
    assert "pilot or test" in capsys.readouterr().err


# --------------------------------------------------------------------------- key findings

def _extract(ext_data, monkeypatch, *extra, dirty=False, responder=_judge_responder):
    monkeypatch.setattr(judge_key_findings, "git_info", _fake_git(dirty=dirty))
    client = FakeClient(responder)
    out = ext_data / "kf"
    code = judge_key_findings.main(["--splits", "test_ext", "--out-dir", str(out), *extra],
                                   client_factory=lambda: client)
    return code, client, out


@pytest.mark.parametrize("extra, dirty, message", [
    ([], False, "--max-cost-usd"),
    (["--max-cost-usd", "3", "--allow-dirty"], True, "dirty working tree"),
    (["--max-cost-usd", "nan"], False, "finite and positive"),
    (["--max-cost-usd", "0"], False, "finite and positive"),
])
def test_key_findings_safeguards(ext_data, monkeypatch, capsys, extra, dirty, message):
    code, client, out = _extract(ext_data, monkeypatch, *extra, dirty=dirty)
    assert code == 2 and message in capsys.readouterr().err
    assert client.requests == [] and not out.exists()


def test_key_findings_of_the_extension_read_inputs_only(ext_data, monkeypatch):
    opened = []
    original_open = Path.open

    def recording_open(self, *args, **kwargs):
        opened.append(str(self))
        return original_open(self, *args, **kwargs)
    monkeypatch.setattr(Path, "open", recording_open)
    code, client, out = _extract(ext_data, monkeypatch, "--max-cost-usd", "3")
    assert code == 0 and len(client.requests) == 3
    assert any(p.endswith("dataset_ext/inputs/test_ext_questions.jsonl") for p in opened)
    assert not any("evaluator_only" in p for p in opened)
    [run] = list(out.iterdir())
    assert run.name.endswith("_draft_abc1234")
    manifest = json.loads((run / "manifest.json").read_text())
    assert set(manifest["question_files"]) == {"test_ext"} and manifest["max_cost_usd"] == 3
    result = json.loads((run / "key_findings.json").read_text())
    assert set(result["questions"]) == {"e0", "e1", "e2"} and result["not_started"] == []
    assert {q["split"] for q in result["questions"].values()} == {"test_ext"}
    review = (run / "review.md").read_text()
    assert "## test_ext" in review and "### e2" in review and "cost cap" not in review
    assert all(GOLD_SENTINEL not in p.read_text() for p in run.rglob("*") if p.is_file())


def test_key_findings_stop_before_the_cap_can_be_exceeded(ext_data, monkeypatch):
    def expensive(request):  # every call uses the whole output allowance: $0.64 + input
        response = _judge_responder(request)
        response.output_tokens = request.max_output_tokens
        return response
    code, client, out = _extract(ext_data, monkeypatch, "--max-cost-usd", "1.5", responder=expensive)
    assert code == 0 and len(client.requests) == 2  # a third call could take the total over the cap
    [run] = list(out.iterdir())
    result = json.loads((run / "key_findings.json").read_text())
    assert result["cost_usd"] <= 1.5 and result["stopped_at_cost_cap"] and result["not_started"] == ["e2"]
    assert "Stopped at the cost cap: 1 question(s) not extracted:** e2" in (run / "review.md").read_text()


def test_a_failed_call_is_kept_as_an_invalid_result(ext_data, monkeypatch):
    def failing(request):
        if "Stem 1" in request.user_prompt:
            return make_response(None, ok=False, error={"type": "APIConnectionError", "message": "down"})
        return _judge_responder(request)
    code, _, out = _extract(ext_data, monkeypatch, "--max-cost-usd", "3", responder=failing)
    [run] = list(out.iterdir())
    result = json.loads((run / "key_findings.json").read_text())
    assert code == 0 and [q for q, v in result["questions"].items() if not v["valid"]] == ["e1"]


def test_key_findings_v1_still_reproduce_from_their_draft(tmp_path, monkeypatch):
    """The v1 freeze covers pilot and test only; the third split must not change it."""
    frozen = ROOT / "data/judge/key_findings/v1"
    manual = json.loads((frozen / "manual_edits.json").read_text())
    edits = [{**e, **{k: v for k, v in e["entry"].items() if k in ("finding", "question_quote")}}
             for e in manual["edits"]]
    edits_file = tmp_path / "edits.json"
    edits_file.write_text(json.dumps({**manual, "edits": edits}))
    draft = frozen.parent / manual["source_run_id"]
    monkeypatch.setattr("sys.argv", ["freeze_key_findings.py", str(draft), str(edits_file), str(tmp_path / "v1")])
    assert freeze_key_findings.main() == 0
    for path in frozen.iterdir():
        assert (tmp_path / "v1" / path.name).read_bytes() == path.read_bytes(), path.name
