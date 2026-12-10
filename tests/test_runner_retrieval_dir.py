"""Runner: --retrieval-dir chooses E_q; without it the run is as before (offline, fake client)."""

from __future__ import annotations

import json
import re

import pytest

import run_condition
from experiment import inputs as data
from experiment.records import sha256_file
from tests.fakes import FakeClient, make_response
from tests.test_c1_condition import _run, _scripted_responder, _write_jsonl, fake_data  # noqa: F401  (fixture)

QUESTIONS = ["q0", "q1", "q2"]
# the manifest keys of a C1 run before --retrieval-dir existed
MANIFEST_KEYS = {"run_id", "condition", "split", "started_at", "model_config", "config_file", "retry_policy",
                 "prompt_files", "schema", "inputs", "limit", "question_ids", "passage_ids", "git", "git_tag",
                 "allow_dirty", "max_cost_usd", "software"}


def _v2_ids() -> dict[str, list[str]]:
    """Another E_q: question i gets the passages of question i + 1, in reverse order."""
    return {qid: [f"Book:{(i + 1) % 3:06d}{j}" for j in reversed(range(10))] for i, qid in enumerate(QUESTIONS)}


def _write_records(directory, ids: dict[str, list[str]]) -> None:
    _write_jsonl(directory / "pilot.jsonl", [
        {"id": qid, "passages": [{"passage_id": pid, "rank": r, "score": 1.0} for r, pid in enumerate(pids, 1)]}
        for qid, pids in ids.items()])


def _v2_dir(root):
    """A retrieval directory made from the current corpus, with a corpus manifest that names it."""
    corpus = data.CORPUS_PASSAGES
    corpus_manifest = corpus.parent / "manifest.json"
    corpus_manifest.write_text(json.dumps({"corpus_version": "fake", "passages_sha256": sha256_file(corpus)}),
                               encoding="utf-8")
    directory = root / "retrieval_v2"
    _write_records(directory, _v2_ids())
    (directory / "manifest.json").write_text(json.dumps({
        "corpus_passages_sha256": sha256_file(corpus),
        "corpus_manifest_sha256": sha256_file(corpus_manifest)}), encoding="utf-8")
    return directory


def _shown_ids(request) -> list[str]:
    return re.findall(r"^\[(Book:\d+)\]$", request.user_prompt, flags=re.M)


def _failing_on(stem: str):
    good = _scripted_responder()

    def respond(request):
        if stem in request.user_prompt:
            return make_response(None, ok=False, error={"type": "APIConnectionError", "message": "down"})
        return good(request)
    return respond


def test_without_the_option_the_run_is_as_before(fake_data):  # noqa: F811
    _v2_dir(fake_data)  # present, but not used
    (data.CORPUS_PASSAGES.parent / "manifest.json").write_text("{}", encoding="utf-8")  # no check without the option
    code, client, runs = _run(fake_data)
    assert code == 0 and len(client.requests) == 3
    [run_dir] = list(runs.iterdir())
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert set(manifest) == MANIFEST_KEYS
    default = data.RETRIEVAL_DIR / "pilot.jsonl"
    assert manifest["inputs"]["retrieval"] == {"path": run_condition.rel(default), "sha256": sha256_file(default),
                                               "manifest_sha256": sha256_file(data.RETRIEVAL_DIR / "manifest.json")}
    bm25 = {qid: [f"Book:{i:06d}{j}" for j in range(10)] for i, qid in enumerate(QUESTIONS)}
    assert manifest["passage_ids"] == bm25
    assert [_shown_ids(r) for r in client.requests] == [bm25[q] for q in QUESTIONS]


def test_retrieval_dir_supplies_eq_and_is_recorded(fake_data):  # noqa: F811
    v2 = _v2_dir(fake_data)
    code, client, runs = _run(fake_data, ["--retrieval-dir", str(v2)])
    assert code == 0 and len(client.requests) == 3
    [run_dir] = list(runs.iterdir())
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert set(manifest) == MANIFEST_KEYS  # no new key: the path tells which E_q was used
    assert manifest["inputs"]["retrieval"] == {"path": run_condition.rel(v2 / "pilot.jsonl"),
                                               "sha256": sha256_file(v2 / "pilot.jsonl"),
                                               "manifest_sha256": sha256_file(v2 / "manifest.json")}
    assert manifest["passage_ids"] == _v2_ids()
    assert [_shown_ids(r) for r in client.requests] == [_v2_ids()[q] for q in QUESTIONS]


def _break(v2, breakage: str) -> None:
    manifest_path = v2 / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    corpus_manifest_path = data.CORPUS_PASSAGES.parent / "manifest.json"
    if breakage == "no manifest":
        manifest_path.unlink()
    elif breakage == "no split file":
        (v2 / "pilot.jsonl").unlink()
    elif breakage == "no corpus sha256":
        del manifest["corpus_passages_sha256"]
        manifest_path.write_text(json.dumps(manifest))
    elif breakage == "other passage file":
        manifest["corpus_passages_sha256"] = "0" * 64
        manifest_path.write_text(json.dumps(manifest))
    elif breakage == "corpus manifest names other passages":
        corpus_manifest_path.write_text(json.dumps({"corpus_version": "fake", "passages_sha256": "0" * 64}))
    elif breakage == "other corpus manifest":
        corpus_manifest = json.loads(corpus_manifest_path.read_text())
        corpus_manifest_path.write_text(json.dumps({**corpus_manifest, "notes": "changed"}))
    elif breakage == "empty record of the last question":
        _write_records(v2, {**_v2_ids(), "q2": []})
    elif breakage == "no record of the last question":
        _write_records(v2, {q: ids for q, ids in _v2_ids().items() if q != "q2"})
    else:
        raise AssertionError(breakage)


@pytest.mark.parametrize("breakage, message", [
    ("no manifest", "manifest.json does not exist"),
    ("no split file", "pilot.jsonl does not exist"),
    ("no corpus sha256", "records no corpus_passages_sha256"),
    ("other passage file", "another passage file"),
    ("corpus manifest names other passages", "names other passages"),
    ("other corpus manifest", "another corpus manifest"),
    ("empty record of the last question", "1 question(s) of the pilot split have no or an empty retrieval record"),
    ("no record of the last question", "1 question(s) of the pilot split have no or an empty retrieval record"),
])
def test_retrieval_dir_refuses_before_any_call(fake_data, capsys, breakage, message):  # noqa: F811
    v2 = _v2_dir(fake_data)
    _break(v2, breakage)
    code = run_condition.main(["--condition", "C1", "--split", "pilot", "--allow-dirty", "--limit", "1",
                               "--runs-dir", str(fake_data / "runs"), "--retrieval-dir", str(v2)],
                              client_factory=lambda: pytest.fail("client must not be created"))
    assert code == 2
    err = capsys.readouterr().err
    assert err.startswith("error: --retrieval-dir:") and message in err
    assert not (fake_data / "runs").exists()


def test_resume_needs_the_same_retrieval(fake_data, capsys):  # noqa: F811
    v2 = _v2_dir(fake_data)
    code, _, runs = _run(fake_data, ["--retrieval-dir", str(v2)], responder=_failing_on("Stem 1"))
    [run_dir] = list(runs.iterdir())
    assert code == 0 and not (run_dir / "predictions/q1.json").exists()

    refused = FakeClient(_scripted_responder())
    code = run_condition.main(["--condition", "C1", "--split", "pilot", "--allow-dirty", "--resume", str(run_dir)],
                              client_factory=lambda: refused)
    assert code == 2 and refused.requests == []
    assert "--retrieval-dir" in capsys.readouterr().err

    client = FakeClient(_scripted_responder())
    code = run_condition.main(["--condition", "C1", "--split", "pilot", "--allow-dirty", "--resume", str(run_dir),
                               "--retrieval-dir", str(v2)], client_factory=lambda: client)
    assert code == 0 and [_shown_ids(r) for r in client.requests] == [_v2_ids()["q1"]]
    assert (run_dir / "predictions/q1.json").exists()
