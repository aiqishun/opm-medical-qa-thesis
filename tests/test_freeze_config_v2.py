"""scripts/freeze_config_v2.py on a small git repository: written once; --check covers every part."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

import freeze_config_v2 as fz

VECTORS = "data/corpus/medqa-textbooks-en-v1/medcpt/enc/article_vectors.f32"


def _write(root: Path, rel: str, content: str | bytes) -> str:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    data = content if isinstance(content, bytes) else content.encode("utf-8")
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def _json(root: Path, rel: str, obj) -> str:
    return _write(root, rel, json.dumps(obj))


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.email=t@example.invalid", "-c", "user.name=t", *args], cwd=root, check=True,
                   capture_output=True)


@pytest.fixture
def world(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    # v1: C1 and the judge, two data groups, FROZEN.json and the code of the v1 tag
    c1 = {rel: _write(root, rel, f"text of {rel}")
          for rel in ("prompts/c1/system.md", "schemas/c1_output.schema.json", "configs/c1.json")}
    judge = {rel: _write(root, rel, f"text of {rel}")
             for rel in ("prompts/judge/support/system.md", "schemas/judge_support.schema.json", "configs/judge.json")}
    passages_sha = _write(root, fz.PASSAGES, '{"id": "Book:1", "text": "t"}\n')
    data = {"retrieval": {"experiments/retrieval/bm25/pilot.jsonl":
                          _write(root, "experiments/retrieval/bm25/pilot.jsonl", "{}\n")},
            "corpus_manifest": {fz.CORPUS_MANIFEST: _json(root, fz.CORPUS_MANIFEST, {"passages_sha256": passages_sha})}}
    _json(root, fz.V1, {"frozen_date": "2026-12-01", "tag": fz.V1_TAG,
                        "conditions": {"C1": {"files": c1}, "C4": {"definition": "C3 round 0"}},
                        "judge": {"files": judge}, "data": data, "retry_policy": "r"})
    for rel in ("src/agents/a.py", "src/llm/client.py", "src/evidence_graph/validate.py", "src/judge/caller.py",
                "scripts/run_judge.py", "scripts/score_judge.py"):
        _write(root, rel, f"# {rel}\n")
    _write(root, ".gitignore", "__pycache__/\n")
    _git(root, "init", "-q")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "v1")
    _git(root, "tag", fz.V1_TAG)
    # retrieval v2
    for rel in ("prompts/retrieval_query_plan/system.md", "prompts/retrieval_query_plan/user.md",
                "schemas/retrieval_query_plan.json", "prompts/retrieval_relevance_judge/system.md",
                "prompts/retrieval_relevance_judge/user.md", "schemas/retrieval_relevance_judge.json",
                fz.WEIGHT_CHECK, f"{fz.SELECTED_DIR}/pilot.jsonl", *fz.CODE):
        _write(root, rel, f"text of {rel}\n")
    _json(root, fz.QUERY_PLANNING["config"], {"model": "planner", "reasoning_effort": "medium",
                                              "max_output_tokens": 16000})
    _json(root, fz.RELEVANCE_JUDGE["config"], {"model": "judge", "reasoning_effort": "medium",
                                               "max_output_tokens": 16000, "shuffle_seed": 1})
    _json(root, fz.HYBRID_CONFIG, {"rrf_k": 60, "k_c": [30, 50, 100], "top_k": 10, "bm25": {"k1": 1.5, "b": 0.75}})
    _json(root, fz.MEDCPT_CONFIG, {"article_encoder": {"repo": "a/article", "revision": "r1", "max_length": 512},
                                   "query_encoder": {"repo": "a/query", "revision": "r2", "max_length": 64},
                                   "cross_encoder": {"repo": "a/cross", "revision": "r3", "max_length": 512},
                                   "dtype": "float32"})
    vectors_sha = _write(root, VECTORS, b"\x00" * 24)
    _json(root, fz.ENCODING_MANIFEST, {"run_id": "enc", "vectors": {"path": VECTORS, "sha256": vectors_sha, "rows": 2,
                                                                    "dim": 3, "dtype": "float32"}})
    _json(root, f"{fz.SELECTED_DIR}/manifest.json", {
        "variant": {"name": fz.SELECTED, "k_c": 30, "original_channel": "dropped", "reranker_scoring": "concept"},
        "run_id": "retrieval-run", "git": {"short": "abc1234"}, "vectors": {"run_id": "enc"},
        "corpus_passages_sha256": passages_sha})
    _json(root, fz.SCORES, {"selection": {"selected": fz.SELECTED, "rule": ["the highest mean mechanism@10"]},
                            "judge_run": {"run_id": "judge-run"}})
    return root


def _main(root: Path, *args: str) -> int:
    return fz.main(list(args), root=root)


def _written(root: Path) -> dict:
    assert _main(root, "--write", "--date", "2026-12-10") == 0
    return json.loads((root / fz.OUT).read_text())


def test_written_once_and_the_check_passes(world, capsys):
    frozen = _written(world)
    assert frozen["v1"] == json.loads((world / fz.V1).read_text())
    assert frozen["tag"] is None and frozen["planned_tag"] == "thesis-test-v2"
    assert frozen["v1_code"] == {"unchanged_since_tag": "thesis-test-v1", "paths": fz.V1_CODE}
    assert frozen["evaluation_inputs_v0_3"]["status"] == "pending"
    r = frozen["retrieval_v2"]
    assert r["retrieval"]["selected_variant"] == {"name": fz.SELECTED, "k_c": 30, "original_channel": "dropped",
                                                  "reranker_scoring": "concept", "rrf_k": 60, "top_k": 10,
                                                  "bm25": {"k1": 1.5, "b": 0.75}}
    assert r["retrieval"]["selection"]["judge_run"] == "judge-run"
    assert r["models"]["medcpt"] == {"article_encoder": {"repo": "a/article", "revision": "r1"},
                                     "query_encoder": {"repo": "a/query", "revision": "r2"},
                                     "cross_encoder": {"repo": "a/cross", "revision": "r3"}}
    assert r["models"]["weights"] == {"weights_file": "pytorch_model.bin", "use_safetensors": False,
                                      "hf_hub_offline": True}
    assert set(r["query_planning"]["files"]) == {"prompts/retrieval_query_plan/system.md",
                                                 "prompts/retrieval_query_plan/user.md",
                                                 "schemas/retrieval_query_plan.json", "configs/retrieval_query_plan.json"}
    assert r["query_planning"]["model"] == "planner" and r["relevance_judge"]["settings"]["shuffle_seed"] == 1
    assert set(r["data"]["local_files"]) == {VECTORS, fz.PASSAGES}
    assert set(r["code"]) == set(fz.CODE)

    before = (world / fz.OUT).read_bytes()
    capsys.readouterr()
    assert _main(world, "--check") == 0
    out = capsys.readouterr().out
    assert "v1: identical to configs/FROZEN.json" in out
    assert f"v1, {fz.PROMPT_FILES_OF_V1}: 6 files, all hashes match" in out
    assert "no difference from thesis-test-v1" in out
    assert "evaluation_inputs_v0_3: pending" in out and "FROZEN_v2.json: all hashes match" in out
    assert _main(world, "--write", "--date", "2026-12-11") == 2  # written once
    assert (world / fz.OUT).read_bytes() == before


def _modify(rel: str):
    return lambda root: (root / rel).write_text("changed\n")


@pytest.mark.parametrize("change, expected", [
    (_modify("prompts/c1/system.md"), "v1: prompts/c1/system.md"),
    (_modify("configs/judge.json"), "v1: configs/judge.json"),
    (_modify("experiments/retrieval/bm25/pilot.jsonl"), "v1: experiments/retrieval/bm25/pilot.jsonl"),
    (lambda root: _json(root, fz.V1, {**json.loads((root / fz.V1).read_text()), "retry_policy": "other"}),
     "v1 differs from configs/FROZEN.json"),
    (_modify("src/agents/a.py"), "v1_code: src/agents/a.py: differs from thesis-test-v1"),
    (lambda root: _write(root, "src/llm/extra.py", "x = 1\n"), "v1_code: src/llm/extra.py: untracked"),
    (_modify("prompts/retrieval_query_plan/system.md"), "retrieval_v2 query planning: prompts/retrieval_query_plan"),
    (lambda root: _write(root, "prompts/retrieval_relevance_judge/extra.md", "x"),
     "retrieval_v2 relevance judge: files added or removed"),
    (_modify(fz.MEDCPT_CONFIG), f"retrieval_v2 retrieval configs: {fz.MEDCPT_CONFIG}"),
    (_modify(fz.SCORES), f"retrieval_v2 selection: {fz.SCORES}"),
    (_modify(f"{fz.SELECTED_DIR}/pilot.jsonl"), f"retrieval_v2 pilot E_q: {fz.SELECTED_DIR}/pilot.jsonl"),
    (_modify(fz.WEIGHT_CHECK), f"retrieval_v2 model check: {fz.WEIGHT_CHECK}"),
    (_modify(VECTORS), f"retrieval_v2 local data files: {VECTORS}"),
    (lambda root: (root / fz.PASSAGES).unlink(), f"retrieval_v2 local data files: {fz.PASSAGES}"),
    (_modify("scripts/run_condition.py"), "retrieval_v2 code: scripts/run_condition.py"),
])
def test_the_check_reports_every_kind_of_difference(world, capsys, change, expected):
    _written(world)
    change(world)
    capsys.readouterr()
    assert _main(world, "--check") == 1
    assert expected in capsys.readouterr().out


def test_the_v0_3_part_once_filled_is_checked(world, capsys):
    frozen = _written(world)
    rel = "data/versions/thesis-v0.3/inputs/test_questions.jsonl"
    frozen["evaluation_inputs_v0_3"] = {"status": "recorded", "files": {rel: _write(world, rel, "{}\n")}}
    (world / fz.OUT).write_text(json.dumps(frozen))
    capsys.readouterr()
    assert _main(world, "--check") == 0
    assert "evaluation_inputs_v0_3: 1 files, all hashes match" in capsys.readouterr().out
    (world / rel).write_text("changed\n")
    assert _main(world, "--check") == 1
    assert f"evaluation_inputs_v0_3: {rel}" in capsys.readouterr().out


@pytest.mark.parametrize("breakage, message", [
    (_modify("prompts/c1/system.md"), "v1: prompts/c1/system.md"),
    (_modify(VECTORS), f"retrieval_v2 local data files: {VECTORS}"),
    (lambda root: _json(root, fz.SCORES, {"selection": {"selected": "kc30-orig-max", "rule": []},
                                          "judge_run": {"run_id": "j"}}), "selected kc30-orig-max"),
    (lambda root: _json(root, fz.ENCODING_MANIFEST, {"run_id": "other", "vectors": {
        "path": VECTORS, "sha256": "0" * 64, "rows": 2, "dim": 3, "dtype": "float32"}}), "used the vectors of enc"),
])
def test_write_refuses_before_writing(world, capsys, breakage, message):
    breakage(world)
    assert _main(world, "--write", "--date", "2026-12-10") == 2
    assert message in capsys.readouterr().err
    assert not (world / fz.OUT).exists()


# --------------------------------------------------------------------------- the update before the tag (2026-12-21)

def _ready_for_update(root: Path) -> dict:
    """The world after the merge: run_judge.py changed up to thesis-test-v1.1, the v0.3 inputs, new code files."""
    frozen = _written(root)
    _write(root, "scripts/run_judge.py", "# scripts/run_judge.py, with the extension split\n")
    _git(root, "add", "scripts/run_judge.py")
    _git(root, "commit", "-q", "-m", "extension split")
    _git(root, "tag", fz.V1_1_TAG)
    for name in ("pilot_questions.jsonl", "test_questions.jsonl", "test_ext_questions.jsonl"):
        _write(root, f"{fz.V03_INPUTS}/{name}", f"{{\"{name}\": 1}}\n")
    for rel in [p for group in fz.EVALUATION_INPUTS.values() for p in group]:
        _write(root, rel, f"text of {rel}\n")
    _write(root, "scripts/run_condition.py", "changed by the merge\n")
    for rel in fz.EXP2_CODE:
        _write(root, rel, f"text of {rel}\n")
    return frozen


def test_the_update_recomputes_three_parts_once(world, capsys):
    before = _ready_for_update(world)
    capsys.readouterr()
    assert _main(world, "--check") == 1
    out = capsys.readouterr().out
    assert "v1_code: scripts/run_judge.py: differs from thesis-test-v1" in out
    assert "retrieval_v2 code: scripts/run_condition.py" in out

    assert _main(world, "--update-before-tag", "--date", "2026-12-21") == 0
    after = json.loads((world / fz.OUT).read_text())
    unchanged = ("prepared_date", "tag", "planned_tag", "decision_record", "v1")
    assert {k: after[k] for k in unchanged} == {k: before[k] for k in unchanged}
    assert {k: v for k, v in after["retrieval_v2"].items() if k != "code"} == \
        {k: v for k, v in before["retrieval_v2"].items() if k != "code"}
    assert after["v1_code"] == {"unchanged_since_tag": "thesis-test-v1.1", "paths": fz.V1_CODE}
    assert list(after["retrieval_v2"]["code"]) == fz.CODE + fz.EXP2_CODE
    v03 = after["evaluation_inputs_v0_3"]
    assert v03["status"] == "frozen" and v03["groups"]["question_inputs_v0_3"] == [
        f"{fz.V03_INPUTS}/{n}" for n in ("pilot_questions.jsonl", "test_ext_questions.jsonl", "test_questions.jsonl")]
    assert len(v03["files"]) == 3 + 3 + 1 + 4 and not any("evaluator_only" in p for p in v03["files"])
    [update] = after["updates"]
    assert update["date"] == "2026-12-21" and update["decision_record"] == fz.UPDATE_RECORD
    assert update["replaced"]["v1_code.unchanged_since_tag"] == "thesis-test-v1"
    assert update["replaced"]["retrieval_v2.code"] == {"scripts/run_condition.py":
                                                       before["retrieval_v2"]["code"]["scripts/run_condition.py"]}
    assert update["replaced"]["evaluation_inputs_v0_3"]["status"] == "pending"
    assert update["added"]["retrieval_v2.code"] == fz.EXP2_CODE
    assert update["v1_code_changed_between_tags"] == ["scripts/run_judge.py"]

    capsys.readouterr()
    assert _main(world, "--check") == 0
    out = capsys.readouterr().out
    assert "no difference from thesis-test-v1.1" in out and "evaluation_inputs_v0_3: 11 files, all hashes match" in out
    text = (world / fz.OUT).read_bytes()
    assert _main(world, "--update-before-tag", "--date", "2026-12-22") == 2  # once
    assert "has been made" in capsys.readouterr().err and (world / fz.OUT).read_bytes() == text

    _write(world, f"{fz.V03_INPUTS}/extra.jsonl", "{}\n")
    assert _main(world, "--check") == 1
    assert f"files added or removed in {fz.V03_INPUTS}" in capsys.readouterr().out


@pytest.mark.parametrize("breakage, message", [
    (_modify("src/agents/a.py"), "v1_code differs from thesis-test-v1.1: src/agents/a.py"),
    (lambda root: _write(root, "src/judge/new.py", "x\n"), "v1_code differs from thesis-test-v1.1: src/judge/new.py"),
    (_modify("prompts/retrieval_query_plan/system.md"), "not updated; differences remain"),
    (_modify("prompts/c1/system.md"), "v1: prompts/c1/system.md"),
    (lambda root: (root / fz.EVALUATION_INPUTS["judge_ext_config"][0]).unlink(), "judge_ext.json"),
])
def test_the_update_refuses_and_writes_nothing(world, capsys, breakage, message):
    _ready_for_update(world)
    breakage(world)
    before = (world / fz.OUT).read_bytes()
    capsys.readouterr()
    assert _main(world, "--update-before-tag", "--date", "2026-12-21") == 2
    assert message in capsys.readouterr().err
    assert (world / fz.OUT).read_bytes() == before and not (world / (fz.OUT + ".incomplete")).exists()


def test_the_update_needs_a_date(world):
    _ready_for_update(world)
    with pytest.raises(SystemExit):
        _main(world, "--update-before-tag")
