"""Retrieval v2, step 5: the sheet of 60 judged pairs for the manual check — offline."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

import judge_retrieval_relevance as jrr
import make_relevance_check_sheet as sheet_script
from evidence import relevance
from tests import relevance_world as world_lib
from tests.fakes import FakeClient
from tests.relevance_world import PASSAGE_MARKER, REASON_MARKER

ROOT = Path(__file__).resolve().parents[1]
openpyxl = pytest.importorskip("openpyxl")


@pytest.fixture
def world(tmp_path, monkeypatch):
    built = world_lib.build(tmp_path, monkeypatch)
    monkeypatch.setattr(jrr, "git_info", world_lib.fake_git())
    monkeypatch.setattr(sheet_script, "git_info", world_lib.fake_git())
    return built


def _judge(world, *extra) -> Path:
    client = FakeClient(world_lib.responder())
    assert jrr.main(world_lib.judge_args(world, *extra), client_factory=lambda: client) == 0
    [run_dir] = list(world["out_root"].iterdir())
    return run_dir


def _make(world, run_dir, sheet_dir=None):
    return sheet_script.main([str(run_dir), "--sheet-dir", str(sheet_dir or world["tmp"] / "sheets"),
                              "--key-dir", str(world["tmp"] / "keys"), "--passages", str(world["passages"])])


def test_the_sheet_holds_60_drawn_pairs_with_empty_columns_and_nothing_of_the_judge(world):
    run_dir = _judge(world)
    assert _make(world, run_dir) == 0
    [key_path] = list((world["tmp"] / "keys").iterdir())
    key = json.loads(key_path.read_text(encoding="utf-8"))
    pairs = [(p["question_id"], p["passage_id"])
             for p in json.loads((run_dir / "pairs.json").read_text(encoding="utf-8"))["pairs"]]
    drawn = random.Random(20261209).sample(sorted(pairs), 60)
    assert [(r["question_id"], r["passage_id"]) for r in key["rows"]] == drawn
    assert key["seed"] == 20261209 and key["population"]["pairs"] == 66
    assert PASSAGE_MARKER not in key_path.read_text(encoding="utf-8")

    [sheet_path] = list((world["tmp"] / "sheets").iterdir())
    assert key["sheet"]["sha256"] == sheet_script.sha256_file(sheet_path)
    workbook = openpyxl.load_workbook(sheet_path)
    assert workbook.sheetnames == ["definitions", "pairs"]
    rows = list(workbook["pairs"].iter_rows(values_only=True))
    assert list(rows[0]) == list(sheet_script.COLUMNS) and len(rows) == 61
    questions = {q["id"]: q for q in world_lib.QUESTIONS}
    for (qid, pid), row in zip(drawn, rows[1:]):
        assert row[1] == questions[qid]["question"]
        assert row[3] == f"[{pid}]\n{PASSAGE_MARKER} passage {int(pid.split(':')[1])} on a cardiology topic."
        assert row[4:] == (None, None, None)  # label, supports_options and notes are left empty
    text = "\n".join(str(c) for ws in workbook for r in ws.iter_rows(values_only=True) for c in r if c is not None)
    for forbidden in [REASON_MARKER, run_dir.name, "evaluator_only", "answer_idx", "bm25"] + list(world["dirs"]):
        assert forbidden not in text
    validations = workbook["pairs"].data_validations.dataValidation
    assert [v.formula1 for v in validations] == ['"mechanism,topical,irrelevant"']


def test_the_definitions_are_copied_verbatim_from_the_judge_prompt(world):
    system = (relevance.PROMPT_DIR / "system.md").read_text(encoding="utf-8")
    lines = sheet_script.definitions(system)
    assert lines[0].startswith("Judge only what the passage states.") and lines[0] in system
    assert lines[2].startswith("1. `label`") and lines[-1].startswith("2. `supports_options`")
    assert "\n".join(lines[2:]) in system and "3. `reason`" not in "\n".join(lines)


def test_refuses_a_sheet_inside_the_repository_and_a_run_with_pairs_left(world):
    run_dir = _judge(world, "--limit", "5")
    assert _make(world, run_dir, sheet_dir=ROOT / "experiments/manual_eval") == 2
    assert _make(world, run_dir) == 2  # 61 pairs have no judgment yet
    assert not (world["tmp"] / "sheets").exists() and not (world["tmp"] / "keys").exists()


def test_the_sheet_and_the_key_are_written_once(world):
    run_dir = _judge(world)
    assert _make(world, run_dir) == 0
    assert _make(world, run_dir) == 2
