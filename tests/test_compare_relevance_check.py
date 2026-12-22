"""Retrieval v2: the author's labels against the relevance judge's on the manual check — offline, invented data."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import compare_relevance_check as check
import judge_retrieval_relevance as jrr
import make_relevance_check_sheet as sheet_script
from evidence import relevance
from experiment.records import sha256_file
from tests import relevance_world as world_lib
from tests.fakes import FakeClient
from tests.relevance_world import PASSAGE_MARKER, REASON_MARKER

openpyxl = pytest.importorskip("openpyxl")
NOTE_MARKER = "NOTETEXTMARKER"
OUTPUTS = ["agreement.json", "agreement.md", "pairs.json"]


def _row(author_label, judge_label, author="", judge=""):
    return {"row": "R00", "question_id": "q", "passage_id": "p",
            "author_label": author_label, "author_supports_options": list(author),
            "judge_label": judge_label, "judge_supports_options": list(judge)}


def _agreements(result):
    return [result["label"]["three_classes"], result["label"]["mechanism_against_other"],
            result["supports_options"]["yes_no_judgments"]]


# --------------------------------------------------------------------------- the measures

def test_full_agreement_is_1():
    result = check.measures([_row("mechanism", "mechanism", "AC", "AC"), _row("topical", "topical"),
                             _row("irrelevant", "irrelevant", "B", "B")])
    for a in _agreements(result):
        assert a["raw_agreement"] == 1 and a["cohen_kappa"] == 1 and a["kappa_note"] is None
    assert result["supports_options"]["identical_sets"]["share"] == 1
    direction = result["direction_of_disagreements"]
    assert direction["label"] == {"judge_higher": 0, "author_higher": 0, "cells": []}
    assert set(direction["supports_options"].values()) == {0}


def test_known_values():
    rows = [_row("mechanism", "mechanism", "A", "A"), _row("mechanism", "mechanism", "AB", "A"),
            _row("mechanism", "mechanism", "", "C"), _row("mechanism", "topical", "B", "D"),
            _row("topical", "mechanism"), _row("topical", "mechanism"), _row("topical", "topical"),
            _row("topical", "topical"), _row("irrelevant", "irrelevant"), _row("irrelevant", "topical", "CD", "")]
    result = check.measures(rows)
    three, two, yes_no = _agreements(result)
    assert three["confusion_matrix"] == {"rows": "author", "columns": "judge", "matrix": {
        "mechanism": {"mechanism": 3, "topical": 1, "irrelevant": 0},
        "topical": {"mechanism": 2, "topical": 2, "irrelevant": 0},
        "irrelevant": {"mechanism": 0, "topical": 1, "irrelevant": 1}}}
    assert three["raw_agreement"] == 0.6 and three["expected_agreement"] == pytest.approx(0.38)
    assert three["cohen_kappa"] == pytest.approx(0.22 / 0.62)
    assert two["confusion_matrix"]["matrix"] == {"mechanism": {"mechanism": 3, "other": 1},
                                                 "other": {"mechanism": 2, "other": 4}}
    assert two["raw_agreement"] == 0.7 and two["cohen_kappa"] == pytest.approx(0.4)

    options = result["supports_options"]
    assert options["identical_sets"] == {"pairs": 10, "identical": 6, "share": 0.6, "of_these_both_empty": 5}
    assert yes_no["n"] == 40 and yes_no["confusion_matrix"]["matrix"] == {"yes": {"yes": 2, "no": 4},
                                                                         "no": {"yes": 2, "no": 32}}
    assert yes_no["raw_agreement"] == 0.85 and yes_no["cohen_kappa"] == pytest.approx(0.07 / 0.22)
    assert options["yes"] == {"author": 6, "judge": 4, "both": 2, "at_least_one_side": 8}

    direction = result["direction_of_disagreements"]
    assert direction["label"] == {"judge_higher": 3, "author_higher": 1, "cells": [
        {"author": "mechanism", "judge": "topical", "pairs": 1},
        {"author": "topical", "judge": "mechanism", "pairs": 2},
        {"author": "irrelevant", "judge": "topical", "pairs": 1}]}
    assert direction["supports_options"] == {"judge_lists_more": 1, "author_lists_more": 2,
                                             "each_lists_a_letter_the_other_does_not": 1}


def test_kappa_is_undefined_when_both_sides_use_one_category_throughout():
    result = check.measures([_row("topical", "topical")] * 5)
    for a in _agreements(result):
        assert a["raw_agreement"] == 1 and a["expected_agreement"] == 1
        assert a["cohen_kappa"] is None and a["kappa_note"].startswith("undefined")


def test_kappa_is_0_with_a_note_when_only_one_side_uses_one_category():
    """The recorded rule (17:40 JST): undefined only when the expected agreement is 1, which it is not here."""
    rows = [_row("topical", "mechanism", "", "A"), _row("topical", "topical"), _row("topical", "irrelevant")]
    for constant, sample in (("author", rows),
                             ("judge", [_row(r["judge_label"], r["author_label"], r["judge_supports_options"],
                                             r["author_supports_options"]) for r in rows])):
        for a in _agreements(check.measures(sample)):
            assert a["expected_agreement"] < 1 and a["cohen_kappa"] == 0
            assert a["kappa_note"] == f"one category throughout: {constant}; the formula then gives 0"


def test_the_threshold_counts_a_judgment_that_both_sides_mark_once():
    nine = [_row("mechanism", "mechanism", "A", "A")] * 9 + [_row("topical", "topical")] * 3
    options = check.measures(nine)["supports_options"]
    assert options["yes"] == {"author": 9, "judge": 9, "both": 9, "at_least_one_side": 9}
    assert options["threshold"]["too_little_ground"] is True
    for tenth in (_row("mechanism", "mechanism", "B", ""), _row("mechanism", "mechanism", "", "B")):
        threshold = check.measures(nine + [tenth])["supports_options"]["threshold"]
        assert threshold["at_least_one_side"] == 10 and threshold["too_little_ground"] is False


# --------------------------------------------------------------------------- the reading rules

@pytest.mark.parametrize("cell, letters", [
    (None, []), ("", []), ("A", ["A"]), ("a, c", ["A", "C"]), ("A C", ["A", "C"]), ("D,B", ["B", "D"]),
    ("A, A", ["A"]), (" b ", ["B"]), ("A , B,C  D", ["A", "B", "C", "D"])])
def test_supports_options_is_read_as_a_set(cell, letters):
    assert check.read_options(cell) == letters


BAD_OPTIONS = ["E", "AC", "A;C", "A/B", "A，C", "A、C", "Ａ", "none", "-", "A.", "A\nC", "A\u00a0C", "=A1", 1, True]
BAD_LABELS = [None, "", "Mechanism", "topical ", "relevant", "mechanism, topical", 2]


@pytest.mark.parametrize("cell", BAD_OPTIONS)
def test_any_other_content_of_supports_options_is_refused(cell):
    with pytest.raises(ValueError, match="supports_options"):
        check.read_options(cell)


@pytest.mark.parametrize("cell", BAD_LABELS)
def test_a_label_that_is_not_one_of_the_three_words_is_refused(cell):
    with pytest.raises(ValueError, match="label"):
        check.read_label(cell)


# --------------------------------------------------------------------------- from the sheet to the outputs

@pytest.fixture
def world(tmp_path, monkeypatch):
    """A fake judge run, its blank sheet of 60 pairs and the key; ``answers`` are the judge's own."""
    built = world_lib.build(tmp_path, monkeypatch)
    for module in (jrr, sheet_script, check):
        monkeypatch.setattr(module, "git_info", world_lib.fake_git())
    assert jrr.main(world_lib.judge_args(built), client_factory=lambda: FakeClient(world_lib.responder())) == 0
    [run_dir] = list(built["out_root"].iterdir())
    assert sheet_script.main([str(run_dir), "--sheet-dir", str(tmp_path / "sheets"), "--key-dir",
                              str(tmp_path / "keys"), "--passages", str(built["passages"])]) == 0
    [sheet], [key_path] = list((tmp_path / "sheets").iterdir()), list((tmp_path / "keys").iterdir())
    key, judged = json.loads(key_path.read_text(encoding="utf-8")), relevance.read_judgments(run_dir)
    counted = [judged[(r["question_id"], r["passage_id"])]["counted_as"] for r in key["rows"]]
    return SimpleNamespace(run_dir=run_dir, sheet=sheet, key=key, out=tmp_path / "check",
                           answers=[(c["label"], ", ".join(c["supports_options"]) or None) for c in counted],
                           args=[str(run_dir), "--sheet", str(sheet), "--key-dir", str(tmp_path / "keys"),
                                 "--out-root", str(tmp_path / "check")])


def _fill(world, change=None, answers=None):
    """The author fills in the sheet (columns E, F and G); ``change`` then edits it."""
    workbook = openpyxl.load_workbook(world.sheet)
    pairs = workbook["pairs"]
    for line, (label, options) in enumerate(answers or world.answers, 2):
        for column, value in (("E", label), ("F", options), ("G", f"{NOTE_MARKER} {line}")):
            pairs[f"{column}{line}"].value = value
    if change:
        change(pairs)
    workbook.save(world.sheet)


def _compare(world, sha256=None):
    return check.main([*world.args, "--sheet-sha256", sha256 or sha256_file(world.sheet)])


def test_a_sheet_filled_like_the_judge_agrees_fully_and_the_outputs_hold_no_text(world, capsys):
    _fill(world)
    before = sha256_file(world.sheet)
    assert _compare(world) == 0
    assert sha256_file(world.sheet) == before
    out_dir = world.out / world.run_dir.name
    assert sorted(path.name for path in out_dir.iterdir()) == OUTPUTS
    result = json.loads((out_dir / "agreement.json").read_text(encoding="utf-8"))
    assert [a["raw_agreement"] for a in _agreements(result)] == [1, 1, 1]
    assert [a["n"] for a in _agreements(result)] == [60, 60, 240]
    assert result["supports_options"]["identical_sets"]["identical"] == 60
    assert result["sheet"]["sha256"] == before and result["sheet"]["sha256_of_the_blank_original"] != before
    pairs = json.loads((out_dir / "pairs.json").read_text(encoding="utf-8"))["pairs"]
    assert [(p["row"], p["question_id"], p["passage_id"]) for p in pairs] == \
        [(r["row"], r["question_id"], r["passage_id"]) for r in world.key["rows"]]
    assert {tuple(sorted(p)) for p in pairs} == {("author_label", "author_supports_options", "judge_label",
                                                  "judge_supports_options", "passage_id", "question_id", "row")}
    text = "".join((out_dir / name).read_text(encoding="utf-8") for name in OUTPUTS) + capsys.readouterr().out
    for question in world_lib.QUESTIONS:
        for forbidden in (question["question"], *question["options"].values()):
            assert forbidden not in text
    for forbidden in (PASSAGE_MARKER, REASON_MARKER, NOTE_MARKER):
        assert forbidden not in text


def test_the_rows_that_differ_are_matched_through_the_key(world):
    answers = list(world.answers)
    label, options = answers[6]
    other = "irrelevant" if label != "irrelevant" else "topical"
    answers[6] = (other, "D" if options is None else None)
    _fill(world, answers=answers)
    assert _compare(world) == 0
    out_dir = world.out / world.run_dir.name
    result = json.loads((out_dir / "agreement.json").read_text(encoding="utf-8"))
    assert result["label"]["three_classes"]["agree"] == 59
    assert result["supports_options"]["identical_sets"]["identical"] == 59
    pair = json.loads((out_dir / "pairs.json").read_text(encoding="utf-8"))["pairs"][6]
    assert (pair["row"], pair["author_label"], pair["judge_label"]) == ("R07", other, label)
    report = (out_dir / "agreement.md").read_text(encoding="utf-8")
    assert [line.split(" | ")[0] for line in report.splitlines() if line.startswith("| R")] == ["| R07"]


@pytest.mark.parametrize("column, value, name", [("F", value, "supports_options") for value in BAD_OPTIONS]
                         + [("E", value, "label") for value in BAD_LABELS])
def test_a_cell_against_the_rules_stops_the_comparison_and_names_the_row(world, capsys, column, value, name):
    _fill(world, lambda pairs: setattr(pairs[f"{column}18"], "value", value))
    capsys.readouterr()
    assert _compare(world) == 2
    assert f"R17: {name}" in capsys.readouterr().err
    assert not world.out.exists()


def _swap(pairs):
    for column in "ABCDEFG":
        a, b = pairs[f"{column}4"], pairs[f"{column}5"]
        a.value, b.value = b.value, a.value


def _swap_text_only(pairs):
    for column in "BCD":
        a, b = pairs[f"{column}4"], pairs[f"{column}5"]
        a.value, b.value = b.value, a.value


@pytest.mark.parametrize("change, message", [
    (lambda pairs: setattr(pairs["D9"], "value", pairs["D9"].value + " x"), "R08: the question"),
    (lambda pairs: setattr(pairs["B9"], "value", "Another stem"), "R08: the question"),
    (lambda pairs: setattr(pairs["C9"], "value", None), "R08: the question"),
    (_swap_text_only, "R03: the question"),
    (_swap, "row ids or their order"),
    (lambda pairs: setattr(pairs["A9"], "value", "R99"), "row ids or their order"),
    (lambda pairs: pairs.delete_rows(30), "59 rows in the sheet, 60 in the key"),
    (lambda pairs: pairs.append(["R61", "q", "o", "p", "topical"]), "61 rows in the sheet, 60 in the key"),
    (lambda pairs: setattr(pairs["H3"], "value", "x"), "line 3: content outside"),
    (lambda pairs: setattr(pairs["E1"], "value", "my label"), "column names"),
    (lambda pairs: setattr(pairs, "title", "other"), 'no sheet "pairs"')])
def test_a_sheet_that_does_not_fit_the_key_is_refused(world, capsys, change, message):
    _fill(world, change)
    capsys.readouterr()
    assert _compare(world) == 2
    error = capsys.readouterr().err
    assert message in error and PASSAGE_MARKER not in error
    assert not world.out.exists()


def test_the_blank_sheet_and_a_sheet_other_than_the_recorded_one_are_refused(world, capsys):
    blank = sha256_file(world.sheet)
    assert _compare(world) == 2 and "blank original" in capsys.readouterr().err
    _fill(world)
    assert _compare(world, sha256=blank) == 2 and "not the recorded one" in capsys.readouterr().err
    assert check.main([*world.args, "--sheet-sha256", ""]) == 2  # for example an unset shell variable
    with pytest.raises(SystemExit):  # neither --check-only nor the recorded sha256
        check.main(world.args)
    assert not world.out.exists()


def test_check_only_compares_nothing(world, capsys):
    _fill(world)
    capsys.readouterr()
    assert check.main([*world.args, "--check-only"]) == 0
    out = capsys.readouterr().out
    assert sha256_file(world.sheet) in out and "60 rows" in out
    assert not any(word in out.lower() for word in ("agreement", "kappa", "%", *relevance.LABELS))
    assert not world.out.exists()


def test_a_dirty_tree_a_changed_judge_run_and_a_second_run_are_refused(world, capsys, monkeypatch):
    _fill(world)
    monkeypatch.setattr(check, "git_info", world_lib.fake_git(dirty=True))
    assert _compare(world) == 2 and "clean working tree" in capsys.readouterr().err
    monkeypatch.setattr(check, "git_info", world_lib.fake_git())
    assert _compare(world) == 0
    assert _compare(world) == 2 and "written once" in capsys.readouterr().err
    manifest = world.run_dir / "manifest.json"
    manifest.write_text(manifest.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert _compare(world) == 2 and "manifest.json" in capsys.readouterr().err
