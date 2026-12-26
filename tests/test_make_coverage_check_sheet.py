"""The blind sheet for the manual check of the coverage judgments — offline, on a committed pilot judge run."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

import make_coverage_check_sheet as script
from judge.caller import JudgeConfig, JudgeTask

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "experiments/judge/20261130T025501Z_judge_pilot_d8dc235"  # 83 coverage pairs per condition
openpyxl = pytest.importorskip("openpyxl")


def _make(tmp_path, sheet_dir=None) -> int:
    return script.main(["--bm25", str(PILOT), "--v2", str(PILOT), "--sheet-dir", str(sheet_dir or tmp_path / "sheets"),
                        "--key-dir", str(tmp_path / "keys")])


def _load(tmp_path):
    key = json.loads((tmp_path / "keys/coverage_check_v1.json").read_text(encoding="utf-8"))
    path = tmp_path / "sheets/coverage_check_v1.xlsx"
    assert key["sheet"]["sha256"] == script.sha256_file(path)
    return key, openpyxl.load_workbook(path)


def _blocks(sheet) -> list[tuple[str, str, str]]:
    blocks: list[tuple[str, str, list[str]]] = []
    for row_id, text, *_ in sheet.iter_rows(min_row=2, values_only=True):
        if row_id:
            blocks.append((row_id, text, []))
        else:
            blocks[-1][2].append(text or "")
    return [(row_id, finding, "\n".join(lines)) for row_id, finding, lines in blocks]


def test_ten_pairs_are_drawn_from_every_stratum_and_the_draw_is_reproducible():
    strata = script.population({"BM25": [PILOT], "v2": [PILOT]})
    assert {stratum: len(pairs) for stratum, pairs in strata.items()} == {stratum: 83 for stratum in script.STRATA}
    sample = script.draw(strata)
    assert Counter((p["retrieval"], p["condition"]) for p in sample) == {stratum: 10 for stratum in script.STRATA}
    assert len({(p["retrieval"], p["judge_input_sha256"]) for p in sample}) == 60  # drawn without replacement
    assert script.draw(strata) == sample and script.draw(strata, seed=1) != sample
    assert [p["condition"] for p in sample] != sorted(p["condition"] for p in sample)  # shuffled


def test_every_block_is_the_judge_input_and_every_label_cell_is_empty(tmp_path):
    assert _make(tmp_path) == 0
    key, workbook = _load(tmp_path)
    assert workbook.sheetnames == ["definitions", "pairs"]
    sheet = workbook["pairs"]
    task = JudgeTask("coverage", JudgeConfig.load(script.CONFIG))
    blocks = _blocks(sheet)
    assert [row_id for row_id, _, _ in blocks] == [row["row"] for row in key["rows"]] == [f"R{i:02d}" for i in range(1, 61)]
    for (_, finding, text), row in zip(blocks, key["rows"]):
        assert task.input_hash({"finding": finding, "explanation": text}) == row["judge_input_sha256"]
    label_cells = {f"C{cells[0].row}" for cells in sheet.iter_rows(min_row=2) if cells[0].value}
    [validation] = sheet.data_validations.dataValidation
    assert validation.formula1 == '"covered,not_covered"' and set(str(validation.sqref).split()) == label_cells
    assert all(cell.value is None for cells in sheet.iter_rows(min_row=2, min_col=3) for cell in cells)


def test_the_sheet_and_the_key_show_nothing_of_the_judge_and_the_sheet_no_condition(tmp_path):
    assert _make(tmp_path) == 0
    key, workbook = _load(tmp_path)
    inputs = {row["judge_input_sha256"] for row in key["rows"]}
    records = [json.loads(path.read_text(encoding="utf-8")) for path in (PILOT / "calls").glob("*_coverage_*.json")]
    reasons = {r["judgment"]["reason"] for r in records if r["input_sha256"] in inputs}
    assert reasons
    text = "\n".join(str(v) for ws in workbook for row in ws.iter_rows(values_only=True) for v in row if v is not None)
    key_text = json.dumps(key, ensure_ascii=False)
    assert not any(reason in text or reason in key_text for reason in reasons)
    assert all("label" not in row and "reason" not in row for row in key["rows"])
    hidden = {row[k] for row in key["rows"] for k in ("question_id", "judge_run", "retrieval")}
    assert not any(value in text for value in hidden)


def test_the_labels_are_copied_verbatim_from_the_judge_prompt(tmp_path):
    assert _make(tmp_path) == 0
    column = [str(value or "") for value, *_ in _load(tmp_path)[1]["definitions"].iter_rows(values_only=True)]
    prompt = script.PROMPT.read_text(encoding="utf-8")
    copied = script.label_section(prompt)
    assert copied in prompt and copied.startswith("Labels:\n- covered:") and "- not_covered:" in copied
    assert copied in "\n".join(column)


def test_an_output_that_does_not_give_the_recorded_judge_input_stops_the_script(tmp_path, monkeypatch):
    monkeypatch.setattr(script, "explanation_text", lambda output: "Sentences:\n- another text")
    assert _make(tmp_path) == 2
    assert not (tmp_path / "sheets").exists() and not (tmp_path / "keys").exists()


def test_the_sheet_stays_outside_the_repository_and_is_written_once(tmp_path):
    assert _make(tmp_path, sheet_dir=ROOT / "experiments/manual_eval") == 2
    assert not (tmp_path / "keys").exists()
    assert _make(tmp_path) == 0
    assert _make(tmp_path) == 2
