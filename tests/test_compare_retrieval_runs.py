"""scripts/compare_retrieval_runs.py: the reproduction check of step 7 on small fake runs."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

import compare_retrieval_runs as cmp

SELECTED_DIR = "medqa-textbooks-en-v1__hybrid-v2-kc30-noorig-concept_k10"
OTHER_DIR = "medqa-textbooks-en-v1__hybrid-v2-kc30-orig-max_k10"


def _records() -> list[dict]:
    return [{"id": f"q{i}", "source": "hybrid-v2", "candidates": 100 + i, "skipped_duplicates": [],
             "passages": [{"rank": r, "passage_id": f"Book:{i}{r:02d}", "score": round(5.0 - 0.123457 * r, 6),
                           "rrf": round(0.03 - 0.001 * r, 8), "channel_ranks": {"q1:medcpt": r}}
                          for r in range(1, 11)]}
            for i in range(2)]


def _write_run(root: Path, records_by_dir: dict[str, list[dict]], run_id: str) -> None:
    for name, records in records_by_dir.items():
        directory = root / name
        directory.mkdir(parents=True)
        (directory / "pilot.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in records))
        (directory / "manifest.json").write_text(json.dumps({
            "run_id": run_id, "git": {"short": "abc1234", "dirty": False}, "score_cache": {"pairs_from_cache": 0},
            "timing": {"wall_clock_s": 1.0}, "models": {}, "code_sha256": {}}))


def _cache(path: Path, scores: dict[tuple[str, str], float], setting: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"setting": setting}) + "\n"
                    + "".join(json.dumps({"q": q, "p": p, "s": s}) + "\n" for (q, p), s in scores.items()))
    return path


@pytest.fixture
def runs(tmp_path):
    reference = tmp_path / "reference"
    _write_run(reference, {SELECTED_DIR: _records(), OTHER_DIR: _records()}, "step3")
    (reference / "medqa-textbooks-en-v1__bm25_k10").mkdir()  # not a v2 directory: ignored
    return tmp_path, reference


def _compare(tmp_path, reference, rerun_records: dict[str, list[dict]], *extra: str) -> tuple[int, dict | None]:
    rerun = tmp_path / "rerun"
    _write_run(rerun, rerun_records, "rerun")
    out = tmp_path / "out.json"
    code = cmp.main(["--rerun-root", str(rerun), "--reference-root", str(reference), "--out", str(out), *extra])
    return code, (json.loads(out.read_text()) if out.exists() else None)


def _changed(change) -> list[dict]:
    records = copy.deepcopy(_records())
    change(records)
    return records


def test_an_identical_rerun_passes(runs, capsys):
    tmp_path, reference = runs
    code, out = _compare(tmp_path, reference, {SELECTED_DIR: _records(), OTHER_DIR: _records()})
    assert code == 0 and out["passed"] is True
    selected = out["selected_variant"]
    assert selected["questions"] == selected["questions_passed"] == selected["ids_identical"] == 2
    assert selected["max_score_difference_units"] == 0 and selected["max_rrf_difference"] == 0
    assert out["other_variants"]["kc30-orig-max_k10"]["questions_passed"] == 2
    assert set(out["rerun"]["files"]) == {f"{d}/{f}" for d in (SELECTED_DIR, OTHER_DIR)
                                          for f in ("pilot.jsonl", "manifest.json")}
    assert out["raw_cross_encoder_scores"] is None
    assert "PASSED" in capsys.readouterr().out
    # written once
    assert cmp.main(["--rerun-root", str(tmp_path / "rerun"), "--reference-root", str(reference),
                     "--out", str(tmp_path / "out.json")]) == 2


def _bump(units: int):
    def change(records):
        records[1]["passages"][3]["score"] = round(records[1]["passages"][3]["score"] + units / 1_000_000, 6)
    return change


def _swap(records):
    records[0]["passages"][0], records[0]["passages"][1] = records[0]["passages"][1], records[0]["passages"][0]


def _rrf(records):
    records[0]["passages"][2]["rrf"] += 1e-8


def _ranks(records):
    records[0]["passages"][2]["channel_ranks"] = {"q1:medcpt": 99}


@pytest.mark.parametrize("change, code, passed_questions", [
    (_bump(1), 0, 2),   # one unit of the 6th decimal: agrees
    (_bump(2), 1, 1),   # two units: does not
    (_swap, 1, 1),      # another order of the same ids
    (_rrf, 0, 2),       # reported only
    (_ranks, 0, 2),     # reported only
])
def test_the_selected_variant_decides(runs, change, code, passed_questions):
    tmp_path, reference = runs
    result, out = _compare(tmp_path, reference, {SELECTED_DIR: _changed(change), OTHER_DIR: _records()})
    assert result == code and out["passed"] is (code == 0)
    assert out["selected_variant"]["questions_passed"] == passed_questions


def test_a_difference_in_another_variant_is_reported_only(runs):
    tmp_path, reference = runs
    code, out = _compare(tmp_path, reference, {SELECTED_DIR: _records(), OTHER_DIR: _changed(_swap)})
    assert code == 0 and out["passed"] is True
    assert out["other_variants"]["kc30-orig-max_k10"]["questions_passed"] == 1


def test_the_raw_scores_of_both_caches_are_compared(runs):
    tmp_path, reference = runs
    setting = {"model": {"repo": "x", "revision": "1"}, "batch_size": 32}
    ref_cache = _cache(tmp_path / "c/ref.jsonl", {("a", "Book:1"): 1.5, ("a", "Book:2"): -2.25, ("b", "Book:3"): 0.5},
                       setting)
    new_cache = _cache(tmp_path / "c/new.jsonl", {("a", "Book:1"): 1.5, ("a", "Book:2"): -2.2500001},
                       {**setting, "model": {**setting["model"], "use_safetensors": False}})
    code, out = _compare(tmp_path, reference, {SELECTED_DIR: _records(), OTHER_DIR: _records()},
                         "--reference-cache", str(ref_cache), "--rerun-cache", str(new_cache))
    raw = out["raw_cross_encoder_scores"]
    assert code == 0 and raw["pairs_in_both"] == 2 and raw["pairs_identical"] == 1
    assert raw["max_abs_difference"] == pytest.approx(1e-7)
    assert raw["setting_differs_in"] == ["model.use_safetensors"]


@pytest.mark.parametrize("rerun_records", [
    {SELECTED_DIR: _records()},                                   # a variant missing
    {SELECTED_DIR: _records()[:1], OTHER_DIR: _records()},        # a question missing
])
def test_inputs_that_do_not_fit_are_refused(runs, rerun_records, capsys):
    tmp_path, reference = runs
    code, out = _compare(tmp_path, reference, rerun_records)
    assert code == 2 and out is None
    assert capsys.readouterr().err.startswith("error:")
