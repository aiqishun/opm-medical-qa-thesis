"""Test-phase tools: answer redaction, statistics, and the blind manual-evaluation sheet (offline)."""

from __future__ import annotations

import json

import pytest

import make_manual_eval_sheet
import run_condition
import score_run
import stats_test
from tests.fakes import FakeClient
from tests.test_c1_condition import SECRET_PASSAGE_TEXT, _fake_git, fake_data  # noqa: F401  (fixture)
from tests.test_c1_condition import _scripted_responder
from tests.test_judge import GOLD_SENTINEL, judged_runs  # noqa: F401  (fixture)

openpyxl = pytest.importorskip("openpyxl")


def _test_run(fake_data, monkeypatch, condition="C1", responder=None):  # noqa: F811
    monkeypatch.setattr(run_condition, "git_info", _fake_git(tag="t1"))
    runs = fake_data / f"test_runs_{condition}"
    assert run_condition.main(["--condition", condition, "--split", "test", "--i-confirm-config-frozen",
                               "--max-cost-usd", "5", "--runs-dir", str(runs)],
                              client_factory=lambda: FakeClient(responder or _scripted_responder())) == 0
    gold = fake_data / "dataset/evaluator_only/test_answers.jsonl"
    gold.write_text("".join(json.dumps({"id": f"q{i}", "answer_idx": "A", "answer": GOLD_SENTINEL}) + "\n"
                            for i in range(3)))
    [run] = list(runs.iterdir())
    return run


def test_test_scores_never_contain_reference_answers(fake_data, monkeypatch):  # noqa: F811
    run = _test_run(fake_data, monkeypatch)
    score = score_run.score_run(run, dataset_dir=fake_data / "dataset")
    assert score["answers_redacted"] and score["answers"]["correct"] == 1
    for entry in score["per_question"]:
        assert "gold" not in entry and "correct" not in entry
    assert GOLD_SENTINEL not in json.dumps(score) and GOLD_SENTINEL not in score_run.format_summary(score)
    full = score_run.score_run(run, dataset_dir=fake_data / "dataset", redact=False)
    assert all("gold" in e for e in full["per_question"])


def test_mcnemar_and_bootstrap():
    m = stats_test.mcnemar_exact([True] * 6 + [False] * 2, [False] * 6 + [True, False])
    assert (m["only_first_correct"], m["only_second_correct"], m["both_wrong"]) == (6, 1, 1)
    assert m["p_value_exact_two_sided"] == pytest.approx(2 * (1 + 7) / 2 ** 7)
    tallies = {"C1": {"accuracy": {"a": [1, 1], "b": [0, 1], "c": [1, 1]}},
               "C2": {"accuracy": {"a": [1, 1], "b": [1, 1], "c": [1, 1]}}}
    result = stats_test.bootstrap(tallies, ["a", "b", "c"], 500, 3)
    acc = result["metrics"]["accuracy"]
    assert acc["C1"]["estimate"] == pytest.approx(2 / 3) and acc["C2"]["ci95"]["low"] == 1.0
    diff = result["paired_differences"]["accuracy"]["C2 - C1"]
    assert diff["estimate"] == pytest.approx(1 / 3) and 0 <= diff["ci95"]["low"] <= diff["ci95"]["high"] <= 1
    assert result == stats_test.bootstrap(tallies, ["a", "b", "c"], 500, 3)  # seeded


def test_manual_eval_sheet_is_blind(judged_runs, tmp_path):  # noqa: F811
    c2, c3 = judged_runs["c2"], judged_runs["c3"]
    args = ["--run", f"COND-ALPHA={c2}", "--run", f"COND-BETA={c3}:fewest", "--run", f"COND-GAMMA={c3}:round0",
            "--questions", "2", "--question-items", "3", "--seed", "4",
            "--sheet-dir", str(tmp_path / "sheets"), "--key-dir", str(tmp_path / "keys")]
    assert make_manual_eval_sheet.main(args) == 0
    [sheet] = list((tmp_path / "sheets").iterdir())
    wb = openpyxl.load_workbook(sheet)
    assert wb.sheetnames == ["definitions", "support", "question"]
    text = "\n".join(str(c.value) for ws in wb for row in ws.iter_rows() for c in row if c.value is not None)
    for word in ("COND-ALPHA", "COND-BETA", "COND-GAMMA", GOLD_SENTINEL, c2.name, c3.name, "your reason"):
        assert word not in text
    assert SECRET_PASSAGE_TEXT in text  # the rater sees the passages
    support = [row for row in wb["support"].iter_rows(min_row=2, values_only=True)]
    assert support and all(row[5] is None for row in support)  # empty label column
    defs = (make_manual_eval_sheet.ROOT / "prompts/judge/support/system.md").read_text()
    assert make_manual_eval_sheet.label_section(defs) in text
    key = json.loads((tmp_path / "keys/test_v1.json").read_text())
    assert key["seed"] == 4 and len(key["sampled_question_ids"]) == 2
    assert SECRET_PASSAGE_TEXT not in json.dumps(key) and not key["sheet"]["committed"]
    rows = {r["row"] for r in key["rows"]}
    assert len(rows) == len(support) + wb["question"].max_row - 1
    # same seed -> same rows
    args2 = [a.replace("sheets", "sheets2").replace("keys", "keys2") for a in args]
    assert make_manual_eval_sheet.main(args2) == 0
    key2 = json.loads((tmp_path / "keys2/test_v1.json").read_text())
    assert [r["judge_input_sha256"] for r in key2["rows"]] == [r["judge_input_sha256"] for r in key["rows"]]


# --------------------------------------------------------------------------- manual vs judge agreement

def test_agreement_kappa_known_value():
    import manual_agreement
    a = manual_agreement.agreement([("a", "a"), ("a", "b"), ("b", "b"), ("b", "b")], ("a", "b"))
    assert a["raw_agreement"] == 0.75 and a["expected_agreement"] == 0.5 and a["cohen_kappa"] == 0.5
    assert a["confusion_matrix"]["matrix"] == {"a": {"a": 1, "b": 1}, "b": {"a": 0, "b": 2}}
    assert manual_agreement.agreement([("a", "a")] * 3, ("a", "b"))["cohen_kappa"] is None  # p_e == 1


def _annotate(sheet, out, labels_by_row, tamper=None):
    wb = openpyxl.load_workbook(sheet)
    for name in ("support", "question"):
        ws = wb[name]
        header = [c.value for c in ws[1]]
        for row in ws.iter_rows(min_row=2):
            rid = row[0].value
            row[header.index("label")].value = labels_by_row[rid]
            row[header.index("notes")].value = "a note that must not be committed"
            if tamper == rid:
                row[header.index("item")].value = "changed"
    wb.save(out)


def test_manual_agreement_end_to_end(judged_runs, tmp_path):  # noqa: F811
    import manual_agreement
    from tests.test_judge import _run_judge
    c2, c3 = judged_runs["c2"], judged_runs["c3"]
    assert make_manual_eval_sheet.main(
        ["--run", f"COND-ALPHA={c2}", "--run", f"COND-BETA={c3}:fewest", "--run", f"COND-GAMMA={c3}:round0",
         "--questions", "2", "--question-items", "3", "--seed", "4",
         "--sheet-dir", str(tmp_path / "sheets"), "--key-dir", str(tmp_path / "keys")]) == 0
    code, _, [judge_run] = _run_judge(judged_runs)
    assert code == 0
    key_path = tmp_path / "keys/test_v1.json"
    key = json.loads(key_path.read_text())
    calls = manual_agreement._read_calls(judge_run)
    judge = {r["row"]: calls[r["judge_input_sha256"]]["judgment"]["label"] for r in key["rows"]}
    flip = next(r for r in judge if r.startswith("S"))
    manual = dict(judge)
    manual[flip] = "not_supported" if judge[flip] != "not_supported" else "supported"
    sheet = tmp_path / "sheets/test_v1_manual_eval.xlsx"
    annotated = sheet.with_name("test_v1_manual_eval_annotated.xlsx")

    # a changed content cell is refused
    _annotate(sheet, annotated, manual, tamper=flip)
    common = ["--judge-run", str(judge_run), "--key", str(key_path), "--exclude", flip]
    assert manual_agreement.main([*common, "--out-dir", str(tmp_path / "bad")]) == 2
    assert not (tmp_path / "bad").exists()

    _annotate(sheet, annotated, manual)
    out = tmp_path / "out"
    assert manual_agreement.main([*common, "--out-dir", str(out)]) == 0
    result = json.loads((out / "manual_agreement.json").read_text())
    n_support = sum(1 for r in judge if r.startswith("S"))
    three = result["all_rows"]["support_three_class"]
    assert three["n"] == n_support and three["agree"] == n_support - 1
    assert result["excluding_discussed_rows"]["support_three_class"]["agree"] == n_support - 1
    assert result["excluding_discussed_rows"]["support_three_class"]["n"] == n_support - 1
    assert result["all_rows"]["restatement"]["raw_agreement"] == 1.0
    [d] = result["disagreements"]
    assert d["row"] == flip and d["judge_label"] == judge[flip] and d["excluded_in_sensitivity"]
    text = (out / "manual_agreement.json").read_text() + (out / "manual_agreement.md").read_text()
    for word in (SECRET_PASSAGE_TEXT, "a note that must not be committed", GOLD_SENTINEL):
        assert word not in text
    assert "AI" in result["annotation_note"]["en"] and not result["sheets"]["annotated"]["committed"]
    with pytest.raises(FileExistsError):  # written once
        manual_agreement.main([*common, "--out-dir", str(out)])
