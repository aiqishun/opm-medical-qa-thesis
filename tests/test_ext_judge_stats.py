"""The judge, the statistics and the combined statistics of the extension split, on fake runs (offline)."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import pytest

import run_condition
import run_judge
import stats_combined
import stats_test
from experiment import inputs as data
from experiment.records import sha256_file
from tests.fakes import FakeClient
from tests.test_c1_condition import _fake_git, _scripted_responder, _write_jsonl, fake_data  # noqa: F401  (fixture)
from tests.test_c2_condition import _c2_responder
from tests.test_c3_condition import Script, accepted_plan
from tests.test_ext_split import ext_data  # noqa: F401  (fixture)
from tests.test_judge import GOLD_SENTINEL, _judge_responder

ROOT = Path(__file__).resolve().parents[1]
CONFIRM = "--i-confirm-judge-frozen"


def _key_findings(path, prefix):
    path.write_text(json.dumps({"status": "frozen", "questions": {
        f"{prefix}{i}": {"valid": True, "findings": [] if i == 2 else
                         [{"id": "k1", "finding": "a stem", "question_quote": f"Stem {i} with"}]} for i in range(3)}}))
    return path


@pytest.fixture
def held_out_runs(ext_data, monkeypatch, tmp_path):  # noqa: F811
    """C1-C3 runs of both held-out splits, a judge config and the two key-finding pins."""
    monkeypatch.setattr(data, "DATASET_DIR", ext_data / "dataset")
    _write_jsonl(ext_data / "dataset/evaluator_only/test_answers.jsonl",
                 [{"id": f"q{i}", "answer_idx": "AB"[i % 2], "answer": GOLD_SENTINEL} for i in range(3)])
    monkeypatch.setattr(run_condition, "git_info", _fake_git(tag="t1"))
    monkeypatch.setattr(run_judge, "latest_tag", lambda root: "t1")
    runs = {}
    for split in ("test", "test_ext"):
        for cond, responder in (("C1", _scripted_responder()), ("C2", _c2_responder),
                                ("C3", Script({q: accepted_plan(q) for q in range(3)}))):
            out = tmp_path / "runs" / split / cond
            assert run_condition.main(["--condition", cond, "--split", split, "--i-confirm-config-frozen",
                                       "--max-cost-usd", "50", "--runs-dir", str(out)],
                                      client_factory=lambda r=responder: FakeClient(r)) == 0
            [runs[split, cond]] = out.iterdir()
    findings = {"test": _key_findings(tmp_path / "v1.json", "q"), "test_ext": _key_findings(tmp_path / "v11.json", "e")}
    config = json.loads((ROOT / "configs/judge.json").read_text())
    config["frozen"]["key_findings"]["sha256"] = sha256_file(findings["test"])
    judge_config, pin = tmp_path / "judge.json", tmp_path / "judge_ext.json"
    judge_config.write_text(json.dumps(config))
    pin.write_text(json.dumps({"base_config": {"path": "judge.json", "sha256": sha256_file(judge_config)},
                               "key_findings": {"path": "v11.json", "sha256": sha256_file(findings["test_ext"])}}))
    monkeypatch.setattr(run_judge, "EXT_CONFIG", pin)
    return {"runs": runs, "findings": findings, "config": judge_config, "root": tmp_path}


def _judge(held_out, monkeypatch, split, *extra, dirty=False, changed=(), findings=None, config=None, cap="50"):
    seen = []
    monkeypatch.setattr(run_judge, "git_info", _fake_git(tag=None, dirty=dirty))
    monkeypatch.setattr(run_judge, "changed_since", lambda root, ref, paths: seen.append(paths) or list(changed))
    client, out = FakeClient(_judge_responder), held_out["root"] / "judge"
    runs = held_out["runs"]
    args = ["--run", f"C1={runs[split, 'C1']}", "--run", f"C2={runs[split, 'C2']}",
            "--run", f"C4={runs[split, 'C3']}:round0", "--run", f"C3={runs[split, 'C3']}:fewest",
            "--key-findings", str(findings or held_out["findings"][split]),
            "--config", str(config or held_out["config"]), "--confirm-cost", "--out-dir", str(out), *extra]
    code = run_judge.main(args + (["--max-cost-usd", cap] if cap else []), client_factory=lambda: client)
    return code, client, out, seen


# --------------------------------------------------------------------------- judge

def test_the_committed_pin_is_complete_and_leaves_the_frozen_judge_alone():
    pin = json.loads((ROOT / "configs/judge_ext.json").read_text())
    frozen = json.loads((ROOT / "configs/FROZEN.json").read_text())
    assert pin["base_config"]["sha256"] == sha256_file(ROOT / "configs/judge.json")
    assert pin["base_config"]["sha256"] in json.dumps(frozen)
    path = ROOT / pin["key_findings"]["path"]
    assert path.parent.name == "v1.1" and pin["key_findings"]["sha256"] == sha256_file(path)
    covered = {q for q, v in json.loads(path.read_text())["questions"].items() if v["split"] == "test_ext"}
    assert covered == {q.id for q in data.load_questions(data.question_file("test_ext"))}
    assert pin["key_findings"]["path"].rsplit("/", 1)[0] in run_judge.EXT_FROZEN_PATHS
    assert set(run_judge.JUDGE_FROZEN_PATHS) < set(run_judge.EXT_FROZEN_PATHS)


@pytest.mark.parametrize("options, message", [
    ({"confirm": False}, CONFIRM),
    ({"dirty": True}, "dirty working tree"),
    ({"changed": ["prompts/x.md"]}, "differ from tag t1"),
    ({"cap": None}, "--max-cost-usd"),
    ({"findings": "test"}, "frozen key findings (v11.json)"),
    ({"config": "other"}, "not the judge config pinned"),
])
def test_judge_safeguards_of_the_extension(held_out_runs, monkeypatch, capsys, options, message):
    options = dict(options)
    confirm = [CONFIRM] if options.pop("confirm", True) else []
    if "findings" in options:
        options["findings"] = held_out_runs["findings"]["test"]  # v1 is not accepted for test_ext
    if "config" in options:
        options["config"] = held_out_runs["root"] / "other.json"
        options["config"].write_text(held_out_runs["config"].read_text() + " ")
    code, client, out, _ = _judge(held_out_runs, monkeypatch, "test_ext", *confirm, **options)
    assert code == 2 and message in capsys.readouterr().err
    assert client.requests == [] and not out.exists()


def test_extension_key_findings_are_refused_for_the_test_split(held_out_runs, monkeypatch, capsys):
    code, client, out, _ = _judge(held_out_runs, monkeypatch, "test", CONFIRM,
                                  findings=held_out_runs["findings"]["test_ext"])
    assert code == 2 and "frozen key findings" in capsys.readouterr().err and not out.exists()


def test_splits_are_never_judged_together(held_out_runs, monkeypatch, capsys):
    runs = held_out_runs["runs"]
    assert run_judge.main(["--run", f"C1={runs['test', 'C1']}", "--run", f"C2={runs['test_ext', 'C2']}"],
                          client_factory=lambda: None) == 2
    assert "from one split" in capsys.readouterr().err


def test_extension_judge_run(held_out_runs, monkeypatch):
    code, client, out, seen = _judge(held_out_runs, monkeypatch, "test_ext", CONFIRM)
    [run] = out.iterdir()
    manifest = json.loads((run / "manifest.json").read_text())
    assert code == 0 and "_judge_test_ext_" in run.name and manifest["split"] == "test_ext"
    assert seen == [run_judge.EXT_FROZEN_PATHS] and manifest["frozen_tag"] == "t1"
    assert manifest["extension_config"]["key_findings"]["sha256"] == manifest["key_findings"]["sha256"]
    occurrences = json.loads((run / "items.json").read_text())["occurrences"]
    assert {o["question_id"] for o in occurrences if o["unit"] == "coverage"} == {"e0", "e1"}  # e2 has no finding
    for request in client.requests:
        text = request.system_prompt + request.user_prompt
        assert GOLD_SENTINEL not in text and "test_ext" not in text


# --------------------------------------------------------------------------- statistics

@pytest.fixture
def both_stats(held_out_runs, monkeypatch):
    """stats_test.py output for both splits."""
    out = {}
    for split in ("test", "test_ext"):
        code, _, judge, seen = _judge(held_out_runs, monkeypatch, split, CONFIRM)
        assert code == 0 and (split != "test" or seen == [run_judge.JUDGE_FROZEN_PATHS])
        [judge_run] = judge.glob(f"*_judge_{split}_abc1234")
        out[split] = held_out_runs["root"] / f"stats_{split}"
        args = [f"--run={c}={held_out_runs['runs'][split, c]}" for c in ("C1", "C2", "C3")]
        assert stats_test.main([*args, "--judge", str(judge_run), "--boot", "20", "--out-dir", str(out[split])]) == 0
    return {**out, "judge_dir": judge_run.parent, "root": held_out_runs["root"]}


def _combine(both_stats, *extra, **changes):
    paths = {**both_stats, **changes}
    return stats_combined.main(["--test-stats", str(paths["test"]), "--ext-stats", str(paths["test_ext"]),
                                "--judge-dir", str(paths["judge_dir"]), "--boot", "20",
                                "--out-dir", str(both_stats["root"] / "combined"), *extra])


def test_extension_statistics_use_the_same_tables(both_stats):
    reports = {s: (both_stats[s] / "report.md").read_text() for s in ("test", "test_ext")}
    assert reports["test"].startswith("# Held-out test split: results")
    assert reports["test_ext"].startswith("# Extension split (test_ext): results")
    shape = [[line.split("|")[1] for line in text.splitlines() if line.startswith("|")] for text in reports.values()]
    assert shape[0] == shape[1]
    stats = {s: json.loads((both_stats[s] / "stats.json").read_text()) for s in reports}
    assert "split" not in stats["test"] and stats["test_ext"]["split"] == "test_ext"
    for path in both_stats["test_ext"].iterdir():
        assert GOLD_SENTINEL not in path.read_text() and '"gold"' not in path.read_text()


def test_combined_statistics_pool_the_questions(both_stats):
    assert _combine(both_stats) == 0
    out = both_stats["root"] / "combined"
    combined = json.loads((out / "stats_combined.json").read_text())
    single = {s: json.loads((both_stats[s] / "stats.json").read_text()) for s in ("test", "test_ext")}
    assert combined["questions"] == 6 and list(combined["splits"]) == ["test", "test_ext"]
    for pair, table in combined["mcnemar"].items():
        for key in ("both_correct", "only_first_correct", "only_second_correct", "both_wrong"):
            assert table[key] == sum(s["mcnemar"][pair][key] for s in single.values())
    metrics = combined["bootstrap"]["metrics"]
    assert {"accuracy", "coverage", "element_strict", "path_consistency"} <= set(metrics)
    for metric, values in metrics.items():
        for cond, entry in values.items():
            parts = [s["bootstrap"]["metrics"][metric][cond] for s in single.values()
                     if cond in s["bootstrap"]["metrics"].get(metric, {})]
            for key in ("numerator", "denominator", "questions_with_items"):
                assert entry[key] == sum(p[key] for p in parts), (metric, cond, key)
            assert entry["estimate"] == pytest.approx(entry["numerator"] / entry["denominator"])
    accuracy = combined["estimates_by_split"]["accuracy"]
    assert accuracy["test"] != accuracy["test_ext"]  # the fake answers differ, so a mix-up would show
    for split, s in single.items():
        assert accuracy[split] == {c: e["estimate"] for c, e in s["bootstrap"]["metrics"]["accuracy"].items()}
    text = (out / "report_combined.md").read_text()
    assert "6 questions = 3 (test, `t1`) + 3 (test_ext, `t1`)" in text
    for path in out.iterdir():  # aggregate counts only: no question ID, so no per-question result
        assert GOLD_SENTINEL not in path.read_text() and not re.search(r"\b[qe][0-2]\b", path.read_text())


def test_combined_statistics_refuse_wrong_or_changed_inputs(both_stats, capsys):
    def refused(message, **changes):
        with pytest.raises(SystemExit) as exc:
            _combine(both_stats, **changes)
        assert exc.value.code == 2 and message in capsys.readouterr().err
        assert not (both_stats["root"] / "combined").exists()

    refused("expected test_ext", test_ext=both_stats["test"])
    path = both_stats["test_ext"] / "stats.json"
    stats = json.loads(path.read_text())
    stats["mcnemar"]["C1 vs C2"]["both_wrong"] += 1
    path.write_text(json.dumps(stats))
    refused("do not match the runs")


def test_combined_statistics_refuse_different_settings_or_shared_questions(both_stats):
    parts = {s: stats_combined.load_split(both_stats[s], s, both_stats["judge_dir"]) for s in ("test", "test_ext")}
    for name, field in (("C2", "prompt_files"), ("C3", "agents"), ("judge", "tasks"), ("C1", "model_config")):
        changed = copy.deepcopy(parts)
        assert changed["test_ext"]["settings"][name][field]
        changed["test_ext"]["settings"][name][field] = "changed"
        with pytest.raises(ValueError, match=f"same frozen settings: {name}"):
            stats_combined.combine(changed, 5, 1)
    with pytest.raises(ValueError, match="share questions"):
        stats_combined.combine({"test": parts["test"], "test_ext": parts["test"]}, 5, 1)


# --------------------------------------------------------------------------- pooled report sections

SECTION_ORDER = ["Answers and outputs", "C3 repair", "Judge (same tables as the pilot report)", "Estimates by split",
                 "Statistics (exploratory)", "Cost (USD)"]


@pytest.mark.parametrize("stats_dir, tag, split", [("test_v1", "thesis-test-v1", "test"),
                                                   ("test_ext_v1", "thesis-test-v1.1", "test_ext")])
def test_pooling_one_recorded_split_reproduces_its_report(stats_dir, tag, split):
    """The pooled sections use the definitions of score_run.py and score_judge.py: one split alone gives its report."""
    recorded = stats_combined.read_recorded(ROOT / "experiments/scores" / stats_dir)
    text = stats_combined.report_sections(stats_combined.pool([recorded]), recorded["stats"], tag, split)
    assert text == (ROOT / "experiments/scores" / stats_dir / "report.md").read_text(encoding="utf-8")


def test_the_combined_report_adds_up_the_counts_of_both_splits(both_stats):
    for split in ("test", "test_ext"):  # the same reproduction on the fake splits
        recorded = stats_combined.read_recorded(both_stats[split])
        assert stats_combined.report_sections(stats_combined.pool([recorded]), recorded["stats"], "t1", split) \
            == (both_stats[split] / "report.md").read_text()
    assert _combine(both_stats) == 0
    out = both_stats["root"] / "combined"
    text = (out / "report_combined.md").read_text()
    assert [line[3:] for line in text.splitlines() if line.startswith("## ")] == SECTION_ORDER
    combined = json.loads((out / "stats_combined.json").read_text())
    pooled = combined["pooled_counts"]
    parts = [stats_combined.read_recorded(both_stats[s]) for s in ("test", "test_ext")]
    for cond in stats_combined.ORDER:
        scores = [p["scores"][cond] for p in parts]
        answers = pooled["scores"][cond]["answers"]
        assert answers["correct"] == sum(s["answers"]["correct"] for s in scores) and answers["n_questions"] == 6
        assert f"| accuracy |" in text and f"{answers['correct']}/6 (" in text
        if "graph" in scores[0]:
            for key in ("validated", "all_checks_passed", "support_path_valid"):
                assert pooled["scores"][cond]["graph"][key] == sum(s["graph"][key] for s in scores)
        judged = pooled["judge"]["conditions"][cond]
        metrics = combined["bootstrap"]["metrics"]
        for unit in ("sentence", "element", "relation"):
            assert judged["units"][unit]["items"] == sum(p["judge"]["conditions"][cond]["units"][unit]["items"]
                                                         for p in parts)
            strict = metrics.get(f"{unit}_strict", {}).get(cond)
            if strict and strict["denominator"]:
                assert judged["units"][unit]["supported_element_rate"] == pytest.approx(strict["estimate"])
                assert judged["units"][unit]["supported_element_rate_lenient"] == pytest.approx(
                    metrics[f"{unit}_lenient"][cond]["estimate"])
        assert judged["coverage"]["coverage_rate"] == pytest.approx(metrics["coverage"][cond]["estimate"])
        if cond in metrics.get("restatement_accuracy", {}):
            assert judged["restatement"]["accuracy"] == pytest.approx(metrics["restatement_accuracy"][cond]["estimate"])
    repair = [p["scores"]["C3"]["repair"] for p in parts]
    assert pooled["scores"]["C3"]["repair"]["entered_repair"] == sum(r["entered_repair"] for r in repair)
    totals = [p["stats"] for p in parts]  # the total cost row equals the sum of both reports' totals
    single = [float((both_stats[s] / "report.md").read_text().rsplit("| total (C1 + C2 + C3 + judge) | ", 1)[1]
                    .split(" ")[0]) for s in ("test", "test_ext")]
    assert pooled["costs"]["total (C1 + C2 + C3 + judge)"] == pytest.approx(sum(single), abs=1e-4) and totals


def _edit(path, change):
    content = json.loads(path.read_text())
    change(content)
    path.write_text(json.dumps(content))


@pytest.mark.parametrize("name, change, message", [
    ("score_C2.json", lambda s: s["answers"].update(abstain=s["answers"]["abstain"] + 1),
     "score_C2.json does not match the runs"),
    ("judge_score.json", lambda j: j["conditions"]["C1"]["coverage"].update(pairs=j["conditions"]["C1"]["coverage"]
                                                                           ["pairs"] + 1),
     "judge_score.json does not match the judge run"),
    ("stats.json", lambda s: s["bootstrap"]["metrics"]["coverage"]["C1"].update(
        denominator=s["bootstrap"]["metrics"]["coverage"]["C1"]["denominator"] + 1),
     "coverage counts of C1 do not match the runs"),
])
def test_combined_statistics_refuse_recorded_counts_that_differ_from_the_runs(both_stats, capsys, name, change,
                                                                              message):
    _edit(both_stats["test_ext"] / name, change)
    with pytest.raises(SystemExit) as exc:
        _combine(both_stats)
    assert exc.value.code == 2 and message in capsys.readouterr().err
    assert not (both_stats["root"] / "combined").exists()


def test_pooling_refuses_inconsistent_parts(both_stats):
    parts = [stats_combined.read_recorded(both_stats[s]) for s in ("test", "test_ext")]
    changed = copy.deepcopy(parts)
    changed[1]["judge"]["conditions"]["C2"]["coverage"]["covered"] += 1
    with pytest.raises(ValueError, match="stats.json and judge_score.json disagree"):
        stats_combined.pool(changed)
    changed = copy.deepcopy(parts)
    changed[1]["scores"]["C1"]["graph"] = changed[1]["scores"]["C2"]["graph"]
    with pytest.raises(ValueError, match="which conditions have a graph"):
        stats_combined.pool(changed)


def test_pooled_rates_follow_the_definitions_of_the_scorers(both_stats):
    """Restatement and coverage divide by valid judgments; shares include unlabelled items; rounds sort as numbers."""
    parts = [stats_combined.read_recorded(both_stats[s]) for s in ("test", "test_ext")]
    for p in parts:  # one invalid restatement and one invalid coverage judgment in each split: counted, not valid
        p["judge"]["conditions"]["C2"]["restatement"]["judged"] += 1
        p["judge"]["conditions"]["C2"]["coverage"]["pairs"] += 1
    judged = stats_combined.pool(parts)["judge"]["conditions"]["C2"]
    assert judged["restatement"]["judged"] == judged["restatement"]["valid"] + 2
    assert judged["coverage"]["pairs"] == judged["coverage"]["valid"] + 2
    for metric, key, field in (("restatement_accuracy", "restatement", "correct"), ("coverage", "coverage", "covered")):
        valid = sum(p["stats"]["bootstrap"]["metrics"][metric]["C2"]["denominator"] for p in parts)
        assert judged[key]["valid"] == valid
        assert judged[key]["accuracy" if key == "restatement" else "coverage_rate"] == pytest.approx(
            sum(p["judge"]["conditions"]["C2"][key][field] for p in parts) / valid)
    grounding = stats_combined.pool_grounding([{"counts": {"question": 1, "passages": 1, "none": 0}, "unlabelled": 2,
                                                "question_quotes_checked": 1, "question_quotes_verbatim": 1}] * 2)
    assert grounding["shares"]["question"] == pytest.approx(2 / 8) and grounding["items"] == 8
    repair = {"questions": 1, "entered_repair": 1, "stop_reasons": {"no_progress": 1}, "answer_changes": {},
              "invalid_agent_outputs": {}, "findings_per_round": {"10": {"questions": 1, "total": 3, "zero": 0}}}
    pooled = stats_combined.pool_repair([{**repair, "repair_rounds_used": {"2": 1, "10": 1}, "selected_round": {"10": 1}},
                                         {**repair, "repair_rounds_used": {"0": 1}, "selected_round": {"2": 1},
                                          "stop_reasons": {"accepted": 1},
                                          "findings_per_round": {"2": {"questions": 2, "total": 3, "zero": 1}}}])
    assert list(pooled["repair_rounds_used"]) == ["0", "2", "10"] and list(pooled["selected_round"]) == ["2", "10"]
    assert list(pooled["stop_reasons"]) == ["accepted", "no_progress"] and list(pooled["findings_per_round"]) == ["2", "10"]
    assert [r["mean"] for r in pooled["findings_per_round"].values()] == [1.5, 3]
    assert isinstance(pooled["findings_per_round"]["10"]["mean"], int)  # as statistics.mean of whole counts
