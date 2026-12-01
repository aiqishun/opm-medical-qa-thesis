"""LLM judge: blinding, deduplication, reproducible order, no evaluator_only access, scoring — offline."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

import freeze_key_findings
import judge_key_findings
import run_condition
import run_judge
import run_judge_control
import score_judge
from experiment import inputs as data
from judge.caller import JudgeConfig, JudgeTask
from judge.items import RunSpec, collect, shuffled_hashes
from judge.render import RELATION_READINGS, GraphText, explanation_text
from tests.fakes import FakeClient, make_response
from tests.test_c1_condition import SECRET_PASSAGE_TEXT, fake_data  # noqa: F401  (fixture)
from tests.test_c2_condition import _c2_responder, good_graph
from tests.test_c3_condition import Script, accepted_plan

ROOT = Path(__file__).resolve().parents[1]
GOLD_SENTINEL = "GOLD-ANSWER-SENTINEL"


# --------------------------------------------------------------------------- helpers

def _judge_responder(request):
    name = request.schema_name
    if name == "judge_support":
        body = {"label": "supported", "reason": "The passage states it."}
    elif name == "judge_restatement":
        body = {"label": "correct", "reason": "Faithful."}
    elif name == "judge_path":
        body = {"best_supported_option": "A", "reason": "Leads to A."}
    elif name == "judge_coverage":
        body = {"label": "covered", "reason": "Mentioned."}
    elif name == "judge_key_findings":
        stem_no = request.user_prompt.split("Stem ")[1].split(" ")[0]
        body = {"findings": [{"id": "k1", "finding": "a stem", "question_quote": f"Stem {stem_no} with"},
                             {"id": "k2", "finding": "invented", "question_quote": "not in the stem"}]}
    else:
        raise AssertionError(name)
    return make_response(json.dumps(body))


@pytest.fixture
def judged_runs(fake_data, monkeypatch):  # noqa: F811
    """A C2 run and a C3 run (all accepted at round 0, so C3 fewest == C4) on the fake pilot data."""
    gold = fake_data / "dataset/evaluator_only/pilot_gold.jsonl"
    gold.write_text("".join(json.dumps({"id": f"q{i}", "answer_idx": "A", "answer": GOLD_SENTINEL}) + "\n"
                            for i in range(3)))
    c2_runs, c3_runs = fake_data / "runs_c2", fake_data / "runs_c3"
    assert run_condition.main(["--condition", "C2", "--split", "pilot", "--allow-dirty", "--runs-dir", str(c2_runs)],
                              client_factory=lambda: FakeClient(_c2_responder)) == 0
    script = Script({q: accepted_plan(q) for q in range(3)})
    assert run_condition.main(["--condition", "C3", "--split", "pilot", "--allow-dirty", "--runs-dir", str(c3_runs)],
                              client_factory=lambda: FakeClient(script)) == 0
    [c2] = list(c2_runs.iterdir())
    [c3] = list(c3_runs.iterdir())
    key_findings = fake_data / "key_findings.json"
    key_findings.write_text(json.dumps({"status": "frozen", "questions": {
        f"q{i}": {"valid": True, "findings": [{"id": "k1", "finding": "a stem", "question_quote": f"Stem {i} with"}]}
        for i in range(3)}}))
    return {"c2": c2, "c3": c3, "key_findings": key_findings, "root": fake_data}


def _run_judge(judged_runs, extra=(), config=None):
    client = FakeClient(_judge_responder)
    out = judged_runs["root"] / "judge_runs"
    args = ["--run", f"COND-ALPHA={judged_runs['c2']}", "--run", f"COND-BETA={judged_runs['c3']}:fewest",
            "--run", f"COND-GAMMA={judged_runs['c3']}:round0", "--key-findings", str(judged_runs["key_findings"]),
            "--allow-dirty", "--confirm-cost", "--out-dir", str(out), *extra]
    if config:
        args += ["--config", str(config)]
    code = run_judge.main(args, client_factory=lambda: client)
    runs = list(out.iterdir()) if out.exists() else []
    return code, client, runs


# --------------------------------------------------------------------------- blinding

def test_judge_inputs_are_blind(judged_runs):
    code, client, [run_dir] = _run_judge(judged_runs)
    assert code == 0 and client.requests
    run_ids = [json.loads((judged_runs[k] / "manifest.json").read_text())["run_id"] for k in ("c2", "c3")]
    forbidden = ["COND-ALPHA", "COND-BETA", "COND-GAMMA", "C2", "C3", "C4", "condition", GOLD_SENTINEL,
                 "evaluator_only", "answer_idx", *run_ids, run_dir.name]
    for request in client.requests:
        text = request.system_prompt + "\n" + request.user_prompt
        for word in forbidden:
            assert word not in text, (word, request.schema_name)
    # judge records never store passage text; items.json has no passage text either
    for path in run_dir.rglob("*.json"):
        assert SECRET_PASSAGE_TEXT not in path.read_text()
    # but the judge did see the cited passage text
    assert any(SECRET_PASSAGE_TEXT in r.user_prompt for r in client.requests if r.schema_name == "judge_support")


def test_judge_sources_never_mention_evaluator_only():
    sources = [*sorted((ROOT / "src/judge").glob("*.py")), ROOT / "scripts/run_judge.py", ROOT / "scripts/run_judge_control.py",
               ROOT / "scripts/judge_key_findings.py", ROOT / "scripts/score_judge.py",
               *sorted((ROOT / "prompts/judge").rglob("*.md"))]
    offenders = [str(p.relative_to(ROOT)) for p in sources if "evaluator_only" in p.read_text()]
    assert len(sources) > 10 and offenders == []


# --------------------------------------------------------------------------- deduplication and order

def test_identical_items_are_judged_once(judged_runs):
    code, client, [run_dir] = _run_judge(judged_runs)
    items = json.loads((run_dir / "items.json").read_text())
    beta = [o for o in items["occurrences"] if o["condition"] == "COND-BETA" and o.get("input_hash")]
    gamma = [o for o in items["occurrences"] if o["condition"] == "COND-GAMMA" and o.get("input_hash")]
    assert beta and {o["input_hash"] for o in beta} == {o["input_hash"] for o in gamma}  # C3 fewest == C4 here
    all_hashes = {o["input_hash"] for o in items["occurrences"] if o.get("input_hash")}
    assert len(client.requests) == len(all_hashes) == len(items["tasks"]) == len(items["order"])
    assert len(list((run_dir / "calls").glob("*.json"))) == len(all_hashes)


def test_shuffled_order_is_reproducible():
    tasks = {f"{i:064x}": {} for i in range(50)}
    first, second = shuffled_hashes(tasks, 7), shuffled_hashes(dict(reversed(list(tasks.items()))), 7)
    assert first == second  # independent of collection order
    assert first != sorted(tasks) and shuffled_hashes(tasks, 8) != first


def test_judge_order_is_reproducible_across_runs(judged_runs):
    _, _, [first] = _run_judge(judged_runs)
    order1 = json.loads((first / "items.json").read_text())["order"]
    out2 = judged_runs["root"] / "judge_runs_2"
    client = FakeClient(_judge_responder)
    run_judge.main(["--run", f"X={judged_runs['c3']}:round0", "--run", f"Y={judged_runs['c2']}",
                    "--run", f"Z={judged_runs['c3']}:fewest", "--key-findings", str(judged_runs["key_findings"]),
                    "--allow-dirty", "--confirm-cost", "--out-dir", str(out2)], client_factory=lambda: client)
    [second] = list(out2.iterdir())
    assert json.loads((second / "items.json").read_text())["order"] == order1  # labels and run order do not matter


# --------------------------------------------------------------------------- guards

def test_cost_guard_and_dry_run(judged_runs, tmp_path):
    config = json.loads((ROOT / "configs/judge.json").read_text())
    config["max_cost_usd_without_confirmation"] = 0.0001
    path = tmp_path / "judge.json"
    path.write_text(json.dumps(config))
    client = FakeClient(_judge_responder)
    out = tmp_path / "out"
    code = run_judge.main(["--run", f"A={judged_runs['c2']}", "--allow-dirty", "--config", str(path),
                           "--out-dir", str(out)], client_factory=lambda: client)
    assert code == 3 and client.requests == [] and not out.exists()
    code = run_judge.main(["--run", f"A={judged_runs['c2']}", "--dry-run", "--out-dir", str(out)],
                          client_factory=lambda: client)
    assert code == 0 and client.requests == [] and not out.exists()


def test_refuses_test_split(judged_runs, tmp_path):
    fake = tmp_path / "run"
    (fake / "predictions").mkdir(parents=True)
    manifest = json.loads((judged_runs["c2"] / "manifest.json").read_text())
    (fake / "manifest.json").write_text(json.dumps({**manifest, "split": "test"}))
    assert run_judge.main(["--run", f"A={fake}", "--dry-run"], client_factory=lambda: None) == 2


# --------------------------------------------------------------------------- rendering

def test_relation_readings_cover_every_type():
    graph = good_graph()
    text = GraphText(graph)
    assert set(RELATION_READINGS) == {"consumption", "result", "effect", "instrument", "input_state", "output_state",
                                      "invocation", "aggregation", "exhibition", "generalization"}
    r1 = next(r for r in graph["relations"] if r["id"] == "r1")  # input_state s1 -> p1
    assert text.relation_reading(r1) == ("The process “valve calcification” takes “aortic valve” "
                                         "out of the state “normal”.")
    item = text.relation_item(r1)
    assert item.startswith("Relation: “normal” (a state of “aortic valve”) —input_state→")
    assert text.element_item("s2") == "State “stenotic” of the object “aortic valve”"
    path = text.path(graph["support_path"], graph["answer_element_id"])
    assert path.splitlines()[0] == "Start: “systolic murmur”."
    assert "1. The process “valve calcification” creates “systolic murmur”." in path
    assert path.splitlines()[-1].startswith("End (the final element of the path): “aortic")
    full = explanation_text({"explanation": [{"sentence": "S."}], "graph": graph})
    assert "Sentences:\n- S." in full and "Relations:" in full


# --------------------------------------------------------------------------- key findings

def test_key_findings_extraction(fake_data, monkeypatch):  # noqa: F811
    gold_dir = fake_data / "dataset/evaluator_only"
    (gold_dir / "test_answers.jsonl").write_text(json.dumps({"id": "q0", "answer_idx": "A",
                                                             "answer": GOLD_SENTINEL}) + "\n")
    client = FakeClient(_judge_responder)
    out = fake_data / "kf"
    assert judge_key_findings.main(["--allow-dirty", "--out-dir", str(out)], client_factory=lambda: client) == 0
    [run_dir] = list(out.iterdir())
    result = json.loads((run_dir / "key_findings.json").read_text())
    assert result["status"].startswith("draft")
    assert len(result["questions"]) == 3  # pilot and test share ids in the fake data; one entry per id
    q0 = result["questions"]["q0"]["findings"]
    assert [f["quote_verbatim"] for f in q0] == [True, False]
    assert len(client.requests) == 6  # 3 pilot + 3 test stems
    for request in client.requests:
        assert GOLD_SENTINEL not in request.user_prompt and "answer" not in request.user_prompt.lower()
        assert "## Question stem" in request.user_prompt and "D. d" in request.user_prompt
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert set(manifest["question_files"]) == {"pilot", "test"}
    review = (run_dir / "review.md").read_text()
    assert "draft, not frozen" in review and "quotes not verbatim: 3" in review and "| k1 | a stem |" in review
    assert result["questions"]["q0"]["over_limit"] is False


def test_key_finding_prompt_states_the_rules():
    text = (ROOT / "prompts/judge/key_findings/system.md").read_text()
    for rule in ("exactly one clinical observation", "a group of normal results reported together in the same sentence",
                 "only if it helps to distinguish between the options", "at most 10 findings", "copied verbatim"):
        assert rule in text


def test_manual_additions_preserve_ids_and_only_they_can_exceed_the_limit():
    findings = [{"id": f"k{i}", "finding": "observation", "question_quote": "Stem", "quote_verbatim": True}
                for i in range(1, 11)]
    draft = {"questions": {"q0": {"split": "pilot", "valid": True, "findings": findings}}}
    questions = {"q0": ("pilot", "Stem with an additional observation.")}
    edits = [{"question_id": "q0", "id": "k2", "action": "delete", "reason": "Question framing"}]
    edits += [{"question_id": "q0", "id": f"k{i}", "action": "add", "reason": "Relevant observation",
               "finding": "new", "question_quote": "additional observation"} for i in (11, 12)]
    frozen, audit = freeze_key_findings.apply_edits(draft, edits, questions)
    assert [f["id"] for f in frozen["q0"]["findings"]] == ["k1", *(f"k{i}" for i in range(3, 13))]
    assert frozen["q0"]["manual_limit_exception"] is True
    assert audit[0]["entry"] == findings[1]
    edits[-1]["question_quote"] = "Additional observation"
    with pytest.raises(ValueError, match="manual quote is not verbatim"):
        freeze_key_findings.apply_edits(draft, edits, questions)
    findings.append({**findings[-1], "id": "k11"})
    with pytest.raises(ValueError, match="automatic extraction exceeds 10"):
        freeze_key_findings.apply_edits(draft, edits, questions)


# --------------------------------------------------------------------------- scoring

def test_score_judge(judged_runs):
    _, _, [run_dir] = _run_judge(judged_runs)
    score = score_judge.score_judge(run_dir, examples=2, seed=1)
    alpha = score["conditions"]["COND-ALPHA"]  # C2 fake run: q2 is invalid, q0/q1 have graphs
    rel = alpha["units"]["relation"]
    # fake C2 graphs cite "Made:up" on r3 -> auto not_supported, without a judge call
    assert rel["counts"]["not_supported"] == 2
    assert rel["counts"]["none"] == 6 and rel["counts"]["supported"] == 0
    elements = alpha["units"]["element"]
    assert elements["counts"]["supported"] == 4 and elements["counts"]["question_correct"] == 2
    assert elements["supported_element_rate"] == pytest.approx(6 / 12)
    assert alpha["path"]["paths"] == 2 and alpha["coverage"]["pairs"] == 2 and alpha["coverage"]["coverage_rate"] == 1
    assert score["conditions"]["COND-BETA"]["units"] == score["conditions"]["COND-GAMMA"]["units"]
    assert score["judge"]["calls"] > 0 and "supported" in score["examples"]
    assert alpha["path"]["best_is_selected"] + alpha["path"]["best_is_other"] == 2  # fake judge always says A
    for label in ("none", "coverage_covered"):
        for example in score["examples"][label]:
            assert example["label"] == label and example["item_text"] and example["reason"]
            assert isinstance(example["passage_ids"], list)
    text = score_judge.format_summary(score)
    assert "supported-element rate" in text and "COND-ALPHA" in text


def test_question_items_need_verbatim_quote():
    occ = {"grounding": "question", "quote_verbatim": False}
    assert score_judge.item_class(occ, {"label": "correct"}) == "question_incorrect"
    assert score_judge.item_class({**occ, "quote_verbatim": True}, {"label": "correct"}) == "question_correct"
    assert score_judge.item_class({"grounding": "none"}, None) == "none"
    assert score_judge.item_class({"grounding": "passages"}, None) == "judge_invalid"


# --------------------------------------------------------------------------- question sample and cost cap

def test_question_sample_is_seeded_and_recorded(judged_runs):
    from judge.items import sample_questions
    ids = [f"q{i:02d}" for i in range(20)]
    first = sample_questions(ids, 10, 5)
    assert first == sample_questions(list(reversed(ids)), 10, 5) and len(first) == 10
    assert first != sample_questions(ids, 10, 6)
    code, client, [run_dir] = _run_judge(judged_runs, extra=["--sample-questions", "2", "--sample-seed", "3"])
    manifest = json.loads((run_dir / "manifest.json").read_text())
    sample = manifest["question_sample"]
    assert sample["seed"] == 3 and len(sample["question_ids"]) == 2
    items = json.loads((run_dir / "items.json").read_text())
    assert {o["question_id"] for o in items["occurrences"]} <= set(sample["question_ids"])


def test_cost_cap_stops_the_run(judged_runs, monkeypatch):
    # each fake call costs 1000 x $8/M + 300 x $40/M = $0.02
    monkeypatch.setattr(run_judge, "reserve_cost", lambda task, values: 20_000)
    code, client, [run_dir] = _run_judge(judged_runs, extra=["--max-cost-usd", "0.05", "--workers", "4"])
    complete = json.loads((run_dir / "complete.json").read_text())
    assert code == 0 and complete["stopped_at_cost_cap"] is True
    assert complete["calls"] == 2 and len(client.requests) == 2 and complete["cost_usd"] <= 0.05
    assert complete["planned_calls"] > 2


def test_cost_cap_checks_the_initial_reservation(judged_runs):
    code, client, [run_dir] = _run_judge(judged_runs, extra=["--max-cost-usd", "0.50"])
    complete = json.loads((run_dir / "complete.json").read_text())
    assert code == 0 and client.requests == []
    assert complete["calls"] == 0 and complete["stopped_at_cost_cap"] is True


# --------------------------------------------------------------------------- revised prompts (2026-12-01)

def test_restatement_sees_the_whole_stem_and_path_not_the_selection(judged_runs):
    _, client, _ = _run_judge(judged_runs)
    restate = [r for r in client.requests if r.schema_name == "judge_restatement"]
    paths = [r for r in client.requests if r.schema_name == "judge_path"]
    assert restate and paths
    stems = {q.question for q in data.load_questions(data.question_file("pilot"))}
    for r in restate:
        assert sum(stem in r.user_prompt for stem in stems) == 1 and "Quoted span" in r.user_prompt
    for r in paths:
        assert "selected" not in (r.system_prompt + r.user_prompt).lower()
    schema = json.loads((ROOT / "schemas/judge_path.schema.json").read_text())
    assert set(schema["required"]) == {"best_supported_option", "reason"}


def test_revised_prompt_texts():
    support = (ROOT / "prompts/judge/support/system.md").read_text()
    assert ("Details that the item takes from the question, such as the patient's values, grades, durations or "
            "sides, are not required of the passages; judge whether the passages support the general fact or "
            "mechanism that the item expresses.") in support
    assert support.index("not_supported:") < support.index("Details that the item takes")
    restatement = (ROOT / "prompts/judge/restatement/system.md").read_text()
    assert "only helps you locate" in restatement and "Do not assess whether the quoted span covers" in restatement


def test_path_consistency_is_computed_by_the_scorer():
    occ = {"selected": "B"}
    assert score_judge.path_class(occ, {"best_supported_option": "B"}) == "best_is_selected"
    assert score_judge.path_class(occ, {"best_supported_option": "C"}) == "best_is_other"
    assert score_judge.path_class(occ, {"best_supported_option": "none"}) == "best_is_none"


# --------------------------------------------------------------------------- negative control

def _control(judged_runs, extra=()):
    _, _, [trial] = _run_judge(judged_runs)
    client = FakeClient(lambda r: make_response(json.dumps({"label": "not_supported", "reason": "Unrelated."})))
    out = judged_runs["root"] / "controls"
    code = run_judge_control.main(["--trial", str(trial), "--runs-dir", str(judged_runs["c2"].parent),
                                   "--runs-dir", str(judged_runs["c3"].parent), "--n", "3", "--seed", "5",
                                   "--allow-dirty", "--confirm-cost", "--out-dir", str(out), *extra],
                                  client_factory=lambda: client)
    return code, client, trial, out


def test_negative_control(judged_runs):
    code, client, trial, out = _control(judged_runs)
    [run_dir] = list(out.iterdir())
    assert code == 0 and run_dir.parent != trial.parent  # a separate run directory
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["kind"] == "negative_control" and manifest["seed"] == 5
    assert manifest["source_judge_run"]["run_id"] == trial.name
    items = json.loads((run_dir / "items.json").read_text())["items"]
    eq = json.loads((judged_runs["c2"] / "manifest.json").read_text())["passage_ids"]
    assert len(items) == 3
    for item in items:
        assert item["donor_question_id"] != item["question_id"]
        assert len(item["passage_ids"]) == len(item["original_passage_ids"])
        assert set(item["passage_ids"]) <= set(eq[item["donor_question_id"]])
        assert not set(item["passage_ids"]) & set(eq[item["question_id"]])
    # the judge saw the replacement passages, never the original ones
    for r in client.requests:
        assert r.schema_name == "judge_support"
    for item in items:  # some request carries the item with exactly its replacement passages
        assert any(item["item_text"] in r.user_prompt and all(f"[{pid}]" in r.user_prompt for pid in item["passage_ids"])
                   for r in client.requests)
    stems = {q.id: q.question for q in data.load_questions(data.question_file("pilot"))}
    for r in client.requests:  # no prompt contains a passage of its own question's E_q
        [qid] = [q for q, stem in stems.items() if stem in r.user_prompt]
        assert not any(f"[{pid}]" in r.user_prompt for pid in eq[qid])
    for path in run_dir.rglob("*.json"):
        assert SECRET_PASSAGE_TEXT not in path.read_text()
    score = score_judge.score_judge(run_dir)
    assert score["labels"]["not_supported"] == 3 and score["items"] == 3
    assert "Negative control" in score_judge.format_summary(score)


def test_negative_control_draw_is_reproducible(judged_runs):
    _, _, trial = _control(judged_runs)[:3]
    items = run_judge_control.support_items(json.loads((trial / "items.json").read_text()))
    eq = json.loads((judged_runs["c2"] / "manifest.json").read_text())["passage_ids"]
    first = run_judge_control.draw_controls(items, eq, 3, 7)
    assert first == run_judge_control.draw_controls(items, eq, 3, 7)
    assert first != run_judge_control.draw_controls(items, eq, 3, 8)


# --------------------------------------------------------------------------- frozen judge and the test split

def test_frozen_judge_refuses_changed_files(tmp_path):
    config = json.loads((ROOT / "configs/judge.json").read_text())
    assert config["frozen"]["files"]  # the committed judge is frozen
    for task in ("support", "restatement", "path", "coverage", "key_findings"):
        JudgeTask(task, JudgeConfig.load(ROOT / "configs/judge.json"))  # hashes match
    config["frozen"]["files"]["prompts/judge/support/system.md"] = "0" * 64
    path = tmp_path / "judge.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="frozen"):
        JudgeTask("support", JudgeConfig.load(path))
    JudgeTask("path", JudgeConfig.load(path))  # other tasks unaffected


def test_test_split_gate(judged_runs, monkeypatch, tmp_path):
    import run_condition
    from tests.test_c1_condition import _fake_git
    from experiment.records import sha256_file
    monkeypatch.setattr(run_condition, "git_info", _fake_git(tag="t1"))
    test_runs = judged_runs["root"] / "runs_c2_test"
    assert run_condition.main(["--condition", "C2", "--split", "test", "--i-confirm-config-frozen",
                               "--max-cost-usd", "5", "--runs-dir", str(test_runs)],
                              client_factory=lambda: FakeClient(_c2_responder)) == 0
    [run] = list(test_runs.iterdir())
    config = json.loads((ROOT / "configs/judge.json").read_text())
    config["frozen"]["key_findings"]["sha256"] = sha256_file(judged_runs["key_findings"])
    cfg = tmp_path / "judge.json"
    cfg.write_text(json.dumps(config))
    out = tmp_path / "out"
    base = ["--run", f"A={run}", "--key-findings", str(judged_runs["key_findings"]), "--config", str(cfg),
            "--confirm-cost", "--out-dir", str(out)]

    def attempt(extra=(), dirty=False, changed=()):
        monkeypatch.setattr(run_judge, "git_info", _fake_git(tag=None, dirty=dirty))
        monkeypatch.setattr(run_judge, "latest_tag", lambda root: "t1")
        monkeypatch.setattr(run_judge, "changed_since", lambda root, ref, paths: list(changed))
        client = FakeClient(_judge_responder)
        return run_judge.main([*base, *extra], client_factory=lambda: client), client

    assert attempt()[0] == 2                                                   # no confirmation flag
    assert attempt(["--i-confirm-judge-frozen"], dirty=True)[0] == 2            # dirty tree
    assert attempt(["--i-confirm-judge-frozen"], changed=["prompts/x.md"])[0] == 2  # changed since the tag
    assert not out.exists()
    code, client = attempt(["--i-confirm-judge-frozen"])
    assert code == 0 and client.requests
    [judge_run] = list(out.iterdir())
    manifest = json.loads((judge_run / "manifest.json").read_text())
    assert manifest["split"] == "test" and manifest["frozen_tag"] == "t1" and "_judge_test_" in judge_run.name
    # wrong key findings are refused
    other = tmp_path / "kf.json"
    other.write_text(judged_runs["key_findings"].read_text() + " ")
    base[3] = str(other)
    assert attempt(["--i-confirm-judge-frozen"])[0] == 2
