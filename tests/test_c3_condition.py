"""C3 (three agents, bounded repair), C4 scoring and C3 graph export — offline, scripted fake client."""

from __future__ import annotations

import copy
import json
import re
from collections import defaultdict
from pathlib import Path

import pytest

import render_graph
import run_condition
import score_run
from agents import get_condition
from agents.base import ModelConfig
from agents.c3 import (ACTIONS, C3Agent, finding_key, longest_shared_run, provided_passage_issues,
                       validator_findings)
from evidence_graph.validate import validate_graph
from experiment.inputs import EvidencePassage, Question
from tests.fakes import FakeClient, make_response
from tests.test_c1_condition import SECRET_PASSAGE_TEXT, fake_data  # noqa: F401  (fixture)
from tests.test_c2_condition import good_graph

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ModelConfig(model="m", reasoning_effort="medium", max_output_tokens=1000, options={"repair_budget": 2})


# --------------------------------------------------------------------------- scripted agents

def pid(q: int, j: int) -> str:
    return f"Book:{q:06d}{j}"


def evidence_json(q: int, selected=(0, 1)) -> str:
    return json.dumps({
        "tested_concept": "A concept.",
        "key_findings": [{"id": "f1", "question_quote": f"Stem {q} with"}],
        "relevant_passages": [{"passage_id": pid(q, j), "contribution": "Explains the mechanism."} for j in selected],
        "evidence_gaps": [{"about": "f1", "description": "No passage on the trigger."}],
    })


def reasoning_output(q: int, answer="A", r3_grounding="none", r3_ids=()) -> dict:
    graph = copy.deepcopy(good_graph())
    graph["objects"][0]["question_quote"] = f"Stem {q} with"
    graph["objects"][1]["passage_ids"] = [pid(q, 0)]
    graph["processes"][0]["passage_ids"] = [pid(q, 1)]
    r3 = next(r for r in graph["relations"] if r["id"] == "r3")
    r3["grounding"], r3["passage_ids"] = r3_grounding, list(r3_ids)
    return {"answer": answer,
            "explanation": [{"sentence": "s", "grounding": "question", "question_quote": f"Stem {q}", "passage_ids": []}],
            "graph": graph}


def verifier_json(*findings) -> str:
    """findings: (target_id, check, problem, action[, candidate_passage_ids])."""
    items = []
    for f in findings:
        items.append({"target_id": f[0], "check": f[1], "problem": f[2], "action": f[3],
                      "candidate_passage_ids": list(f[4]) if len(f) > 4 else []})
    return json.dumps({"findings": items, "accept": not findings})


class Script:
    """Per question: a list of responses per agent, consumed in order."""

    def __init__(self, plans: dict[int, dict[str, list]]) -> None:
        self.plans = plans
        self.seen: dict[tuple[int, str], int] = defaultdict(int)
        self.prompts: dict[tuple[int, str], list[str]] = defaultdict(list)

    def __call__(self, request):
        q = int(re.search(r"Stem (\d+) with", request.user_prompt).group(1))
        agent = {"c3_evidence": "evidence", "c3_verification": "verification"}.get(request.schema_name, "reasoning")
        index = self.seen[(q, agent)]
        self.seen[(q, agent)] += 1
        self.prompts[(q, agent)].append(request.user_prompt)
        item = self.plans[q][agent][index]
        return item if not isinstance(item, str) else make_response(item)


def accepted_plan(q: int) -> dict[str, list]:
    return {"evidence": [evidence_json(q)], "reasoning": [json.dumps(reasoning_output(q))],
            "verification": [verifier_json()]}


def _run_c3(fake_data, plans, extra=()):
    script = Script(plans)
    client = FakeClient(script)
    runs = fake_data / "runs"
    code = run_condition.main(["--condition", "C3", "--split", "pilot", "--allow-dirty", "--runs-dir", str(runs),
                               *extra], client_factory=lambda: client)
    assert code == 0
    [run_dir] = list(runs.iterdir())
    preds = {p.stem: json.loads(p.read_text()) for p in (run_dir / "predictions").glob("*.json")}
    return run_dir, preds, script, client


# --------------------------------------------------------------------------- controller

def test_accepted_at_round_0(fake_data):
    run_dir, preds, script, client = _run_c3(fake_data, {q: accepted_plan(q) for q in range(3)})
    assert len(client.requests) == 9
    extra = preds["q0"]["extra"]
    assert extra["stop_reason"] == "accepted" and extra["final_round"] == 0 and extra["repair_rounds_used"] == 0
    assert preds["q0"]["n_calls"] == 3 and preds["q0"]["answer"] == "A"
    calls = [json.loads(p.read_text()) for p in sorted((run_dir / "calls").glob("*.json"))]
    assert [c["agent"] for c in calls[:3]] == ["evidence", "reasoning", "verification"]
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["repair_budget"] == 2 and manifest["model_config"]["options"] == {"repair_budget": 2}
    assert set(manifest["agents"]["evidence"]["prompt_files"]) == {"system", "user"}  # no evidence repair
    assert "user_repair" in manifest["agents"]["reasoning"]["prompt_files"]


def test_all_agents_see_all_passages_and_reasoning_gets_notes(fake_data):
    plans = {q: accepted_plan(q) for q in range(3)}
    plans[0]["evidence"] = [evidence_json(0, selected=(0, 7))]
    _, preds, script, _ = _run_c3(fake_data, plans)
    for agent in ("evidence", "reasoning", "verification"):
        prompt = script.prompts[(0, agent)][0]
        assert {m for m in re.findall(r"\[(Book:\d+)\]", prompt)} == {pid(0, j) for j in range(10)}, agent
    reasoning = script.prompts[(0, "reasoning")][0]
    assert f"- {pid(0, 0)}: Explains the mechanism." in reasoning and f"- {pid(0, 7)}: Explains" in reasoning
    assert "Tested concept: A concept." in reasoning and '- f1: "Stem 0 with"' in reasoning
    assert "- f1: No passage on the trigger." in reasoning
    assert preds["q0"]["extra"]["rounds"][0]["evidence"]["recommended"] == [pid(0, 0), pid(0, 7)]


def test_repair_add_evidence_goes_to_reasoning_with_candidates(fake_data):
    plans = {q: accepted_plan(q) for q in range(3)}
    plans[1] = {
        "evidence": [evidence_json(1)],
        "reasoning": [json.dumps(reasoning_output(1, answer="A")),
                      json.dumps(reasoning_output(1, answer="B", r3_grounding="passages", r3_ids=[pid(1, 2)]))],
        "verification": [verifier_json(("r3", "evidence_support", "Passage 2 states it.", "add_evidence", [pid(1, 2)]),
                                       ("o3", "answer_consistency", "Path is weak.", "revise_answer_link")),
                         verifier_json()],
    }
    _, preds, script, _ = _run_c3(fake_data, plans)
    extra = preds["q1"]["extra"]
    assert extra["stop_reason"] == "accepted" and extra["final_round"] == 1
    assert preds["q1"]["n_calls"] == 5 and script.seen[(1, "evidence")] == 1  # evidence only in round 0
    assert [r["n_findings"] for r in extra["rounds"]] == [2, 0]
    assert preds["q1"]["answer"] == "B" and extra["rounds"][0]["answer"] == "A"
    repair_prompt = script.prompts[(1, "reasoning")][1]
    assert f"Candidate passages: {pid(1, 2)}." in repair_prompt and "action revise_answer_link" in repair_prompt
    for rule in ("Do not remove findings stated in the question", "Do not move a finding that distinguishes",
                 'such as "possible"', "Change only the elements and relations named"):
        assert rule in repair_prompt
    assert all(f"[{pid(1, j)}]" in repair_prompt for j in range(10))


def test_no_progress_when_count_does_not_drop_and_budget_exhausted(fake_data):
    plans = {q: accepted_plan(q) for q in range(3)}
    # q0: 1 finding, then 1 different finding (ids changed) -> no_progress after round 1
    plans[0] = {"evidence": [evidence_json(0)], "reasoning": [json.dumps(reasoning_output(0))] * 2,
                "verification": [verifier_json(("p1", "relation_semantics", "Misused.", "revise_relation")),
                                 verifier_json(("p9", "applicability", "Other.", "remove_element"))]}
    # q1: 3 -> 2 -> 1 findings: progress every round, budget exhausted after round 2
    f = [("p1", "applicability", "x", "revise_relation"), ("o2", "applicability", "y", "remove_element"),
         ("o3", "applicability", "z", "remove_element")]
    plans[1] = {"evidence": [evidence_json(1)], "reasoning": [json.dumps(reasoning_output(1))] * 3,
                "verification": [verifier_json(*f), verifier_json(*f[1:]), verifier_json(*f[2:])]}
    _, preds, _, _ = _run_c3(fake_data, plans)
    q0 = preds["q0"]["extra"]
    assert q0["stop_reason"] == "no_progress" and preds["q0"]["n_calls"] == 5
    assert q0["last_round"] == 1 and q0["final_round"] == 0  # 1 vs 1 finding: tie -> earlier round
    q1 = preds["q1"]["extra"]
    assert q1["stop_reason"] == "budget_exhausted" and q1["final_round"] == 2 and q1["last_round"] == 2
    assert preds["q1"]["n_calls"] == 7
    assert [r["n_findings"] for r in q1["rounds"]] == [3, 2, 1]
    assert q1["rounds"][-1]["findings"][0]["target_id"] == "o3"  # unresolved findings are returned
    assert preds["q1"]["validity"] == "valid"


def test_more_findings_after_repair_is_no_progress(fake_data):
    plans = {q: accepted_plan(q) for q in range(3)}
    plans[0] = {"evidence": [evidence_json(0)], "reasoning": [json.dumps(reasoning_output(0))] * 2,
                "verification": [verifier_json(("p1", "applicability", "x", "revise_relation")),
                                 verifier_json(("p1", "applicability", "x", "revise_relation"),
                                               ("o2", "applicability", "y", "remove_element"))]}
    _, preds, _, _ = _run_c3(fake_data, plans)
    assert preds["q0"]["extra"]["stop_reason"] == "no_progress"
    assert preds["q0"]["extra"]["last_round"] == 1
    assert preds["q0"]["extra"]["final_round"] == 0  # fewest findings (1 < 2) is the final output


def test_invalid_outputs(fake_data):
    plans = {q: accepted_plan(q) for q in range(3)}
    plans[0]["reasoning"] = ["not json"]
    plans[1] = {"evidence": [evidence_json(1)],
                "reasoning": [json.dumps(reasoning_output(1)), '{"answer": "B"}'],
                "verification": [verifier_json(("p1", "applicability", "x", "revise_relation"))]}
    plans[2]["verification"] = ["garbage"]
    _, preds, _, _ = _run_c3(fake_data, plans)
    assert preds["q0"]["validity"] == "invalid" and preds["q0"]["extra"]["stop_reason"] == "invalid_output"
    assert preds["q0"]["invalid_reason"].startswith("reasoning: json_decode_error")
    q1 = preds["q1"]
    assert q1["extra"]["stop_reason"] == "repair_invalid" and q1["extra"]["final_round"] == 0
    assert q1["validity"] == "valid" and q1["answer"] == "A"
    assert q1["extra"]["rounds"][1]["reasoning_valid"] is False
    q2 = preds["q2"]["extra"]["rounds"][0]
    assert q2["verifier_valid"] is False and q2["findings"] == []  # validator findings only (none here)
    assert preds["q2"]["extra"]["stop_reason"] == "verifier_invalid"  # not "accepted": never fully verified
    assert preds["q2"]["validity"] == "valid" and preds["q2"]["extra"]["final_round"] == 0


def test_invalid_evidence_makes_question_invalid(fake_data):
    plans = {q: accepted_plan(q) for q in range(3)}
    plans[0]["evidence"] = ['{"tested_concept": "x"}']
    _, preds, script, _ = _run_c3(fake_data, plans)
    assert preds["q0"]["validity"] == "invalid" and preds["q0"]["invalid_reason"].startswith("evidence: schema")
    assert script.seen[(0, "reasoning")] == 0


def test_verifier_invalid_after_repair_and_with_validator_findings(fake_data):
    plans = {q: accepted_plan(q) for q in range(3)}
    plans[0] = {"evidence": [evidence_json(0)], "reasoning": [json.dumps(reasoning_output(0))] * 2,
                "verification": [verifier_json(("p1", "applicability", "x", "revise_relation")), "garbage"]}
    bad = reasoning_output(1)
    bad["graph"]["support_path"] = ["o3", "r4", "p1"]
    plans[1] = {"evidence": [evidence_json(1)], "reasoning": [json.dumps(bad), json.dumps(reasoning_output(1))],
                "verification": ["garbage", verifier_json()]}
    _, preds, _, _ = _run_c3(fake_data, plans)
    q0 = preds["q0"]["extra"]
    assert q0["stop_reason"] == "verifier_invalid" and q0["last_round"] == 1
    assert q0["final_round"] == 0  # the unverified round 1 (0 findings) is not preferred over verified round 0
    q1 = preds["q1"]["extra"]
    assert q1["rounds"][0]["verifier_valid"] is False and q1["rounds"][0]["n_findings"] > 0
    assert q1["stop_reason"] == "accepted" and q1["final_round"] == 1


def test_citation_outside_eq_and_flagged_verifier_findings(fake_data):
    plans = {q: accepted_plan(q) for q in range(3)}
    plans[0]["reasoning"] = [json.dumps(reasoning_output(0, r3_grounding="passages", r3_ids=["Book:404"])),
                             json.dumps(reasoning_output(0))]
    plans[0]["verification"] = [verifier_json(("r1", "evidence_support", "x", "add_evidence"),
                                              ("r2", "evidence_support", "y", "add_evidence", ["Book:999"])),
                                verifier_json()]
    _, preds, _, _ = _run_c3(fake_data, plans)
    round0 = preds["q0"]["extra"]["rounds"][0]
    got = {(f["target_id"], f["check"], f["action"]) for f in round0["findings"]}
    assert ("r3", "citation_validity", "add_evidence") in got and ("r3", "provided_passages", "add_evidence") in got
    verifier = [f for f in round0["findings"] if f["source"] == "verifier"]
    assert verifier[0]["add_evidence_without_candidates"] is True
    assert verifier[1]["candidates_not_in_Eq"] == ["Book:999"]
    assert preds["q0"]["extra"]["stop_reason"] == "accepted"


def test_no_passage_text_in_run_files(fake_data):
    run_dir, _, _, _ = _run_c3(fake_data, {q: accepted_plan(q) for q in range(3)})
    for path in run_dir.rglob("*.json"):
        assert SECRET_PASSAGE_TEXT not in path.read_text()


def test_copy_flags():
    assert longest_shared_run("the aortic valve narrows over many years of life", "x the aortic valve narrows over "
                              "many years of life y") == 9
    agent = C3Agent(CONFIG, FakeClient(lambda r: None))
    evidence = json.loads(evidence_json(0))
    text = "one two three four five six seven eight nine"
    evidence["relevant_passages"][0]["contribution"] = "copied: " + text
    assert agent._copy_flags(evidence, {pid(0, 0): text}) == [{"passage_id": pid(0, 0), "shared_consecutive_words": 9}]


# --------------------------------------------------------------------------- deterministic findings

def test_validator_issue_to_action_mapping():
    graph = good_graph()
    graph["relations"].append({"id": "r9", "type": "result", "source_id": "o2", "target_id": "p1",
                               "grounding": "passages", "question_quote": None, "passage_ids": []})
    graph["objects"].append({"id": "o9", "label": "x", "is_question_finding": False, "grounding": "question",
                             "question_quote": "not in stem", "passage_ids": ["Book:404"]})
    graph["support_path"] = ["o1", "r3", "p1"]
    validation = validate_graph(graph, answer="B", stem="A harsh systolic murmur.", allowed_passages={"Book:1", "Book:2"})
    findings = validator_findings(validation, [{"id": "explanation:0", "problem": "passage_not_provided",
                                                "passage_id": "Book:7"}])
    got = {(f["target_id"], f["check"], f["action"]) for f in findings}
    assert ("r9", "endpoint_types", "revise_relation") in got
    assert ("r9", "grounding_rules", "add_evidence") in got  # passages without citation
    assert ("o9", "citation_validity", "add_evidence") in got
    assert ("o9", "question_quotes", "revise_grounding") in got
    assert ("o9", "connectivity", "remove_element") in got  # isolated
    assert ("p1", "connectivity", "revise_answer_link") in got  # path ends at p1, not at the answer o3
    assert ("explanation:0", "provided_passages", "add_evidence") in got
    assert all(f["source"] == "validator" and f["action"] in ACTIONS for f in findings)


def test_finding_key_ignores_wording():
    a = [{"target_id": "r1", "check": "applicability", "action": "revise_relation", "problem": "one"}]
    b = [{"target_id": "r1", "check": "applicability", "action": "revise_relation", "problem": "two"}]
    assert finding_key(a) == finding_key(b)


def test_provided_passage_issues_cover_explanation_and_graph():
    output = reasoning_output(0, r3_grounding="passages", r3_ids=["Book:9"])
    output["explanation"][0]["passage_ids"] = ["Book:8"]
    issues = provided_passage_issues(output, {pid(0, 0), pid(0, 1)})
    assert {(i["id"], i["passage_id"]) for i in issues} == {("explanation:0", "Book:8"), ("r3", "Book:9")}


# --------------------------------------------------------------------------- prompts, schemas, config

def test_reasoning_prompt_and_schema_reuse_c2_verbatim():
    c2 = (ROOT / "prompts/c2/system.md").read_text()
    c3 = (ROOT / "prompts/c3_reasoning/system.md").read_text()
    assert c2.split("\n\n", 1)[1] == c3.split("\n\n", 1)[1]  # everything after the introduction is identical
    intro = c3.split("\n\n", 1)[0]
    assert "ten numbered textbook passages" in intro and "any of the ten passages" in intro
    assert json.loads((ROOT / "schemas/c3_reasoning.schema.json").read_text()) == \
        json.loads((ROOT / "schemas/c2_output.schema.json").read_text())


def test_verifier_prompt_criteria():
    text = (ROOT / "prompts/c3_verification/system.md").read_text()
    for phrase in ("Do not require a passage to prove anything about this particular patient",
                   "report only if the information in the question contradicts",
                   "Never report add_evidence without candidate passages",
                   "Do not ask for information that is neither in the question nor in the passages"):
        assert phrase in text
    assert not (ROOT / "prompts/c3_evidence/user_repair.md").exists()


def _walk_objects(node):
    if isinstance(node, dict):
        if node.get("type") == "object":
            yield node
        for value in node.values():
            yield from _walk_objects(value)
    elif isinstance(node, list):
        for value in node:
            yield from _walk_objects(value)


@pytest.mark.parametrize("name", ["c3_evidence", "c3_reasoning", "c3_verification"])
def test_c3_schemas_are_strict_mode_compatible(name):
    schema = json.loads((ROOT / f"schemas/{name}.schema.json").read_text())
    for obj in _walk_objects(schema):
        assert obj["additionalProperties"] is False and set(obj["required"]) == set(obj["properties"])


def test_evidence_schema_limits_and_verifier_vocabulary():
    ev = json.loads((ROOT / "schemas/c3_evidence.schema.json").read_text())["properties"]
    assert "gap_responses" not in ev
    assert ev["key_findings"]["items"]["properties"]["question_quote"]["maxLength"] == 300
    assert "maxLength" in ev["relevant_passages"]["items"]["properties"]["contribution"]
    ver = json.loads((ROOT / "schemas/c3_verification.schema.json").read_text())["properties"]
    item = ver["findings"]["items"]["properties"]
    assert set(item["check"]["enum"]) == {"evidence_support", "applicability", "relation_semantics",
                                          "answer_consistency"}
    assert set(item["action"]["enum"]) == set(ACTIONS) - {"revise_grounding"}
    assert item["candidate_passage_ids"]["type"] == "array"


def test_c3_config_matches_c1_c2_and_sets_budget():
    c1 = json.loads((ROOT / "configs/c1.json").read_text())
    c3 = json.loads((ROOT / "configs/c3.json").read_text())
    assert c3["repair_budget"] == 2
    assert {k: c3[k] for k in ("model", "reasoning_effort", "max_output_tokens")} == \
        {k: c1[k] for k in ("model", "reasoning_effort", "max_output_tokens")}
    assert get_condition("C3") is C3Agent


# --------------------------------------------------------------------------- scoring (C3 and C4) and export

def _mixed_plans():
    plans = {q: accepted_plan(q) for q in range(3)}  # gold: q0 A, q1 B, q2 C
    plans[1] = {"evidence": [evidence_json(1)],
                "reasoning": [json.dumps(reasoning_output(1, answer="A")),
                              json.dumps(reasoning_output(1, answer="B", r3_grounding="passages", r3_ids=[pid(1, 0)]))],
                "verification": [verifier_json(("o3", "answer_consistency", "Wrong option.", "revise_answer_link")),
                                 verifier_json()]}
    plans[2]["reasoning"] = ["{"]
    return plans


def test_score_c3_and_c4(fake_data):
    run_dir, _, _, _ = _run_c3(fake_data, _mixed_plans())
    c3 = score_run.score_run(run_dir, dataset_dir=fake_data / "dataset")
    c4 = score_run.score_run(run_dir, dataset_dir=fake_data / "dataset", round_=0)
    assert c3["answers"]["correct"] == 2 and c3["answers"]["invalid"] == 1
    assert c4["answers"]["correct"] == 1 and c4["answers"]["invalid"] == 1
    assert c4["condition"] == "C3 round 0 (= C4)" and c4["cost"]["calls"] == 3 + 3 + 2
    assert c3["cost"]["calls"] == 3 + 5 + 2  # q1 repair: no add_evidence, so no evidence call
    repair = c3["repair"]
    assert repair["entered_repair"] == 1 and repair["stop_reasons"] == {"accepted": 2, "invalid_output": 1}
    assert repair["answer_changes"]["wrong_to_correct"] == 1 and repair["answer_changes"]["correct_to_correct"] == 1
    assert repair["changed_questions"] == [{"question_id": "q1", "round0": "A", "final": "B", "gold": "B",
                                            "kind": "wrong_to_correct"}]
    assert repair["findings_per_round"]["0"]["total"] == 1 and repair["findings_per_round"]["1"]["total"] == 0
    assert repair["relation_none_share"]["round0"]["none"] == 8 and repair["relation_none_share"]["final"]["none"] == 7
    assert c3["cost"]["per_agent"]["reasoning_repair r1"]["calls"] == 1
    assert c3["cost"]["per_question_calls"]["max"] == 5
    text = score_run.format_summary(c3)
    assert "Repair: 1/3 questions entered repair" in text and "reasoning_repair r1" in text
    assert "repair" not in c4


def test_render_c3_round0_and_final(fake_data, tmp_path):
    run_dir, _, _, _ = _run_c3(fake_data, _mixed_plans())
    out = tmp_path / "g"
    assert render_graph.main([str(run_dir), "--out-dir", str(out)]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["q0.md", "q1.md"]
    q1 = (out / "q1.md").read_text()
    assert "## Round 0 (before repair = C4)" in q1 and "## Final (round 1)" in q1
    assert q1.count("```mermaid") == 2 and "answer_consistency · revise_answer_link" in q1
    assert "Stop reason **accepted**" in q1
    q0 = (out / "q0.md").read_text()
    assert q0.count("```mermaid") == 1 and "no repair round" in q0
    assert SECRET_PASSAGE_TEXT not in q1


def test_lost_question_findings():
    before = reasoning_output(0)
    after = copy.deepcopy(before)
    assert score_run.lost_question_findings(before, after) == {"removed": [], "pending_review": []}
    after["graph"]["objects"][0]["id"] = "o9"  # renamed id, same label: kept
    assert score_run.lost_question_findings(before, after)["removed"] == []
    after["graph"]["objects"][0]["label"] = "Murmur, harsh"  # new label, same quote: kept
    after["graph"]["objects"][0]["question_quote"] = "Stem 0 with."  # trailing punctuation is normalized away
    assert score_run.lost_question_findings(before, after) == {"removed": [], "pending_review": []}
    after["graph"]["objects"][0]["question_quote"] = "something else entirely"
    after["graph"]["objects"][0]["label"] = "systolic murmur loud"  # one word added: near, needs review
    result = score_run.lost_question_findings(before, after)
    assert result["removed"] == [] and result["pending_review"][0].startswith("o1: systolic murmur")
    after["graph"]["objects"][0]["label"] = "Pericardial rub"
    assert score_run.lost_question_findings(before, after)["removed"] == ["o1: systolic murmur"]


def test_lost_question_findings_show_the_closest_match_with_stable_ties():
    before = reasoning_output(0)
    after = copy.deepcopy(before)
    finding = after["graph"]["objects"][0]
    finding.update(label="diastolic murmur", question_quote="loud systolic murmur")
    result = score_run.lost_question_findings(before, after)
    assert result["pending_review"] == ["o1: systolic murmur ~ loud systolic murmur"]

    finding["label"] = "soft systolic murmur"
    result = score_run.lost_question_findings(before, after)
    assert result["pending_review"] == ["o1: systolic murmur ~ soft systolic murmur"]


# --------------------------------------------------------------------------- finding matching and selection rule

from evidence_graph.finding_match import compare_rounds, normalize_label, text_similarity, target_descriptor  # noqa: E402


def _finding(target, check="applicability", action="revise_relation"):
    return {"target_id": target, "check": check, "action": action, "problem": "p", "source": "verifier"}


def test_normalize_label():
    assert normalize_label("  Left-ventricular   ejection_fraction. ") == "left ventricular ejection fraction"
    assert normalize_label("(High)") == "high"


def test_text_similarity_rules():
    assert text_similarity("reduced ejection fraction", "reduced ejection fraction") is None  # equal: not "near"
    assert text_similarity("aortic stenosis", "severe aortic stenosis") is not None  # one word inserted
    assert text_similarity("aortic stenosis", "mitral stenosis") is not None  # one word substituted
    assert text_similarity("loss of contractility after infarction", "infarction causes contractility loss") \
        is not None  # stop-word-free Jaccard 3/4
    assert text_similarity("pulmonary embolism", "cardiac tamponade with hypotension") is None


def test_descriptors_ignore_ids_and_include_state_owner():
    a = reasoning_output(0)
    b = copy.deepcopy(a)
    for item in b["graph"]["objects"] + b["graph"]["processes"] + b["graph"]["states"] + b["graph"]["relations"]:
        item["id"] = "x" + item["id"]
    for rel in b["graph"]["relations"]:
        rel["source_id"], rel["target_id"] = "x" + rel["source_id"], "x" + rel["target_id"]
    for st in b["graph"]["states"]:
        st["owner_object_id"] = "x" + st["owner_object_id"]
    assert target_descriptor(a, "r1") == target_descriptor(b, "xr1")
    assert target_descriptor(a, "s1") == ("state", "normal", "aortic valve")
    b["graph"]["objects"][1]["label"] = "Mitral valve"  # same state label, different owner
    assert target_descriptor(a, "s1") != target_descriptor(b, "xs1")


def test_compare_rounds_by_content():
    a = reasoning_output(0)
    b = copy.deepcopy(a)
    for item in b["graph"]["relations"]:  # renumber ids in the next round
        item["id"] = item["id"].replace("r", "q")
    b["graph"]["processes"][0]["label"] = "valve calcification process"  # near (one word added)
    prev = [_finding("r1"), _finding("o3", "answer_consistency", "revise_answer_link"), _finding("p1"),
            _finding("explanation:0", "evidence_support", "add_evidence")]
    nxt = [_finding("q1"), _finding("o2", "relation_semantics"), _finding("p1"),
           _finding("explanation:0", "evidence_support", "add_evidence")]
    result = compare_rounds(a, prev, b, nxt)
    # r1 (s1 -input_state-> p1) vs q1: same type, same source, near process label -> pending
    # p1 (process) vs p1 (near label) -> pending; o3 resolved; o2 new; explanation persisted
    assert result["counts"]["graph"] == {"persisted": 0, "resolved": 1, "new": 1, "pending": 2}
    assert result["counts"]["explanation"] == {"persisted": 1, "resolved": 0, "new": 0, "pending": 0}
    assert result["new_by_check"] == {"relation_semantics": 1}
    assert {p["previous"]["target_id"] for p in result["pending_review"]} == {"r1", "p1"}


def test_pending_pairs_are_one_to_one():
    a = reasoning_output(0)
    b = copy.deepcopy(a)
    b["graph"]["processes"][0]["label"] = "valve calcification process"
    result = compare_rounds(a, [_finding("p1")], b, [_finding("p1"), _finding("p1")])
    assert len(result["pending_review"]) == 1 and result["counts"]["graph"]["new"] == 1


def test_selection_rules():
    rounds = [{"round": 0, "reasoning_valid": True, "verifier_valid": True, "n_findings": 2},
              {"round": 1, "reasoning_valid": True, "verifier_valid": True, "n_findings": 3},
              {"round": 2, "reasoning_valid": True, "verifier_valid": True, "n_findings": 2},
              {"round": 3, "reasoning_valid": False}]
    assert score_run.select_round({"rounds": rounds}, "last")["round"] == 2
    assert score_run.select_round({"rounds": rounds}, "fewest")["round"] == 0  # tie -> earlier
    rounds[1].update(n_findings=0, verifier_valid=False)  # unverified "0 findings" is not preferred
    assert score_run.select_round({"rounds": rounds}, "fewest")["round"] == 0


def test_score_with_selection_rule(fake_data):
    plans = {q: accepted_plan(q) for q in range(3)}  # gold: q0 A, q1 B, q2 C
    plans[1] = {"evidence": [evidence_json(1)],
                "reasoning": [json.dumps(reasoning_output(1, answer="B")), json.dumps(reasoning_output(1, answer="A"))],
                "verification": [verifier_json(("p1", "applicability", "x", "revise_relation")),
                                 verifier_json(("p1", "applicability", "x", "revise_relation"),
                                               ("o2", "applicability", "y", "remove_element"))]}
    run_dir, preds, _, _ = _run_c3(fake_data, plans)
    last = score_run.score_run(run_dir, dataset_dir=fake_data / "dataset", select="last")
    fewest = score_run.score_run(run_dir, dataset_dir=fake_data / "dataset", select="fewest")
    assert last["answers"]["correct"] == 1 and fewest["answers"]["correct"] == 2
    assert last["repair"]["answer_changes"]["correct_to_wrong"] == 1
    assert fewest["repair"]["answer_changes"]["correct_to_wrong"] == 0
    assert fewest["repair"]["selected_round"] == {"0": 3}
    assert fewest["selection_rule"].startswith("fewest:")
    changes = last["repair"]["finding_changes"]
    assert changes["totals"]["graph"] == {"persisted": 1, "resolved": 0, "new": 1, "pending": 0}
    assert "never by id" in changes["matching_rules"]


def test_controller_returns_fewest_findings_round(fake_data):
    plans = {q: accepted_plan(q) for q in range(3)}
    plans[1] = {"evidence": [evidence_json(1)],
                "reasoning": [json.dumps(reasoning_output(1, answer="B")), json.dumps(reasoning_output(1, answer="A"))],
                "verification": [verifier_json(("p1", "applicability", "x", "revise_relation")),
                                 verifier_json(("p1", "applicability", "x", "revise_relation"),
                                               ("o2", "applicability", "y", "remove_element"))]}
    run_dir, preds, _, _ = _run_c3(fake_data, plans)
    q1 = preds["q1"]
    assert q1["answer"] == "B" and q1["extra"]["final_round"] == 0 and q1["extra"]["last_round"] == 1
    assert q1["extra"]["selection_rule"] == "fewest_findings_earliest_on_tie_verified_first"
    default = score_run.score_run(run_dir, dataset_dir=fake_data / "dataset")
    assert default["selection_rule"].startswith("fewest:") and default["answers"]["correct"] == 2


def test_manual_decisions_resolve_pending_pairs(fake_data, tmp_path):
    plans = {q: accepted_plan(q) for q in range(3)}
    reworded = reasoning_output(0)
    reworded["graph"]["processes"][0]["label"] = "valve calcification process"  # near p1 -> pending pair
    plans[0] = {"evidence": [evidence_json(0)], "reasoning": [json.dumps(reasoning_output(0)), json.dumps(reworded)],
                "verification": [verifier_json(("p1", "applicability", "x", "revise_relation"),
                                               ("o3", "applicability", "y", "remove_element")),
                                 verifier_json(("p1", "applicability", "x", "revise_relation"),
                                               ("o2", "relation_semantics", "z", "revise_relation"))]}
    run_dir, _, _, _ = _run_c3(fake_data, plans)  # 2 -> 2 findings: no_progress after round 1
    without = score_run.score_run(run_dir, dataset_dir=fake_data / "dataset", decisions_path=None)
    [pair] = without["repair"]["finding_changes"]["pending_review"]
    assert without["repair"]["finding_changes"]["totals"]["graph"] == {"persisted": 0, "resolved": 1, "new": 1,
                                                                      "pending": 1}
    decision = {"type": "finding_match", "run_id": without["run_id"], "question_id": "q0", "from_round": 0,
                "to_round": 1, "check": pair["previous"]["check"], "previous_target": pair["previous"]["target"],
                "next_target": pair["next"]["target"], "decision": "persisted"}
    path = tmp_path / "decisions.json"
    path.write_text(json.dumps({"decided_by": "author", "date": "2026-11-29", "decisions": [decision]}))
    with_ = score_run.score_run(run_dir, dataset_dir=fake_data / "dataset", decisions_path=path)
    assert with_["repair"]["finding_changes"]["totals"]["graph"] == {"persisted": 1, "resolved": 1, "new": 1,
                                                                    "pending": 0}
    assert with_["repair"]["manual_decisions"]["n_for_this_run"] == 1
    assert len(with_["repair"]["manual_decisions"]["sha256"]) == 64
    path.write_text(json.dumps({"decisions": [{**decision, "decision": "different"}]}))
    diff = score_run.score_run(run_dir, dataset_dir=fake_data / "dataset", decisions_path=path)
    assert diff["repair"]["finding_changes"]["totals"]["graph"] == {"persisted": 0, "resolved": 2, "new": 2,
                                                                   "pending": 0}
    path.write_text(json.dumps({"decisions": [{**decision, "run_id": "another run"}]}))  # other runs are ignored
    other = score_run.score_run(run_dir, dataset_dir=fake_data / "dataset", decisions_path=path)
    assert other["repair"]["finding_changes"]["totals"]["graph"]["pending"] == 1


def test_committed_decisions_file_is_well_formed():
    data = json.loads((ROOT / "experiments/manual_decisions/c3_finding_matching.json").read_text())
    assert data["date"] == "2026-11-29" and len(data["decisions"]) == 6
    assert {d["decision"] for d in data["decisions"]} == {"persisted", "kept"}


# --------------------------------------------------------------------------- verifier re-run diagnostic

def test_rerun_verifier_diagnostic(fake_data):
    import rerun_verifier
    plans = {q: accepted_plan(q) for q in range(3)}
    plans[0]["verification"] = [verifier_json(("p1", "applicability", "x", "revise_relation"),
                                              ("o3", "answer_consistency", "y", "revise_answer_link")),
                                verifier_json(("p1", "applicability", "x", "revise_relation"),
                                              ("o2", "applicability", "w", "remove_element"))]
    plans[0]["reasoning"] = [json.dumps(reasoning_output(0))] * 2
    source, _, _, _ = _run_c3(fake_data, plans)  # 2 -> 2 findings: no_progress after round 1
    source_before = {p: p.read_text() for p in source.rglob("*.json")}

    rerun_plans = {0: {"verification": [verifier_json(("p1", "applicability", "x", "revise_relation"),
                                                      ("o2", "relation_semantics", "z", "revise_relation"))]},
                   1: {"verification": [verifier_json()]}, 2: {"verification": [verifier_json()]}}
    script = Script(rerun_plans)
    runs = fake_data / "reruns"
    code = rerun_verifier.main([str(source), "--allow-dirty", "--runs-dir", str(runs)],
                               client_factory=lambda: FakeClient(script))
    assert code == 0
    [run_dir] = list(runs.iterdir())
    assert "_C3-verifier-rerun_pilot_" in run_dir.name
    analysis = json.loads((run_dir / "analysis.json").read_text())
    assert analysis["questions_with_identical_input"] == 3  # rebuilt prompts hash-identical to the originals
    assert analysis["totals"]["identical"] == 1 and analysis["totals"]["only_original"] == 1
    assert analysis["totals"]["only_rerun"] == 1
    assert analysis["only_rerun_by_check"] == {"relation_semantics": 1}
    assert len(list((run_dir / "calls").glob("*.json"))) == 3
    assert {p: p.read_text() for p in source.rglob("*.json")} == source_before  # source run untouched
    assert script.seen[(0, "evidence")] == 0 and script.seen[(0, "reasoning")] == 0  # verifier only
    for path in run_dir.rglob("*.json"):
        assert SECRET_PASSAGE_TEXT not in path.read_text()
