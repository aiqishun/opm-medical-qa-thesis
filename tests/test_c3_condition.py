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


def evidence_json(q: int, selected=(0, 1), responses=()) -> str:
    return json.dumps({
        "tested_concept": "A concept.",
        "key_findings": [{"id": "f1", "question_quote": f"Stem {q} with"}],
        "relevant_passages": [{"passage_id": pid(q, j), "contribution": "Explains the mechanism."} for j in selected],
        "evidence_gaps": [],
        "gap_responses": list(responses),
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
    return json.dumps({"findings": [dict(zip(("target_id", "check", "problem", "action"), f)) for f in findings],
                       "accept": not findings})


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
    assert all(c["round"] == 0 for c in calls)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["repair_budget"] == 2 and manifest["model_config"]["options"] == {"repair_budget": 2}
    assert set(manifest["agents"]) == {"evidence", "reasoning", "verification"}
    assert "user_repair" in manifest["agents"]["reasoning"]["prompt_files"]


def test_reasoning_sees_only_selected_passages(fake_data):
    plans = {q: accepted_plan(q) for q in range(3)}
    plans[0]["evidence"] = [evidence_json(0, selected=(0, 1, 7))]
    _, _, script, _ = _run_c3(fake_data, plans)
    evidence_prompt = script.prompts[(0, "evidence")][0]
    reasoning_prompt = script.prompts[(0, "reasoning")][0]
    assert all(f"[{pid(0, j)}]" in evidence_prompt for j in range(10))
    assert {m for m in re.findall(r"\[(Book:\d+)\]", reasoning_prompt)} == {pid(0, 0), pid(0, 1), pid(0, 7)}
    assert "A concept." in reasoning_prompt and '- f1: "Stem 0 with"' in reasoning_prompt


def test_repair_with_evidence_then_accepted(fake_data):
    plans = {q: accepted_plan(q) for q in range(3)}
    plans[1] = {
        "evidence": [evidence_json(1),
                     evidence_json(1, selected=(0, 1, 2), responses=[
                         {"target_id": "r3", "outcome": "added_passages", "passage_ids": [pid(1, 2)],
                          "note": "Supports the link."}])],
        "reasoning": [json.dumps(reasoning_output(1, answer="A")),
                      json.dumps(reasoning_output(1, answer="B", r3_grounding="passages", r3_ids=[pid(1, 2)]))],
        "verification": [verifier_json(("r3", "evidence_support", "No support.", "add_evidence"),
                                       ("o3", "answer_consistency", "Path is weak.", "revise_answer_link")),
                         verifier_json()],
    }
    _, preds, script, _ = _run_c3(fake_data, plans)
    extra = preds["q1"]["extra"]
    assert extra["stop_reason"] == "accepted" and extra["final_round"] == 1 and preds["q1"]["n_calls"] == 6
    assert [r["n_findings"] for r in extra["rounds"]] == [2, 0]
    assert extra["rounds"][1]["evidence"]["added"] == [pid(1, 2)]
    assert extra["rounds"][1]["provided_passages"] == [pid(1, 0), pid(1, 1), pid(1, 2)]
    assert preds["q1"]["answer"] == "B" and extra["rounds"][0]["answer"] == "A"
    repair_prompt = script.prompts[(1, "reasoning")][1]
    assert f"[{pid(1, 2)}]" in repair_prompt and "Your previous output" in repair_prompt
    assert "`r3`: added_passages" in repair_prompt and "action revise_answer_link" in repair_prompt
    evidence_repair = script.prompts[(1, "evidence")][1]
    assert "target_id `r3`" in evidence_repair and "o3" not in evidence_repair.split("## Evidence requests")[1]
    verify_prompt = script.prompts[(1, "verification")][0]
    assert f"[{pid(1, 0)}]\n{SECRET_PASSAGE_TEXT}" in verify_prompt  # cited passage text is shown
    assert f"[{pid(1, 5)}]" not in verify_prompt and pid(1, 5) in verify_prompt  # unselected: id only


def test_no_progress_and_budget_exhausted(fake_data):
    same = ("p1", "relation_semantics", "Misused.", "revise_relation")
    plans = {q: accepted_plan(q) for q in range(3)}
    plans[0] = {"evidence": [evidence_json(0)], "reasoning": [json.dumps(reasoning_output(0))] * 2,
                "verification": [verifier_json(same), verifier_json(same)]}
    plans[1] = {"evidence": [evidence_json(1)], "reasoning": [json.dumps(reasoning_output(1))] * 3,
                "verification": [verifier_json(("p1", "applicability", "x", "revise_relation")),
                                 verifier_json(("o2", "applicability", "y", "remove_element")),
                                 verifier_json(("o3", "applicability", "z", "remove_element"))]}
    _, preds, _, _ = _run_c3(fake_data, plans)
    assert preds["q0"]["extra"]["stop_reason"] == "no_progress" and preds["q0"]["extra"]["final_round"] == 1
    assert preds["q0"]["n_calls"] == 5  # no evidence repair: no add_evidence finding
    q1 = preds["q1"]["extra"]
    assert q1["stop_reason"] == "budget_exhausted" and q1["final_round"] == 2 and preds["q1"]["n_calls"] == 7
    assert q1["rounds"][-1]["findings"][0]["target_id"] == "o3"  # unresolved findings are returned
    assert preds["q1"]["validity"] == "valid"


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


def test_verifier_invalid_after_repair_and_with_validator_findings(fake_data):
    plans = {q: accepted_plan(q) for q in range(3)}
    # q0: repair round fixes the verifier's finding, but the round-1 verifier output is invalid
    plans[0] = {"evidence": [evidence_json(0)], "reasoning": [json.dumps(reasoning_output(0))] * 2,
                "verification": [verifier_json(("p1", "applicability", "x", "revise_relation")), "garbage"]}
    # q1: round-0 verifier invalid but the validators find a problem -> repair continues
    bad = reasoning_output(1)
    bad["graph"]["support_path"] = ["o3", "r4", "p1"]
    plans[1] = {"evidence": [evidence_json(1)], "reasoning": [json.dumps(bad), json.dumps(reasoning_output(1))],
                "verification": ["garbage", verifier_json()]}
    _, preds, _, _ = _run_c3(fake_data, plans)
    assert preds["q0"]["extra"]["stop_reason"] == "verifier_invalid" and preds["q0"]["extra"]["final_round"] == 1
    q1 = preds["q1"]["extra"]
    assert q1["rounds"][0]["verifier_valid"] is False and q1["rounds"][0]["n_findings"] > 0
    assert q1["stop_reason"] == "accepted" and q1["final_round"] == 1


def test_invalid_evidence_repair_keeps_previous_evidence(fake_data):
    plans = {q: accepted_plan(q) for q in range(3)}
    plans[0] = {"evidence": [evidence_json(0), "broken"],
                "reasoning": [json.dumps(reasoning_output(0))] * 2,
                "verification": [verifier_json(("r3", "evidence_support", "x", "add_evidence")), verifier_json()]}
    _, preds, script, _ = _run_c3(fake_data, plans)
    r1 = preds["q0"]["extra"]["rounds"][1]
    assert r1["evidence"]["valid"] is False and r1["provided_passages"] == [pid(0, 0), pid(0, 1)]
    assert "no passages were added" in script.prompts[(0, "reasoning")][1]
    assert preds["q0"]["extra"]["stop_reason"] == "accepted"


def test_citing_unselected_passage_is_an_add_evidence_finding(fake_data):
    plans = {q: accepted_plan(q) for q in range(3)}
    plans[0]["reasoning"] = [json.dumps(reasoning_output(0, r3_grounding="passages", r3_ids=[pid(0, 5)])),
                             json.dumps(reasoning_output(0))]
    plans[0]["verification"] = [verifier_json(), verifier_json()]
    plans[0]["evidence"] = [evidence_json(0), evidence_json(0)]
    _, preds, _, _ = _run_c3(fake_data, plans)
    round0 = preds["q0"]["extra"]["rounds"][0]
    assert round0["validation"]["all_passed"]  # pid(0, 5) is in E_q
    [finding] = round0["findings"]
    assert (finding["target_id"], finding["check"], finding["action"]) == ("r3", "provided_passages", "add_evidence")
    assert preds["q0"]["extra"]["stop_reason"] == "accepted" and preds["q0"]["extra"]["final_round"] == 1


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
    assert "cite only the passages provided" in c3.split("\n\n", 1)[0]
    assert json.loads((ROOT / "schemas/c3_reasoning.schema.json").read_text()) == \
        json.loads((ROOT / "schemas/c2_output.schema.json").read_text())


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
    assert ev["key_findings"]["items"]["properties"]["question_quote"]["maxLength"] == 300
    assert "maxLength" in ev["relevant_passages"]["items"]["properties"]["contribution"]
    ver = json.loads((ROOT / "schemas/c3_verification.schema.json").read_text())["properties"]
    item = ver["findings"]["items"]["properties"]
    assert set(item["check"]["enum"]) == {"evidence_support", "applicability", "relation_semantics",
                                          "answer_consistency"}
    assert set(item["action"]["enum"]) == set(ACTIONS) - {"revise_grounding"}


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
