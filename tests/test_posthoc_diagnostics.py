"""Post hoc diagnostics (offline: fake runs, a fake frozen-judge run, a fake corpus)."""

from __future__ import annotations

import json

import pytest

import posthoc_diagnostics as pd
import run_judge
from experiment.records import sha256_file
from tests.fakes import FakeClient, make_response
from tests.test_c1_condition import SECRET_PASSAGE_TEXT, fake_data  # noqa: F401  (fixture)
from tests.test_judge import GOLD_SENTINEL, _judge_responder, judged_runs  # noqa: F401  (fixture)

QUOTE12 = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"


# --------------------------------------------------------------------------- definitions

def _graph():
    return {"objects": [{"id": "o1", "label": "Leg swelling"}, {"id": "o3", "label": "Deep vein thrombosis"}],
            "processes": [{"id": "p1", "label": "Venous stasis"}],
            "states": [{"id": "s1", "label": "Swollen", "owner_object_id": "o1"}],
            "relations": [{"id": "r1", "type": "invocation", "source_id": "o1", "target_id": "p1", "grounding": "none"},
                          {"id": "r2", "type": "result", "source_id": "p1", "target_id": "o3", "grounding": "none"}],
            "support_path": ["o1", "r1", "p1", "r2", "o3"], "answer_element_id": "o3"}


def test_path_relations_and_classes():
    g = _graph()
    assert pd.path_relation_ids(g) == ["r1", "r2"]
    g["support_path"] = ["o1", "r1", "p1", "r1", "o1"]  # a relation is counted once per path
    assert pd.path_relation_ids(g) == ["r1"]
    assert pd.classify([]) == "no_relations"
    assert [pd.classify(f) for f in ([True, True], [True, False], [False, False])] == ["all", "partial", "none"]


def test_literal_prediction():
    options = {"A": "Deep vein thrombosis", "B": "Pulmonary embolism", "C": "Thrombosis of the portal vein",
               "D": "Cellulitis"}
    # A: 3/3 words shared; C: 2/3 ("of", "the" are stop words) -> A
    assert pd.literal_prediction("Deep vein thrombosis", options) == "A"
    assert pd.words("The patient's left-leg DVT") == {"s", "left", "leg", "dvt"}  # retrieval stop words, sets
    assert pd.literal_prediction("Unrelated finding", options) is None  # best score 0
    assert pd.literal_prediction("vein", {"A": "vein", "B": "vein", "C": "x", "D": "y"}) is None  # tie


def test_masked_path_rendering():
    from judge.render import GraphText
    g = _graph()
    masked = pd.masked_graph(g)
    text = GraphText(masked).path(masked["support_path"], masked["answer_element_id"])
    assert "Deep vein thrombosis" not in text and text.count(pd.MASK) == 2  # relation reading and End line
    assert g["objects"][1]["label"] == "Deep vein thrombosis"  # the original is unchanged
    g["answer_element_id"] = "s1"
    state_text = GraphText(pd.masked_graph(g)).path(g["support_path"], "s1")
    assert f"“{pd.MASK}” (a state of “Leg swelling”)" in state_text  # the owner label is not masked


# --------------------------------------------------------------------------- end to end

@pytest.fixture
def posthoc(judged_runs, tmp_path):  # noqa: F811
    """A frozen-judge run with the labels C2, C4, C3 over the fake runs, and a fake corpus with a marker passage."""
    out = judged_runs["root"] / "judge_runs_posthoc"
    args = ["--run", f"C2={judged_runs['c2']}", "--run", f"C3={judged_runs['c3']}:fewest",
            "--run", f"C4={judged_runs['c3']}:round0", "--key-findings", str(judged_runs["key_findings"]),
            "--allow-dirty", "--confirm-cost", "--out-dir", str(out)]
    assert run_judge.main(args, client_factory=lambda: FakeClient(_judge_responder)) == 0
    [judge_run] = list(out.iterdir())
    base = ["--judge-run", str(judge_run), "--runs-dir", str(judged_runs["c2"].parent),
            "--runs-dir", str(judged_runs["c3"].parent)]
    ctx = pd.load_context(judge_run, [judged_runs["c2"].parent, judged_runs["c3"].parent])
    reading = pd.audit_objects(ctx)[0]["reading"]
    corpus = tmp_path / "posthoc_corpus"
    corpus.mkdir()
    lines = (judged_runs["root"] / "corpus/passages.jsonl").read_text().splitlines()
    lines.append(json.dumps({"id": "Marker:000001", "book": "Marker", "index": 1,
                             "text": f"TARGETED-MARKER {QUOTE12} {reading}"}))
    (corpus / "passages.jsonl").write_text("\n".join(lines) + "\n")
    manifest = tmp_path / "retrieval_manifest.json"
    manifest.write_text(json.dumps({
        "bm25_sha256": sha256_file(pd.ROOT / "src/evidence/bm25.py"),
        "corpus_passages_sha256": sha256_file(corpus / "passages.jsonl"),
        "retrieval": {"k1": 1.5, "b": 0.75, "k": 10, "tokenizer": "test"}}))
    return {**judged_runs, "judge_run": judge_run, "base": base, "ctx": ctx,
            "judge_args": [*base, "--corpus", str(corpus), "--retrieval-manifest", str(manifest), "--allow-dirty",
                           "--workers", "2", "--posthoc-dir", str(tmp_path / "posthoc")]}


def _responder(request):
    prompt = request.user_prompt
    if request.schema_name == "judge_path":
        return make_response(json.dumps({"best_supported_option": "B", "reason": "Leads to B."}))
    if "Stem 0" in prompt:
        body = {"label": "supported", "reason": "Stated."}
    elif "Stem 1" in prompt and "TARGETED-MARKER" in prompt:
        body = {"label": "partially_supported", "reason": f"It says {QUOTE12} only."}
    else:
        body = {"label": "not_supported", "reason": "Not stated."}
    return make_response(json.dumps(body))


def test_numbers_writes_results_and_reports_differences(posthoc, tmp_path):
    out = tmp_path / "scores"
    assert pd.main(["numbers", *posthoc["base"], "--out-dir", str(out)]) == 0
    result = json.loads((out / "posthoc_0_numbers.json").read_text())
    a = result["a_support_path_grounding"]["C4"]
    assert sum(a["questions"].values()) == len(posthoc["ctx"].question_ids)
    assert result["differences_from_expected"]  # the fake data cannot reproduce the thesis numbers
    assert result["c_literal_matching"]["by_condition"]["C2"]["missing_graphs"] == 1  # the invalid C2 output


def test_judge_items_1_and_2(posthoc, tmp_path):
    client = FakeClient(_responder)
    out = tmp_path / "scores"
    assert pd.main(["judge", *posthoc["judge_args"], "--out-dir", str(out)], client_factory=lambda: client) == 0
    audit = json.loads((out / "posthoc_1_source_audit.json").read_text())
    objects = pd.audit_objects(posthoc["ctx"])
    assert audit["objects"] == len(objects) >= 3
    # the fake judge: Stem 0 supported against E_q; Stem 1 partially supported if the marker passage is cited
    for r in audit["rows"]:
        expected = {"q0": "in_Eq_supported",
                    "q1": "targeted_partially_supported" if "Marker:000001" in r["passage_ids"] else "not_found"}
        assert r["class"] == expected.get(r["question_id"], "not_found")
    targeted = [r for r in audit["rows"] if r["class"] == "targeted_partially_supported"]
    assert targeted and all("[passage text removed]" in r["reason_1b"] for r in targeted)  # 12 passage words
    assert all("overlap_with_Eq" in r for r in audit["rows"] if r["question_id"] != "q0")
    assert set(audit["examples"]) == {"in_Eq", "targeted", "not_found"}
    # phase 1(a) cites all of E_q for every object; phase 1(b) only for the objects not found in E_q
    support = [r for r in client.requests if r.schema_name == "judge_support"]
    assert len(support) == len(objects) + sum(o["question_id"] != "q0" for o in objects)
    assert all(r.user_prompt.count("\n[") >= 1 for r in support)
    masked = json.loads((out / "posthoc_2_masked_path.json").read_text())
    assert masked["graphs"] == 8  # C2 2 (one C2 output invalid) + C4 3 + C3 3
    run_dir = next((tmp_path / "posthoc").iterdir())
    manifest = json.loads((run_dir / "manifest.json").read_text())
    present = [g for g in manifest["item2_graphs"] if not g.get("missing")]
    distinct_masked = {g["masked_input_sha256"] for g in present}
    assert masked["unique_judge_inputs"] == len(distinct_masked) == len({g["unmasked_input_sha256"] for g in present})
    assert masked["by_condition"]["C2"]["missing_graphs"] == 1
    paths = [r.user_prompt for r in client.requests if r.schema_name == "judge_path"]
    assert len(paths) == len(distinct_masked)
    assert all(f"End (the final element of the path): “{pd.MASK}”" in p for p in paths)
    text = "\n".join(p.read_text() for p in [*run_dir.rglob("*.json"), *out.glob("*")])
    for word in (SECRET_PASSAGE_TEXT, "TARGETED-MARKER", QUOTE12, GOLD_SENTINEL):
        assert word not in text
    complete = json.loads((run_dir / "complete.json").read_text())
    assert complete["calls_by_phase"]["2"] == len(distinct_masked) and not complete["stopped_at_cost_cap"]
    with pytest.raises(FileExistsError):  # results are written once
        pd.summarize(run_dir, out)


def test_judge_stops_above_the_estimate_threshold(posthoc, tmp_path):
    client = FakeClient(_responder)
    code = pd.main(["judge", *posthoc["judge_args"], "--out-dir", str(tmp_path / "s"), "--stop-above-usd", "0"],
                   client_factory=lambda: client)
    assert code == 3 and not client.requests and not (tmp_path / "posthoc").exists()


def test_split_reports_aggregates_and_the_exception_only(posthoc, tmp_path):
    out = tmp_path / "scores"
    assert pd.main(["split", *posthoc["base"], "--dataset-dir", str(posthoc["root"] / "dataset"),
                    "--case-question", "q0", "--case-question", "q1", "--out-dir", str(out)]) == 0
    result = json.loads((out / "posthoc_3_by_correctness.json").read_text())
    c4 = result["by_condition"]["C4"]
    assert c4["correct"]["questions"] + c4["incorrect"]["questions"] == 3
    cases = {c["question_id"]: c for c in result["author_exception"]["questions"]}
    assert cases["q0"]["C2"] == "correct" and cases["q1"]["C2"] == "incorrect"  # fake gold: A; C2 answered A, B
    text = (out / "posthoc_3_by_correctness.json").read_text() + (out / "posthoc_3_by_correctness.md").read_text()
    assert GOLD_SENTINEL not in text and "q2" not in text  # no per-question result outside the exception
    assert '"answer' not in text
