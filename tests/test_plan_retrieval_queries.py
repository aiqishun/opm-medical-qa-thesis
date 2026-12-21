"""Retrieval v2, step 1 (query planning): files, request, checks and the runner — all offline."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

import plan_retrieval_queries as prq
from evidence import query_plan as qp
from experiment import inputs as data
from experiment.inputs import Question
from experiment.records import sha256_file
from tests.fakes import FakeClient, make_response

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = [
    {"id": "p0", "question": "Stem zero: syncope on exertion and a systolic murmur {{braces}}. Most likely diagnosis?",
     "options": {"A": "Aortic stenosis", "B": "Mitral regurgitation", "C": "Hypertrophic cardiomyopathy",
                 "D": "Atrial septal defect"}},
    {"id": "p1", "question": "Stem one: atrial fibrillation with a rapid ventricular rate. Best next drug?",
     "options": {"A": "Digoxin", "B": "Amiodarone", "C": "Verapamil", "D": "Metoprolol"}},
    {"id": "p2", "question": "Stem two: pleuritic chest pain relieved by sitting forward. Expected ECG finding?",
     "options": {"A": "Diffuse ST elevation", "B": "Delta waves", "C": "Peaked T waves", "D": "QT prolongation"}},
]
TEST_SPLIT_MARKER = "TEST-SPLIT-QUESTION-NEVER-READ"
VALID = {"tested_concept": "Mechanisms that link the findings of the case to the tested cardiology concept.",
         "queries": ["left ventricular outflow obstruction and exertional syncope",
                     "pathophysiology of the findings described in the case"]}
COST_PER_FAKE_CALL = (1000 * 2.0 + 300 * 10.0) / 1e6  # tests.fakes usage at the gpt-6.2-sol prices


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _fake_git(dirty: bool = False, commit: str = "c" * 40):
    return lambda root: {"commit": commit, "short": commit[:7], "branch": "b", "tag": None, "dirty": dirty,
                         "modified_tracked": [], "untracked_code_files": ["src/x.py"] if dirty else []}


@pytest.fixture
def pilot(tmp_path, monkeypatch):
    inputs_dir = tmp_path / "dataset/inputs"
    _write_jsonl(inputs_dir / "pilot_questions.jsonl", QUESTIONS)
    _write_jsonl(inputs_dir / "test_questions.jsonl",
                 [{"id": "t0", "question": TEST_SPLIT_MARKER, "options": {"A": "a", "B": "b", "C": "c", "D": "d"}}])
    monkeypatch.setattr(data, "INPUTS_DIR", inputs_dir)
    monkeypatch.setattr(prq, "git_info", _fake_git())
    return tmp_path


def _responder(overrides: dict[str, object] | None = None):
    """A valid plan for every question; ``overrides`` maps a stem prefix to a raw text or a response."""
    def respond(request):
        for stem, value in (overrides or {}).items():
            if stem in request.user_prompt:
                return value if not isinstance(value, str) else make_response(value)
        return make_response(json.dumps(VALID))
    return respond


def _run(pilot, *extra, responder=None):
    client = FakeClient(responder or _responder())
    code = prq.main(["--max-cost-usd", "1", "--plans-dir", str(pilot / "retrieval_plans"), *extra],
                    client_factory=lambda: client)
    return code, client


def _run_dir(pilot) -> Path:
    [run_dir] = list((pilot / "retrieval_plans").iterdir())
    return run_dir


def _snapshot(run_dir: Path) -> dict[str, bytes]:
    return {str(p.relative_to(run_dir)): p.read_bytes() for p in run_dir.rglob("*.json")}


def _no_client():
    pytest.fail("the client must not be created")


# --------------------------------------------------------------------------- files and request

def test_planner_files_follow_the_decision_record():
    config = json.loads((ROOT / "configs/retrieval_query_plan.json").read_text())
    assert config == {"model": "gpt-6.2-sol", "reasoning_effort": "medium", "max_output_tokens": 16000,
                      "max_words_per_query": 30}
    for condition in ("c1", "c2", "c3"):  # the model and settings of C1-C3
        frozen = json.loads((ROOT / f"configs/{condition}.json").read_text())
        assert {k: frozen[k] for k in ("model", "reasoning_effort", "max_output_tokens")} == \
               {k: config[k] for k in ("model", "reasoning_effort", "max_output_tokens")}

    schema = json.loads((ROOT / "schemas/retrieval_query_plan.json").read_text())
    assert schema["additionalProperties"] is False and sorted(schema["required"]) == sorted(schema["properties"])
    assert schema["properties"]["tested_concept"] == {**schema["properties"]["tested_concept"],
                                                      "type": "string", "maxLength": 200}
    queries = schema["properties"]["queries"]
    assert (queries["type"], queries["minItems"], queries["maxItems"], queries["items"]["type"]) == \
           ("array", 2, 4, "string")

    system = (ROOT / "prompts/retrieval_query_plan/system.md").read_text()
    user = (ROOT / "prompts/retrieval_query_plan/user.md").read_text()
    assert re.findall(r"\{\{([a-z_]+)\}\}", system) == []
    assert sorted(re.findall(r"\{\{([a-z_]+)\}\}", user)) == ["options", "question"]
    assert "at most 200 characters" in system and f"at most {config['max_words_per_query']} English words" in system
    assert "Do not decide which option is correct" in system and "patient-specific values" in system
    # revision of 2026-12-09 22:32 JST (decision record): no boilerplate opening; options by meaning
    assert 'do not begin with phrases such as "The question tests" or "This question tests"' in system
    assert "a synonym or a more specific concept that falls under it" in system
    assert "they must mention all four in the same way" in system


def test_request_contains_only_the_question_and_options():
    planner = qp.QueryPlanner.load(qp.PlannerConfig.load())
    question = Question(id="ID-NOT-SENT", question="A stem with {{options}} in it?",
                        options={"A": "first", "B": "second", "C": "third", "D": "fourth"})
    request = planner.build_request(question)
    assert request.user_prompt == ("## Question\n\nA stem with {{options}} in it?\n\n"
                                   "## Options\n\nA. first\nB. second\nC. third\nD. fourth\n")
    assert request.system_prompt == (ROOT / "prompts/retrieval_query_plan/system.md").read_text()
    assert "ID-NOT-SENT" not in request.user_prompt + request.system_prompt
    assert (request.model, request.reasoning_effort, request.max_output_tokens) == ("gpt-6.2-sol", "medium", 16000)
    assert (request.schema_name, request.strict_schema) == ("retrieval_query_plan", True)
    assert request.schema == json.loads((ROOT / "schemas/retrieval_query_plan.json").read_text())


# --------------------------------------------------------------------------- validity

def _plan(**changes) -> str:
    return json.dumps({**VALID, **changes})


@pytest.mark.parametrize("response, reason", [
    (make_response(_plan()), None),
    (make_response(_plan(queries=[" ".join(["word"] * 30), "short query"])), None),
    (make_response(_plan(queries=["word " * 31, "short query"])), "query_word_limit"),
    (make_response(_plan(queries=["   ", "short query"])), "query_word_limit"),
    (make_response(_plan(tested_concept=" \n ")), "blank_tested_concept"),
    (make_response(_plan(tested_concept="x" * 201)), "schema_violation"),
    (make_response(_plan(queries=["only one"])), "schema_violation"),
    (make_response(_plan(queries=["q one", "q two", "q three", "q four", "q five"])), "schema_violation"),
    (make_response(_plan(extra="field")), "schema_violation"),
    (make_response("not json"), "json_decode_error"),
    (make_response(_plan(), status="incomplete", incomplete_reason="max_output_tokens"),
     "status_incomplete:max_output_tokens"),
    (make_response(None, ok=False, error={"type": "APIConnectionError", "message": "down"}), "api_error"),
], ids=["valid", "30_words", "31_words", "blank_query", "blank_concept", "long_concept", "one_query",
        "five_queries", "extra_key", "not_json", "incomplete", "api_error"])
def test_check_accepts_valid_plans_only(response, reason):
    check = qp.QueryPlanner.load(qp.PlannerConfig.load()).check(response)
    assert check["valid"] is (reason is None)
    assert (check["reason"] or "").startswith(reason or "")


def test_option_mentions_and_singling_out():
    options = QUESTIONS[0]["options"]
    mentions = qp.option_mentions(["aortic  STENOSIS and exertional syncope",
                                   "mitral regurgitation versus aortic stenosis versus hypertrophic cardiomyopathy "
                                   "versus atrial septal defect",
                                   "stenosis of the aortic valve"], options)
    assert mentions == [["A"], ["A", "B", "C", "D"], []]
    assert qp.singles_out_option(mentions) is True
    assert qp.singles_out_option(mentions[1:]) is False
    roman = {"A": "IV", "B": "II", "C": "I", "D": "III"}
    assert qp.option_mentions(["survival in heart failure", "class IV heart failure"], roman) == [[], ["A"]]
    assert qp.plan_diagnostics({"queries": "not a list"}, options, 30) is None
    assert qp.plan_diagnostics(None, options, 30) is None


# --------------------------------------------------------------------------- runner: refusals

def test_an_evaluation_split_needs_the_held_out_safeguards(pilot, capsys):
    """Without --i-confirm-config-frozen (and a clean tree at a tag) nothing is read, called or written."""
    for split in ("test", "test_ext"):
        code = prq.main(["--split", split, "--max-cost-usd", "1", "--plans-dir", str(pilot / "retrieval_plans")],
                        client_factory=_no_client)
        assert code == 2 and "--i-confirm-config-frozen" in capsys.readouterr().err
    assert not (pilot / "retrieval_plans").exists()
    with pytest.raises(SystemExit) as exc:
        prq.main(["--split", "train", "--max-cost-usd", "1"], client_factory=_no_client)
    assert exc.value.code == 2


def test_estimate_makes_no_call_and_writes_nothing(pilot, capsys):
    code = prq.main(["--estimate", "--plans-dir", str(pilot / "retrieval_plans")], client_factory=_no_client)
    out = capsys.readouterr().out
    assert code == 0 and "3 call(s), one per question (3 of 3 pilot questions)" in out and "$0.180" in out
    assert prq.main(["--estimate", "--limit", "1"], client_factory=_no_client) == 0
    assert "1 call(s), one per question (1 of 3 pilot questions)" in capsys.readouterr().out
    assert not (pilot / "retrieval_plans").exists()


def test_cost_cap_is_required(pilot, capsys):
    code = prq.main(["--plans-dir", str(pilot / "retrieval_plans")], client_factory=_no_client)
    assert code == 2 and "--max-cost-usd" in capsys.readouterr().err


def test_dirty_tree_is_refused_unless_allowed(pilot, monkeypatch, capsys):
    monkeypatch.setattr(prq, "git_info", _fake_git(dirty=True))
    code = prq.main(["--max-cost-usd", "1", "--plans-dir", str(pilot / "retrieval_plans")],
                    client_factory=_no_client)
    assert code == 2 and "src/x.py" in capsys.readouterr().err
    code, client = _run(pilot, "--allow-dirty")
    assert code == 0 and len(client.requests) == 3


# --------------------------------------------------------------------------- runner: records

def test_one_call_per_question_written_once_with_hashes_tokens_and_cost(pilot):
    code, client = _run(pilot)
    assert code == 0
    assert [r.user_prompt.split("\n")[2] for r in client.requests] == [q["question"] for q in QUESTIONS]
    run_dir = _run_dir(pilot)
    assert re.fullmatch(r"\d{8}T\d{6}Z_plan_pilot_ccccccc", run_dir.name)
    assert sorted(_snapshot(run_dir)) == ["calls/0001_p0.json", "calls/0002_p1.json", "calls/0003_p2.json",
                                          "complete.json", "manifest.json", "plans/p0.json", "plans/p1.json",
                                          "plans/p2.json"]

    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["question_ids"] == ["p0", "p1", "p2"] and manifest["split"] == "pilot"
    for role in ("system", "user"):
        path = ROOT / f"prompts/retrieval_query_plan/{role}.md"
        assert manifest["prompt_files"][role] == {"path": f"prompts/retrieval_query_plan/{role}.md",
                                                  "sha256": sha256_file(path)}
    assert manifest["schema"]["sha256"] == sha256_file(ROOT / "schemas/retrieval_query_plan.json")
    assert manifest["config_file"] == {"path": "configs/retrieval_query_plan.json",
                                       "sha256": sha256_file(ROOT / "configs/retrieval_query_plan.json")}
    assert manifest["inputs"]["questions"]["sha256"] == sha256_file(data.INPUTS_DIR / "pilot_questions.jsonl")
    assert manifest["model_config"]["sampling_parameters"] == "none (not sent)"
    assert manifest["cost"]["reserve_per_call_usd"] == pytest.approx(0.18)

    calls = [json.loads(p.read_text()) for p in sorted((run_dir / "calls").glob("*.json"))]
    assert [c["question_id"] for c in calls] == ["p0", "p1", "p2"]
    assert all(c["usage"]["input_tokens"] == 1000 and c["cost_usd"] == pytest.approx(COST_PER_FAKE_CALL)
               for c in calls)
    assert all(c["schema_sha256"] == manifest["schema"]["sha256"] and c["parse"]["valid"] for c in calls)

    plan = json.loads((run_dir / "plans/p0.json").read_text())
    assert plan["valid"] is True and plan["invalid_reason"] is None and plan["output"] == VALID
    assert plan["diagnostics"] == {"words_per_query": [7, 8], "max_words_per_query": 30,
                                   "option_mentions": [[], []], "singles_out_option": False}
    complete = json.loads((run_dir / "complete.json").read_text())
    assert complete["counts"] == {"calls": 3, "planned": 3, "valid": 3, "invalid": 0, "api_failed": 0,
                                  "singles_out_option": 0}
    assert complete["cost_usd"] == pytest.approx(3 * COST_PER_FAKE_CALL) and complete["stopped_at_cost_cap"] is False

    sent = "".join(r.system_prompt + r.user_prompt for r in client.requests)
    written = "".join(p.read_text() for p in run_dir.rglob("*.json"))
    assert TEST_SPLIT_MARKER not in sent + written


def test_limit_plans_the_first_questions_and_resume_plans_the_rest_of_the_split(pilot, capsys):
    code, client = _run(pilot, "--limit", "1")
    run_dir = _run_dir(pilot)
    assert code == 0 and len(client.requests) == 1 and "Stem zero" in client.requests[0].user_prompt
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["question_ids"] == ["p0", "p1", "p2"] and manifest["limit"] == 1
    complete = json.loads((run_dir / "complete.json").read_text())
    assert complete["deferred_questions"] == ["p1", "p2"] and complete["counts"]["planned"] == 1
    assert complete["stopped_at_cost_cap"] is False and complete["not_started_questions"] == []
    assert f"2 question(s) deferred by --limit; plan them with --resume {run_dir}" in capsys.readouterr().out
    before = _snapshot(run_dir)

    client = FakeClient(_responder())
    assert prq.main(["--max-cost-usd", "1", "--resume", str(run_dir)], client_factory=lambda: client) == 0
    assert [r.user_prompt.split("\n")[2] for r in client.requests] == [q["question"] for q in QUESTIONS[1:]]
    after = _snapshot(run_dir)
    assert all(after[name] == content for name, content in before.items())  # nothing rewritten
    assert set(after) - set(before) == {"calls/0002_p1.json", "calls/0003_p2.json", "plans/p1.json",
                                        "plans/p2.json", "resumes/01.json"}
    resume = json.loads((run_dir / "resumes/01.json").read_text())
    assert resume["filled_questions"] == ["p1", "p2"] and resume["deferred_questions"] == []
    assert resume["run_cost_usd"] == pytest.approx(3 * COST_PER_FAKE_CALL)


def test_invalid_content_is_recorded_and_never_planned_again(pilot):
    long_plan = json.dumps({**VALID, "queries": ["word " * 31, "short query"]})
    singling = json.dumps({**VALID, "queries": ["digoxin in atrial fibrillation with rapid rate", "rate control"]})
    code, _ = _run(pilot, responder=_responder({"Stem zero": long_plan, "Stem one": singling}))
    run_dir = _run_dir(pilot)
    p0 = json.loads((run_dir / "plans/p0.json").read_text())
    assert code == 0 and p0["valid"] is False and p0["invalid_reason"].startswith("query_word_limit")
    assert p0["output"]["queries"][0] == "word " * 31 and p0["diagnostics"]["words_per_query"] == [31, 2]
    p1 = json.loads((run_dir / "plans/p1.json").read_text())
    assert p1["valid"] is True and p1["diagnostics"]["option_mentions"] == [["A"], []]  # reported, still valid
    complete = json.loads((run_dir / "complete.json").read_text())
    assert complete["counts"] == {"calls": 3, "planned": 3, "valid": 2, "invalid": 1, "api_failed": 0,
                                  "singles_out_option": 1}

    client = FakeClient(_responder())
    assert prq.main(["--max-cost-usd", "1", "--resume", str(run_dir)], client_factory=lambda: client) == 0
    assert client.requests == []


def test_api_failure_leaves_the_question_unplanned_and_resume_fills_only_it(pilot):
    down = make_response(None, ok=False, error={"type": "APIConnectionError", "message": "down"})
    code, _ = _run(pilot, responder=_responder({"Stem one": down}))
    run_dir = _run_dir(pilot)
    assert code == 0 and not (run_dir / "plans/p1.json").exists()
    failure = json.loads((run_dir / "api_failures/p1__initial.json").read_text())
    assert failure["error"]["type"] == "APIConnectionError"
    complete = json.loads((run_dir / "complete.json").read_text())
    assert complete["counts"]["api_failed"] == 1 and complete["api_failed_questions"] == ["p1"]
    before = _snapshot(run_dir)

    client = FakeClient(_responder())
    code = prq.main(["--max-cost-usd", "1", "--resume", str(run_dir), "--note", "network error on p1"],
                    client_factory=lambda: client)
    assert code == 0 and len(client.requests) == 1 and "Stem one" in client.requests[0].user_prompt
    after = _snapshot(run_dir)
    assert all(after[name] == content for name, content in before.items())  # nothing rewritten
    assert set(after) - set(before) == {"calls/0004_p1.json", "plans/p1.json", "resumes/01.json"}
    resume = json.loads((run_dir / "resumes/01.json").read_text())
    assert resume["filled_questions"] == ["p1"] and resume["note"] == "network error on p1"
    assert resume["cost_usd"] == pytest.approx(COST_PER_FAKE_CALL)
    assert resume["run_cost_usd"] == pytest.approx(3 * COST_PER_FAKE_CALL)  # the failed call cost nothing


def test_cost_cap_covers_every_attempt_of_the_run(pilot, capsys):
    # reservation 0.18 per call; each fake call costs 0.005
    code, client = _run(pilot, "--max-cost-usd", "0.188")
    run_dir = _run_dir(pilot)
    complete = json.loads((run_dir / "complete.json").read_text())
    assert code == 0 and len(client.requests) == 2
    assert complete["stopped_at_cost_cap"] is True and complete["not_started_questions"] == ["p2"]
    assert "stopping at the cost cap" in capsys.readouterr().out

    client = FakeClient(_responder())  # 0.010 spent + 0.18 reserved > 0.188: still nothing
    assert prq.main(["--max-cost-usd", "0.188", "--resume", str(run_dir)], client_factory=lambda: client) == 0
    assert client.requests == []
    assert json.loads((run_dir / "resumes/01.json").read_text())["stopped_at_cost_cap"] is True

    client = FakeClient(_responder())
    assert prq.main(["--max-cost-usd", "0.2", "--resume", str(run_dir)], client_factory=lambda: client) == 0
    assert len(client.requests) == 1
    resume = json.loads((run_dir / "resumes/02.json").read_text())
    assert resume["filled_questions"] == ["p2"] and resume["run_cost_usd"] == pytest.approx(3 * COST_PER_FAKE_CALL)


def test_resume_refuses_another_commit_or_prompt(pilot, monkeypatch, tmp_path, capsys):
    down = make_response(None, ok=False, error={"type": "RateLimitError", "message": "slow down"})
    _run(pilot, responder=_responder({"Stem two": down}))
    run_dir = _run_dir(pilot)
    capsys.readouterr()

    monkeypatch.setattr(prq, "git_info", _fake_git(commit="d" * 40))
    assert prq.main(["--max-cost-usd", "1", "--resume", str(run_dir)], client_factory=_no_client) == 2
    assert "commit" in capsys.readouterr().err

    monkeypatch.setattr(prq, "git_info", _fake_git())
    changed = tmp_path / "changed_prompts"
    changed.mkdir()
    (changed / "system.md").write_text(qp.PROMPT_DIR.joinpath("system.md").read_text() + "\nOne more rule.\n")
    (changed / "user.md").write_text(qp.PROMPT_DIR.joinpath("user.md").read_text())
    monkeypatch.setattr(qp, "PROMPT_DIR", changed)
    monkeypatch.setattr(qp, "ROOT", tmp_path)
    assert prq.main(["--max-cost-usd", "1", "--resume", str(run_dir)], client_factory=_no_client) == 2
    assert "provenance 'prompt_files' differs" in capsys.readouterr().err


def test_sources_never_mention_evaluator_only():
    sources = [ROOT / "scripts/plan_retrieval_queries.py", ROOT / "src/evidence/query_plan.py",
               *sorted((ROOT / "prompts/retrieval_query_plan").glob("*"))]
    assert all(p.is_file() for p in sources) and len(sources) == 4
    assert [str(p.relative_to(ROOT)) for p in sources if "evaluator_only" in p.read_text()] == []
