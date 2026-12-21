"""Retrieval v2, step 4 (relevance judge): pairs, request, checks and the runner — all offline."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

import judge_retrieval_relevance as jrr
from evidence import relevance
from experiment.inputs import Question
from experiment.records import sha256_file
from tests import relevance_world as world_lib
from tests.fakes import FakeClient, make_response
from tests.relevance_world import PASSAGE_MARKER, QUESTIONS, REASON_MARKER

ROOT = Path(__file__).resolve().parents[1]
PAIRS_PER_QUESTION = 22  # offsets 3i .. 3i + 12 + 9 of the 13 overlapping top-10 lists
COST_PER_FAKE_CALL = (1000 * 8.0 + 300 * 40.0) / 1e6  # tests.fakes usage at the gpt-6.2-astra prices


@pytest.fixture
def world(tmp_path, monkeypatch):
    built = world_lib.build(tmp_path, monkeypatch)
    monkeypatch.setattr(jrr, "git_info", world_lib.fake_git())
    return built


def _run(world, *extra, responder=None, cap="15"):
    client = FakeClient(responder or world_lib.responder())
    code = jrr.main(world_lib.judge_args(world, *extra, cap=cap), client_factory=lambda: client)
    return code, client


def _run_dir(world) -> Path:
    [run_dir] = list(world["out_root"].iterdir())
    return run_dir


def _judgments(run_dir: Path) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((run_dir / "judgments").glob("*.json"))]


def _judge() -> relevance.RelevanceJudge:
    return relevance.RelevanceJudge.load(relevance.JudgeConfig.load())


QUESTION = Question(id=QUESTIONS[0]["id"], question=QUESTIONS[0]["question"], options=QUESTIONS[0]["options"])


# --- files, configuration and request -----------------------------------------------------------------------------

def test_the_configuration_has_the_frozen_judge_settings(tmp_path):
    config = relevance.JudgeConfig.load()
    frozen = json.loads((ROOT / "configs/judge.json").read_text(encoding="utf-8"))
    assert (config.model, config.reasoning_effort, config.max_output_tokens) == \
        (frozen["model"], frozen["reasoning_effort"], frozen["max_output_tokens"]) == ("gpt-6.2-astra", "medium", 16000)
    assert config.prices_usd_per_million == frozen["prices_usd_per_million"]
    assert config.shuffle_seed == 20261209
    other = json.loads(relevance.CONFIG_PATH.read_text(encoding="utf-8"))
    other["reasoning_effort"] = "high"
    (tmp_path / "c.json").write_text(json.dumps(other), encoding="utf-8")
    with pytest.raises(ValueError, match="reasoning_effort differs from the frozen judge"):
        relevance.JudgeConfig.load(tmp_path / "c.json")


def test_the_request_holds_the_question_the_options_and_the_passage_only():
    judge = _judge()
    request = judge.build_request(QUESTION, "Book_1:000007", "Text of the passage.")
    assert request.system_prompt == (relevance.PROMPT_DIR / "system.md").read_text(encoding="utf-8")
    assert request.user_prompt == (
        "## Question\n\n" + QUESTION.question + "\n\n## Options\n\n"
        "A. Aortic stenosis\nB. Mitral regurgitation\nC. Hypertrophic cardiomyopathy\nD. Atrial septal defect"
        "\n\n## Passage\n\n[Book_1:000007]\nText of the passage.\n")
    assert request.api_parameters() == {
        "model": "gpt-6.2-astra", "reasoning": {"effort": "medium"}, "max_output_tokens": 16000,
        "text_format": {"type": "json_schema", "name": "retrieval_relevance_judge", "strict": True}, "store": False}
    assert request.schema == json.loads((ROOT / "schemas/retrieval_relevance_judge.json").read_text(encoding="utf-8"))


def test_the_prompt_states_the_rules_of_the_decision_record():
    system = (relevance.PROMPT_DIR / "system.md").read_text(encoding="utf-8")
    for phrase in ("You are not told which option is correct", "Judge only what the passage states",
                   "Your own medical knowledge is not evidence",
                   "An option counts only if what the passage states supports that option as the answer",
                   "A mere mention of the option is not enough",
                   "a passage that shows why an option does not fit does not support it",
                   "needs a medical fact that neither the passage nor the question states",
                   "it may contain several letters if the passage supports several options as candidate answers",
                   "at most 200 characters"):
        assert phrase in system
    assert "explain" not in system.split("2. `supports_options`")[1].split("3. `reason`")[0]  # 16:25 JST entry
    schema = json.loads((ROOT / "schemas/retrieval_relevance_judge.json").read_text(encoding="utf-8"))
    assert schema["properties"]["supports_options"]["description"] == \
        "The letters of the options that the passage supports as the answer; empty if none."
    assert schema["required"] == ["label", "supports_options", "reason"]
    assert schema["properties"]["label"]["enum"] == list(relevance.LABELS)
    assert schema["properties"]["supports_options"]["items"]["enum"] == ["A", "B", "C", "D"]
    assert schema["properties"]["supports_options"]["maxItems"] == 4
    assert "minItems" not in schema["properties"]["supports_options"]
    assert schema["properties"]["reason"]["maxLength"] == 200


# --- checks ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("raw, kind", [
    ('{"label": "relevant", "supports_options": [], "reason": "r"}', "schema_violation"),
    ('{"label": "topical", "supports_options": ["E"], "reason": "r"}', "schema_violation"),
    ('{"label": "topical", "supports_options": ["A", "B", "C", "D", "A"], "reason": "r"}', "schema_violation"),
    ('{"label": "topical", "supports_options": [], "reason": "' + REASON_MARKER + 'x' * 200 + '"}', "schema_violation"),
    ('{"label": "topical", "reason": "r"}', "schema_violation"),
    ('{"label": "topical", "supports_options": [], "reason": "r", "extra": 1}', "schema_violation"),
    ('not json', "json_decode_error"),
    ("", "empty_output"),
])
def test_an_invalid_output_counts_as_irrelevant_with_no_option(raw, kind):
    check = _judge().check(make_response(raw))
    assert not check["valid"]
    assert relevance.invalid_kind(check["reason"]) == kind
    assert relevance.counted(check) == {"label": "irrelevant", "supports_options": []}
    assert REASON_MARKER not in relevance.invalid_kind(check["reason"])


def test_an_incomplete_call_is_invalid_and_its_kind_keeps_only_the_status():
    check = _judge().check(make_response(None, status="incomplete", incomplete_reason="max_output_tokens"))
    assert relevance.invalid_kind(check["reason"]) == "status_incomplete:max_output_tokens"
    assert relevance.counted(check) == {"label": "irrelevant", "supports_options": []}


def test_supports_options_is_read_as_a_set():
    check = _judge().check(make_response('{"label": "mechanism", "supports_options": ["C", "A", "C"], "reason": "r"}'))
    assert check["valid"] and relevance.repeated_letter(check)
    assert relevance.counted(check) == {"label": "mechanism", "supports_options": ["A", "C"]}
    empty = _judge().check(make_response('{"label": "topical", "supports_options": [], "reason": "r"}'))
    assert relevance.counted(empty) == {"label": "topical", "supports_options": []}
    assert not relevance.repeated_letter(empty)


# --- pairs -------------------------------------------------------------------------------------------------------

def test_pairs_are_the_union_of_the_13_top_10_lists_sorted_then_shuffled(world):
    dirs = relevance.retrieval_dirs(world_lib.CORPUS_VERSION, world["retrieval_root"], world["bm25_dir"])
    assert list(dirs)[:5] == ["bm25", "kc30-orig-max", "kc30-orig-concept", "kc30-noorig-max", "kc30-noorig-concept"]
    assert len(dirs) == 13
    ids = [q["id"] for q in QUESTIONS]
    retrievals = [relevance.load_retrieval(name, d, "pilot", ids, 10) for name, d in dirs.items()]
    pairs = relevance.judge_pairs(retrievals)
    assert pairs == sorted({(q["id"], world_lib.passage_id((3 * i + j + r) % 40))
                            for i, q in enumerate(QUESTIONS) for j in range(13) for r in range(10)})
    assert len(pairs) == 3 * PAIRS_PER_QUESTION
    order = relevance.call_order(reversed(pairs), 20261209)
    expected = list(pairs)
    random.Random(20261209).shuffle(expected)
    assert order == expected != pairs


def test_a_retrieval_without_a_top_10_of_distinct_passages_is_refused(world):
    directory = world["dirs"]["kc50-noorig-max"]
    rows = [json.loads(line) for line in (directory / "pilot.jsonl").read_text(encoding="utf-8").splitlines()]
    rows[1]["passages"][3]["passage_id"] = rows[1]["passages"][2]["passage_id"]
    world_lib.write_jsonl(directory / "pilot.jsonl", rows)
    code, client = _run(world)
    assert code == 2 and client.requests == []
    assert not world["out_root"].exists()


def test_a_retrieval_of_another_corpus_is_refused(world, capsys):
    (world["dirs"]["kc100-orig-concept"] / "manifest.json").write_text(
        json.dumps({"corpus_passages_sha256": "0" * 64}), encoding="utf-8")
    code, client = _run(world)
    assert code == 2 and client.requests == []
    assert "kc100-orig-concept" in capsys.readouterr().err


# --- the runner --------------------------------------------------------------------------------------------------

def test_estimate_makes_no_call_and_writes_nothing(world, capsys):
    def no_client():
        raise AssertionError("--estimate must not create a client")
    assert jrr.main(world_lib.judge_args(world, "--estimate"), client_factory=no_client) == 0
    assert "66 call(s)" in capsys.readouterr().out
    assert not world["out_root"].exists() and not world["raw_root"].exists()


def test_a_run_judges_every_pair_once_in_the_shuffled_order(world):
    code, client = _run(world)
    assert code == 0
    run_dir = _run_dir(world)
    pairs = json.loads((run_dir / "pairs.json").read_text(encoding="utf-8"))
    order = [(p["question_id"], p["passage_id"]) for p in pairs["pairs"]]
    assert len(order) == len(set(order)) == 66 and pairs["seed"] == 20261209
    asked = [(next(q["id"] for q in QUESTIONS if q["question"] in r.user_prompt),
              world_lib.passage_id(world_lib.judged_index(r.user_prompt))) for r in client.requests]
    assert asked == order
    judgments = _judgments(run_dir)
    assert [(j["question_id"], j["passage_id"]) for j in judgments] == order
    assert [j["order_index"] for j in judgments] == list(range(66))
    first = judgments[0]
    index = world_lib.judged_index(client.requests[0].user_prompt)
    expected = world_lib.fake_output(index)
    assert first["label"] == expected["label"] and first["valid"] is True
    assert first["supports_options"] == sorted(set(expected["supports_options"]))
    assert first["counted_as"] == {"label": expected["label"], "supports_options": sorted(set(expected["supports_options"]))}
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["pairs"]["count"] == 66 and manifest["pairs"]["file_sha256"] == sha256_file(run_dir / "pairs.json")
    assert sorted(manifest["inputs"]["retrievals"]) == sorted(world["dirs"])
    assert manifest["model_config"] == {"model": "gpt-6.2-astra", "reasoning_effort": "medium",
                                        "max_output_tokens": 16000, "sampling_parameters": "none (not sent)"}
    complete = json.loads((run_dir / "complete.json").read_text(encoding="utf-8"))
    assert complete["counts"]["judged"] == complete["counts"]["valid"] == 66
    assert complete["pairs_without_judgment"] == 0
    assert complete["run_cost_usd"] == pytest.approx(66 * COST_PER_FAKE_CALL)


def test_committed_records_hold_no_passage_text_and_no_reason(world):
    overrides = {7: '{"label": "topical", "supports_options": [], "reason": "' + REASON_MARKER + 'y' * 250 + '"}'}
    assert _run(world, responder=world_lib.responder(overrides))[0] == 0
    run_dir = _run_dir(world)
    for path in run_dir.rglob("*.json"):
        text = path.read_text(encoding="utf-8")
        assert PASSAGE_MARKER not in text and REASON_MARKER not in text, path
    invalid = [j for j in _judgments(run_dir) if not j["valid"]]
    assert len(invalid) == 3  # passage 7 is in the top 10 of all three questions
    assert {j["invalid_kind"] for j in invalid} == {"schema_violation"}
    assert all(j["label"] is None and j["counted_as"] == {"label": "irrelevant", "supports_options": []}
               for j in invalid)
    [raw_dir] = list(world["raw_root"].iterdir())
    raw = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((raw_dir / "calls").glob("*.json"))]
    assert len(raw) == 66 and all(REASON_MARKER in r["raw_text"] for r in raw)
    for judgment in _judgments(run_dir):
        local = Path(judgment["local_record"]["path"])
        assert sha256_file(local) == judgment["local_record"]["sha256"]
    assert all(PASSAGE_MARKER not in json.dumps(r) for r in raw)  # prompts are kept as hashes only


def test_the_cost_cap_stops_before_a_call(world):
    code, client = _run(world, cap="0.81")  # reservation 0.72 per call, each fake call costs 0.02
    assert code == 0 and len(client.requests) == 5
    complete = json.loads((_run_dir(world) / "complete.json").read_text(encoding="utf-8"))
    assert complete["stopped_at_cost_cap"] and len(complete["not_started"]) == 61
    assert complete["pairs_without_judgment"] == 61


def test_limit_then_resume_judges_every_pair_once(world):
    assert _run(world, "--limit", "7")[0] == 0
    run_dir = _run_dir(world)
    complete = json.loads((run_dir / "complete.json").read_text(encoding="utf-8"))
    assert complete["deferred_by_limit"] == 59 and complete["pairs_without_judgment"] == 59
    code, client = _run(world, "--resume", str(run_dir))
    assert code == 0 and len(client.requests) == 59
    judged = relevance.read_judgments(run_dir)
    assert len(judged) == 66
    resume = json.loads((run_dir / "resumes/01.json").read_text(encoding="utf-8"))
    assert resume["pairs_without_judgment"] == 0 and resume["run_cost_usd"] == pytest.approx(66 * COST_PER_FAKE_CALL)
    code, client = _run(world, "--resume", str(run_dir))
    assert code == 0 and client.requests == []


def test_an_api_failure_leaves_the_pair_for_resume_and_commits_no_error_message(world):
    failure = make_response(None, ok=False, error={"type": "APIConnectionError", "message": "secret detail"})
    assert _run(world, responder=world_lib.responder({11: failure}))[0] == 0
    run_dir = _run_dir(world)
    failed = [j for j in _judgments(run_dir) if not j["api_ok"]]
    assert len(failed) == 3 and all(j["api_error"] == {"type": "APIConnectionError"} for j in failed)
    assert all(j["counted_as"] is None for j in failed)
    assert "secret detail" not in "".join(p.read_text(encoding="utf-8") for p in run_dir.rglob("*.json"))
    assert len(relevance.read_judgments(run_dir)) == 63
    code, client = _run(world, "--resume", str(run_dir))
    assert code == 0 and len(client.requests) == 3
    assert len(relevance.read_judgments(run_dir)) == 66


def test_resume_refuses_another_commit_or_changed_inputs(world, monkeypatch, capsys):
    assert _run(world, "--limit", "3")[0] == 0
    run_dir = _run_dir(world)
    monkeypatch.setattr(jrr, "git_info", world_lib.fake_git(commit="d" * 40))
    code, client = _run(world, "--resume", str(run_dir))
    assert code == 2 and client.requests == [] and "commit" in capsys.readouterr().err
    monkeypatch.setattr(jrr, "git_info", world_lib.fake_git())
    records = world["dirs"]["bm25"] / "pilot.jsonl"
    records.write_text(records.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    code, client = _run(world, "--resume", str(run_dir))
    assert code == 2 and client.requests == [] and "inputs differ" in capsys.readouterr().err


def test_refuses_a_dirty_tree_and_an_evaluation_split_without_the_safeguards(world, monkeypatch, capsys):
    monkeypatch.setattr(jrr, "git_info", world_lib.fake_git(dirty=True))
    code, client = _run(world)
    assert code == 2 and client.requests == [] and not world["out_root"].exists()
    monkeypatch.setattr(jrr, "git_info", world_lib.fake_git())
    capsys.readouterr()
    assert jrr.main(world_lib.judge_args(world, "--split", "test"), client_factory=lambda: None) == 2
    assert "--i-confirm-config-frozen" in capsys.readouterr().err and not world["out_root"].exists()
    with pytest.raises(SystemExit) as exc:
        jrr.main(world_lib.judge_args(world, "--split", "train"), client_factory=lambda: None)
    assert exc.value.code == 2


def test_local_records_must_be_ignored_by_git_inside_the_repository(tmp_path):
    assert jrr.ignored_by_git(ROOT, ROOT / "data/corpus/medqa-textbooks-en-v1/relevance_judge")
    assert not jrr.ignored_by_git(ROOT, ROOT / "experiments/retrieval_relevance")
    assert jrr.ignored_by_git(ROOT, tmp_path / "raw")
