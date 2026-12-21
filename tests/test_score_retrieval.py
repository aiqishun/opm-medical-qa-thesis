"""Retrieval v2: the retrieval metrics, the bootstrap and the selection rule of score_retrieval.py — all offline."""

from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path

import pytest

import judge_retrieval_relevance as jrr
import score_retrieval as sr
import score_run
from evidence import hybrid, relevance
from tests import relevance_world as world_lib
from tests.fakes import FakeClient

VARIANTS = hybrid.variants(hybrid.load_config(relevance.HYBRID_CONFIG))


@pytest.fixture
def world(tmp_path, monkeypatch):
    built = world_lib.build(tmp_path, monkeypatch)
    monkeypatch.setattr(jrr, "git_info", world_lib.fake_git())
    monkeypatch.setattr(world_lib.data, "DATASET_DIR", built["dataset"])
    return built


def _judge(world, *extra, responder=None) -> Path:
    client = FakeClient(responder or world_lib.responder())
    assert jrr.main(world_lib.judge_args(world, *extra), client_factory=lambda: client) == 0
    [run_dir] = list(world["out_root"].iterdir())
    return run_dir


def _j(label: str, *letters: str) -> dict:
    return {"label": label, "supports_options": sorted(letters)}


def _expected(world, invalid: frozenset[int] = frozenset()) -> dict[str, dict[str, Fraction]]:
    """Sums over the questions, derived from the world's definition rather than from the judge run."""
    out = {}
    for j, name in enumerate(world["dirs"]):
        sums = {"mechanism": 0, "correct": 0, "distractor": 0}
        for i, question in enumerate(world_lib.QUESTIONS):
            gold = world_lib.GOLD[question["id"]]
            for pid in world_lib.top10(i, j):
                index = int(pid.split(":")[1])
                output = {"label": "irrelevant", "supports_options": []} if index in invalid \
                    else world_lib.fake_output(index)
                letters = set(output["supports_options"])
                sums["mechanism"] += output["label"] == "mechanism"
                sums["correct"] += gold in letters
                sums["distractor"] += bool(letters) and gold not in letters
        n = len(world_lib.QUESTIONS)
        out[name] = {"mechanism_at_10": Fraction(sums["mechanism"], 10 * n),
                     "correct_option_evidence_at_10": Fraction(sums["correct"], n),
                     "distractor_evidence_at_10": Fraction(sums["distractor"], n)}
    return out


# --- per-question metrics ----------------------------------------------------------------------------------------

def test_question_values_follow_the_definitions():
    judged = {"p1": _j("mechanism", "A"), "p2": _j("topical", "B"), "p3": _j("irrelevant"),
              "p4": _j("mechanism", "B", "C"), "p5": _j("irrelevant"), "p6": _j("topical"),
              "p7": _j("irrelevant", "C"), "p8": _j("irrelevant"), "p9": _j("irrelevant"), "p10": _j("irrelevant"),
              "p11": _j("mechanism"), "p12": _j("mechanism")}  # p11, p12: judged for another retrieval
    values = sr.question_values([f"p{i}" for i in range(1, 11)], judged, "B", 10)
    dcg = 2 / math.log2(2) + 1 / math.log2(3) + 2 / math.log2(5) + 1 / math.log2(7)
    ideal = sum(gain / math.log2(rank + 1) for rank, gain in enumerate([2, 2, 2, 2, 1, 1, 0, 0, 0, 0], 1))
    assert values["mechanism_at_10"] == Fraction(2, 10)
    assert values["precision_at_10"] == Fraction(4, 10)
    assert values["ndcg_at_10"] == pytest.approx(dcg / ideal)
    assert values["any_mechanism"] == 1
    assert values["correct_option_evidence_at_10"] == 2  # p2 {B}, p4 {B, C}
    assert values["distractor_evidence_at_10"] == 2      # p1 {A}, p7 {C}: not empty, no B


def test_ndcg_is_zero_when_no_judged_passage_of_the_question_has_a_gain():
    judged = {f"p{i}": _j("irrelevant", "A") for i in range(1, 11)}
    values = sr.question_values(list(judged), judged, "A", 10)
    assert values["ndcg_at_10"] == 0.0 and values["mechanism_at_10"] == 0 and values["any_mechanism"] == 0
    assert values["correct_option_evidence_at_10"] == 10 and values["distractor_evidence_at_10"] == 0


# --- selection and bootstrap -------------------------------------------------------------------------------------

def _means(mechanism: dict[str, Fraction], ndcg: dict[str, float]) -> dict[str, dict]:
    return {v.name: {"mechanism_at_10": mechanism.get(v.name, Fraction(1, 10)), "ndcg_at_10": ndcg.get(v.name, 0.1)}
            for v in VARIANTS}


def test_the_selection_takes_the_highest_mean_mechanism_at_10():
    result = sr.select(_means({"kc100-noorig-concept": Fraction(3, 10)}, {"kc30-orig-max": 0.9}), VARIANTS)
    assert result["selected"] == "kc100-noorig-concept"
    assert [step["criterion"] for step in result["steps"]] == sr.RULE[:1]


def test_ties_go_to_ndcg_then_the_smaller_k_c_then_kept_before_dropped_and_max_before_concept():
    tie = Fraction(3, 10)
    mechanism = {"kc50-orig-max": tie, "kc30-noorig-concept": tie}
    assert sr.select(_means(mechanism, {"kc50-orig-max": 0.6, "kc30-noorig-concept": 0.5}),
                     VARIANTS)["selected"] == "kc50-orig-max"
    result = sr.select(_means(mechanism, {"kc50-orig-max": 0.5, "kc30-noorig-concept": 0.5}), VARIANTS)
    assert result["selected"] == "kc30-noorig-concept"
    assert [step["criterion"] for step in result["steps"]] == sr.RULE[:3]
    mechanism = {"kc30-noorig-max": tie, "kc30-orig-concept": tie, "kc50-orig-max": tie}
    result = sr.select(_means(mechanism, {name: 0.5 for name in mechanism}), VARIANTS)
    assert result["selected"] == "kc30-orig-concept"
    assert result["steps"][-1] == {"criterion": sr.RULE[3], "value": None, "remaining": ["kc30-orig-concept"]}


def test_the_bootstrap_is_reproducible_and_paired():
    base = [0.1, 0.4, 0.2, 0.9, 0.5]
    values = {"bm25": {m: base for m in sr.METRICS}, "kc30-orig-max": {m: base for m in sr.METRICS},
              "kc30-orig-concept": {m: [v + 0.1 for v in base] for m in sr.METRICS}}
    first = sr.bootstrap(values, 5, 300, 7)
    assert first == sr.bootstrap(values, 5, 300, 7)
    intervals, diffs = first
    assert diffs[("kc30-orig-max", "mechanism_at_10")] == {"low": 0.0, "high": 0.0, "replicates": 300}
    shifted = diffs[("kc30-orig-concept", "ndcg_at_10")]
    assert shifted["low"] == pytest.approx(0.1) and shifted["high"] == pytest.approx(0.1)
    assert intervals[("bm25", "mechanism_at_10")]["low"] <= sum(base) / 5 <= intervals[("bm25", "mechanism_at_10")]["high"]
    assert ("bm25", "mechanism_at_10") not in diffs


# --- scoring a judge run -----------------------------------------------------------------------------------------

def test_scores_of_a_judge_run_follow_the_judgments_and_hold_aggregates_only(world, monkeypatch):
    run_dir = _judge(world)
    calls, real = [], score_run.load_gold
    monkeypatch.setattr(score_run, "load_gold", lambda split, dataset_dir: calls.append((split, dataset_dir))
                        or real(split, dataset_dir))
    result = sr.score(run_dir, boot=200, seed=1)
    assert calls == [("pilot", world["dataset"])]
    expected = _expected(world)
    assert list(result["results"]) == list(world["dirs"])
    for name, row in result["results"].items():
        assert Fraction(row["mechanism_at_10"]["exact"]) == expected[name]["mechanism_at_10"]
        for metric in sr.SECONDARY:
            assert Fraction(row[metric]["exact"]) == expected[name][metric]
        assert row["mechanism_at_10"]["ci95"]["replicates"] == 200
    assert sorted(result["paired_differences_from_bm25"]) == sorted(v.name for v in VARIANTS)
    assert result["selection"]["selected"] in {v.name for v in VARIANTS}
    assert result["judge_run"]["pairs"] == 66 and result["judge_run"]["invalid_outputs"] == 0
    text = json.dumps(result)
    for question_id in world_lib.GOLD:
        assert question_id not in text  # no per-question entry of any kind
    assert "per_question" not in text and "answer_idx" not in text


def test_an_invalid_judgment_counts_as_irrelevant_with_no_option(world):
    invalid = '{"label": "mechanism", "supports_options": ["A"], "reason": "' + "z" * 201 + '"}'
    run_dir = _judge(world, responder=world_lib.responder({9: invalid}))  # 9 would be mechanism, ["A"]
    result = sr.score(run_dir, boot=50, seed=1)
    expected = _expected(world, invalid=frozenset({9}))
    assert result["judge_run"]["invalid_outputs"] == 3
    for name, row in result["results"].items():
        assert Fraction(row["mechanism_at_10"]["exact"]) == expected[name]["mechanism_at_10"]
        assert Fraction(row["correct_option_evidence_at_10"]["exact"]) == expected[name]["correct_option_evidence_at_10"]
    assert expected != _expected(world)


def test_refuses_to_score_a_run_with_pairs_left_to_judge(world):
    run_dir = _judge(world, "--limit", "5")
    with pytest.raises(ValueError, match="61 of 66 pairs have no judgment"):
        sr.score(run_dir, boot=10)


def test_refuses_a_retrieval_file_that_changed_after_judging(world):
    run_dir = _judge(world)
    records = world["dirs"]["kc50-orig-concept"] / "pilot.jsonl"
    records.write_text(records.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="kc50-orig-concept: the retrieval file differs"):
        sr.score(run_dir, boot=10)


def test_refuses_answers_that_miss_a_question_without_printing_any(world):
    run_dir = _judge(world)
    world_lib.write_jsonl(world["dataset"] / "evaluator_only/pilot_gold.jsonl",
                          [{"id": "pilot-q-alpha", "answer_idx": "A"}])
    with pytest.raises(ValueError, match="do not cover every pilot question") as exc:
        sr.score(run_dir, boot=10)
    assert "pilot-q-alpha" not in str(exc.value)


def test_main_writes_the_scores_once(world, tmp_path, capsys):
    run_dir = _judge(world)
    out_root = tmp_path / "scores"
    assert sr.main([str(run_dir), "--out-root", str(out_root)]) == 0
    written = json.loads((out_root / run_dir.name / "scores.json").read_text(encoding="utf-8"))
    assert written["bootstrap"]["replicates"] == 10_000 and written["bootstrap"]["seed"] == 20261129
    assert "selected:" in capsys.readouterr().out
    assert sr.main([str(run_dir), "--out-root", str(out_root)]) == 2
