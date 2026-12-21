"""Experiment 2: the retrieval scripts on the evaluation splits, under the held-out safeguards — all offline.

docs/decisions/2026-12-21_experiment2.md: query planning, hybrid retrieval, the copy of the
selected variant, the relevance judge and its scores on ``test`` / ``test_ext``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import copy_selected_retrieval as csr
import judge_retrieval_relevance as jrr
import plan_retrieval_queries as prq
import retrieve_evidence_v2 as rev2
import score_retrieval as sr
import score_run
from evidence import relevance
from experiment import inputs as data
from experiment.guards import held_out_problem
from experiment.records import sha256_file
from tests import relevance_world as world_lib
from tests.fakes import FakeClient
from tests.test_plan_retrieval_queries import QUESTIONS as PLAN_QUESTIONS
from tests.test_plan_retrieval_queries import _responder as plan_responder
from tests.test_retrieve_evidence_v2 import FakeCrossEncoder, FakeQueryEncoder, _make_world

ROOT = Path(__file__).resolve().parents[1]
EVAL_QUESTIONS = [
    {"id": "test-q-one", "question": "Stem one: exertional dyspnea and a loud S2. Most likely cause?",
     "options": {"A": "Pulmonary hypertension", "B": "Asthma", "C": "Anemia", "D": "Pneumonia"}},
    {"id": "test-q-two", "question": "Stem two: crushing chest pain and ST elevation. First drug?",
     "options": {"A": "Aspirin", "B": "Digoxin", "C": "Warfarin", "D": "Furosemide"}},
]
EVAL_GOLD = {"test-q-one": "A", "test-q-two": "B"}


def tagged_git(dirty: bool = False, tag: str | None = "thesis-test-v2", commit: str = "e" * 40):
    return lambda root: {"commit": commit, "short": commit[:7], "branch": "b", "tag": tag, "dirty": dirty,
                         "modified_tracked": ["x"] if dirty else [], "untracked_code_files": []}


def _never_read(split, *args, **kwargs):
    raise AssertionError(f"the {split} question file must not be read")


# --------------------------------------------------------------------------- the safeguards

@pytest.mark.parametrize("git, confirmed, expected", [
    (tagged_git(), True, None),
    (tagged_git(), False, "--i-confirm-config-frozen"),
    (tagged_git(dirty=True), True, "dirty working tree"),
    (tagged_git(tag=None), True, "exactly at a git tag"),
    (lambda root: {"dirty": None, "tag": "t"}, True, "dirty working tree"),  # git unavailable
])
def test_held_out_safeguards_are_those_of_the_runner(git, confirmed, expected):
    for split in ("test", "test_ext"):
        problem = held_out_problem(split, git(None), confirmed)
        assert (problem is None) if expected is None else (expected in problem)
    assert held_out_problem("pilot", tagged_git(dirty=True, tag=None)(None), False) is None


@pytest.mark.parametrize("git, flag", [(tagged_git(), []), (tagged_git(dirty=True), ["--i-confirm-config-frozen"]),
                                       (tagged_git(tag=None), ["--i-confirm-config-frozen"])])
@pytest.mark.parametrize("split", ["test", "test_ext"])
def test_every_script_refuses_before_reading_an_evaluation_question(tmp_path, monkeypatch, capsys, git, flag, split):
    monkeypatch.setattr(data, "question_file", _never_read)
    for module in (prq, rev2, jrr):
        monkeypatch.setattr(module, "git_info", git)

    def no_client():
        raise AssertionError("no client may be created")

    assert prq.main(["--split", split, "--estimate", *flag], client_factory=no_client) == 2
    assert prq.main(["--split", split, "--max-cost-usd", "2", "--plans-dir", str(tmp_path / "p"), *flag],
                    client_factory=no_client) == 2
    assert rev2.main(["--split", split, "--plans-run", str(tmp_path), "--vectors-manifest", str(tmp_path / "m"),
                      "--output-root", str(tmp_path / "o"), *flag],
                     query_encoder_factory=no_client, cross_encoder_factory=no_client) == 2
    assert jrr.main(["--split", split, "--max-cost-usd", "30", "--out-root", str(tmp_path / "j"), *flag],
                    client_factory=no_client) == 2
    assert jrr.main(["--split", split, "--estimate", *flag], client_factory=no_client) == 2
    err = capsys.readouterr().err
    assert err.count("error: ") == 5 and not any((tmp_path / d).exists() for d in ("p", "o", "j"))


# --------------------------------------------------------------------------- query planning

def test_query_planning_of_an_evaluation_split_at_a_tag(tmp_path, monkeypatch):
    inputs_dir = tmp_path / "dataset/inputs"
    world_lib.write_jsonl(inputs_dir / "test_questions.jsonl", PLAN_QUESTIONS)
    monkeypatch.setattr(data, "INPUTS_DIR", inputs_dir)
    monkeypatch.setattr(prq, "git_info", tagged_git())
    client = FakeClient(plan_responder())
    code = prq.main(["--split", "test", "--i-confirm-config-frozen", "--max-cost-usd", "2",
                     "--plans-dir", str(tmp_path / "plans")], client_factory=lambda: client)
    assert code == 0 and len(client.requests) == len(PLAN_QUESTIONS)
    [run_dir] = list((tmp_path / "plans").iterdir())
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert run_dir.name.startswith("20") and "_plan_test_" in run_dir.name
    assert manifest["split"] == "test" and manifest["git"]["tag"] == "thesis-test-v2"
    assert "experiment 2" in manifest["purpose"] and "2026-12-21_experiment2.md" in manifest["purpose"]
    assert sorted(p.stem for p in (run_dir / "plans").glob("*.json")) == sorted(q["id"] for q in PLAN_QUESTIONS)


# --------------------------------------------------------------------------- hybrid retrieval

@pytest.fixture
def eval_retrieval_world(tmp_path, monkeypatch):
    world = _make_world(tmp_path, monkeypatch)
    test_file = tmp_path / "dataset/inputs/test_questions.jsonl"
    plans = tmp_path / "plans/20261222T000000Z_plan_test_fake"
    (plans / "plans").mkdir(parents=True)
    (plans / "manifest.json").write_text(json.dumps({
        "split": "test", "question_ids": ["t0"],
        "inputs": {"questions": {"path": "x", "sha256": sha256_file(test_file)}}}))
    (plans / "complete.json").write_text("{}")
    (plans / "plans/t0.json").write_text(json.dumps({
        "run_id": plans.name, "question_id": "t0", "valid": True, "invalid_reason": None,
        "output": {"tested_concept": "Aortic valve calcification", "queries": ["aortic stenosis murmur", "valve"]}}))
    monkeypatch.setattr(rev2, "git_info", tagged_git())
    return {**world, "test_plans": plans}


def _retrieve(world, output_root: Path, *extra: str) -> int:
    return rev2.main(["--split", "test", "--i-confirm-config-frozen", "--plans-run", str(world["test_plans"]),
                      "--vectors-manifest", str(world["vectors_manifest"]), "--passages", str(world["corpus"]),
                      "--bm25-dir", str(world["v1"]), "--output-root", str(output_root),
                      "--cache-dir", str(world["tmp"] / "cache"), *extra],
                     query_encoder_factory=lambda spec: FakeQueryEncoder(spec, log=[]),
                     cross_encoder_factory=lambda spec: FakeCrossEncoder(spec, log=[]))


def test_hybrid_retrieval_of_an_evaluation_split_writes_outside_the_repository(eval_retrieval_world, capsys):
    world = eval_retrieval_world
    inside = ROOT / "experiments/retrieval_never_written_by_a_test"
    assert _retrieve(world, inside) == 2 and "outside the repository" in capsys.readouterr().err
    assert not inside.exists()
    out = world["tmp"] / "outside"
    assert _retrieve(world, out) == 0
    dirs = sorted(out.iterdir())
    assert len(dirs) == 12 and all(sorted(p.name for p in d.iterdir()) == ["manifest.json", "test.jsonl"]
                                   for d in dirs)
    manifest = json.loads((dirs[0] / "manifest.json").read_text())
    test_file = world["tmp"] / "dataset/inputs/test_questions.jsonl"
    assert manifest["question_files"] == {"test": {"path": manifest["question_files"]["test"]["path"],
                                                   "sha256": sha256_file(test_file), "questions": 1}}
    assert manifest["query_plans"]["run_id"] == world["test_plans"].name and manifest["git"]["tag"] == "thesis-test-v2"
    assert "experiment 2" in manifest["purpose"]


def test_hybrid_retrieval_refuses_plans_of_another_split(eval_retrieval_world, capsys):
    world = eval_retrieval_world
    code = rev2.main(["--split", "test", "--i-confirm-config-frozen", "--plans-run", str(world["plans"]),
                      "--vectors-manifest", str(world["vectors_manifest"]), "--passages", str(world["corpus"]),
                      "--bm25-dir", str(world["v1"]), "--output-root", str(world["tmp"] / "o")],
                     query_encoder_factory=lambda spec: FakeQueryEncoder(spec, log=[]),
                     cross_encoder_factory=lambda spec: FakeCrossEncoder(spec, log=[]))
    assert code == 2 and "planned the 'pilot' split, not 'test'" in capsys.readouterr().err


# --------------------------------------------------------------------------- copying the selected variant

@pytest.fixture
def copy_world(tmp_path, monkeypatch):
    built = world_lib.build(tmp_path, monkeypatch)
    inputs_dir = tmp_path / "dataset/inputs"
    world_lib.write_jsonl(inputs_dir / "test_questions.jsonl", EVAL_QUESTIONS)
    passages_sha = sha256_file(built["passages"])
    source = tmp_path / "outside" / f"{world_lib.CORPUS_VERSION}__hybrid-v2-kc30-noorig-concept_k10"
    world_lib.write_jsonl(source / "test.jsonl", [
        {"id": q["id"], "passages": [{"passage_id": pid, "rank": r, "score": 1.0 - r / 100}
                                     for r, pid in enumerate(world_lib.top10(i, 5), 1)]}
        for i, q in enumerate(EVAL_QUESTIONS)])
    manifest = {"variant": {"name": "kc30-noorig-concept", "k_c": 30}, "corpus_passages_sha256": passages_sha,
                "records": {"path": "test.jsonl", "sha256": sha256_file(source / "test.jsonl")},
                "question_files": {"test": {"path": "x", "sha256": sha256_file(inputs_dir / "test_questions.jsonl"),
                                            "questions": 2}},
                "git": {"tag": "thesis-test-v2", "dirty": False}}
    (source / "manifest.json").write_text(json.dumps(manifest))
    return {**built, "source": source, "manifest": manifest}


def _copy(world, *extra) -> int:
    return csr.main(["--split", "test", "--from", str(world["source"].parent), "--passages", str(world["passages"]),
                     "--retrieval-root", str(world["retrieval_root"]), *extra])


def test_the_selected_variant_is_copied_byte_for_byte_and_once(copy_world, capsys):
    assert _copy(copy_world) == 0
    target = copy_world["retrieval_root"] / f"{world_lib.CORPUS_VERSION}__hybrid-v2-kc30-noorig-concept_k10__test"
    assert sorted(p.name for p in target.iterdir()) == ["manifest.json", "test.jsonl"]
    for name in ("manifest.json", "test.jsonl"):
        assert (target / name).read_bytes() == (copy_world["source"] / name).read_bytes()
    assert relevance.evaluation_retrieval_dirs(world_lib.CORPUS_VERSION, "test", copy_world["retrieval_root"])[
        "kc30-noorig-concept"] == target
    assert _copy(copy_world) == 2 and "written once" in capsys.readouterr().err


@pytest.mark.parametrize("change, message", [
    (lambda s, m: (s / "extra.json").write_text("{}"), "not manifest.json and test.jsonl only"),
    (lambda s, m: m.update(variant={"name": "kc30-orig-max"}), "not the variant"),
    (lambda s, m: m.update(records={"path": "test.jsonl", "sha256": "0" * 64}), "does not match its manifest"),
    (lambda s, m: m["question_files"]["test"].update(sha256="0" * 64), "current test question file"),
    (lambda s, m: m.update(corpus_passages_sha256="0" * 64), "another passage file"),
    (lambda s, m: m.update(git={"tag": None, "dirty": False}), "at a git tag"),
    (lambda s, m: m.update(git={"tag": "t", "dirty": True}), "clean working tree"),
])
def test_the_copy_refuses_a_source_that_is_not_the_selected_retrieval_of_this_split(copy_world, capsys, change,
                                                                                      message):
    manifest = json.loads(json.dumps(copy_world["manifest"]))
    change(copy_world["source"], manifest)
    (copy_world["source"] / "manifest.json").write_text(json.dumps(manifest))
    assert _copy(copy_world) == 2 and message in capsys.readouterr().err
    assert not copy_world["retrieval_root"].joinpath(
        f"{world_lib.CORPUS_VERSION}__hybrid-v2-kc30-noorig-concept_k10__test").exists()


def test_the_copy_only_takes_evaluation_splits(copy_world):
    with pytest.raises(SystemExit):
        csr.main(["--split", "pilot", "--from", str(copy_world["source"].parent)])


# --------------------------------------------------------------------------- relevance judge and scores

@pytest.fixture
def eval_judge_world(copy_world, monkeypatch):
    world = copy_world
    assert _copy(world) == 0
    world_lib.write_jsonl(world["bm25_dir"] / "test.jsonl", [
        {"id": q["id"], "passages": [{"passage_id": pid, "rank": r, "score": 10.0 - r}
                                     for r, pid in enumerate(world_lib.top10(i, 0), 1)]}
        for i, q in enumerate(EVAL_QUESTIONS)])
    world_lib.write_jsonl(world["dataset"] / "evaluator_only/test_answers.jsonl",
                          [{"id": qid, "answer_idx": letter} for qid, letter in EVAL_GOLD.items()])
    monkeypatch.setattr(data, "DATASET_DIR", world["dataset"])
    monkeypatch.setattr(jrr, "git_info", tagged_git())
    return world


def _judge_eval(world, *extra) -> tuple[int, FakeClient]:
    client = FakeClient(world_lib.responder())
    code = jrr.main(world_lib.judge_args(world, "--split", "test", "--i-confirm-config-frozen", *extra, cap="30"),
                    client_factory=lambda: client)
    return code, client


def test_the_relevance_judge_labels_the_union_of_the_two_retrievals_once(eval_judge_world):
    world = eval_judge_world
    code, client = _judge_eval(world)
    assert code == 0
    [run_dir] = list(world["out_root"].iterdir())
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert list(manifest["inputs"]["retrievals"]) == ["bm25", "kc30-noorig-concept"]
    assert manifest["split"] == "test" and "experiment 2" in manifest["purpose"]
    expected = sorted({(q["id"], pid) for i, q in enumerate(EVAL_QUESTIONS)
                       for j in (0, 5) for pid in world_lib.top10(i, j)})
    pairs = json.loads((run_dir / "pairs.json").read_text())
    assert sorted((p["question_id"], p["passage_id"]) for p in pairs["pairs"]) == expected
    assert "top 10 of the 2 retrievals" in pairs["order"] and len(client.requests) == len(expected)
    committed = "".join(p.read_text() for p in run_dir.rglob("*.json"))
    assert world_lib.REASON_MARKER not in committed and world_lib.PASSAGE_MARKER not in committed


def test_scores_of_an_evaluation_split_compare_the_two_retrievals_and_hold_aggregates_only(eval_judge_world,
                                                                                           monkeypatch):
    world = eval_judge_world
    assert _judge_eval(world)[0] == 0
    [run_dir] = list(world["out_root"].iterdir())
    calls, real = [], score_run.load_gold
    monkeypatch.setattr(score_run, "load_gold", lambda split, dataset_dir: calls.append((split, dataset_dir))
                        or real(split, dataset_dir))
    result = sr.score(run_dir, boot=200, seed=1)
    assert calls == [("test", world["dataset"])]
    assert list(result["results"]) == ["bm25", "kc30-noorig-concept"] and "selection" not in result
    assert list(result["paired_differences_from_bm25"]) == ["kc30-noorig-concept"]
    assert result["split"] == "test" and "(2 retrievals)" in result["definitions"]["ndcg_at_10"]
    text = json.dumps(result)
    assert not any(qid in text for qid in EVAL_GOLD) and "answer_idx" not in text
    _, _, question_ids, _, values = sr.question_table(run_dir)
    assert question_ids == [q["id"] for q in EVAL_QUESTIONS]
    for name in ("bm25", "kc30-noorig-concept"):
        for metric in sr.METRICS:
            assert result["results"][name][metric]["estimate"] == pytest.approx(
                sum(float(v) for v in values[name][metric]) / len(question_ids))


def test_an_evaluation_judge_run_must_cover_exactly_the_two_retrievals(eval_judge_world):
    world = eval_judge_world
    assert _judge_eval(world)[0] == 0
    [run_dir] = list(world["out_root"].iterdir())
    manifest = json.loads((run_dir / "manifest.json").read_text())
    manifest["inputs"]["retrievals"]["kc30-orig-max"] = manifest["inputs"]["retrievals"]["bm25"]
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="covers other retrievals"):
        sr.score(run_dir, boot=10, seed=1)


def test_new_sources_never_mention_evaluator_only():
    sources = [ROOT / "scripts/copy_selected_retrieval.py", ROOT / "scripts/run_with_model_check.py",
               ROOT / "src/experiment/guards.py"]
    assert all(p.is_file() for p in sources)
    assert [str(p.relative_to(ROOT)) for p in sources if "evaluator_only" in p.read_text()] == []
