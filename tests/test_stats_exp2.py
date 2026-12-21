"""Experiment 2 statistics (scripts/stats_exp2.py) on fake runs, judge runs and relevance judgments (offline)."""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

import pytest

import score_retrieval
import stats_exp2
import stats_test
from evidence import relevance
from experiment import inputs as data
from experiment.records import sha256_file
from tests.test_ext_judge_stats import both_stats, held_out_runs  # noqa: F401  (fixtures)
from tests.test_c1_condition import fake_data, _write_jsonl  # noqa: F401  (fixture)
from tests.test_ext_split import ext_data  # noqa: F401  (fixture)
from tests.test_judge import GOLD_SENTINEL

ROOT = Path(__file__).resolve().parents[1]
LABELS = ("mechanism", "topical", "irrelevant")
OPTIONS = ([], ["A"], ["B"], ["C", "A"])
BOOT = 20


@pytest.fixture
def ten_passages(ext_data):  # noqa: F811
    """A top 10 for the extension questions too, and BM25 manifests that name the corpus (before any run)."""
    _write_jsonl(ext_data / "retrieval_ext/test_ext.jsonl",
                 [{"id": f"e{i}", "passages": [{"passage_id": f"Book:{i:06d}{j}", "rank": j + 1, "score": 1.0}
                                               for j in range(10)]} for i in range(3)])
    corpus_sha = sha256_file(data.CORPUS_PASSAGES)
    for directory in (ext_data / "retrieval", ext_data / "retrieval_ext"):
        (directory / "manifest.json").write_text(json.dumps({"corpus_passages_sha256": corpus_sha}))
    return ext_data


def _plans(root: Path, split: str, question_ids: list[str]) -> Path:
    run = root / f"plans_{split}"
    (run / "plans").mkdir(parents=True)
    (run / "calls").mkdir()
    (run / "manifest.json").write_text(json.dumps({
        "split": split, "question_ids": question_ids,
        "inputs": {"questions": {"sha256": sha256_file(data.question_file(split))}}}))
    (run / "complete.json").write_text("{}")
    for i, qid in enumerate(question_ids):
        valid = i != len(question_ids) - 1  # the last question keeps BM25
        (run / "plans" / f"{qid}.json").write_text(json.dumps({
            "run_id": run.name, "question_id": qid, "valid": valid, "invalid_reason": None if valid else "x",
            "output": {"tested_concept": "a concept", "queries": ["a query"]},
            "diagnostics": {"singles_out_option": i == 0}}))
        (run / "calls" / f"{i:04d}.json").write_text(json.dumps({"api_ok": True, "model_returned": "gpt-6.2-sol",
                                                                  "cost_usd": 0.001}))
    return run


def _selected(root: Path, split: str, plans: Path, same: bool) -> Path:
    """kc30-noorig-concept of the split: the BM25 file itself (``same``) or the same passages in another order."""
    target = root / "retrieval" / relevance.selected_dir_name("medqa-textbooks-en-v1", split, 10)
    target.mkdir(parents=True)
    source = data.retrieval_dir(split) / f"{split}.jsonl"
    if same:
        shutil.copyfile(source, target / f"{split}.jsonl")
    else:
        rows = [json.loads(line) for line in source.read_text().splitlines()]
        for row in rows:
            ids = [p["passage_id"] for p in sorted(row["passages"], key=lambda p: p["rank"])][::-1]
            row["passages"] = [{"passage_id": pid, "rank": r + 1, "score": 0.5} for r, pid in enumerate(ids)]
        _write_jsonl(target / f"{split}.jsonl", rows)
    (target / "manifest.json").write_text(json.dumps({
        "corpus_passages_sha256": sha256_file(data.CORPUS_PASSAGES), "query_plans": {"run_id": plans.name},
        "counts": {"fallback": 1}}))
    return target


def _relevance(root: Path, split: str, selected: Path) -> Path:
    run = root / f"relevance_{split}"
    question_ids = [q.id for q in data.load_questions(data.question_file(split))]
    dirs = {relevance.BASELINE: data.retrieval_dir(split), relevance.SELECTED_VARIANT: selected}
    retrievals = [relevance.load_retrieval(name, d, split, question_ids, 10) for name, d in dirs.items()]
    pairs = relevance.judge_pairs(retrievals)
    (run / "judgments").mkdir(parents=True)
    (run / "manifest.json").write_text(json.dumps({
        "run_id": run.name, "split": split,
        "inputs": {"questions": {"sha256": sha256_file(data.question_file(split))},
                   "retrievals": {r.name: {"dir": str(r.directory), "records_sha256": r.records_sha256}
                                  for r in retrievals}}}))
    (run / "pairs.json").write_text(json.dumps({"pairs": [{"question_id": q, "passage_id": p} for q, p in pairs]}))
    rng = random.Random(len(pairs))
    for i, (qid, pid) in enumerate(pairs):
        label, options = LABELS[rng.randrange(3)], OPTIONS[rng.randrange(4)]
        (run / "judgments" / f"{i:04d}.json").write_text(json.dumps({
            "api_ok": True, "question_id": qid, "passage_id": pid, "valid": i % 7 != 3, "repeated_letter": False,
            "counted_as": {"label": label if i % 7 != 3 else "irrelevant",
                           "supports_options": options if i % 7 != 3 else []},
            "cost_usd": 0.01, "model_returned": "gpt-6.2-astra"}))
    return run


@pytest.fixture
def exp2(ten_passages, both_stats):  # noqa: F811
    root = both_stats["root"]
    out = {"root": root, "judge_dir": both_stats["judge_dir"],
           "stats": {s: both_stats[s] for s in ("test", "test_ext")}}
    for split in ("test", "test_ext"):
        question_ids = [q.id for q in data.load_questions(data.question_file(split))]
        out[f"plans_{split}"] = _plans(root, split, question_ids)
    return out


def _inputs(exp2, same=True, v2=None):
    for split in ("test", "test_ext"):
        selected = _selected(exp2["root"], split, exp2[f"plans_{split}"], same)
        exp2[f"relevance_{split}"] = _relevance(exp2["root"], split, selected)
    v2 = v2 or exp2["stats"]
    return [*(f"--bm25={s}={exp2['stats'][s]}" for s in ("test", "test_ext")),
            *(f"--v2={s}={v2[s]}" for s in ("test", "test_ext")),
            *(f"--relevance={s}={exp2[f'relevance_{s}']}" for s in ("test", "test_ext")),
            *(f"--plans={s}={exp2[f'plans_{s}']}" for s in ("test", "test_ext")),
            "--judge-dir", str(exp2["judge_dir"]), "--boot", str(BOOT)]


def _run(exp2, *extra, **kwargs):
    out = exp2["root"] / "exp2"
    code = stats_exp2.main([*_inputs(exp2, **kwargs), "--out-dir", str(out), *extra])
    return code, out


def _differences(node, path=()):
    """Every (path, entry) of a v2 - bm25 difference, and the McNemar discordant counts."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "v2 - bm25":
                yield path + (key,), value
            else:
                yield from _differences(value, path + (key,))


# --------------------------------------------------------------------------- identity

def test_the_same_results_on_both_sides_give_differences_of_zero(exp2):
    code, out = _run(exp2)
    assert code == 0
    stats = json.loads((out / "stats_exp2.json").read_text())
    assert list(stats["views"]) == ["combined", "test", "test_ext"]
    assert [stats["views"][v]["questions"] for v in stats["views"]] == [6, 3, 3]
    found = list(_differences(stats["views"]))
    metrics = {path[2] for path, _ in found if path[1] == "metrics"}
    assert set(stats_exp2.METRICS) <= metrics and set(score_retrieval.METRICS) <= {
        path[2] for path, _ in found if path[1] == "retrieval"}
    for path, entry in found:
        if entry["estimate"] is None:
            continue
        assert entry["estimate"] == 0, path
        assert entry["ci95"]["low"] == entry["ci95"]["high"] == 0, path
        assert entry["ci95"]["replicates"] > 0, path
    for view in stats["views"].values():
        for cond, table in view["mcnemar"].items():
            assert table["only_first_correct"] == table["only_second_correct"] == 0
            assert table["p_value_exact_two_sided"] == 1.0
        sp, diag = view["support_path"], view["diagnostic_by_correctness"]
        assert sp["bm25"] == sp["v2"] and diag["bm25"] == diag["v2"]
        r = view["retrieval"]
        assert r["questions_with_a_mechanism_passage"]["bm25"] == r["questions_with_a_mechanism_passage"]["v2"]
        assert view["descriptive"]["shared_passages_in_top_10"]["distribution"]["10"] == view["questions"]
        assert view["descriptive"]["questions_without_a_valid_plan"] == len(view["splits"])
        assert view["descriptive"]["plans_singling_out_an_option"] == len(view["splits"])
    primary = stats["views"]["combined"]["metrics"]["relation_strict"]["C3"]
    assert primary["bm25"] == primary["v2"] and primary["bm25"]["estimate"] is not None
    costs = stats["costs_usd"]["combined"]
    assert costs["BM25: total"] == costs["v2: total"] > 0
    assert costs["v2: query planning"] == 0.006 and costs["relevance judge (both retrievals)"] > 0


def test_each_side_reproduces_the_bootstrap_of_stats_test(exp2):
    """One draw per replicate, as stats_test.bootstrap: each side of a split view equals its recorded stats.json."""
    code, out = _run(exp2)
    assert code == 0
    stats = json.loads((out / "stats_exp2.json").read_text())
    for split in ("test", "test_ext"):
        recorded = json.loads((exp2["stats"][split] / "stats.json").read_text())["bootstrap"]["metrics"]
        view = stats["views"][split]["metrics"]
        checked = 0
        for metric, (source, _) in stats_exp2.METRICS.items():
            for cond, entry in view.get(metric, {}).items():
                if source in recorded and cond in recorded[source]:
                    assert entry["bm25"] == recorded[source][cond], (split, metric, cond)
                    checked += 1
        assert checked >= 20


def test_the_retrieval_view_of_a_split_equals_score_retrieval(exp2, monkeypatch):
    monkeypatch.setattr(stats_exp2, "check_split", lambda *args: None)  # v2 ranks the passages differently here
    code, out = _run(exp2, same=False)
    assert code == 0
    stats = json.loads((out / "stats_exp2.json").read_text())
    for split in ("test", "test_ext"):
        scored = score_retrieval.score(exp2[f"relevance_{split}"], boot=BOOT, seed=stats_exp2.SEED)
        view = stats["views"][split]["retrieval"]
        for metric in score_retrieval.METRICS:
            assert view[metric]["bm25"]["estimate"] == scored["results"]["bm25"][metric]["estimate"]
            assert view[metric]["bm25"]["ci95"] == scored["results"]["bm25"][metric]["ci95"]
            selected = scored["results"][relevance.SELECTED_VARIANT][metric]
            assert (view[metric]["v2"]["estimate"], view[metric]["v2"]["ci95"]) == (selected["estimate"],
                                                                                    selected["ci95"])
            diff = scored["paired_differences_from_bm25"][relevance.SELECTED_VARIANT][metric]
            assert view[metric]["v2 - bm25"] == diff


# --------------------------------------------------------------------------- checks

def test_a_v2_side_whose_e_q_is_not_kc30_is_refused(exp2, capsys):
    """The same runs on both sides, but kc30-noorig-concept ranks other passages first: the v2 runs did not use it."""
    with pytest.raises(SystemExit) as exc:
        _run(exp2, same=False)
    assert exc.value.code == 2
    assert "the E_q of the v2 C1 run is not kc30-noorig-concept" in capsys.readouterr().err


def test_sides_with_other_settings_or_questions_are_refused(exp2, capsys, monkeypatch):
    real = stats_exp2.load_side

    def changed(stats_dir, split, judge_dir):
        side = real(stats_dir, split, judge_dir)
        if stats_dir == exp2["root"] / "v2" / split:
            side["settings"]["C2"] = {**side["settings"]["C2"], "model_config": {"model": "other"}}
        return side

    v2 = {s: exp2["root"] / "v2" / s for s in ("test", "test_ext")}
    for split, path in v2.items():
        shutil.copytree(exp2["stats"][split], path)
    monkeypatch.setattr(stats_exp2, "load_side", changed)
    with pytest.raises(SystemExit):
        _run(exp2, v2=v2)
    assert "test: the two sides were not run with the same settings: C2" in capsys.readouterr().err


@pytest.mark.parametrize("option", ["--bm25", "--v2", "--relevance", "--plans"])
def test_every_input_is_needed_once_for_each_split(exp2, option, capsys):
    args = [a for a in _inputs(exp2) if not a.startswith(f"{option}=test_ext=")]
    with pytest.raises(SystemExit):
        stats_exp2.main([*args, "--out-dir", str(exp2["root"] / "x")])
    assert f"{option}: give test=DIR and test_ext=DIR once each" in capsys.readouterr().err


# --------------------------------------------------------------------------- the paired bootstrap

def test_paired_bootstrap_on_known_tallies():
    questions = [f"q{i}" for i in range(8)]
    bm25 = {"C3": {"relation_strict": {q: [float(i % 2), 1.0] for i, q in enumerate(questions)}}}
    v2 = {"C3": {"relation_strict": {q: [1.0, 1.0] for q in questions}}}
    tallies = {"bm25": {c: dict(bm25.get(c, {})) for c in stats_exp2.ORDER},
               "v2": {c: dict(v2.get(c, {})) for c in stats_exp2.ORDER}}
    result = stats_exp2.paired_bootstrap(tallies, questions, 200, 7)["relation_strict"]["C3"]
    assert result["bm25"]["estimate"] == 0.5 and result["v2"]["estimate"] == 1.0
    assert result["v2 - bm25"]["estimate"] == 0.5
    assert 0 < result["v2 - bm25"]["ci95"]["low"] <= 0.5 <= result["v2 - bm25"]["ci95"]["high"] <= 1
    # each side alone is stats_test.bootstrap with the same seed
    alone = stats_test.bootstrap({c: tallies["bm25"][c] for c in stats_test.ORDER}, questions, 200, 7)
    assert alone["metrics"]["relation_strict"]["C3"]["ci95"] == result["bm25"]["ci95"]


def test_mcnemar_orientation_is_bm25_first():
    table = stats_exp2.mcnemar_exact([True, True, False, False], [True, False, False, False])
    assert (table["only_first_correct"], table["only_second_correct"]) == (1, 0)


# --------------------------------------------------------------------------- output

def test_only_aggregates_are_written(exp2):
    code, out = _run(exp2)
    assert code == 0
    assert sorted(p.name for p in out.iterdir()) == ["report_exp2.md", "stats_exp2.json"]
    question_ids = [q.id for s in ("test", "test_ext") for q in data.load_questions(data.question_file(s))]
    for path in out.iterdir():
        text = path.read_text()
        assert GOLD_SENTINEL not in text and '"gold"' not in text
        for qid in question_ids:
            assert f'"{qid}"' not in text and f"| {qid} |" not in text
    report = (out / "report_exp2.md").read_text()
    for section in ("## Primary comparison", "## Secondary metrics (exploratory)", "## Accuracy: exact McNemar",
                    "## Support-path grounding", "## Retrieval quality", "## Diagnostic: correctly and incorrectly",
                    "## Descriptive statistics", "## Cost (USD)", "## Model ids named by the responses"):
        assert section in report
    assert "| combined (6 questions) **(primary)** |" in report


def test_the_output_is_reproducible(exp2):
    code, out = _run(exp2)
    first = {p.name: p.read_bytes() for p in out.iterdir()}
    assert code == 0 and stats_exp2.main([*_inputs_again(exp2), "--out-dir", str(out)]) == 0
    assert {p.name: p.read_bytes() for p in out.iterdir()} == first


def _inputs_again(exp2):
    return [*(f"--bm25={s}={exp2['stats'][s]}" for s in ("test", "test_ext")),
            *(f"--v2={s}={exp2['stats'][s]}" for s in ("test", "test_ext")),
            *(f"--relevance={s}={exp2[f'relevance_{s}']}" for s in ("test", "test_ext")),
            *(f"--plans={s}={exp2[f'plans_{s}']}" for s in ("test", "test_ext")),
            "--judge-dir", str(exp2["judge_dir"]), "--boot", str(BOOT)]


def test_the_script_never_mentions_evaluator_only():
    assert "evaluator_only" not in (ROOT / "scripts/stats_exp2.py").read_text()
