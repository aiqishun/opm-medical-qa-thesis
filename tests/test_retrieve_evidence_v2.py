"""Retrieval v2, step 3 (hybrid retrieval, RRF, Cross-Encoder reranking, score cache), with fake models only."""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
from array import array
from fractions import Fraction
from pathlib import Path

import pytest

import encode_corpus_medcpt as enc
import retrieve_evidence as v1_script
import retrieve_evidence_v2 as rev2
from evidence import hybrid, medcpt
from evidence.bm25 import BM25Index, tokenize
from evidence.hybrid import Channel, Plan, QuestionChannels, ScoreCache, Variant
from experiment import inputs as data
from experiment.records import sha256_file, sha256_text

ROOT = Path(__file__).resolve().parents[1]
SECRET = "SECRETPASSAGETEXT"
DIM = 8
BOOKS = ["Anatomy_Gray", "InternalMed_Harrison"]
VOCAB = ["aortic", "stenosis", "murmur", "syncope", "valve", "calcification", "hypertrophy", "angina",
         "pericarditis", "friction", "rub", "effusion", "tamponade", "digoxin", "amiodarone", "verapamil",
         "fibrillation", "atrial", "rate", "rhythm", "potassium", "hyperkalemia", "peaked", "waves"]
QUESTIONS = [
    {"id": "p0", "question": "Exertional syncope and a harsh murmur with valve calcification. Most likely diagnosis?",
     "options": {"A": "Aortic stenosis", "B": "Atrial fibrillation", "C": "Pericarditis", "D": "Hyperkalemia"}},
    {"id": "p1", "question": "Palpitations with an irregular rhythm and a rapid rate. Best drug?",
     "options": {"A": "Digoxin", "B": "Amiodarone", "C": "Verapamil", "D": "Potassium"}},
    {"id": "p2", "question": "Pleuritic pain with a friction rub. Expected finding?",
     "options": {"A": "Effusion", "B": "Tamponade", "C": "Peaked waves", "D": "Angina"}},
]
PLANS = {
    "p0": {"tested_concept": "Aortic valve calcification and outflow obstruction",
           "queries": ["aortic stenosis murmur syncope", "valve calcification hypertrophy"]},
    "p1": {"tested_concept": "Rate control in atrial fibrillation",
           "queries": ["atrial fibrillation rate control", "digoxin amiodarone verapamil potassium",
                       "irregular rhythm rate"]},
}
TEST_MARKER = "TEST-SPLIT-QUESTION-NEVER-READ"
NO_COPIES = range(1000)  # every passage is its own first copy


def words(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def bag(text: str) -> list[float]:
    vector = [0.0] * DIM
    for word in words(text):
        vector[int(hashlib.sha256(word.encode()).hexdigest(), 16) % DIM] += 1.0
    return vector


class FakeArticleEncoder:
    dim = DIM

    def __init__(self, spec, device=None):
        self.spec, self.device = spec, device or "mps"

    def encode(self, inputs):
        return [bag(f"{book} {text}") for book, text in inputs]

    def provenance(self):
        return {"repo": self.spec.repo, "revision": self.spec.revision, "device": self.device, "fake": True}


class FakeQueryEncoder:
    dim = DIM

    def __init__(self, spec, device=None, log=None):
        self.spec, self.device, self.log = spec, device or "mps", log if log is not None else []

    def encode(self, texts):
        assert all(isinstance(t, str) for t in texts)
        self.log.append(list(texts))
        return [bag(t) for t in texts]

    def tokenizer(self, texts, truncation):
        assert truncation is False
        return {"input_ids": [t.split() * (30 if "digoxin" in t else 1) for t in texts]}

    def provenance(self):
        return {"repo": self.spec.repo, "revision": self.spec.revision, "device": self.device, "fake": True}


def fake_cross_score(query: str, passage: str) -> float:
    return float(len(set(words(query)) & set(words(passage))))


def distinct_cross_score(query: str, passage: str) -> float:
    """As fake_cross_score, plus a fraction that differs between passage texts, so different contents never tie."""
    return fake_cross_score(query, passage) + int(hashlib.sha256(passage.encode()).hexdigest()[:6], 16) % 997 / 1000


class FakeCrossEncoder:
    def __init__(self, spec, device=None, log=None, crash_at_batch=None, distinct=False):
        self.spec, self.device = spec, device or "mps"
        self.log = log if log is not None else []
        self.crash_at_batch, self.calls = crash_at_batch, 0
        self.function = distinct_cross_score if distinct else fake_cross_score

    def score(self, pairs):
        self.calls += 1
        if self.calls == self.crash_at_batch:
            raise RuntimeError("interrupted")
        self.log.append(list(pairs))
        return [self.function(q, p) for q, p in pairs]

    def pair_lengths(self, pairs):
        return [len(q.split()) + len(p.split()) * 20 for q, p in pairs]

    def provenance(self):
        return {"repo": self.spec.repo, "revision": self.spec.revision, "device": self.device, "fake": True}


def _fake_git(dirty=False):
    return lambda root: {"commit": "f" * 40, "short": "fffffff", "branch": "b", "tag": None, "dirty": dirty,
                         "modified_tracked": [], "untracked_code_files": ["src/x.py"] if dirty else []}


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _passage_text(i: int) -> str:
    return " ".join([SECRET, *(VOCAB[(i * 7 + j * 3) % len(VOCAB)] for j in range(6)), "passage", str(i)])


@pytest.fixture
def world(tmp_path, monkeypatch):
    return _make_world(tmp_path, monkeypatch)


@pytest.fixture
def world_copies(tmp_path, monkeypatch):
    """Passages 20-39 are copies of passages 0-19: the same book (by parity) and the same text."""
    return _make_world(tmp_path, monkeypatch, copies=True)


def _make_world(tmp_path, monkeypatch, copies=False):
    corpus = tmp_path / "corpus/passages.jsonl"
    _write_jsonl(corpus, [{"id": f"{BOOKS[i % 2]}:{i:06d}", "book": BOOKS[i % 2], "index": i,
                           "text": _passage_text(i - 20 if copies and i >= 20 else i)} for i in range(40)])
    (corpus.parent / "manifest.json").write_text(json.dumps({"corpus_version": "fake-v1",
                                                             "passages_sha256": sha256_file(corpus)}))
    dataset = tmp_path / "dataset"
    _write_jsonl(dataset / "inputs/pilot_questions.jsonl", QUESTIONS)
    _write_jsonl(dataset / "inputs/test_questions.jsonl",
                 [{"id": "t0", "question": TEST_MARKER, "options": {"A": "a", "B": "b", "C": "c", "D": "d"}}])
    (dataset / "manifest.json").write_text("{}")
    monkeypatch.setattr(data, "INPUTS_DIR", dataset / "inputs")

    v1_dir = tmp_path / "v1"  # the v1 E_q, made by the v1 script itself
    monkeypatch.setattr(sys, "argv", ["retrieve_evidence.py", "--dataset", str(dataset), "--corpus",
                                      str(corpus.parent), "--output", str(v1_dir), "--k", "2"])
    v1_script.main()

    monkeypatch.setattr(enc, "git_info", _fake_git())
    assert enc.main(["--all", "--allow-dirty", "--passages", str(corpus), "--vectors-root", str(tmp_path / "vectors"),
                     "--records-dir", str(tmp_path / "encodings")], encoder_factory=FakeArticleEncoder) == 0
    [vectors_manifest] = list((tmp_path / "encodings").glob("*/manifest.json"))

    plans = tmp_path / "plans/20261209T000000Z_plan_pilot_fake"
    pilot = dataset / "inputs/pilot_questions.jsonl"
    (plans / "plans").mkdir(parents=True)
    (plans / "manifest.json").write_text(json.dumps({
        "split": "pilot", "question_ids": [q["id"] for q in QUESTIONS],
        "inputs": {"questions": {"path": "x", "sha256": sha256_file(pilot)}}}))
    (plans / "complete.json").write_text("{}")
    for qid, output in [*PLANS.items(), ("p2", {"tested_concept": "x", "queries": ["a " * 40, "b"]})]:
        (plans / "plans" / f"{qid}.json").write_text(json.dumps({
            "run_id": plans.name, "question_id": qid, "valid": qid != "p2",
            "invalid_reason": None if qid != "p2" else "query_word_limit", "output": output}))

    config = json.loads(hybrid.CONFIG_PATH.read_text())
    config.update({"k_c": [3, 5, 8], "top_k": 2})
    config_path = tmp_path / "hybrid.json"
    config_path.write_text(json.dumps(config))
    monkeypatch.setattr(rev2, "HYBRID_CONFIG", config_path)
    monkeypatch.setattr(rev2, "git_info", _fake_git())
    return {"tmp": tmp_path, "corpus": corpus, "v1": v1_dir, "vectors_manifest": vectors_manifest, "plans": plans,
            "pilot": pilot, "config": config}


def _run(world, out="out", cache="cache", *extra, cross_options=None, logs=None):
    logs = logs if logs is not None else {"query": [], "cross": []}
    code = rev2.main(["--plans-run", str(world["plans"]), "--vectors-manifest", str(world["vectors_manifest"]),
                      "--passages", str(world["corpus"]), "--bm25-dir", str(world["v1"]),
                      "--output-root", str(world["tmp"] / out), "--cache-dir", str(world["tmp"] / cache), *extra],
                     query_encoder_factory=lambda spec: FakeQueryEncoder(spec, log=logs["query"]),
                     cross_encoder_factory=lambda spec: FakeCrossEncoder(spec, log=logs["cross"],
                                                                         **(cross_options or {})))
    return code, logs


def _outputs(world, out="out") -> dict[str, Path]:
    return {p.name: p for p in sorted((world["tmp"] / out).iterdir())}


def _records(path: Path) -> list[dict]:
    return [json.loads(line) for line in (path / "pilot.jsonl").read_text().splitlines()]


# --------------------------------------------------------------------------- configuration

def test_config_is_the_preregistered_grid():
    config = hybrid.load_config()
    assert (config["rrf_k"], config["k_c"], config["top_k"], config["bm25"]) == (60, [30, 50, 100], 10,
                                                                                {"k1": 1.5, "b": 0.75})
    assert config["cross_encoder_passage_format"] == "{book}. {text}"
    assert [v.name for v in hybrid.variants(config)] == [
        f"kc{k}-{o}-{s}" for k in (30, 50, 100) for o in ("orig", "noorig") for s in ("max", "concept")]


def test_original_query_is_the_v1_query():
    for row in QUESTIONS:
        question = data.Question(row["id"], row["question"], row["options"])
        assert rev2.original_query(question) == v1_script.build_query(row)


def test_modules_import_without_torch():
    code = ("import sys; sys.path[:0] = ['src', 'scripts']; import evidence.hybrid, evidence.rerank, "
            "retrieve_evidence_v2; print('torch' in sys.modules or 'transformers' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_score_cache_is_gitignored():
    path = "data/corpus/medqa-textbooks-en-v1/medcpt/cross_scores/0123456789abcdef.jsonl"
    assert subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT).returncode == 0


# --------------------------------------------------------------------------- fusion and reranking

def test_rrf_is_exact_and_ties_go_to_the_lower_position():
    channels = [Channel("a", ((5, 9.0), (2, 8.0), (7, 7.0))), Channel("b", ((7, 1.0), (5, 0.9), (2, 0.8))),
                Channel("c", ((2, 3.0), (7, 2.0), (5, 1.0)))]
    fused = hybrid.rrf_scores(channels, 3, 60)
    assert fused[5] == fused[2] == fused[7] == Fraction(1, 61) + Fraction(1, 62) + Fraction(1, 63)
    ranked, skipped = hybrid.rerank(fused, lambda position: 1.0, 3, NO_COPIES)
    assert [p for p, _ in ranked] == [2, 5, 7] and skipped == []
    assert hybrid.rrf_scores(channels, 1, 60) == {5: Fraction(1, 61), 7: Fraction(1, 61), 2: Fraction(1, 61)}
    assert hybrid.channel_ranks(channels, 2) == {5: {"a": 1, "b": 2}, 2: {"a": 2, "c": 1}, 7: {"b": 1, "c": 2}}


def test_rerank_orders_by_score_then_rrf_then_position():
    fused = {4: Fraction(1, 61), 9: Fraction(1, 61), 2: Fraction(1, 62), 3: Fraction(1, 70)}
    scores = {4: 0.5, 9: 0.5, 2: 0.5, 3: 0.9}
    assert hybrid.rerank(fused, scores.__getitem__, 3, NO_COPIES) == ([(3, 0.9), (4, 0.5), (9, 0.5)], [])
    with pytest.raises(ValueError, match="non-finite"):
        hybrid.rerank(fused, lambda position: math.nan, 2, NO_COPIES)


def test_vector_index_is_exact_breaks_ties_by_position_and_loads_with_its_sha256(tmp_path):
    index = hybrid.VectorIndex(array("f", [1, 1, 1, 2, 0, 0, 1, 1, 1]), 3)
    query = [1e16, 1.0, -1e16]  # a plain left-to-right sum loses the 1.0
    assert index.inner_products(query) == [1.0, 2e16, 1.0]
    assert index.top_k(query, 3) == [(1, 2e16), (0, 1.0), (2, 1.0)]
    writer = medcpt.VectorWriter(tmp_path / "v.f32", 3)
    writer.write([[0.5, -1.25, 3.0], [7.0, 0.0, -2.0]])
    written = writer.close()
    loaded, digest = hybrid.VectorIndex.load(tmp_path / "v.f32", 3)
    assert (loaded.rows, list(loaded.values), digest) == (2, [0.5, -1.25, 3.0, 7.0, 0.0, -2.0], written["sha256"])
    with pytest.raises(ValueError, match="2 values"):
        loaded.inner_products([1.0, 2.0])


def test_needed_pairs_cover_every_variant_once_in_a_fixed_order():
    plan = Plan("concept text", ("q one", "q two"))
    channels = QuestionChannels(Channel("original:bm25", ((8, 1.0), (3, 0.5))),
                                (Channel("q1:bm25", ((3, 2.0),)), Channel("q1:medcpt", ((1, 0.3),)),
                                 Channel("q2:bm25", ((8, 1.0),)), Channel("q2:medcpt", ((1, 0.1),))))
    other = Plan("q one", ("q one", "q three"))  # a repeated text is scored once per passage
    assert hybrid.needed_pairs([(plan, channels), (other, channels)], NO_COPIES) == [
        (text, p) for text in ("q one", "q two", "concept text") for p in (1, 3, 8)] + [("q three", p) for p in (1, 3, 8)]


def test_hybrid_record_max_and_concept(tmp_path):
    ids = [f"B:{i:06d}" for i in range(6)]
    plan = Plan("the concept", ("first query", "second query"))
    channels = QuestionChannels(Channel("original:bm25", ((0, 9.0), (1, 8.0))),
                                (Channel("q1:bm25", ((2, 1.0), (3, 0.5))), Channel("q1:medcpt", ((3, 0.4), (4, 0.2))),
                                 Channel("q2:bm25", ((5, 1.0),)), Channel("q2:medcpt", ((2, 0.9),))))
    cache = ScoreCache(tmp_path / "c.jsonl", {"s": 1})
    table = {("first query", 0): 0.1, ("second query", 0): 0.2, ("the concept", 0): 5.0,
             ("first query", 1): 0.3, ("second query", 1): 0.0, ("the concept", 1): 0.0,
             ("first query", 2): 2.0, ("second query", 2): 0.1, ("the concept", 2): 1.0,
             ("first query", 3): 0.0, ("second query", 3): 3.0, ("the concept", 3): 1.0,
             ("first query", 4): 0.5, ("second query", 4): 0.5, ("the concept", 4): 4.0,
             ("first query", 5): 1.0, ("second query", 5): 1.0, ("the concept", 5): 1.0}
    cache.add([(sha256_text(text), ids[p], value) for (text, p), value in table.items()])
    record = hybrid.hybrid_record("q", plan, channels, Variant(2, True, "max"), cache, ids, NO_COPIES, 3, 60)
    assert [(p["passage_id"], p["score"]) for p in record["passages"]] == [(ids[3], 3.0), (ids[2], 2.0), (ids[5], 1.0)]
    assert record["candidates"] == 6 and record["passages"][0]["channel_ranks"] == {"q1:bm25": 2, "q1:medcpt": 1}
    assert record["skipped_duplicates"] == []
    concept = hybrid.hybrid_record("q", plan, channels, Variant(2, True, "concept"), cache, ids, NO_COPIES, 3, 60)
    assert [p["passage_id"] for p in concept["passages"]] == [ids[0], ids[4], ids[2]]  # 1.0 ties: 2 has the higher RRF
    dropped = hybrid.hybrid_record("q", plan, channels, Variant(1, False, "concept"), cache, ids, NO_COPIES, 3, 60)
    assert [p["passage_id"] for p in dropped["passages"]] == [ids[2], ids[3], ids[5]]
    assert all("original:bm25" not in p["channel_ranks"] for p in dropped["passages"])


# --------------------------------------------------------------------------- copies of identical passages

def test_content_groups_name_each_group_by_its_first_copy():
    keys = [("A", "x"), ("A", "y"), ("A", "x"), ("B", "x"), ("A", "y"), ("A", "x")]
    assert hybrid.content_groups(keys) == [0, 1, 0, 3, 1, 0]


def test_first_distinct_skips_later_copies_and_fills_from_further_down():
    group = [0, 1, 0, 3, 1, 5]  # 2 is a copy of 0, 4 a copy of 1
    assert hybrid.first_distinct([0, 2, 1, 4, 3, 5], group, 3) == ([0, 1, 3], [(2, 0), (4, 1)])
    assert hybrid.first_distinct([0, 1, 2, 3], group, 2) == ([0, 1], [])  # a copy after the list is full is not met
    with pytest.raises(ValueError, match="before the first copy"):
        hybrid.first_distinct([2, 0, 1, 3], group, 3)
    with pytest.raises(ValueError, match="before the first copy"):
        hybrid.first_distinct([4, 3, 5], group, 2)  # its first copy is not among the candidates at all
    with pytest.raises(ValueError, match="only 2 distinct"):
        hybrid.first_distinct([0, 2, 1, 4], group, 3)


def test_a_copy_takes_its_first_copy_score_and_is_skipped(tmp_path):
    ids = [f"B:{i:06d}" for i in range(6)]
    group = [0, 1, 2, 3, 2, 5]  # 4 is a copy of 2
    plan = Plan("the concept", ("first query",))
    channels = QuestionChannels(Channel("original:bm25", ((2, 5.0), (4, 5.0), (0, 1.0))),
                                (Channel("q1:bm25", ((2, 3.0), (4, 3.0), (1, 2.0))),
                                 Channel("q1:medcpt", ((1, 0.9), (2, 0.5), (4, 0.5)))))
    pairs = hybrid.needed_pairs([(plan, channels)], group)
    assert pairs == [(text, p) for text in ("first query", "the concept") for p in (0, 1, 2)]  # 4 is not scored
    cache = ScoreCache(tmp_path / "c.jsonl", {"s": 1})
    table = {0: 0.1, 1: 0.5, 2: 0.9}
    cache.add([(sha256_text(text), ids[p], table[p]) for text, p in pairs])
    record = hybrid.hybrid_record("q", plan, channels, Variant(3, True, "max"), cache, ids, group, 3, 60)
    assert [(p["passage_id"], p["score"]) for p in record["passages"]] == [(ids[2], 0.9), (ids[1], 0.5), (ids[0], 0.1)]
    assert record["skipped_duplicates"] == [{"passage_id": ids[4], "same_as": ids[2]}]


def test_a_fallback_keeps_the_bm25_ranking_with_one_passage_per_content():
    ids = [f"B:{i:06d}" for i in range(6)]
    original = Channel("original:bm25", ((3, 9.0), (5, 9.0), (1, 4.25), (0, 2.0), (2, 1.0)))  # 5 is a copy of 3
    record = hybrid.fallback_record("q", original, ids, [0, 1, 2, 3, 4, 3], 3, "invalid plan: x")
    assert record == {"id": "q", "source": "bm25-v1-fallback", "fallback_reason": "invalid plan: x",
                      "passages": [{"rank": 1, "passage_id": ids[3], "score": 9.0},
                                   {"rank": 2, "passage_id": ids[1], "score": 4.25},
                                   {"rank": 3, "passage_id": ids[0], "score": 2.0}],
                      "skipped_duplicates": [{"passage_id": ids[5], "same_as": ids[3]}]}
    without = hybrid.fallback_record("q", original, ids, NO_COPIES, 3, "r")
    assert [p["passage_id"] for p in without["passages"]] == [ids[3], ids[5], ids[1]]
    assert without["skipped_duplicates"] == []


# --------------------------------------------------------------------------- score cache

def test_score_cache_round_trip_and_refusals(tmp_path):
    path = tmp_path / "cache" / ScoreCache.file_name({"model": "m"})
    cache = ScoreCache(path, {"model": "m"})
    cache.add([("q1", "B:000001", 0.1 + 0.2), ("q1", "B:000002", -3.5)])
    again = ScoreCache(path, {"model": "m"})
    assert (again.loaded, again.score("q1", "B:000001"), ("q1", "B:000002") in again) == (2, 0.1 + 0.2, True)
    with pytest.raises(ValueError, match="already has a score"):
        again.add([("q1", "B:000001", 0.3)])
    with pytest.raises(ValueError, match="non-finite"):
        again.add([("q2", "B:000001", math.nan)])
    with pytest.raises(ValueError, match="another setting"):
        ScoreCache(path, {"model": "other"})
    with path.open("a") as handle:
        handle.write(json.dumps({"p": "B:000002", "q": "q1", "s": 9.0}) + "\n")
    with pytest.raises(ValueError, match="second, different score"):
        ScoreCache(path, {"model": "m"})
    partial = tmp_path / "partial.jsonl"
    partial.write_text(json.dumps({"setting": {"model": "m"}}) + "\n" + '{"p": "B:0')
    with pytest.raises(ValueError, match="incomplete"):
        ScoreCache(partial, {"model": "m"})


# --------------------------------------------------------------------------- inputs

def test_plan_run_gives_plans_and_fallbacks(world):
    ids = [q["id"] for q in QUESTIONS]
    (world["plans"] / "plans/p1.json").unlink()
    plans, info = hybrid.load_plan_run(world["plans"], ids, sha256_file(world["pilot"]))
    assert plans["p0"] == Plan(PLANS["p0"]["tested_concept"], tuple(PLANS["p0"]["queries"]))
    assert plans["p1"] is None and plans["p2"] is None
    assert info["fallback_questions"] == {"p1": "no plan (API failure)", "p2": "invalid plan: query_word_limit"}
    assert set(info["plan_files_sha256"]) == {"p0", "p2"}


@pytest.mark.parametrize("change, message", [
    (lambda d: (d / "superseded.json").write_text("{}"), "superseded"),
    (lambda d: (d / "complete.json").unlink(), "complete.json"),
    (lambda d: _edit(d / "manifest.json", split="test"), "'test' split"),
    (lambda d: _edit(d / "manifest.json", question_ids=["p0", "p1"]), "other questions"),
    (lambda d: _edit(d / "manifest.json", inputs={"questions": {"sha256": "0" * 64}}), "another version"),
])
def test_plan_run_refusals(world, change, message):
    change(world["plans"])
    with pytest.raises(ValueError, match=message):
        hybrid.load_plan_run(world["plans"], [q["id"] for q in QUESTIONS], sha256_file(world["pilot"]))


def _edit(path: Path, **changes) -> None:
    path.write_text(json.dumps(json.loads(path.read_text()) | changes))


def _load_vectors(world):
    passages = [json.loads(line) for line in world["corpus"].read_text().splitlines()]
    revision = medcpt.load_config()["article_encoder"]["revision"]
    return hybrid.load_vector_run(world["vectors_manifest"], [p["id"] for p in passages],
                                  sha256_file(world["corpus"]), revision)


def test_vector_run_loads_through_its_manifest(world):
    index, info = _load_vectors(world)
    manifest = json.loads(world["vectors_manifest"].read_text())
    assert (index.rows, index.dim, info["vectors_sha256"]) == (40, DIM, manifest["vectors"]["sha256"])


def _tamper_vectors(world):
    path = Path(json.loads(world["vectors_manifest"].read_text())["vectors"]["path"])
    data_ = bytearray(path.read_bytes())
    data_[0] ^= 1
    path.write_bytes(bytes(data_))


def _move_to_incomplete(world):
    manifest = json.loads(world["vectors_manifest"].read_text())
    old = Path(manifest["vectors"]["path"]).parent
    new = old.with_name(old.name + medcpt.INCOMPLETE_SUFFIX)
    shutil.move(old, new)
    manifest["vectors"]["path"] = str(new / "article_vectors.f32")
    manifest["ids_file"]["path"] = str(new / "ids.json")
    world["vectors_manifest"].write_text(json.dumps(manifest))


@pytest.mark.parametrize("change, message", [
    (lambda w: _edit(w["vectors_manifest"], mode="trial"), "trial run"),
    (lambda w: _edit(w["vectors_manifest"], verification={"passed": False}), "did not pass"),
    (lambda w: _edit(w["vectors_manifest"], model={"revision": "0" * 40}), "another Article Encoder revision"),
    (lambda w: _edit(w["vectors_manifest"], corpus={"passages_sha256": "0" * 64}), "another passage file"),
    (_tamper_vectors, "does not match the sha256"),
    (_move_to_incomplete, "incomplete run directory"),
])
def test_vector_run_refusals(world, change, message):
    change(world)
    with pytest.raises(ValueError, match=message):
        _load_vectors(world)


# --------------------------------------------------------------------------- the runner

def test_run_writes_twelve_variants_with_ids_and_scores_only(world, capsys):
    code, logs = _run(world)
    assert code == 0
    outputs = _outputs(world)
    assert list(outputs) == sorted(f"fake-v1__hybrid-v2-kc{k}-{o}-{s}_k2" for k in (3, 5, 8)
                                   for o in ("orig", "noorig") for s in ("max", "concept"))
    v1 = {r["id"]: r for r in _records(world["v1"])}
    for name, path in outputs.items():
        assert sorted(p.name for p in path.iterdir()) == ["manifest.json", "pilot.jsonl"]
        for file in path.iterdir():
            assert SECRET not in file.read_text() and TEST_MARKER not in file.read_text()
        records = _records(path)
        assert [r["id"] for r in records] == ["p0", "p1", "p2"]
        assert records[2]["source"] == "bm25-v1-fallback" and records[2]["passages"] == v1["p2"]["passages"]
        assert all(r["skipped_duplicates"] == [] for r in records)
        for record in records[:2]:
            assert record["source"] == "hybrid-v2" and [p["rank"] for p in record["passages"]] == [1, 2]
            k_c = int(name.split("-kc")[1].split("-")[0])
            for passage in record["passages"]:
                assert passage["channel_ranks"] and min(passage["channel_ranks"].values()) <= k_c
                assert ("-noorig-" not in name) or "original:bm25" not in passage["channel_ranks"]
        manifest = json.loads((path / "manifest.json").read_text())
        assert manifest["records"]["sha256"] == sha256_file(path / "pilot.jsonl")
        assert manifest["query_plans"]["run_id"] == world["plans"].name
        assert manifest["vectors"]["vectors_sha256"] == json.loads(world["vectors_manifest"].read_text())["vectors"]["sha256"]
        assert manifest["models"]["cross_encoder"]["revision"] == medcpt.load_config()["cross_encoder"]["revision"]
        assert manifest["counts"]["fallback"] == 1 and manifest["bm25_v1"]["original_channel_top_k_equal"]
        assert manifest["query_encoder_inputs"] == {"queries": 5, "max_length": 64, "over_max_length": 1}
        assert manifest["score_cache"]["pairs_scored"] == manifest["score_cache"]["pairs_needed"] > 0
        assert manifest["corpus_copies"] == {"groups_with_copies": 0, "later_copies": 0,
                                             "copies_have_identical_vectors": True}
        assert manifest["counts"]["skipped_duplicates"] == manifest["counts"]["questions_with_skipped_duplicates"] == 0
    assert sum(map(len, logs["cross"])) == json.loads((path / "manifest.json").read_text())["score_cache"]["pairs_needed"]
    assert all(TEST_MARKER not in str(batch) for batch in logs["query"])
    assert "error" not in capsys.readouterr().err


def test_reranker_scores_follow_the_variant_definitions(world):
    assert _run(world)[0] == 0
    passages = {json.loads(line)["id"]: json.loads(line) for line in world["corpus"].read_text().splitlines()}
    for name, path in _outputs(world).items():
        for record in _records(path)[:2]:
            plan = PLANS[record["id"]]
            for passage in record["passages"]:
                text = "{book}. {text}".format(**passages[passage["passage_id"]])
                expected = (max(fake_cross_score(q, text) for q in plan["queries"]) if name.endswith("-max_k2")
                            else fake_cross_score(plan["tested_concept"], text))
                assert passage["score"] == expected


def test_same_inputs_give_the_same_ids_and_a_filled_cache_is_reused(world):
    assert _run(world, "out1", "cache1")[0] == 0
    assert _run(world, "out2", "cache2")[0] == 0
    code, logs = _run(world, "out3", "cache1")
    assert code == 0 and logs["cross"] == []
    first, second, third = (_outputs(world, out) for out in ("out1", "out2", "out3"))
    for name in first:
        assert (first[name] / "pilot.jsonl").read_bytes() == (second[name] / "pilot.jsonl").read_bytes() == \
               (third[name] / "pilot.jsonl").read_bytes()
    cache_info = json.loads((third[name] / "manifest.json").read_text())["score_cache"]
    assert cache_info["pairs_scored"] == 0 and cache_info["pairs_from_cache"] == cache_info["pairs_needed"]


def test_an_interrupted_reranking_writes_no_output_and_keeps_its_scores(world):
    with pytest.raises(RuntimeError, match="interrupted"):
        _run(world, cross_options={"crash_at_batch": 2})
    assert not (world["tmp"] / "out").exists()
    [cache_file] = list((world["tmp"] / "cache").iterdir())
    kept = len(cache_file.read_text().splitlines()) - 1
    assert kept == 32  # the first batch
    code, logs = _run(world)
    assert code == 0 and sum(map(len, logs["cross"])) == \
        json.loads((next(iter(_outputs(world).values())) / "manifest.json").read_text())["score_cache"]["pairs_needed"] - kept


@pytest.mark.parametrize("prepare, message", [
    (lambda w: (w["tmp"] / "out/fake-v1__hybrid-v2-kc5-noorig-max_k2").mkdir(parents=True), "written once"),
    (lambda w: (w["tmp"] / "out/fake-v1__hybrid-v2-kc3-orig-max_k2.incomplete").mkdir(parents=True), "written once"),
    (lambda w: _swap_v1_ranks(w["v1"] / "pilot.jsonl"), "differs from the v1 E_q"),
    (lambda w: _edit(w["v1"] / "manifest.json", retrieval={"k": 10}), "keeps 10 passages"),
    (lambda w: (w["plans"] / "superseded.json").write_text("{}"), "superseded"),
])
def test_refusals_before_any_model_is_loaded(world, capsys, prepare, message):
    prepare(world)
    code, logs = _run(world)
    assert code == 2 and message in capsys.readouterr().err
    assert logs == {"query": [], "cross": []}
    assert not list((world["tmp"] / "out").rglob("*.jsonl"))


def _swap_v1_ranks(path: Path) -> None:
    records = [json.loads(line) for line in path.read_text().splitlines()]
    first = records[0]["passages"]
    first[0]["passage_id"], first[1]["passage_id"] = first[1]["passage_id"], first[0]["passage_id"]
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


def test_copies_count_once_and_the_first_copy_is_kept(world_copies):
    assert _run(world_copies, cross_options={"distinct": True})[0] == 0
    corpus = [json.loads(line) for line in world_copies["corpus"].read_text().splitlines()]
    first_copy: dict[tuple[str, str], str] = {}
    group = {p["id"]: first_copy.setdefault((p["book"], p["text"]), p["id"]) for p in corpus}
    assert sum(group[i] != i for i in group) == 20
    bm25 = BM25Index([tokenize(p["text"]) for p in corpus])
    fallback = [corpus[i]["id"] for i, _ in bm25.top_k(tokenize(v1_script.build_query(QUESTIONS[2])), 40) if i < 20][:2]
    hybrid_skips = 0
    for path in _outputs(world_copies).values():
        manifest = json.loads((path / "manifest.json").read_text())
        assert manifest["corpus_copies"] == {"groups_with_copies": 20, "later_copies": 20,
                                             "copies_have_identical_vectors": True}
        records = _records(path)
        for record in records:
            kept = [p["passage_id"] for p in record["passages"]]
            assert len(kept) == 2 and all(group[i] == i for i in kept)  # one per content, always the first copy
            assert all(s["same_as"] in kept and group[s["passage_id"]] == s["same_as"]
                       for s in record["skipped_duplicates"])
        assert [p["passage_id"] for p in records[2]["passages"]] == fallback
        skipped = [len(r["skipped_duplicates"]) for r in records]
        assert manifest["counts"]["skipped_duplicates"] == sum(skipped)
        assert manifest["counts"]["questions_with_skipped_duplicates"] == sum(n > 0 for n in skipped)
        hybrid_skips += sum(skipped[:2])
    assert hybrid_skips > 0
    [cache_file] = list((world_copies["tmp"] / "cache").iterdir())
    scored = {json.loads(line)["p"] for line in cache_file.read_text().splitlines()[1:]}
    assert scored and all(group[i] == i for i in scored)  # the Cross-Encoder saw first copies only


def test_refuses_copies_with_different_vectors_before_any_model_is_loaded(world_copies, capsys):
    manifest = json.loads(world_copies["vectors_manifest"].read_text())
    path = Path(manifest["vectors"]["path"])
    vectors = bytearray(path.read_bytes())
    vectors[25 * DIM * 4] ^= 1  # passage 25, a copy of passage 5
    path.write_bytes(bytes(vectors))
    manifest["vectors"]["sha256"] = hashlib.sha256(bytes(vectors)).hexdigest()
    world_copies["vectors_manifest"].write_text(json.dumps(manifest))
    code, logs = _run(world_copies)
    assert code == 2 and "another vector than their first copy" in capsys.readouterr().err
    assert logs == {"query": [], "cross": []}


def test_refuses_a_dirty_tree_and_an_evaluation_split_without_the_safeguards(world, monkeypatch, capsys):
    monkeypatch.setattr(rev2, "git_info", _fake_git(dirty=True))
    assert _run(world)[0] == 2 and "uncommitted changes" in capsys.readouterr().err
    monkeypatch.setattr(rev2, "git_info", _fake_git())
    code, logs = _run(world, "out", "cache", "--split", "test")
    assert code == 2 and "--i-confirm-config-frozen" in capsys.readouterr().err
    assert logs == {"query": [], "cross": []} and not (world["tmp"] / "out").exists()
    with pytest.raises(SystemExit):
        _run(world, "out", "cache", "--split", "train")
