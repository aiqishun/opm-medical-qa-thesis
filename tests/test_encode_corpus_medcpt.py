"""Retrieval v2, step 2 (MedCPT encoding): config, vector files and the runner, with fake encoders."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

import encode_corpus_medcpt as enc
from evidence import medcpt
from experiment.records import sha256_file, sha256_text

ROOT = Path(__file__).resolve().parents[1]
SECRET = "SECRET-PASSAGE-TEXT"
BOOKS = ["Anatomy_Gray", "InternalMed_Harrison"]


class FakeEncoder:
    """4-dim vectors computed from the input; records every batch."""

    dim = 4

    def __init__(self, spec, device=None, log=None):
        self.spec, self.device = spec, device or "mps"
        self.batches = log if log is not None else []

    def encode(self, inputs):
        self.batches.append((self.device, list(inputs)))
        return [fake_vector(book, text) for book, text in inputs]

    def provenance(self):
        return {"repo": self.spec.repo, "revision": self.spec.revision, "device": self.device, "fake": True}


def fake_vector(book: str, text: str) -> list[float]:
    return [float(len(book)), float(len(text)), float(sum(map(ord, text)) % 997), 0.5]


def _fake_git(dirty=False):
    return lambda root: {"commit": "e" * 40, "short": "eeeeeee", "branch": "b", "tag": None, "dirty": dirty,
                         "modified_tracked": [], "untracked_code_files": ["src/x.py"] if dirty else []}


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    rows = [{"id": f"{BOOKS[i % 2]}:{i:06d}", "book": BOOKS[i % 2], "index": i, "text": f"{SECRET} number {i}"}
            for i in range(10)]
    path = tmp_path / "corpus/passages.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (path.parent / "manifest.json").write_text(json.dumps({"corpus_version": "fake-v1",
                                                           "passages_sha256": sha256_file(path)}))
    monkeypatch.setattr(enc, "git_info", _fake_git())
    return path, rows


def _run(corpus_path, tmp_path, *extra, log=None):
    log = [] if log is None else log
    code = enc.main(["--passages", str(corpus_path), "--records-dir", str(tmp_path / "records"), *extra],
                    encoder_factory=lambda spec, device=None: FakeEncoder(spec, device, log))
    return code, log


def _only_run(tmp_path) -> tuple[Path, dict]:
    [record_dir] = list((tmp_path / "records").iterdir())
    return record_dir, json.loads((record_dir / "manifest.json").read_text())


# --------------------------------------------------------------------------- configuration

def test_config_pins_the_three_models_as_recorded():
    config = medcpt.load_config()
    assert {k: (config[k]["repo"], config[k]["max_length"]) for k in medcpt.MODEL_KEYS} == {
        "article_encoder": ("ncbi/MedCPT-Article-Encoder", 512),
        "query_encoder": ("ncbi/MedCPT-Query-Encoder", 64),
        "cross_encoder": ("ncbi/MedCPT-Cross-Encoder", 512)}
    assert all(len(config[k]["revision"]) == 40 for k in medcpt.MODEL_KEYS)
    assert (config["dtype"], config["batch_size"], config["trial_seed"]) == ("float32", 32, 20261209)


def test_config_refuses_a_branch_name_as_revision(tmp_path):
    config = json.loads(medcpt.CONFIG_PATH.read_text())
    config["query_encoder"]["revision"] = "main"
    path = tmp_path / "c.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="full commit hash"):
        medcpt.load_config(path)


def test_vectors_and_environment_are_gitignored():
    for path in ("data/corpus/medqa-textbooks-en-v1/medcpt/run/article_vectors.f32",
                 "data/corpus/medqa-textbooks-en-v1/medcpt/run/ids.json", ".venv-retrieval/bin/python"):
        assert subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT).returncode == 0, path


def test_module_imports_without_torch():
    code = ("import sys; sys.path.insert(0, 'src'); import evidence.medcpt; "
            "print('torch' in sys.modules or 'transformers' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


# --------------------------------------------------------------------------- vector files

def test_vector_writer_round_trip_and_never_overwrites(tmp_path):
    path = tmp_path / "v.f32"
    writer = medcpt.VectorWriter(path, 3)
    writer.write([[1.0, -2.5, 0.25], [3.0, 4.0, 5.0]])
    info = writer.close()
    assert medcpt.read_vectors(path, 3) == [(1.0, -2.5, 0.25), (3.0, 4.0, 5.0)]
    assert info == {"rows": 2, "dim": 3, "dtype": "float32", "byte_order": "little",
                    "layout": "row-major, no header", "bytes": 24, "sha256": sha256_file(path)}
    with pytest.raises(FileExistsError):
        medcpt.VectorWriter(path, 3)
    with pytest.raises(ValueError, match="expected 3"):
        medcpt.VectorWriter(tmp_path / "w.f32", 3).write([[1.0, 2.0]])


def test_trial_positions_are_seeded_and_in_corpus_order():
    first = medcpt.trial_positions(85073, 200, 20261209)
    assert first == medcpt.trial_positions(85073, 200, 20261209) and first == sorted(set(first))
    assert len(first) == 200 and first != medcpt.trial_positions(85073, 200, 1)


def test_compare_vectors():
    same = medcpt.compare_vectors([[1.0, 0.0]], [[1.0, 0.0]])
    assert same == {"max_abs_difference": 0.0, "min_cosine_similarity": 1.0}
    other = medcpt.compare_vectors([[1.0, 0.0], [0.0, 2.0]], [[1.0, 0.0], [2.0, 0.0]])
    assert other == {"max_abs_difference": 2.0, "min_cosine_similarity": 0.0}


# --------------------------------------------------------------------------- runner

def test_trial_encodes_the_seeded_sample_and_writes_no_text(corpus, tmp_path):
    path, rows = corpus
    code, log = _run(path, tmp_path, "--trial", "4", "--batch-size", "3", "--vectors-root", str(tmp_path / "vec"))
    assert code == 0
    positions = medcpt.trial_positions(10, 4, 20261209)
    expected = [rows[i] for i in positions]
    mps_batches = [batch for device, batch in log if device == "mps"]
    assert [len(b) for b in mps_batches] == [3, 1]
    assert [pair for batch in mps_batches for pair in batch] == [(r["book"], r["text"]) for r in expected]
    assert [batch for device, batch in log if device == "cpu"] == [mps_batches[0]]  # device check: first batch

    record_dir, manifest = _only_run(tmp_path)
    assert record_dir.name.endswith("_medcpt-article_trial4_eeeeeee")
    vec_dir = tmp_path / "vec" / record_dir.name
    assert medcpt.read_vectors(vec_dir / "article_vectors.f32", 4) == \
           [tuple(fake_vector(r["book"], r["text"])) for r in expected]
    assert json.loads((vec_dir / "ids.json").read_text()) == [r["id"] for r in expected]
    assert manifest["passage_ids"] == [r["id"] for r in expected]
    assert manifest["passage_ids_sha256"] == sha256_text("\n".join(r["id"] for r in expected))
    assert manifest["vectors"]["sha256"] == sha256_file(vec_dir / "article_vectors.f32")
    assert manifest["vectors"]["rows"] == 4 and manifest["batch_size"] == 3
    assert manifest["trial"]["seed"] == 20261209 and manifest["estimate_all"]["passages"] == 10
    assert manifest["device_check"] == {"devices": ["mps", "cpu"], "passages": 3, "max_abs_difference": 0.0,
                                        "min_cosine_similarity": 1.0}
    assert manifest["corpus"]["passages_sha256"] == sha256_file(path)
    assert manifest["config_file"]["sha256"] == sha256_file(ROOT / "configs/retrieval_v2_medcpt.json")
    assert manifest["model"]["revision"] == medcpt.load_config()["article_encoder"]["revision"]
    assert SECRET not in (record_dir / "manifest.json").read_text()  # the committed record holds no text


def test_all_encodes_every_passage_in_corpus_order(corpus, tmp_path):
    path, rows = corpus
    code, log = _run(path, tmp_path, "--all", "--batch-size", "4")
    assert code == 0 and [len(b) for _, b in log] == [4, 4, 2]  # no device check outside the trial
    record_dir, manifest = _only_run(tmp_path)
    vec_dir = path.parent / "medcpt" / record_dir.name  # default: next to the passage file
    assert medcpt.read_vectors(vec_dir / "article_vectors.f32", 4) == \
           [tuple(fake_vector(r["book"], r["text"])) for r in rows]
    assert json.loads((vec_dir / "ids.json").read_text()) == [r["id"] for r in rows]
    assert manifest["passage_ids"] is None and manifest["trial"] is None and manifest["estimate_all"] is None
    assert manifest["passage_ids_sha256"] == sha256_text("\n".join(r["id"] for r in rows))


def test_refuses_a_passage_file_that_differs_from_the_corpus_manifest(corpus, tmp_path, capsys):
    path, _ = corpus
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"id": "X:000000", "book": "X", "index": 0, "text": "extra"}) + "\n")
    code, log = _run(path, tmp_path, "--all")
    assert code == 2 and log == [] and "does not match the sha256" in capsys.readouterr().err
    assert not (tmp_path / "records").exists()


def test_refuses_a_dirty_tree_unless_allowed(corpus, tmp_path, monkeypatch, capsys):
    path, _ = corpus
    monkeypatch.setattr(enc, "git_info", _fake_git(dirty=True))
    code, log = _run(path, tmp_path, "--trial", "2")
    assert code == 2 and log == [] and "src/x.py" in capsys.readouterr().err
    code, _ = _run(path, tmp_path, "--trial", "2", "--allow-dirty")
    assert code == 0


def test_trial_and_all_are_exclusive_and_one_is_required(corpus, tmp_path):
    path, _ = corpus
    for extra in ([], ["--trial", "2", "--all"]):
        with pytest.raises(SystemExit) as exc:
            _run(path, tmp_path, *extra)
        assert exc.value.code == 2
