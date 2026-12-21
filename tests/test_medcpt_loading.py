"""MedCPT model loading: the pinned pytorch_model.bin only (use_safetensors=False), and only offline.

Decided in docs/decisions/2026-12-09_retrieval_v2_development.md, 2026-12-10 16:05 JST. Fake torch and
transformers modules stand in for the real ones.
"""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest

import encode_corpus_medcpt as enc
import retrieve_evidence_v2 as rev2
from evidence import medcpt
from evidence.medcpt import HFEncoder, ModelSpec
from evidence.rerank import HFCrossEncoder

SPEC = ModelSpec(repo="ncbi/MedCPT-Fake", revision="f" * 40, max_length=64)


class _FakeModel:
    config = SimpleNamespace(hidden_size=8, num_labels=1)

    def to(self, device):
        return self

    def eval(self):
        return self


@pytest.fixture
def fake_libraries(monkeypatch):
    calls = []

    def loader(name):
        def from_pretrained(repo, **kwargs):
            calls.append((name, repo, kwargs))
            return _FakeModel()
        return SimpleNamespace(from_pretrained=from_pretrained)

    torch = types.ModuleType("torch")
    torch.float32, torch.__version__ = "float32", "0-fake"
    torch.backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False))
    transformers = types.ModuleType("transformers")
    transformers.__version__ = "0-fake"
    for name in ("AutoModel", "AutoTokenizer", "AutoModelForSequenceClassification"):
        setattr(transformers, name, loader(name))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setenv("HF_HUB_DISABLE_TELEMETRY", "1")
    return calls


@pytest.mark.parametrize("cls, model_class", [(HFEncoder, "AutoModel"),
                                              (HFCrossEncoder, "AutoModelForSequenceClassification")])
def test_the_models_load_the_pinned_bin_only(fake_libraries, monkeypatch, cls, model_class):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    loaded = cls(SPEC, device="cpu")
    [tokenizer, model] = fake_libraries
    assert tokenizer == ("AutoTokenizer", SPEC.repo, {"revision": SPEC.revision})
    assert model == (model_class, SPEC.repo, {"revision": SPEC.revision, "dtype": "float32",
                                              "use_safetensors": False})
    provenance = loaded.provenance()
    assert provenance["weights_file"] == "pytorch_model.bin"
    assert provenance["use_safetensors"] is False and provenance["hf_hub_offline"] is True


@pytest.mark.parametrize("value", [None, "0", "true"])
@pytest.mark.parametrize("cls", [HFEncoder, HFCrossEncoder])
def test_the_models_refuse_to_load_unless_hf_hub_offline_is_1(monkeypatch, cls, value):
    if value is None:
        monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    else:
        monkeypatch.setenv("HF_HUB_OFFLINE", value)
    monkeypatch.setitem(sys.modules, "torch", None)  # importing torch would raise ImportError instead
    with pytest.raises(RuntimeError, match="HF_HUB_OFFLINE=1"):
        cls(SPEC, device="cpu")
    assert medcpt.offline_problem() is not None


def test_the_scripts_refuse_before_any_work_unless_hf_hub_offline_is_1(monkeypatch, capsys, tmp_path):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)

    def no_work(*args, **kwargs):
        raise AssertionError("nothing may run before the offline check")

    monkeypatch.setattr(rev2, "git_info", no_work)
    monkeypatch.setattr(enc, "git_info", no_work)
    assert rev2.main(["--plans-run", str(tmp_path), "--vectors-manifest", str(tmp_path / "m.json")]) == 2
    assert "HF_HUB_OFFLINE=1" in capsys.readouterr().err
    assert enc.main(["--trial", "1"]) == 2
    assert "HF_HUB_OFFLINE=1" in capsys.readouterr().err


def test_the_weight_file_check_refuses_unless_hf_hub_offline_is_1(monkeypatch, tmp_path):
    import check_medcpt_weight_files as chk

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    assert chk.main(["--output", str(tmp_path / "out.json")]) == 2
    assert not (tmp_path / "out.json").exists()


def test_the_weight_file_check_requires_the_same_names_dtypes_shapes_and_values():
    torch = pytest.importorskip("torch")
    import check_medcpt_weight_files as chk

    first = {"w": torch.ones(2, 3), "b": torch.zeros(3)}
    assert chk.compare_tensors(first, {name: t.clone() for name, t in first.items()})["identical"]
    for second in ({"w": torch.ones(2, 3), "b": torch.zeros(3, dtype=torch.float64)},
                   {"w": torch.ones(3, 2), "b": torch.zeros(3)},
                   {"w": torch.ones(2, 3), "b": torch.tensor([0.0, 0.0, 1e-30])},
                   {"w": torch.ones(2, 3)}):
        assert not chk.compare_tensors(first, second)["identical"]
