"""MedCPT encoders for retrieval v2 (step 2 of docs/decisions/2026-12-09_retrieval_v2_development.md).

The models and their revisions are pinned in ``configs/retrieval_v2_medcpt.json``.
torch and transformers are imported only when a real model is loaded; they are
installed in ``.venv-retrieval`` from ``requirements-retrieval.txt``. The rest of
this module (inputs, batching, vector files) uses the standard library only and
is tested with fake encoders.

Vector files have no header: float32, little-endian, row-major, rows x dim.
Row i belongs to the i-th id of the id list stored next to the file.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import struct
import sys
import time
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs/retrieval_v2_medcpt.json"
MODEL_KEYS = ("article_encoder", "query_encoder", "cross_encoder")
INCOMPLETE_SUFFIX = ".incomplete"  # a run directory is renamed without it only when complete and verified
REENCODE_SAMPLE = 20
REENCODE_MIN_COSINE = 0.999
# Decision record, 2026-12-10 16:05 JST: only the pinned pytorch_model.bin, and only from the local cache.
WEIGHTS = {"weights_file": "pytorch_model.bin", "use_safetensors": False, "hf_hub_offline": True}


def offline_problem() -> str | None:
    """Why no model may be loaded now, or None. Models come only from the local cache (HF_HUB_OFFLINE=1).

    Offline, transformers asks the Hub nothing and starts no format conversion.
    """
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        return ("set HF_HUB_OFFLINE=1: MedCPT models are loaded only from the local Hugging Face cache "
                "(download the pinned files first)")
    return None


@dataclass(frozen=True)
class ModelSpec:
    repo: str
    revision: str
    max_length: int


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    for key in MODEL_KEYS:
        revision = config[key]["revision"]
        if len(revision) != 40 or any(ch not in "0123456789abcdef" for ch in revision):
            raise ValueError(f"{key}: the revision must be a full commit hash, not {revision!r}")
    return config


def model_spec(config: dict[str, Any], key: str) -> ModelSpec:
    return ModelSpec(**config[key])


def article_pair(passage: Any) -> tuple[str, str]:
    """The Article Encoder's input: [textbook name, passage text], with the ``book`` field as stored."""
    return passage.book, passage.text


def trial_positions(n_passages: int, size: int, seed: int) -> list[int]:
    """``size`` corpus positions drawn without replacement with ``seed``, returned in corpus order."""
    return sorted(random.Random(seed).sample(range(n_passages), size))


class Encoder(Protocol):
    dim: int
    device: str

    def encode(self, inputs: Sequence[tuple[str, str]] | Sequence[str]) -> list[list[float]]: ...

    def provenance(self) -> dict[str, Any]: ...


class VectorWriter:
    """Writes float32 rows to a new file (never an existing one) and hashes the bytes written."""

    def __init__(self, path: Path, dim: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self.dim, self.rows = path, dim, 0
        self._handle = path.open("xb")
        self._sha256 = hashlib.sha256()
        self._row = struct.Struct(f"<{dim}f")

    def write(self, rows: Sequence[Sequence[float]]) -> None:
        for row in rows:
            if len(row) != self.dim:
                raise ValueError(f"a vector has {len(row)} values, expected {self.dim}")
            data = self._row.pack(*row)
            self._handle.write(data)
            self._sha256.update(data)
            self.rows += 1

    def close(self) -> dict[str, Any]:
        self._handle.flush()
        os.fsync(self._handle.fileno())
        self._handle.close()
        return {"rows": self.rows, "dim": self.dim, "dtype": "float32", "byte_order": "little",
                "layout": "row-major, no header", "bytes": self.rows * self.dim * 4,
                "sha256": self._sha256.hexdigest()}


def read_vectors(path: Path, dim: int) -> list[tuple[float, ...]]:
    """All rows of a vector file (small files only: tests and checks)."""
    row = struct.Struct(f"<{dim}f")
    data = path.read_bytes()
    if len(data) % row.size:
        raise ValueError(f"{path}: {len(data)} bytes is not a whole number of {dim}-dim float32 rows")
    return [row.unpack_from(data, offset) for offset in range(0, len(data), row.size)]


def read_rows(path: Path, dim: int, positions: Sequence[int]) -> list[tuple[float, ...]]:
    """The rows at ``positions`` of a vector file."""
    row = struct.Struct(f"<{dim}f")
    rows = []
    with path.open("rb") as handle:
        for position in positions:
            handle.seek(position * row.size)
            data = handle.read(row.size)
            if len(data) != row.size:
                raise ValueError(f"{path}: no row {position}")
            rows.append(row.unpack(data))
    return rows


def scan_vectors(path: Path, dim: int) -> dict[str, Any]:
    """Row count, non-finite values (NaN, +-Inf) and the range of the finite rows' L2 norms."""
    row_bytes = 4 * dim
    size = path.stat().st_size
    if size % row_bytes:
        raise ValueError(f"{path}: {size} bytes is not a whole number of {dim}-dim float32 rows")
    non_finite, rows_with_non_finite = 0, 0
    min_norm, max_norm = math.inf, 0.0
    with path.open("rb") as handle:
        while chunk := handle.read(row_bytes * 4096):
            values = array("f")
            values.frombytes(chunk)
            if sys.byteorder != "little":
                values.byteswap()
            for start in range(0, len(values), dim):
                row = values[start:start + dim]
                bad = sum(1 for x in row if not math.isfinite(x))
                if bad:
                    non_finite += bad
                    rows_with_non_finite += 1
                    continue
                norm = math.sqrt(sum(x * x for x in row))
                min_norm, max_norm = min(min_norm, norm), max(max_norm, norm)
    return {"rows": size // row_bytes, "non_finite_values": non_finite, "rows_with_non_finite": rows_with_non_finite,
            "min_l2_norm": round(min_norm, 4) if min_norm != math.inf else None,
            "max_l2_norm": round(max_norm, 4) if min_norm != math.inf else None}


def verify_vectors(vectors_path: Path, ids_path: Path, dim: int, expected_ids: list[str],
                   reencode: Callable[[list[int]], list[list[float]]], seed: int) -> dict[str, Any]:
    """The checks a run must pass before it is renamed to its final directory.

    ``expected_ids`` must come from a fresh read of the passage file, and
    ``reencode(rows)`` must encode the passages of those rows from that read
    with a freshly loaded model, so that a shifted or mixed-up row is detected.
    """
    scan = scan_vectors(vectors_path, dim)
    stored_ids = json.loads(ids_path.read_text(encoding="utf-8"))
    positions = sorted(random.Random(seed).sample(range(len(expected_ids)), min(REENCODE_SAMPLE, len(expected_ids))))
    diff = compare_vectors(read_rows(vectors_path, dim, positions), reencode(positions))
    checks = {
        "rows_equal_passages": scan["rows"] == len(expected_ids),
        "no_nan_or_inf": scan["non_finite_values"] == 0,
        "ids_equal_passage_file_order": stored_ids == expected_ids,
        "ids_unique": len(set(stored_ids)) == len(stored_ids),
        "reencoded_rows_match": diff["non_finite_pairs"] == 0 and diff["min_cosine_similarity"] >= REENCODE_MIN_COSINE,
    }
    return {"passed": all(checks.values()), "checks": checks, "expected_rows": len(expected_ids), "scan": scan,
            "reencode": {"seed": seed, "rows": positions, "ids": [expected_ids[p] for p in positions],
                         "max_abs_difference": float(f"{diff['max_abs_difference']:.3g}"),
                         "min_cosine_similarity": round(diff["min_cosine_similarity"], 8),
                         "non_finite_pairs": diff["non_finite_pairs"], "threshold": REENCODE_MIN_COSINE,
                         "rule": "every re-encoded row and stored row finite, and cosine similarity >= threshold"}}


OnBatch = Callable[[int, list[list[float]], float], None]  # (first row index, rows, seconds)


def encode_batches(encoder: Encoder, inputs: Sequence[Any], batch_size: int, writer: VectorWriter,
                   on_batch: OnBatch | None = None) -> list[float]:
    """Encode ``inputs`` in their order, ``batch_size`` at a time, and write every row; the seconds per batch."""
    seconds = []
    for start in range(0, len(inputs), batch_size):
        batch = inputs[start:start + batch_size]
        began = time.perf_counter()
        rows = encoder.encode(batch)
        elapsed = time.perf_counter() - began
        if len(rows) != len(batch):
            raise ValueError(f"the encoder returned {len(rows)} vectors for {len(batch)} inputs")
        writer.write(rows)
        seconds.append(elapsed)
        if on_batch is not None:
            on_batch(start, rows, elapsed)
    return seconds


def compare_vectors(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> dict[str, Any]:
    """Largest absolute difference and lowest cosine similarity between paired vectors.

    A pair with a NaN or infinite value is not measured but counted in ``non_finite_pairs``.
    """
    max_abs, min_cos, non_finite = 0.0, 1.0, 0
    for x, y in zip(a, b, strict=True):
        if len(x) != len(y):
            raise ValueError("paired vectors differ in length")
        if not all(map(math.isfinite, x)) or not all(map(math.isfinite, y)):
            non_finite += 1
            continue
        max_abs = max(max_abs, max(abs(p - q) for p, q in zip(x, y)))
        norm = math.sqrt(sum(p * p for p in x)) * math.sqrt(sum(q * q for q in y))
        min_cos = min(min_cos, sum(p * q for p, q in zip(x, y)) / norm if norm else 0.0)
    return {"max_abs_difference": max_abs, "min_cosine_similarity": min_cos, "non_finite_pairs": non_finite}


def pick_device(torch: Any) -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


class HFEncoder:
    """A MedCPT bi-encoder (Article or Query) at a pinned revision.

    The [CLS] vector of the last hidden state, fp32, eval mode, no gradients.
    Text pairs are truncated with the tokenizer's ``longest_first`` strategy.
    """

    def __init__(self, spec: ModelSpec, device: str | None = None) -> None:
        problem = offline_problem()
        if problem:
            raise RuntimeError(problem)
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        import torch
        import transformers
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self.spec = spec
        self.device = device or pick_device(torch)
        self.tokenizer = AutoTokenizer.from_pretrained(spec.repo, revision=spec.revision)
        self.model = AutoModel.from_pretrained(spec.repo, revision=spec.revision, dtype=torch.float32,
                                               use_safetensors=WEIGHTS["use_safetensors"])
        self.model.to(self.device).eval()
        self.dim = int(self.model.config.hidden_size)
        self._versions = {"torch": torch.__version__, "transformers": transformers.__version__}

    def encode(self, inputs: Sequence[tuple[str, str]] | Sequence[str]) -> list[list[float]]:
        torch = self._torch
        if inputs and isinstance(inputs[0], tuple):
            first, second = [a for a, _ in inputs], [b for _, b in inputs]
        else:
            first, second = list(inputs), None
        with torch.no_grad():
            batch = self.tokenizer(first, second, truncation=True, padding=True, max_length=self.spec.max_length,
                                   return_tensors="pt").to(self.device)
            cls = self.model(**batch).last_hidden_state[:, 0, :]
        return cls.to("cpu", torch.float32).tolist()

    def provenance(self) -> dict[str, Any]:
        return {"repo": self.spec.repo, "revision": self.spec.revision, "max_length": self.spec.max_length,
                "device": self.device, "dtype": "float32", "pooling": "[CLS] of the last hidden state",
                "mode": "eval, no gradients", "truncation": "longest_first", **WEIGHTS, **self._versions}
