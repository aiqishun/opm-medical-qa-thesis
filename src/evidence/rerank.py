"""The MedCPT Cross-Encoder for retrieval v2 (step 3 of docs/decisions/2026-12-09_retrieval_v2_development.md).

The model and its revision are pinned in ``configs/retrieval_v2_medcpt.json``.
torch and transformers are imported only when the model is loaded (in
``.venv-retrieval``); the tests use a fake with the same methods.
"""

from __future__ import annotations

import os
from typing import Any, Sequence

from evidence.medcpt import WEIGHTS, ModelSpec, offline_problem, pick_device


class HFCrossEncoder:
    """Scores (query, passage) pairs: the logit of the single output, fp32, eval mode, no gradients.

    A pair longer than ``max_length`` tokens is truncated on the passage side only.
    """

    truncation = "only_second"

    def __init__(self, spec: ModelSpec, device: str | None = None) -> None:
        problem = offline_problem()
        if problem:
            raise RuntimeError(problem)
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        import torch
        import transformers
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self.spec = spec
        self.device = device or pick_device(torch)
        self.tokenizer = AutoTokenizer.from_pretrained(spec.repo, revision=spec.revision)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            spec.repo, revision=spec.revision, dtype=torch.float32, use_safetensors=WEIGHTS["use_safetensors"])
        if self.model.config.num_labels != 1:
            raise ValueError(f"{spec.repo}: expected one output, found {self.model.config.num_labels}")
        self.model.to(self.device).eval()
        self._versions = {"torch": torch.__version__, "transformers": transformers.__version__}

    def score(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        torch = self._torch
        with torch.no_grad():
            batch = self.tokenizer([q for q, _ in pairs], [p for _, p in pairs], truncation=self.truncation,
                                   padding=True, max_length=self.spec.max_length, return_tensors="pt").to(self.device)
            logits = self.model(**batch).logits[:, 0]
        return logits.to("cpu", torch.float32).tolist()

    def pair_lengths(self, pairs: Sequence[tuple[str, str]]) -> list[int]:
        """Tokens of each pair before truncation (for the count of truncated pairs)."""
        encoded = self.tokenizer([q for q, _ in pairs], [p for _, p in pairs], truncation=False)
        return [len(ids) for ids in encoded["input_ids"]]

    def provenance(self) -> dict[str, Any]:
        return {"repo": self.spec.repo, "revision": self.spec.revision, "max_length": self.spec.max_length,
                "device": self.device, "dtype": "float32", "output": "logit of the single output",
                "mode": "eval, no gradients", "truncation": self.truncation, **WEIGHTS, **self._versions}
