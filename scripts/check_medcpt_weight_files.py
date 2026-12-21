#!/usr/bin/env python3
"""Retrieval v2: each MedCPT model's pinned pytorch_model.bin against the weights steps 2 and 3 loaded.

    HF_HUB_OFFLINE=1 .venv-retrieval/bin/python scripts/check_medcpt_weight_files.py

Decided in docs/decisions/2026-12-09_retrieval_v2_development.md (2026-12-10 16:05 JST, "MedCPT weight
files"). Steps 2 and 3 loaded the model.safetensors of the Article and Query Encoders and the
pytorch_model.bin of the Cross-Encoder; from now on every loader passes use_safetensors=False. For each model
at its pinned revision, from the local cache only, this script:

- computes the sha256 of each weight file of the revision and compares it with the Hub's LFS sha256 in
  HUB_LFS_SHA256 (from the Hub's file list, read on 2026-12-10);
- if the revision also has a model.safetensors: compares it with the pytorch_model.bin tensor by tensor
  (names, dtypes, shapes and values, exactly), then loads the model both ways (use_safetensors True and
  False) and compares the two state dicts exactly;
- loads the model with use_safetensors=False, as the loaders now do.

The pytorch_model.bin files are downloaded beforehand, at the pinned revisions, with telemetry off; this
script makes no network request (HF_HUB_OFFLINE=1 is required). Output, written once:
experiments/retrieval_checks/medcpt_weight_files.json, with sha256, tensor names and outcomes only.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from evidence.medcpt import CONFIG_PATH, MODEL_KEYS, load_config, offline_problem  # noqa: E402
from experiment.records import git_info, sha256_file, write_once_json  # noqa: E402

OUTPUT = ROOT / "experiments/retrieval_checks/medcpt_weight_files.json"
BIN, SAFETENSORS = "pytorch_model.bin", "model.safetensors"
HUB_LFS_SHA256 = {
    "article_encoder": {BIN: "cd871cb879712bac60904311303a08a77bbf2a05cbcac6c7b073c26f1e235914",
                        SAFETENSORS: "a5d5ffe4d8666c1d0aa15f371b94fc3492ca8f927e5621abd4b3ee9fc845b0f3"},
    "query_encoder": {BIN: "debe354238bfd65f4f059d37e9c49a41c0908a2584d7a9328fc3155865a0fe9b",
                      SAFETENSORS: "19d78c0d5eaee2f81e6c47c5425bbadcc0c6af016cbb5da4a000d64e59d6e342"},
    "cross_encoder": {BIN: "61d5ccd48869e03500544525fc231641d7daa9ba267b202c82724750038dc1e0"},
}
MODEL_CLASSES = {"article_encoder": "AutoModel", "query_encoder": "AutoModel",
                 "cross_encoder": "AutoModelForSequenceClassification"}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def compare_tensors(first: Mapping[str, Any], second: Mapping[str, Any]) -> dict[str, Any]:
    """Names, dtypes, shapes and values of two name -> tensor maps; ``identical`` only if all agree exactly."""
    import torch

    common = sorted(set(first) & set(second))
    differing = [name for name in common
                 if first[name].dtype != second[name].dtype or first[name].shape != second[name].shape
                 or not torch.equal(first[name], second[name])]
    only_first, only_second = sorted(set(first) - set(second)), sorted(set(second) - set(first))
    return {"common": len(common), "only_in_first": only_first, "only_in_second": only_second,
            "differing": differing, "identical": not (differing or only_first or only_second)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    problem = offline_problem()
    if problem:
        print(f"error: {problem}", file=sys.stderr)
        return 2
    if args.output.exists():
        print(f"error: {args.output} exists; the check is written once", file=sys.stderr)
        return 2
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    import huggingface_hub
    import safetensors
    import torch
    import transformers
    from safetensors.torch import load_file

    config = load_config(CONFIG_PATH)
    models: dict[str, Any] = {}
    for key in MODEL_KEYS:
        repo, revision = config[key]["repo"], config[key]["revision"]
        model_class = getattr(transformers, MODEL_CLASSES[key])
        entry: dict[str, Any] = {"repo": repo, "revision": revision, "files": {}}
        paths = {}
        for name, expected in HUB_LFS_SHA256[key].items():
            path = Path(huggingface_hub.hf_hub_download(repo, name, revision=revision, local_files_only=True))
            paths[name] = path
            actual = file_sha256(path)
            entry["files"][name] = {"sha256": actual, "hub_lfs_sha256": expected, "match": actual == expected}
        if SAFETENSORS in paths:
            entry["file_tensors"] = {
                "first": BIN, "second": SAFETENSORS,
                **compare_tensors(torch.load(paths[BIN], map_location="cpu", weights_only=True),
                                  load_file(str(paths[SAFETENSORS]), device="cpu"))}
            loaded = {flag: model_class.from_pretrained(repo, revision=revision, dtype=torch.float32,
                                                        use_safetensors=flag).state_dict()
                      for flag in (False, True)}
            entry["loaded_state_dicts"] = {"first": "use_safetensors=False", "second": "use_safetensors=True",
                                           **compare_tensors(loaded[False], loaded[True])}
            del loaded
        else:
            model_class.from_pretrained(repo, revision=revision, dtype=torch.float32, use_safetensors=False)
            entry["loads_with_use_safetensors_false"] = True
        models[key] = entry
        print(f"{key}: " + ", ".join(f"{n} sha256 {'ok' if f['match'] else 'MISMATCH'}"
                                     for n, f in entry["files"].items())
              + (f"; tensors identical: {entry['file_tensors']['identical']}, loaded state dicts identical: "
                 f"{entry['loaded_state_dicts']['identical']}" if "file_tensors" in entry else ""), flush=True)

    passed = all(f["match"] for m in models.values() for f in m["files"].values()) and all(
        m["file_tensors"]["identical"] and m["loaded_state_dicts"]["identical"]
        for m in models.values() if "file_tensors" in m)
    write_once_json(args.output, {
        "purpose": "retrieval v2: the pinned pytorch_model.bin against the weights steps 2 and 3 loaded "
                   "(docs/decisions/2026-12-09_retrieval_v2_development.md, 2026-12-10 16:05 JST)",
        "models": models,
        "passed": passed,
        "environment": {"HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE")},
        "software": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__, "safetensors": safetensors.__version__,
                     "huggingface_hub": huggingface_hub.__version__},
        "config_file": {"path": str(CONFIG_PATH.relative_to(ROOT)), "sha256": sha256_file(CONFIG_PATH)},
        "git": git_info(ROOT),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "created_at": datetime.now(timezone.utc).isoformat(),
    })
    print(f"passed: {passed}; written to {args.output}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
