"""An offline world for the relevance judge and the retrieval scorer.

Three pilot questions, a corpus of 40 passages and the 13 retrievals (BM25 and
the 12 variants of configs/retrieval_v2_hybrid.json), each with a top 10 per
question that overlaps the others. A fake judge labels a passage by its corpus
index. Every passage text holds PASSAGE_MARKER and every reason REASON_MARKER,
so a test can check that committed outputs hold neither.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from evidence import relevance
from experiment import inputs as data
from experiment.records import sha256_file
from tests.fakes import make_response

CORPUS_VERSION = "medqa-textbooks-en-v1"
PASSAGE_MARKER = "CORPUSTEXTMARKER"
REASON_MARKER = "REASONTEXTMARKER"
N_PASSAGES = 40
QUESTIONS = [
    {"id": "pilot-q-alpha", "question": "Stem alpha: syncope on exertion and a systolic murmur. Most likely cause?",
     "options": {"A": "Aortic stenosis", "B": "Mitral regurgitation", "C": "Hypertrophic cardiomyopathy",
                 "D": "Atrial septal defect"}},
    {"id": "pilot-q-beta", "question": "Stem beta: atrial fibrillation with a rapid ventricular rate. Next drug?",
     "options": {"A": "Digoxin", "B": "Amiodarone", "C": "Verapamil", "D": "Metoprolol"}},
    {"id": "pilot-q-gamma", "question": "Stem gamma: pleuritic chest pain relieved by sitting forward. ECG?",
     "options": {"A": "Diffuse ST elevation", "B": "Delta waves", "C": "Peaked T waves", "D": "QT prolongation"}},
]
GOLD = {"pilot-q-alpha": "A", "pilot-q-beta": "B", "pilot-q-gamma": "C"}
LABEL_BY_INDEX = ("mechanism", "topical", "irrelevant")
OPTIONS_BY_INDEX = ([], ["A"], ["B"], ["C", "A"])
_PASSAGE_ID = re.compile(r"^\[(Book_\d:(\d{6}))\]$", re.MULTILINE)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def passage_id(index: int) -> str:
    return f"Book_{index % 2}:{index:06d}"


def top10(question_index: int, retrieval_index: int) -> list[str]:
    return [passage_id((3 * question_index + retrieval_index + r) % N_PASSAGES) for r in range(10)]


def build(tmp_path: Path, monkeypatch: Any) -> dict[str, Any]:
    inputs_dir = tmp_path / "dataset/inputs"
    write_jsonl(inputs_dir / "pilot_questions.jsonl", QUESTIONS)
    write_jsonl(inputs_dir / "test_questions.jsonl",
                [{"id": "t0", "question": "TEST-SPLIT-NEVER-READ", "options": {"A": "a", "B": "b", "C": "c", "D": "d"}}])
    monkeypatch.setattr(data, "INPUTS_DIR", inputs_dir)
    write_jsonl(tmp_path / "dataset/evaluator_only/pilot_gold.jsonl",
                [{"id": qid, "answer_idx": letter} for qid, letter in GOLD.items()])

    corpus = tmp_path / "corpus"
    rows = [{"id": passage_id(i), "book": f"Book_{i % 2}", "index": i,
             "text": f"{PASSAGE_MARKER} passage {i} on a cardiology topic."} for i in range(N_PASSAGES)]
    write_jsonl(corpus / "passages.jsonl", rows)
    passages_sha = sha256_file(corpus / "passages.jsonl")
    (corpus / "manifest.json").write_text(json.dumps({"corpus_version": CORPUS_VERSION,
                                                      "passages_sha256": passages_sha}), encoding="utf-8")

    retrieval_root, bm25_dir = tmp_path / "retrieval", tmp_path / "bm25"
    dirs = relevance.retrieval_dirs(CORPUS_VERSION, retrieval_root, bm25_dir)
    for j, directory in enumerate(dirs.values()):
        write_jsonl(directory / "pilot.jsonl",
                    [{"id": q["id"], "passages": [{"passage_id": pid, "rank": r, "score": 10.0 - r}
                                                  for r, pid in enumerate(top10(i, j), 1)]}
                     for i, q in enumerate(QUESTIONS)])
        (directory / "manifest.json").write_text(json.dumps({"corpus_passages_sha256": passages_sha}),
                                                 encoding="utf-8")
    return {"tmp": tmp_path, "passages": corpus / "passages.jsonl", "retrieval_root": retrieval_root,
            "bm25_dir": bm25_dir, "dirs": dirs, "out_root": tmp_path / "out", "raw_root": tmp_path / "raw",
            "dataset": tmp_path / "dataset"}


def judged_index(user_prompt: str) -> int:
    [(_, index)] = _PASSAGE_ID.findall(user_prompt)
    return int(index)


def fake_output(index: int) -> dict[str, Any]:
    return {"label": LABEL_BY_INDEX[index % 3], "supports_options": list(OPTIONS_BY_INDEX[index % 4]),
            "reason": f"{REASON_MARKER} {index}"}


def responder(overrides: dict[int, Any] | None = None):
    """A valid judgment for every passage; ``overrides`` maps a corpus index to a raw text or a response."""
    def respond(request):
        index = judged_index(request.user_prompt)
        value = (overrides or {}).get(index)
        if value is None:
            return make_response(json.dumps(fake_output(index)))
        return make_response(value) if isinstance(value, str) else value
    return respond


def fake_git(dirty: bool = False, commit: str = "c" * 40):
    return lambda root: {"commit": commit, "short": commit[:7], "branch": "b", "tag": None, "dirty": dirty,
                         "modified_tracked": [], "untracked_code_files": ["src/x.py"] if dirty else []}


def judge_args(world: dict[str, Any], *extra: str, cap: str = "15") -> list[str]:
    return ["--max-cost-usd", cap, "--passages", str(world["passages"]),
            "--retrieval-root", str(world["retrieval_root"]), "--bm25-dir", str(world["bm25_dir"]),
            "--out-root", str(world["out_root"]), "--raw-root", str(world["raw_root"]), *extra]
