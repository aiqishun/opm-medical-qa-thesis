"""Counting copies of identical passages in a retrieval's top k (retrieval v2, step 3)."""

from __future__ import annotations

import json
from pathlib import Path

import count_duplicate_passages as counter
from experiment.records import sha256_file

CONTENTS = [("A", "x"), ("A", "y"), ("A", "x"), ("B", "x"), ("A", "x"), ("A", "y")]  # 2 and 4 copy 0; 5 copies 1


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _record(question_id: str, positions: list[int]) -> dict:
    ranked = [{"rank": rank, "passage_id": f"{CONTENTS[p][0]}:{p:06d}", "score": 1.0}
              for rank, p in enumerate(positions, 1)]
    return {"id": question_id, "passages": ranked[::-1]}  # stored out of rank order


def _setup(tmp_path: Path) -> tuple[Path, Path]:
    passages = tmp_path / "corpus/passages.jsonl"
    _write_jsonl(passages, [{"id": f"{book}:{i:06d}", "book": book, "index": i, "text": f"SECRET {text}"}
                            for i, (book, text) in enumerate(CONTENTS)])
    retrieval = tmp_path / "retrieval"
    _write_jsonl(retrieval / "pilot.jsonl", [_record("qa", [2, 0, 4, 3]),   # 0 and 4 repeat 2's content: 2
                                             _record("qb", [1, 3, 5]),      # 5 repeats 1: 1
                                             _record("qc", [0, 1, 3])])     # none
    _write_jsonl(retrieval / "test.jsonl", [_record("qd", [3, 0])])
    (retrieval / "manifest.json").write_text(json.dumps({"corpus_passages_sha256": sha256_file(passages)}))
    return passages, retrieval


def test_counts_copies_of_a_higher_ranked_passage_and_writes_counts_only(tmp_path, capsys):
    passages, retrieval = _setup(tmp_path)
    output = tmp_path / "checks/counts.json"
    assert counter.main(["--retrieval-dir", str(retrieval), "--passages", str(passages),
                         "--output", str(output)]) == 0
    result = json.loads(output.read_text())
    assert result["corpus"]["groups_with_copies"] == 2 and result["corpus"]["later_copies"] == 3
    counts = {split: {k: v for k, v in values.items() if not k.startswith("records")}
              for split, values in result["splits"].items()}
    assert counts == {"pilot": {"questions": 3, "passages": 10, "copies_of_a_higher_ranked_passage": 3,
                                "questions_with_such_copies": 2},
                      "test": {"questions": 1, "passages": 2, "copies_of_a_higher_ranked_passage": 0,
                               "questions_with_such_copies": 0}}
    assert result["splits"]["test"]["records_sha256"] == sha256_file(retrieval / "test.jsonl")
    for text in (output.read_text(), capsys.readouterr().out):
        assert not any(marker in text for marker in ("SECRET", ":00000", '"qa"', '"qd"'))


def test_refuses_a_retrieval_from_another_passage_file(tmp_path, capsys):
    passages, retrieval = _setup(tmp_path)
    (retrieval / "manifest.json").write_text(json.dumps({"corpus_passages_sha256": "0" * 64}))
    assert counter.main(["--retrieval-dir", str(retrieval), "--passages", str(passages)]) == 2
    assert "another passage file" in capsys.readouterr().err
