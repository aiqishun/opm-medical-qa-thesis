"""Checks for regenerating the source-training reserve (fake data only)."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import build_reserve_candidates as reserve
import build_thesis_dataset as v01

SENTINEL = "SENTINEL-ANSWER-TEXT"


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def raw_rows() -> list[dict]:
    def row(question: str, split: str, options: dict | None = None) -> dict:
        options = options or {"A": "choice one", "B": "choice two"}
        return {"question": question, "options": options, "answer_idx": "A",
                "answer": options["A"], "split": split, "meta_info": "step1"}

    rows = [
        row("Train vignette one asks about heart failure.", "train"),          # 0 candidate
        row("Train vignette two asks about atrial fibrillation.", "train"),    # 1 candidate
        row("Train vignette three describes murmur findings.", "train"),       # 2 candidate
        row("Train vignette four has no screening term.", "train"),            # 3 term only in answer
        row("Inherited vignette asks about pericarditis.", "train"),           # 4 inherited list
        row("Inherited vignette asks about pericarditis.", "train",            # 5 variant of exposed stem
            {"A": "other one", "B": "other two"}),
        row("Annotated vignette asks about angina.", "train"),                 # 6 graph-annotation stem
        row("Test vignette one asks about endocarditis.", "test"),             # 7 test candidate
        row("Test vignette two asks about myocarditis.", "test"),              # 8 test candidate
        row("Test vignette three has no screening term.", "test"),             # 9
        row("Train vignette five asks about ECG changes.", "train"),           # 10 candidate, bad answer
        row("Shared stem asks about cardiomyopathy.", "train"),                # 11 cross-split stem
        row("Shared stem asks about cardiomyopathy.", "test",                  # 12 cross-split stem
            {"A": "third one", "B": "third two"}),
    ]
    rows[3]["answer"] = "heart failure"
    rows[3]["explanation"] = "aortic stenosis"
    # Answer fields that thesis-v0.1 would reject must not matter: they are never read.
    rows[10]["answer_idx"] = "Z"
    rows[10]["answer"] = SENTINEL
    return rows


PARENT_COUNTS = {"raw_rows": 13, "raw_unique_cases": 13, "raw_original_splits": {"test": 4, "train": 9},
                 "raw_repeated_stem_groups": 2, "raw_cross_split_stem_groups": 1,
                 "legacy_source_occurrences": 2, "legacy_unique_candidates": 1,
                 "prospective_test_candidates": 2, "prospective_train_candidates": 4}


def write_parent(root: Path, counts: dict, test_ids: list[str]) -> None:
    parent = root / reserve.PARENT_DIR
    (parent / "inputs").mkdir(parents=True, exist_ok=True)
    (parent / "manifest.json").write_text(json.dumps({"counts": counts}), encoding="utf-8")
    write_jsonl(parent / reserve.PARENT_TEST_INPUTS,
                [{"id": cid, "question": "q", "options": {"A": "a", "B": "b"}} for cid in test_ids])
    listing = [hashlib.sha256((parent / rel).read_bytes()).hexdigest() + "  " + rel
               for rel in ("manifest.json", reserve.PARENT_TEST_INPUTS)]
    (parent / "MANIFEST.sha256").write_text("\n".join(listing) + "\n", encoding="utf-8")


def fixture(root: Path) -> tuple[Path, list[dict]]:
    rows = raw_rows()
    raw = root / "local_raw.jsonl"
    write_jsonl(raw, rows)
    for relative in v01.SOURCES.values():
        write_jsonl(root / relative, [rows[4]])
    for relative in reserve.EXPOSURE_FILES:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("sample_id,question,gold_relations\nq0000,Annotated vignette asks about angina.,x\n",
                        encoding="utf-8")
    scope = root / reserve.SCOPE_RULES
    scope.parent.mkdir(parents=True, exist_ok=True)
    scope.write_text("# Scope rules\n\n## Core rule\n\nFixture.\n", encoding="utf-8")
    write_parent(root, PARENT_COUNTS, [v01.case_id(rows[7]), v01.case_id(rows[8])])
    return raw, rows


def read_output(output: Path) -> list[dict]:
    return v01.read_jsonl(output / reserve.CANDIDATES)


class ReserveBuildTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.raw, self.rows = fixture(self.root)
        self.output = self.root / "out"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_reproduces_parent_screening_and_ranks_training_candidates(self) -> None:
        manifest = reserve.build(self.root, self.raw, self.output)
        candidates = read_output(self.output)
        expected = {v01.case_id(self.rows[i]) for i in (0, 1, 2, 10)}
        self.assertEqual({row["id"] for row in candidates}, expected)
        self.assertEqual([row["review_rank"] for row in candidates], [1, 2, 3, 4])
        self.assertEqual([row["id"] for row in candidates],
                         sorted(expected, key=lambda cid: v01.digest([reserve.REVIEW_SEED, cid])))
        self.assertEqual(manifest["source_partition_counts"], {"train": 4})
        self.assertTrue(manifest["checks"]["test_candidate_ids_equal_parent"]["identical"])

    def test_exposed_stems_variants_and_cross_split_stems_are_excluded(self) -> None:
        reserve.build(self.root, self.raw, self.output)
        ids = {row["id"] for row in read_output(self.output)}
        for index in (3, 4, 5, 6, 11, 12):
            self.assertNotIn(v01.case_id(self.rows[index]), ids)

    def test_records_carry_only_question_fields_and_rank(self) -> None:
        reserve.build(self.root, self.raw, self.output)
        for row in read_output(self.output):
            self.assertEqual(set(row), {"id", "question", "options", "review_rank", "review_batch"})

    def test_answer_fields_are_never_read_or_written(self) -> None:
        reserve.build(self.root, self.raw, self.output)
        for path in self.output.iterdir():
            self.assertNotIn(SENTINEL, path.read_text(encoding="utf-8"))
        self.assertEqual(set(reserve.read_question_only(self.raw)[0]), {"question", "options", "split"})

    def test_train_count_mismatch_stops_without_output(self) -> None:
        write_parent(self.root, {**PARENT_COUNTS, "prospective_train_candidates": 5},
                     [v01.case_id(self.rows[7]), v01.case_id(self.rows[8])])
        with self.assertRaisesRegex(reserve.CheckError, "prospective_train_candidates"):
            reserve.build(self.root, self.raw, self.output)
        self.assertFalse(self.output.exists())

    def test_test_id_mismatch_stops_without_output(self) -> None:
        write_parent(self.root, PARENT_COUNTS, [v01.case_id(self.rows[7]), v01.case_id(self.rows[9])])
        with self.assertRaisesRegex(reserve.CheckError, "test candidate ids differ"):
            reserve.build(self.root, self.raw, self.output)
        self.assertFalse(self.output.exists())

    def test_modified_parent_file_is_rejected(self) -> None:
        path = self.root / reserve.PARENT_DIR / "manifest.json"
        path.write_text(path.read_text() + " ", encoding="utf-8")
        with self.assertRaisesRegex(reserve.CheckError, "MANIFEST.sha256"):
            reserve.build(self.root, self.raw, self.output)

    def test_deterministic_refuses_overwrite_and_check_mode(self) -> None:
        reserve.build(self.root, self.raw, self.output)
        other = self.root / "other"
        reserve.build(self.root, self.raw, other)
        for name in (reserve.CANDIDATES, reserve.MANIFEST):
            self.assertEqual((self.output / name).read_bytes(), (other / name).read_bytes())
        with self.assertRaises(v01.DatasetError):
            reserve.build(self.root, self.raw, self.output)
        reserve.build(self.root, self.raw, self.output, check=True)
        path = self.output / reserve.CANDIDATES
        path.write_text(path.read_text() + "\n", encoding="utf-8")
        with self.assertRaises(reserve.CheckError):
            reserve.build(self.root, self.raw, self.output, check=True)


class BatchTests(unittest.TestCase):
    def test_batches_of_one_hundred(self) -> None:
        self.assertEqual([reserve.batch_of(rank) for rank in (1, 100, 101, 200, 201, 400, 401, 456)],
                         [1, 1, 2, 2, 3, 4, 5, 5])

    def test_rank_is_independent_of_input_order(self) -> None:
        rows = [{"question": f"Question {i} about angina.", "options": {"A": "a", "B": "b"}} for i in range(7)]
        forward = [row["id"] for row in reserve.rank_candidates(rows)]
        backward = [row["id"] for row in reserve.rank_candidates(list(reversed(rows)))]
        self.assertEqual(forward, backward)


if __name__ == "__main__":
    unittest.main()
