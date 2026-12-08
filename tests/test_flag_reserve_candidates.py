"""Checks for the automatic reserve flags (fake data only)."""

from __future__ import annotations

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import build_reserve_candidates as reserve
import build_thesis_dataset as v01
import flag_reserve_candidates as flags

SENTINEL = "SENTINEL-ANSWER-TEXT"
OPTIONS = {"A": "choice one", "B": "choice two"}


def words(prefix: str, n: int = 60) -> str:
    return " ".join(f"{prefix}{i}" for i in range(n))


def item(question: str, options: dict | None = None) -> dict:
    row = {"question": question, "options": options or OPTIONS}
    return {"id": v01.case_id(row), **row}


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def write_listing(version_dir: Path) -> None:
    listing = [hashlib.sha256(p.read_bytes()).hexdigest() + "  " + p.relative_to(version_dir).as_posix()
               for p in sorted(version_dir.rglob("*")) if p.is_file() and p.name != "MANIFEST.sha256"]
    (version_dir / "MANIFEST.sha256").write_text("\n".join(listing) + "\n", encoding="utf-8")


class Fixture:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.inherited_stem = item("Inherited vignette about murmur " + words("i"))
        self.dev = item("Development vignette about angina " + words("d"))
        self.pilot = item("Pilot vignette about angina " + words("p"))
        self.reserve = {
            "near_dev": item("Development vignette about angina " + words("d") + " extra"),
            "picture": item("The picture below shows an ECG " + words("q")),
            "pair_a": item("Reserve pair vignette about ECG " + words("r")),
            "pair_b": item("Reserve pair vignette about ECG " + words("r") + " not"),
            "quarantined": item("Quarantined vignette about endocarditis " + words("s")),
            "figures": item("Figures 1 and 2 show the ECG " + words("t")),
            "same_stem": item(self.inherited_stem["question"], {"A": "other one", "B": "other two"}),
        }
        self.tests = [item("Test vignette with a picture of the ECG " + words("u")),
                      item("Test vignette whose figure shows the ECG " + words("v")),
                      item("Test vignette about myocarditis " + words("w"))]
        self.write()

    def write(self) -> None:
        root = self.root
        candidates = [{**row, "review_rank": rank, "review_batch": reserve.batch_of(rank)}
                      for rank, row in enumerate(self.reserve.values(), 1)]
        review = root / reserve.OUTPUT
        write_jsonl(review / reserve.CANDIDATES, candidates)
        (review / reserve.MANIFEST).write_text(json.dumps({"files": {
            reserve.CANDIDATES: reserve.sha256_file(review / reserve.CANDIDATES)}}), encoding="utf-8")

        v01_dir = root / flags.V01
        write_jsonl(v01_dir / "inputs/prospective_test_questions.jsonl", self.tests)
        (v01_dir / "manifest.json").write_text(json.dumps({"counts": {
            "prospective_test_candidates": 3, "pilot_cases": 1, "reviewed_train_cases": 2,
            "legacy_unique_candidates": 3, "prospective_test_visual_reference_flags": 1}}), encoding="utf-8")
        write_listing(v01_dir)

        v02_dir = root / flags.V02
        write_jsonl(v02_dir / "inputs/test_questions.jsonl", [self.tests[1]])
        write_jsonl(v02_dir / "inputs/pilot_questions.jsonl", [self.pilot])
        write_jsonl(v02_dir / "inputs/reviewed_train_questions.jsonl", [self.pilot, self.dev])
        (v02_dir / "quarantine").mkdir(parents=True)
        (v02_dir / "quarantine/never_evaluate_ids.json").write_text(
            json.dumps([self.reserve["quarantined"]["id"], self.tests[2]["id"]]), encoding="utf-8")
        (v02_dir / "manifest.json").write_text(json.dumps({"evaluation_ids": [self.tests[1]["id"]]}),
                                               encoding="utf-8")
        (v02_dir / "evaluator_only").mkdir()
        (v02_dir / "evaluator_only/test_answers.jsonl").write_text(json.dumps({"answer": SENTINEL}) + "\n")
        write_listing(v02_dir)

        processed = [{"question": row["question"], "options": row["options"], "split": "train",
                      "answer_idx": "A", "answer": SENTINEL, "matched_terms": [SENTINEL]}
                     for row in (self.inherited_stem, self.dev, self.pilot)]
        for relative in v01.SOURCES.values():
            write_jsonl(root / relative, processed)


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


class FlagTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.fx = Fixture(self.root)
        self.manifest = flags.build(self.root)
        self.review = self.root / reserve.OUTPUT
        self.rows = {row["id"]: row for row in read_csv(self.review / flags.FLAGS)}
        self.pairs = read_csv(self.review / flags.PAIRS)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def flag(self, key: str) -> dict:
        return self.rows[self.fx.reserve[key]["id"]]

    def test_exhibit_pattern_adds_picture_and_plural_figures(self) -> None:
        self.assertEqual((self.flag("picture")["exhibit_flag"], self.flag("picture")["matched_terms"]),
                         ("yes", "picture"))
        self.assertEqual(self.flag("figures")["matched_terms"], "figures")
        self.assertEqual(self.flag("pair_a")["exhibit_flag"], "no")
        for text in ["the figure", "an image", "shown above", "a radiograph", "the diagram"]:
            self.assertTrue(flags.OLD_EXHIBIT.search(text) and flags.NEW_EXHIBIT.search(text))
        self.assertIsNone(flags.NEW_EXHIBIT.search("configured disfigurement"))

    def test_recheck_of_test_candidates_reports_new_flags_only(self) -> None:
        recheck = self.manifest["test_candidate_exhibit_recheck"]
        self.assertEqual((recheck["old_pattern_flags"], recheck["new_pattern_flags"]), (1, 2))
        self.assertEqual([row["id"] for row in recheck["flagged_only_by_new_pattern"]], [self.fx.tests[0]["id"]])

    def test_near_duplicates_against_development_pool_and_within_reserve(self) -> None:
        near_dev = self.flag("near_dev")
        self.assertEqual(near_dev["near_duplicate_of"], self.fx.dev["id"])
        self.assertEqual(near_dev["near_duplicate_sets"], "dev_pool,inherited_pool")
        a, b = self.flag("pair_a"), self.flag("pair_b")
        self.assertEqual((a["near_duplicate_of"], b["near_duplicate_of"]), (b["id"], a["id"]))
        reserve_pairs = [p for p in self.pairs if p["other_sets"] == "reserve"]
        self.assertEqual(len(reserve_pairs), 1)
        self.assertEqual((reserve_pairs[0]["reserve_id"], reserve_pairs[0]["other_review_rank"]), (a["id"], "4"))
        self.assertEqual(self.manifest["counts"]["near_duplicate_pairs"], 2)

    def test_identical_stem_is_reported_by_stem_id_not_as_pair(self) -> None:
        same = self.flag("same_stem")
        self.assertEqual(same["same_stem_as"], self.fx.inherited_stem["id"])
        self.assertEqual(same["near_duplicate_of"], "")

    def test_quarantined_reserve_item_is_auto_excluded(self) -> None:
        row = self.flag("quarantined")
        self.assertEqual((row["quarantined"], row["auto_exclusion"]), ("yes", flags.QUARANTINE_REASON))
        self.assertEqual(self.flag("picture")["auto_exclusion"], "")
        self.assertEqual([q["id"] for q in self.manifest["counts"]["quarantined"]], [row["id"]])

    def test_no_answer_text_in_outputs(self) -> None:
        for name in (flags.FLAGS, flags.PAIRS, flags.FLAGS_MANIFEST):
            text = (self.review / name).read_text(encoding="utf-8")
            self.assertNotIn(SENTINEL, text)
            self.assertNotIn("answer_idx", text)

    def test_check_mode_overwrite_and_tampered_inputs(self) -> None:
        flags.build(self.root, check=True)
        with self.assertRaises(flags.FlagError):
            flags.build(self.root)
        path = self.review / reserve.CANDIDATES
        path.write_text(path.read_text() + "\n", encoding="utf-8")
        with self.assertRaisesRegex(flags.FlagError, "does not match"):
            flags.build(self.root, check=True)

    def test_old_pattern_count_must_match_parent(self) -> None:
        v01_dir = self.root / flags.V01
        manifest = json.loads((v01_dir / "manifest.json").read_text())
        manifest["counts"]["prospective_test_visual_reference_flags"] = 2
        (v01_dir / "manifest.json").write_text(json.dumps(manifest))
        write_listing(v01_dir)
        with self.assertRaisesRegex(flags.FlagError, "old pattern"):
            flags.build(self.root, check=True)


if __name__ == "__main__":
    unittest.main()
