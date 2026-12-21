"""Checks for freezing thesis-v0.3 (fake data only; no real question or answer is read)."""

from __future__ import annotations

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import build_thesis_dataset as v01
import flag_reserve_candidates as flagger
import freeze_thesis_v03 as freeze
import reserve_review as rr

RULES = "# Scope rules (fixture)\n\n## Core rule\n\nFixture.\n"
SENTINEL = "EXPLANATION-SENTINEL"
BATCHES = {1: [1, 2, 3, 4], 2: [5, 6, 7], 3: [8, 9]}
AUTO_RANK = 6
# rank -> (is_cardiology, include, exclusion_reason)
DECIDED = {1: ("yes", "yes", ""), 2: ("no", "no", "out_of_scope"), 3: ("yes", "yes", ""),
           4: ("yes", "no", "near_duplicate"), 5: ("yes", "yes", ""), 7: ("yes", "no", "essential_missing_exhibit"),
           8: ("yes", "yes", ""), 9: ("yes", "yes", "")}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(freeze.jsonl_text(rows), encoding="utf-8")


def listing(version_dir: Path) -> None:
    lines = [sha(p) + "  " + p.relative_to(version_dir).as_posix()
             for p in sorted(version_dir.rglob("*")) if p.is_file() and p.name != "MANIFEST.sha256"]
    (version_dir / "MANIFEST.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")


def mcq(question: str) -> dict:
    row = {"question": question, "options": {k: f"{k.lower()}ption text for {question[:12]}" for k in "ABCD"}}
    return {"id": v01.case_id(row), **row}


class Fixture:
    def __init__(self, root: Path) -> None:
        self.root, self.parent, self.review = root, root / "thesis-v0.2", root / "review"
        self.raw, self.output = root / "raw.jsonl", root / "out" / "thesis-v0.3"
        self.tests = [mcq("Original test question one?"), mcq("Original test question two?")]
        self.reserve = {rank: {**mcq(f"Reserve question number {rank}?"), "review_rank": rank, "review_batch": batch}
                        for batch, ranks in BATCHES.items() for rank in ranks}
        self.write_parent()
        self.write_raw()
        self.write_review()

    def write_parent(self) -> None:
        p = self.parent
        jsonl(p / "inputs/test_questions.jsonl", [{k: t[k] for k in freeze.INPUT_FIELDS} for t in self.tests])
        jsonl(p / "evaluator_only/test_answers.jsonl",
              [{"id": t["id"], "answer_idx": "A", "answer": t["options"]["A"], "original_split": "test"}
               for t in self.tests])
        dev = mcq("Development question?")
        jsonl(p / "inputs/pilot_questions.jsonl", [dev])
        jsonl(p / "inputs/reviewed_train_questions.jsonl", [dev])
        jsonl(p / "evaluator_only/pilot_gold.jsonl", [{"id": dev["id"], "answer_idx": "C"}])
        jsonl(p / "evaluator_only/reviewed_train_gold.jsonl", [{"id": dev["id"], "answer_idx": "C"}])
        (p / "review").mkdir()
        (p / "review/scope_rules.md").write_text(RULES, encoding="utf-8")
        (p / "quarantine").mkdir()
        (p / "quarantine/never_evaluate_ids.json").write_text(
            json.dumps([self.reserve[AUTO_RANK]["id"], mcq("Excluded test variant?")["id"]]), encoding="utf-8")
        (p / "manifest.json").write_text(json.dumps({"evaluation_ids": [t["id"] for t in self.tests]}),
                                         encoding="utf-8")
        listing(p)

    def write_raw(self) -> None:
        rows = [{"question": r["question"], "options": r["options"], "answer_idx": "B", "answer": r["options"]["B"],
                 "split": "train", "explanation": SENTINEL} for r in self.reserve.values()]
        rows += [{"question": t["question"], "options": t["options"], "answer_idx": "A", "answer": t["options"]["A"],
                  "split": "test", "explanation": SENTINEL} for t in self.tests]
        self.raw.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def write_review(self, decided_batches: tuple[int, ...] = (1, 2), stop_after: int | None = 2) -> None:
        r = self.review
        r.mkdir(exist_ok=True)
        candidates = list(self.reserve.values())
        jsonl(r / rr.CANDIDATES, candidates)
        (r / rr.MANIFEST).write_text(json.dumps({
            "files": {rr.CANDIDATES: sha(r / rr.CANDIDATES)}, "scope_rules": {"sha256": sha(self.parent /
                                                                                          "review/scope_rules.md")},
            "sources": [{"role": "local_raw_source_not_bundled", "sha256": sha(self.raw)}]}), encoding="utf-8")
        with (r / rr.FLAGS).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=flagger.FLAG_FIELDS)
            writer.writeheader()
            for c in candidates:
                auto = c["review_rank"] == AUTO_RANK
                writer.writerow({**{f: "" for f in flagger.FLAG_FIELDS}, "id": c["id"],
                                 "review_rank": c["review_rank"], "review_batch": c["review_batch"],
                                 "auto_exclusion": flagger.QUARANTINE_REASON if auto else ""})
        (r / rr.FLAGS_MANIFEST).write_text(json.dumps({"files": {rr.FLAGS: sha(r / rr.FLAGS)}}), encoding="utf-8")
        self.write_decisions([rank for b in decided_batches for rank in BATCHES[b]])
        (r / rr.AGREEMENT).write_text(json.dumps({"completed_batches": list(decided_batches)}), encoding="utf-8")
        if stop_after is not None:
            (r / rr.STOP).write_text(json.dumps({"stop_after_batch": stop_after,
                                                 "completed_batches": list(range(1, stop_after + 1))}),
                                     encoding="utf-8")

    def write_decisions(self, ranks: list[int], change: dict | None = None) -> None:
        rows = []
        for rank in ranks:
            c = self.reserve[rank]
            if rank == AUTO_RANK:
                final, note = dict(rr.AUTO_DECISION), rr.AUTO_NOTE
            else:
                cardio, include, reason = DECIDED[rank]
                final = {"is_cardiology": cardio, "include_for_evaluation": include, "exclusion_reason": reason,
                         "rule_applied": "Core rule", "reason_and_evidence": "Tests a cardiovascular concept."}
                note = rr.LLM_NOTE
            final.update((change or {}).get(rank, {}))
            rows.append({"id": c["id"], "review_number": rank, **final, "reviewer": "SHUN QI",
                         "review_date": "2026-12-09", "labeling_note": note, "review_rank": rank,
                         "review_batch": c["review_batch"]})
        with (self.review / rr.DECISIONS).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rr.DECISION_COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

    def run(self, output: Path | None = None) -> dict:
        return freeze.freeze(self.parent, self.review, self.raw, output or self.output, frozen_on="2026-12-12")


def answer_keys(value) -> bool:
    if isinstance(value, dict):
        return bool({"answer", "answer_idx"} & set(value)) or any(answer_keys(v) for v in value.values())
    if isinstance(value, list):
        return any(answer_keys(v) for v in value)
    return False


class FreezeV03Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.fx = Fixture(Path(self.tmp.name))

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def ids(self, *ranks: int) -> list[str]:
        return [self.fx.reserve[rank]["id"] for rank in ranks]

    def test_original_28_are_byte_identical_and_extension_follows_review_order(self) -> None:
        manifest = self.fx.run()
        out, parent = self.fx.output, self.fx.parent
        for relative in freeze.CARRIED:
            self.assertEqual((out / relative).read_bytes(), (parent / relative).read_bytes(), relative)
        ext = v01.read_jsonl(out / "inputs/test_ext_questions.jsonl")
        self.assertEqual([row["id"] for row in ext], self.ids(1, 3, 5))
        self.assertTrue(all(set(row) == {"id", "question", "options"} for row in ext))
        self.assertEqual((out / "inputs/test_all_questions.jsonl").read_text(),
                         (parent / "inputs/test_questions.jsonl").read_text()
                         + (out / "inputs/test_ext_questions.jsonl").read_text())
        answers = v01.read_jsonl(out / "evaluator_only/test_ext_answers.jsonl")
        self.assertEqual([(a["id"], a["answer_idx"], a["original_split"]) for a in answers],
                         [(cid, "B", "train") for cid in self.ids(1, 3, 5)])
        all_answers = v01.read_jsonl(out / "evaluator_only/test_all_answers.jsonl")
        self.assertEqual([a["original_split"] for a in all_answers], ["test", "test", "train", "train", "train"])
        self.assertEqual(manifest["counts"]["source_partitions"], {"test": 2, "train": 3})
        self.assertEqual(manifest["evaluation_ids"]["extension"], self.ids(1, 3, 5))
        self.assertEqual(manifest["counts"]["reserve_excluded"],
                         {"essential_missing_exhibit": 1, "near_duplicate": 1,
                          "near_duplicate_across_source_splits": 1, "out_of_scope": 1})

    def test_answers_only_in_evaluator_only(self) -> None:
        self.fx.run()
        out = self.fx.output
        for path in out.rglob("*"):
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8")
            self.assertNotIn(SENTINEL, text)
            if "evaluator_only" in path.parts:
                continue
            self.assertNotIn("answer_idx", text, path.name)
            if path.suffix == ".jsonl":
                self.assertFalse(any(answer_keys(row) for row in v01.read_jsonl(path)), path.name)
            if path.suffix == ".json":
                self.assertFalse(answer_keys(json.loads(text)), path.name)

    def test_review_quarantine_and_checksums(self) -> None:
        manifest = self.fx.run()
        out = self.fx.output
        self.assertEqual((out / "review/scope_rules.md").read_text(), RULES)
        for name in freeze.REVIEW_COPIES:
            self.assertEqual((out / "review" / name).read_bytes(), (self.fx.review / name).read_bytes())
        quarantine = json.loads((out / "quarantine/never_evaluate_ids.json").read_text())
        parent = json.loads((self.fx.parent / "quarantine/never_evaluate_ids.json").read_text())
        self.assertEqual(set(quarantine), set(parent) | set(self.ids(4)))
        self.assertEqual(manifest["new_never_evaluate_ids"], self.ids(4))
        listed = freeze.listed_checksums(out)
        files = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
        self.assertEqual(set(listed), files - {"MANIFEST.sha256"})
        self.assertTrue(all(freeze.sha256(out / rel) == digest for rel, digest in listed.items()))

    def test_deterministic_and_never_overwrites(self) -> None:
        self.fx.run()
        other = self.fx.root / "again" / "thesis-v0.3"
        self.fx.run(other)
        self.assertEqual((other / "MANIFEST.sha256").read_bytes(), (self.fx.output / "MANIFEST.sha256").read_bytes())
        with self.assertRaisesRegex(freeze.FreezeError, "immutable"):
            self.fx.run()

    def test_only_batches_up_to_the_stop_are_frozen(self) -> None:
        self.fx.write_review(decided_batches=(1, 2, 3), stop_after=3)
        manifest = self.fx.run()
        self.assertEqual(manifest["evaluation_ids"]["extension"], self.ids(1, 3, 5, 8, 9))
        self.assertEqual(manifest["counts"]["review_batches_completed"], 3)

    def assert_refused(self, message: str) -> None:
        with self.assertRaisesRegex(freeze.FreezeError, message):
            self.fx.run()
        self.assertFalse(self.fx.output.exists())

    def test_decisions_beyond_the_stop_are_refused(self) -> None:
        self.fx.write_review(decided_batches=(1, 2, 3), stop_after=2)
        (self.fx.review / rr.AGREEMENT).write_text(json.dumps({"completed_batches": [1, 2]}))
        self.assert_refused("beyond the stopping point")

    def test_missing_or_early_stopping_point_is_refused(self) -> None:
        (self.fx.review / rr.STOP).unlink()
        self.assert_refused("stopping_point.json is missing")
        self.fx.write_review(decided_batches=(1,), stop_after=1)
        self.assert_refused("after batch 2 or later")

    def test_incomplete_batch_is_refused(self) -> None:
        self.fx.write_decisions([1, 2, 3, 4, 5, 6])
        self.assert_refused(r"not completely imported: batch 2 \(1 missing\)")

    def test_unclear_or_invalid_decision_is_refused(self) -> None:
        self.fx.write_decisions([1, 2, 3, 4, 5, 6, 7], {3: {"include_for_evaluation": "unclear"}})
        self.assert_refused("'unclear'")
        self.fx.write_decisions([1, 2, 3, 4, 5, 6, 7], {3: {"exclusion_reason": "source_quality"}})
        self.assert_refused("empty exclusion_reason")

    def test_changed_automatic_exclusion_is_refused(self) -> None:
        self.fx.write_decisions([1, 2, 3, 4, 5, 6, 7], {AUTO_RANK: {"include_for_evaluation": "yes",
                                                                    "exclusion_reason": ""}})
        self.assert_refused("AUTO row")

    def test_agreement_must_cover_the_completed_batches(self) -> None:
        (self.fx.review / rr.AGREEMENT).write_text(json.dumps({"completed_batches": [1]}))
        self.assert_refused("draft_agreement.json")

    def test_changed_inputs_are_refused(self) -> None:
        path = self.fx.parent / "inputs/pilot_questions.jsonl"
        path.write_text(path.read_text() + "\n")
        self.assert_refused("parent checksum mismatch")

    def test_changed_review_files_and_raw_are_refused(self) -> None:
        candidates = self.fx.review / rr.CANDIDATES
        original = candidates.read_bytes()
        candidates.write_bytes(original + b"\n")
        self.assert_refused("does not match")
        candidates.write_bytes(original)
        self.fx.raw.write_text(self.fx.raw.read_text() + "\n")
        self.assert_refused("raw file differs")

    def test_inconsistent_raw_answer_is_rejected(self) -> None:
        rows = [json.loads(line) for line in self.fx.raw.read_text().splitlines()]
        rows[0]["answer"] = "text that is not an option"
        self.fx.raw.write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.fx.write_review()
        with self.assertRaisesRegex(v01.DatasetError, "answer text and answer_idx disagree"):
            self.fx.run()


if __name__ == "__main__":
    unittest.main()
