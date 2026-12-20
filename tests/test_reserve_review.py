"""Checks for the reserve review tool (fake data only; no real question or answer is read)."""

from __future__ import annotations

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import flag_reserve_candidates as flagger
import reserve_review as rr

try:
    import openpyxl
except ImportError:  # the sheet tests are skipped, as in the other sheet tests of this repository
    openpyxl = None

RULES = "# Scope rules (fixture)\n\nIntro.\n\n" + "".join(
    f"## {name}\n\nFixture text for {name}.\n\n" for name in [*rr.SECTIONS, "Labeling protocol"])
BATCH_SIZES = {1: 6, 2: 4, 3: 3}
AUTO_RANK = 8  # in batch 2
REASON = "Tests a cardiac concept."
SECRET = "Draft reason with private wording."


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_project(root: Path) -> list[dict]:
    review = root / rr.REVIEW
    review.mkdir(parents=True)
    rules = root / rr.SCOPE_RULES
    rules.parent.mkdir(parents=True)
    rules.write_text(RULES, encoding="utf-8")
    candidates, rank = [], 0
    for batch, n in BATCH_SIZES.items():
        for _ in range(n):
            rank += 1
            candidates.append({"id": f"mq_{rank:064x}", "question": f"Question {rank} about a heart finding?",
                               "options": {k: f"option {k} words alpha beta gamma {rank}" for k in "ABCD"},
                               "review_rank": rank, "review_batch": batch})
    (review / rr.CANDIDATES).write_text("".join(json.dumps(c, sort_keys=True) + "\n" for c in candidates),
                                        encoding="utf-8")
    (review / rr.MANIFEST).write_text(json.dumps({"files": {rr.CANDIDATES: sha(review / rr.CANDIDATES)},
                                                  "scope_rules": {"sha256": sha(rules)}}), encoding="utf-8")
    with (review / rr.FLAGS).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=flagger.FLAG_FIELDS)
        writer.writeheader()
        for c in candidates:
            auto = c["review_rank"] == AUTO_RANK
            writer.writerow({**{f: "" for f in flagger.FLAG_FIELDS}, "id": c["id"], "review_rank": c["review_rank"],
                             "review_batch": c["review_batch"], "exhibit_flag": "no", "quarantined":
                             "yes" if auto else "no", "auto_exclusion": flagger.QUARANTINE_REASON if auto else ""})
    (review / rr.FLAGS_MANIFEST).write_text(json.dumps({"files": {rr.FLAGS: sha(review / rr.FLAGS)}}),
                                            encoding="utf-8")
    return candidates


LABELS = {"in": ("yes", "yes", ""), "out": ("no", "no", "out_of_scope"), "unclear": ("unclear", "unclear", "")}


def write_drafts(project: Path, work: Path, batch: int, labels: dict | None = None) -> None:
    """labels: {(model, id): 'in' | 'out' | 'unclear'}; default 'in'."""
    labels = labels or {}
    for model in rr.MODELS:
        for part, rows in rr.package_ids(project, batch).items():
            lines = [",".join(rr.DRAFT_FIELDS)]
            for row in rows:
                cardio, include, reason = LABELS[labels.get((model, row["id"]), "in")]
                lines.append(f'{row["id"]},{cardio},{include},{reason},"Core rule","{SECRET}"')
            path = work / "drafts" / model / f"{rr.tag(batch)}_{part}.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def draft_path(work: Path, model: str = "chatgpt", batch: int = 1, part: str = "a") -> Path:
    return work / "drafts" / model / f"{rr.tag(batch)}_{part}.csv"


class Base(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.project, self.work = base / "repo", base / "work"
        self.project.mkdir()
        self.candidates = make_project(self.project)
        self.ids = {c["review_rank"]: c["id"] for c in self.candidates}

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def batch_ids(self, batch: int) -> list[str]:
        return [c["id"] for c in self.candidates if c["review_batch"] == batch]


class PackageTests(Base):
    def test_two_halves_with_verbatim_rules_and_no_auto_item(self) -> None:
        a, b = rr.make_drafting_packages(self.project, self.work, 1)
        self.assertEqual((a.name, b.name), ("b01_a.md", "b01_b.md"))
        text_a, text_b = a.read_text(encoding="utf-8"), b.read_text(encoding="utf-8")
        self.assertIn(RULES.rstrip("\n"), text_a)
        self.assertEqual([i for i in self.ids.values() if i in text_a], [self.ids[r] for r in (1, 2, 3)])
        self.assertEqual([i for i in self.ids.values() if i in text_b], [self.ids[r] for r in (4, 5, 6)])
        self.assertIn("Question 2 about a heart finding?", text_a)
        self.assertIn("- C. option C words alpha beta gamma 2", text_a)
        self.assertIn(",".join(rr.DRAFT_FIELDS), text_a)
        self.assertIn("3 lines", text_a)
        a2, b2 = rr.make_drafting_packages(self.project, self.work, 2)
        both = a2.read_text(encoding="utf-8") + b2.read_text(encoding="utf-8")
        self.assertNotIn(self.ids[AUTO_RANK], both)
        self.assertIn(self.ids[7], both)

    def test_refuses_overwrite_unknown_batch_and_work_dir_inside_repo(self) -> None:
        rr.make_drafting_packages(self.project, self.work, 1)
        with self.assertRaises(rr.ReviewError):
            rr.make_drafting_packages(self.project, self.work, 1)
        with self.assertRaises(rr.ReviewError):
            rr.make_drafting_packages(self.project, self.work, 9)
        with self.assertRaisesRegex(rr.ReviewError, "outside the repository"):
            rr.make_drafting_packages(self.project, self.project / "work", 1)

    def test_changed_scope_rules_are_rejected(self) -> None:
        (self.project / rr.SCOPE_RULES).write_text(RULES + "\nextra\n", encoding="utf-8")
        with self.assertRaisesRegex(rr.ReviewError, "sha256"):
            rr.make_drafting_packages(self.project, self.work, 1)


class DraftTests(Base):
    def test_valid_drafts_are_imported_with_agreement_counts(self) -> None:
        ids = self.batch_ids(1)
        write_drafts(self.project, self.work, 1, {("gemini", ids[0]): "out", ("claude", ids[1]): "unclear"})
        report = rr.import_drafts(self.project, self.work, 1)
        self.assertTrue(report["ok"])
        include = report["agreement"]["include_for_evaluation"]
        self.assertEqual((report["agreement"]["items"], include["all_three"]), (6, 4))
        self.assertEqual(include["pairwise"], {"chatgpt_gemini": 5, "chatgpt_claude": 5, "gemini_claude": 4})
        self.assertTrue(rr.imported_drafts_path(self.work, 1).is_file())

    def test_problems_are_listed_and_files_never_changed(self) -> None:
        write_drafts(self.project, self.work, 1)
        path = draft_path(self.work)
        lines = path.read_text(encoding="utf-8").splitlines()
        first, second, third = (lines[i].split(",", 5) for i in (1, 2, 3))
        first[2] = "Yes"                                         # value not allowed
        second[2], second[3] = "no", ""                          # include=no without a reason
        third[4] = '"Cardiac stuff"'                             # not a rule section
        lines[1:4] = [",".join(first), ",".join(second), ",".join(third)]
        lines.append(f'mq_extra,yes,yes,,"Core rule","{"x" * 201}"')  # extra id
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        before = path.read_bytes()
        draft_path(self.work, "gemini", 1, "b").unlink()
        report = rr.import_drafts(self.project, self.work, 1)
        self.assertFalse(report["ok"])
        problems = " ".join(report["files"]["drafts/chatgpt/b01_a.csv"]["problems"])
        for text in ("'Yes' is not one of", "exclusion_reason is empty", "rule_applied does not name",
                     "not in the package"):
            self.assertIn(text, problems)
        self.assertEqual(report["files"]["drafts/gemini/b01_b.csv"]["problems"], ["file is missing"])
        self.assertEqual(path.read_bytes(), before)
        self.assertFalse(rr.imported_drafts_path(self.work, 1).exists())
        self.assertNotIn(SECRET, json.dumps(report))

    def test_missing_ids_long_reason_header_and_field_count(self) -> None:
        write_drafts(self.project, self.work, 1)
        path = draft_path(self.work)
        lines = path.read_text(encoding="utf-8").splitlines()
        lines[1] = lines[1].replace(SECRET, "y" * 201)
        lines[2] = lines[2].replace('"Core rule",', "Core rule,").replace(f'"{SECRET}"', "a, b")
        del lines[3]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        problems = " ".join(rr.import_drafts(self.project, self.work, 1)["files"]["drafts/chatgpt/b01_a.csv"]
                            ["problems"])
        self.assertIn("201 characters", problems)
        self.assertIn("7 fields instead of 6", problems)
        self.assertIn("id(s) of the package missing", problems)
        path.write_text("ID,cardiology\n", encoding="utf-8")
        report = rr.import_drafts(self.project, self.work, 1)
        self.assertIn("header must be exactly", report["files"]["drafts/chatgpt/b01_a.csv"]["problems"][0])

    def test_option_words_warn_and_fences_bom_and_spaces_are_tolerated(self) -> None:
        write_drafts(self.project, self.work, 1)
        path = draft_path(self.work)
        lines = path.read_text(encoding="utf-8").splitlines()
        lines[1] = lines[1].replace(SECRET, "Points to option B words alpha beta.")
        lines[2] = ", ".join(lines[2].split(","))
        path.write_text("﻿```csv\n" + "\n".join(lines) + "\n```\n", encoding="utf-8")
        report = rr.import_drafts(self.project, self.work, 1)
        self.assertTrue(report["ok"], report)
        warnings = report["files"]["drafts/chatgpt/b01_a.csv"]["warnings"]
        self.assertEqual(len(warnings), 1)
        self.assertIn("consecutive words of an option", warnings[0])
        self.assertNotIn("alpha", warnings[0])

    def test_option_overlap_needs_four_consecutive_words(self) -> None:
        options = {"A": "increased left ventricular end-diastolic pressure", "B": "aortic stenosis"}
        self.assertTrue(rr.option_overlap("Tests left ventricular end-diastolic pressure.", options))
        self.assertFalse(rr.option_overlap("Tests aortic stenosis severity.", options))
        self.assertFalse(rr.option_overlap("Tests increased left ventricular mass.", options))

    def test_rule_applied_format(self) -> None:
        for value in ("Core rule", "Core: incidental murmur", "Pharmacology: drug selection; Other: exhibit",
                      "vascular disease", "Neurological injury: cardiac source"):
            self.assertIsNone(rr.rule_problem(value), value)
        for value in ("", "Cardiology", "Core; hemodynamic mechanism", "Core;"):
            self.assertIsNotNone(rr.rule_problem(value), value)


def fill(path: Path, decisions: dict[str, dict]) -> None:
    wb = openpyxl.load_workbook(path)
    ws = wb[rr.SHEET]
    header = [c.value for c in ws[1]]
    for row in ws.iter_rows(min_row=2):
        cid = row[header.index("id")].value
        for field, value in decisions.get(cid, {}).items():
            row[header.index(field)].value = value
    wb.save(path)


INCLUDE = {"is_cardiology": "yes", "include_for_evaluation": "yes", "rule_applied": "Core rule",
           "reason_and_evidence": REASON}
EXCLUDE = {"is_cardiology": "no", "include_for_evaluation": "no", "exclusion_reason": "out_of_scope",
           "rule_applied": "Core", "reason_and_evidence": "Tests a renal concept."}


@unittest.skipIf(openpyxl is None, "openpyxl not installed")
class SheetAndDecisionTests(Base):
    def prepare(self, batch: int) -> Path:
        write_drafts(self.project, self.work, batch, {("claude", self.batch_ids(batch)[0]): "out"})
        self.assertTrue(rr.import_drafts(self.project, self.work, batch)["ok"])
        return rr.make_adjudication_sheet(self.project, self.work, batch)

    def complete(self, batch: int, changes: dict | None = None) -> dict:
        path = self.prepare(batch)
        decisions = {cid: dict(INCLUDE) for cid in self.batch_ids(batch) if cid != self.ids[AUTO_RANK]}
        decisions[self.batch_ids(batch)[-1]] = dict(EXCLUDE)
        for cid, change in (changes or {}).items():
            decisions[cid] = {**decisions[cid], **change}
        fill(path, decisions)
        return rr.import_decisions(self.project, self.work, batch, "2026-12-09")

    def test_sheet_layout_drafts_agreement_and_auto_row(self) -> None:
        path = self.prepare(2)
        ws = openpyxl.load_workbook(path)[rr.SHEET]
        header = [c.value for c in ws[1]]
        self.assertEqual(header, rr.FIXED_COLUMNS + list(rr.FINAL_FIELDS))
        rows = [dict(zip(header, r)) for r in ws.iter_rows(min_row=2, values_only=True)]
        self.assertEqual([r["review_rank"] for r in rows], [7, 8, 9, 10])
        self.assertEqual([r["agreement"] for r in rows], ["no", "auto", "yes", "yes"])
        self.assertEqual(rows[0]["differs_on"], "is_cardiology, include_for_evaluation, exclusion_reason")
        self.assertEqual((rows[0]["include_chatgpt"], rows[0]["include_claude"]), ("yes", "no"))
        self.assertIn(SECRET, rows[0]["draft_gemini"])
        self.assertIn("AUTO-EXCLUDED", rows[1]["auto_flags"])
        self.assertEqual(rows[1]["exclusion_reason"], "near_duplicate_across_source_splits")
        self.assertTrue(all(r["is_cardiology"] is None for r in rows if r["agreement"] != "auto"))
        with self.assertRaises(rr.ReviewError):
            rr.make_adjudication_sheet(self.project, self.work, 2)
        with self.assertRaisesRegex(rr.ReviewError, "already made"):
            rr.import_drafts(self.project, self.work, 2)

    def test_import_appends_decisions_in_order_and_never_overwrites(self) -> None:
        summary = self.complete(1)
        self.assertEqual((summary["included"], summary["excluded"]), (5, {"out_of_scope": 1}))
        with self.assertRaisesRegex(rr.ReviewError, "never overwritten"):
            rr.import_decisions(self.project, self.work, 1, "2026-12-09")
        self.complete(2)
        rows = rr.read_decisions(self.project)
        self.assertEqual(list(rows[0]), rr.DECISION_COLUMNS)
        self.assertEqual([int(r["review_rank"]) for r in rows], list(range(1, 11)))
        auto = next(r for r in rows if r["id"] == self.ids[AUTO_RANK])
        self.assertEqual((auto["is_cardiology"], auto["labeling_note"]), ("not_assessed", rr.AUTO_NOTE))
        other = rows[0]
        self.assertEqual((other["reviewer"], other["review_date"], other["labeling_note"], other["review_batch"]),
                         ("SHUN QI", "2026-12-09", f"{rr.LLM_NOTE}; {rr.REASON_NOTES[1]}", "1"))
        second = next(r for r in rows if r["review_batch"] == "2" and r["id"] != self.ids[AUTO_RANK])
        self.assertEqual(second["labeling_note"], f"{rr.LLM_NOTE}; {rr.REASON_NOTES[2]}")
        self.assertEqual(rr.labeling_note("x", 3, False), rr.LLM_NOTE)  # no reason note recorded for batch 3
        revised = rr.REASON_REVISED[0]
        self.assertEqual(rr.labeling_note(revised, 1, False),
                         f"{rr.LLM_NOTE}; {rr.REASON_NOTES[1]}; {rr.ROW_NOTES[revised]}")
        self.assertEqual(len(rr.ROW_NOTES), 8)
        self.assertEqual(rr.completed_batches(self.project), [1, 2])

    def test_batches_must_be_imported_in_order(self) -> None:
        self.prepare(2)
        with self.assertRaisesRegex(rr.ReviewError, "in order"):
            rr.import_decisions(self.project, self.work, 2, "2026-12-09")

    def assert_rejected(self, changes: dict, message: str) -> None:
        with self.assertRaisesRegex(rr.ReviewError, message):
            self.complete(1, changes)
        self.assertFalse((self.project / rr.REVIEW / rr.DECISIONS).exists())

    def test_unclear_is_rejected(self) -> None:
        self.assert_rejected({self.ids[1]: {"include_for_evaluation": "unclear"}}, "'unclear'")

    def test_included_item_needs_scope_and_no_reason(self) -> None:
        self.assert_rejected({self.ids[1]: {"exclusion_reason": "source_quality"}}, "empty exclusion_reason")

    def test_rule_must_name_a_section(self) -> None:
        self.assert_rejected({self.ids[1]: {"rule_applied": "Cardiology"}}, "rule_applied")

    def test_reason_must_not_repeat_option_words(self) -> None:
        self.assert_rejected({self.ids[2]: {"reason_and_evidence": "Option D words alpha beta here."}},
                             "consecutive words")

    def test_unresolved_boundary_case_needs_other_section(self) -> None:
        change = {"is_cardiology": "no", "include_for_evaluation": "no",
                  "exclusion_reason": "unresolved_boundary_case", "rule_applied": "Core"}
        self.assert_rejected({self.ids[1]: change}, "Other boundary cases")
        (self.project / rr.REVIEW / rr.DECISIONS).unlink(missing_ok=True)
        for path in self.work.glob("adjudication_b01*"):
            path.unlink()
        (self.work / "imported" / "adjudication_b01_blank.json").unlink()
        summary = self.complete(1, {self.ids[1]: {**change, "rule_applied": "Other boundary cases: risk factor"}})
        self.assertEqual(summary["excluded"]["unresolved_boundary_case"], 1)

    def test_edited_fixed_column_or_auto_row_is_rejected(self) -> None:
        path = self.prepare(2)
        decisions = {cid: dict(INCLUDE) for cid in self.batch_ids(2) if cid != self.ids[AUTO_RANK]}
        fill(path, {**decisions, self.ids[7]: {**INCLUDE, "question": "Edited question"},
                    self.ids[AUTO_RANK]: {"include_for_evaluation": "yes"}})
        self.complete(1)
        with self.assertRaises(rr.ReviewError) as caught:
            rr.import_decisions(self.project, self.work, 2, "2026-12-09")
        self.assertIn("fixed column", str(caught.exception))
        self.assertIn("AUTO row", str(caught.exception))
        self.assertEqual(rr.completed_batches(self.project), [1])

    def test_reordered_rows_are_rejected(self) -> None:
        path = self.prepare(1)
        wb = openpyxl.load_workbook(path)
        ws = wb[rr.SHEET]
        second = [c.value for c in ws[3]]
        for c, value in enumerate([c.value for c in ws[2]], 1):
            ws.cell(row=3, column=c, value=value)
        for c, value in enumerate(second, 1):
            ws.cell(row=2, column=c, value=value)
        wb.save(path)
        with self.assertRaisesRegex(rr.ReviewError, "reordered"):
            rr.import_decisions(self.project, self.work, 1, "2026-12-09")

    def test_agreement_status_and_stop(self) -> None:
        self.complete(1)
        with self.assertRaisesRegex(rr.ReviewError, "at least 2"):
            rr.record_stop(self.project, 1, "2026-12-10 10:00 JST")
        self.complete(2)
        result = rr.compute_agreement(self.project, self.work)
        self.assertEqual(result["completed_batches"], [1, 2])
        self.assertEqual(result["batches"]["2"]["items"], 3)
        self.assertEqual(result["cumulative"]["items"], 9)
        self.assertEqual(result["cumulative"]["include_for_evaluation"]["all_three"], 7)
        text = (self.project / rr.REVIEW / rr.AGREEMENT).read_text(encoding="utf-8")
        self.assertNotIn(SECRET, text)
        state = rr.status(self.project)
        self.assertEqual((state["completed_batches"], state["next_batch"], state["may_stop_now"]), ([1, 2], 3, True))
        # batch 1: 5 included + 1 excluded; batch 2: 2 included + 1 excluded + 1 automatic exclusion
        self.assertEqual(state["cumulative"]["included"], 7)
        with self.assertRaisesRegex(rr.ReviewError, "exactly"):
            rr.record_stop(self.project, 3, "2026-12-10 10:00 JST")
        stop = rr.record_stop(self.project, 2, "2026-12-10 10:00 JST")
        self.assertEqual((stop["stop_after_batch"], stop["included"]), (2, 7))
        with self.assertRaisesRegex(rr.ReviewError, "cannot be changed"):
            rr.record_stop(self.project, 2, "2026-12-10 11:00 JST")


class CommandLineTests(Base):
    def test_status_and_errors_exit_cleanly(self) -> None:
        self.assertEqual(rr.main(["--project-root", str(self.project), "status"]), 0)
        self.assertEqual(rr.main(["--project-root", str(self.project), "make-drafting-packages", "--batch", "9",
                                  "--work-dir", str(self.work)]), 1)


if __name__ == "__main__":
    unittest.main()
