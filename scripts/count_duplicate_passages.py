#!/usr/bin/env python3
"""Count copies of identical passages in the top 10 of a retrieval (retrieval v2, step 3).

    python scripts/count_duplicate_passages.py --splits pilot test \\
        --output experiments/retrieval_checks/v1_bm25_k10_duplicates.json

Decided in docs/decisions/2026-12-09_retrieval_v2_development.md (entry of
2026-12-10 13:30 JST). Passages with the same book and the same text are
copies of one another. Counted per split:
- the passages in a question's list whose content equals that of a passage
  ranked higher in the same list (what the retrieval v2 rule skips);
- the questions with at least one such passage.

Only the retrieval records (passage ids and ranks) and the passage file are
read: no question file and no answer. The output holds counts and sha256
only, no question id and no passage id. The default is the v1 E_q, which this
script does not change.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from evidence.corpus import load_passages  # noqa: E402
from evidence.hybrid import content_groups  # noqa: E402
from experiment import inputs as data  # noqa: E402
from experiment.records import git_info, sha256_file, write_once_json  # noqa: E402

DEFINITION = ("copies: passages with the same book and the same text. copies_of_a_higher_ranked_passage: the "
              "passages in a question's list whose content equals that of a passage ranked higher in the same "
              "list; questions_with_such_copies: the questions with at least one")


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def count_copies(records: Iterable[Mapping[str, Any]], first_copy: Mapping[str, str]) -> dict[str, int]:
    questions = passages = copies = with_copies = 0
    for record in records:
        seen: set[str] = set()
        found = 0
        for passage in sorted(record["passages"], key=lambda p: p["rank"]):
            content = first_copy[passage["passage_id"]]
            found += content in seen
            seen.add(content)
        questions, passages = questions + 1, passages + len(record["passages"])
        copies, with_copies = copies + found, with_copies + (found > 0)
    return {"questions": questions, "passages": passages, "copies_of_a_higher_ranked_passage": copies,
            "questions_with_such_copies": with_copies}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--retrieval-dir", type=Path, default=data.RETRIEVAL_DIR, help="default: the v1 E_q")
    parser.add_argument("--splits", nargs="+", default=["pilot", "test"])
    parser.add_argument("--passages", type=Path, default=data.CORPUS_PASSAGES)
    parser.add_argument("--output", type=Path, help="write the counts here (written once)")
    args = parser.parse_args(argv)

    manifest_path = args.retrieval_dir / "manifest.json"
    passages_sha = sha256_file(args.passages)
    if json.loads(manifest_path.read_text(encoding="utf-8"))["corpus_passages_sha256"] != passages_sha:
        print(f"error: {args.retrieval_dir} was retrieved from another passage file", file=sys.stderr)
        return 2
    passages = load_passages(args.passages)
    groups = content_groups((p.book, p.text) for p in passages)
    first_copy = {p.id: passages[first].id for p, first in zip(passages, groups)}
    later = [position for position, first in enumerate(groups) if first != position]

    splits = {}
    for split in args.splits:
        path = args.retrieval_dir / f"{split}.jsonl"
        records = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
        splits[split] = {"records": rel(path), "records_sha256": sha256_file(path),
                         **count_copies(records, first_copy)}
    git = git_info(ROOT)
    result = {
        "purpose": "retrieval v2, step 3: copies of identical passages in a retrieval's top 10 "
                   "(docs/decisions/2026-12-09_retrieval_v2_development.md, 2026-12-10 13:30 JST)",
        "definition": DEFINITION,
        "retrieval": {"dir": rel(args.retrieval_dir), "manifest_sha256": sha256_file(manifest_path)},
        "corpus": {"passages": len(passages), "passages_sha256": passages_sha,
                   "groups_with_copies": len({groups[position] for position in later}), "later_copies": len(later)},
        "splits": splits,
        "git": {"commit": git["commit"], "dirty": git["dirty"]},
        "script_sha256": sha256_file(Path(__file__)),
    }
    if args.output:
        write_once_json(args.output, result)
    print(json.dumps({"corpus": result["corpus"], "splits": splits}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
