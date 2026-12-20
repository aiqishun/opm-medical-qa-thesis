#!/usr/bin/env python3
"""Retrieve a fixed BM25 passage set E_q for every question, once, for all conditions.

Queries use the question stem and the four option texts only. The output stores
passage identifiers and scores, not textbook text, so it can be committed to a
public repository; agents resolve the text from the local corpus.

    python3 scripts/retrieve_evidence.py                      # pilot and test (thesis-v0.2)
    python3 scripts/retrieve_evidence.py --splits test_ext    # extension questions (thesis-v0.3), own directory
    python3 scripts/retrieve_evidence.py --splits test --check   # recompute and compare with the stored file

An existing file is never overwritten with different content: if any output
file differs from what is stored, the script stops and writes nothing.
``--check`` writes nothing at all and exits 1 unless every stored retrieval
file is byte-identical to the recomputed one.

The script also checks that no question stem appears verbatim in the corpus.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evidence.bm25 import STOPWORDS, BM25Index, tokenize  # noqa: E402
from evidence.corpus import load_passages  # noqa: E402
from experiment import inputs as data  # noqa: E402

CORPUS = ROOT / "data/corpus/medqa-textbooks-en-v1"
SPLITS = {split: f"inputs/{name}" for split, name in data.SPLIT_FILES.items()}
ALLOWED_INPUT_FIELDS = {"id", "question", "options"}
STEM_PROBE_CHARS = 120


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", unicodedata.normalize("NFKC", text).lower()).split())


def read_questions(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in rows:
        extra = set(row) - ALLOWED_INPUT_FIELDS
        if extra:
            raise SystemExit(f"{path.name}: input record carries forbidden fields {sorted(extra)}")
    return rows


def build_query(row: dict) -> str:
    options = " ".join(row["options"][key] for key in sorted(row["options"]))
    return f"{row['question']} {options}"


def write_without_overwriting(files: dict[Path, str]) -> None:
    """Write all files, or none if one of them exists with different content."""
    different = [path for path, text in files.items() if path.exists() and path.read_text(encoding="utf-8") != text]
    if different:
        raise SystemExit("error: refusing to overwrite existing retrieval files with different content: "
                         + ", ".join(str(path) for path in different))
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--splits", nargs="+", default=["pilot", "test"], choices=sorted(SPLITS))
    parser.add_argument("--dataset", type=Path, default=None, help="default: the dataset version of the splits")
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--k1", type=float, default=1.5)
    parser.add_argument("--b", type=float, default=0.75)
    parser.add_argument("--output", type=Path, default=None, help="default: the retrieval directory of the splits")
    parser.add_argument("--check", action="store_true", help="compare with the stored files; write nothing")
    args = parser.parse_args()
    if len({data.dataset_dir(split) for split in args.splits}) != 1:
        parser.error("test_ext belongs to another dataset version than pilot and test; run it separately")
    dataset = args.dataset or data.dataset_dir(args.splits[0])

    corpus_manifest = json.loads((args.corpus / "manifest.json").read_text(encoding="utf-8"))
    passages_path = args.corpus / "passages.jsonl"
    if sha256_file(passages_path) != corpus_manifest["passages_sha256"]:
        raise SystemExit("passages.jsonl does not match the corpus manifest; rebuild the corpus")
    passages = load_passages(passages_path)
    print(f"Loaded {len(passages)} passages; indexing ...", flush=True)
    index = BM25Index([tokenize(p.text) for p in passages], k1=args.k1, b=args.b)

    run_name = f"{corpus_manifest['corpus_version']}__bm25_k{args.k}"
    if set(args.splits) & data.EXT_SPLITS:
        run_name += f"__{data.EXT_DATASET_DIR.name}"
    output = args.output or ROOT / "experiments/retrieval" / run_name

    corpus_norm = None
    leakage = {}
    question_files = {}
    retrieved = {}
    for split in args.splits:
        relative = SPLITS[split]
        questions = read_questions(dataset / relative)
        question_files[split] = {"path": relative, "sha256": sha256_file(dataset / relative), "questions": len(questions)}
        records = []
        for row in questions:
            hits = index.top_k(tokenize(build_query(row)), args.k)
            records.append({"id": row["id"], "passages": [
                {"rank": rank, "passage_id": passages[doc].id, "score": round(score, 6)}
                for rank, (doc, score) in enumerate(hits, 1)]})
        retrieved[output / f"{split}.jsonl"] = "".join(json.dumps(r, sort_keys=True) + "\n" for r in records)
        if args.check:
            continue
        if corpus_norm is None:
            corpus_norm = normalize(" ".join(p.text for p in passages))
        found = [row["id"] for row in questions if normalize(row["question"])[:STEM_PROBE_CHARS] in corpus_norm]
        leakage[split] = {"stems_checked": len(questions), "stems_found_in_corpus": len(found), "ids": found}
        print(f"  {split}: {len(records)} questions retrieved; stems found in corpus: {len(found)}", flush=True)

    if args.check:
        failed = False
        for path, text in retrieved.items():
            same = path.exists() and path.read_bytes() == text.encode("utf-8")
            failed = failed or not same
            print(f"  {path.name}: {'byte-identical to the stored file' if same else 'DIFFERS from the stored file'} "
                  f"({text.count(chr(10))} questions, sha256 {hashlib.sha256(text.encode('utf-8')).hexdigest()})")
        raise SystemExit(1 if failed else 0)

    manifest = {
        "run": run_name,
        "dataset_version": dataset.name,
        "dataset_manifest_sha256": sha256_file(dataset / "manifest.json"),
        "question_files": question_files,
        "corpus_version": corpus_manifest["corpus_version"],
        "corpus_passages_sha256": corpus_manifest["passages_sha256"],
        "retrieval": {"method": "Okapi BM25 (src/evidence/bm25.py)", "k": args.k, "k1": args.k1, "b": args.b,
                      "query": "question stem + option texts A-D (no answer, no labels)",
                      "tokenizer": "lower-case [a-z0-9] tokens, fixed stop-word list, no stemming",
                      "stopwords": sorted(STOPWORDS), "tie_break": "lower corpus position"},
        "leakage_check": {"method": f"first {STEM_PROBE_CHARS} normalized characters of each stem searched in the normalized corpus",
                          **leakage},
        "script_sha256": sha256_file(Path(__file__)),
        "bm25_sha256": sha256_file(SRC_DIR / "evidence/bm25.py"),
    }
    write_without_overwriting({**retrieved, output / "manifest.json": json.dumps(manifest, indent=2) + "\n"})
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
