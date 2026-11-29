"""Match findings across repair rounds by content, not by identifier (repair statistics for C3).

Element and relation ids change between rounds, so a finding of round b-1 is
compared with the findings of round b through the content of its target. The
rules below were fixed by the author (2026-11-29). The score output names
them, and Chapter 5 describes them.

Normalization of a label or sentence: replace hyphens and underscores with
spaces, collapse runs of whitespace into one space, strip punctuation and
whitespace at both ends, lowercase.

Target descriptor (each finding's target is looked up in its own round's output):
* object / process: (kind, normalized label)
* state: ("state", normalized label, normalized label of the owner object)
* relation: ("relation", type, descriptor of source, descriptor of target)
* explanation sentence (target "explanation:i"): ("explanation", normalized sentence)
* whole graph (target "graph"): ("graph",)
* unknown target id: ("unknown", id), which matches only the same id

Exact match: same check and the same target descriptor. Matching is one to one
(a multiset): duplicates are paired one to one.

Pending manual review: an unmatched pair with the same check and the same
target type (object/process/state/explanation, or relation with the same type)
whose descriptors are near but not equal. Two texts are near if their word
sequences differ by exactly one word (one insertion, deletion or substitution),
or if the Jaccard similarity of their word sets, after removing the fixed
English stop-word list of the retrieval step (``evidence.bm25.STOPWORDS``), is at
least 0.5. A state is near if its label and owner label are each equal or near
and at least one is near. A relation is near if both endpoints are equal or
near and at least one is near. Pending pairs are one to one, chosen greedily by
decreasing similarity. They are never decided automatically.

Classification of a transition b-1 -> b:
* persisted: exact matches;
* resolved: findings of b-1 that are neither matched nor pending;
* new: findings of b that are neither matched nor pending;
* pending: pairs for manual review (counted separately; neither of the above).
Findings whose target is an explanation sentence are counted separately from
those whose target is a graph element, a relation or the whole graph.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from evidence.bm25 import STOPWORDS

RULES = (
    "Findings of consecutive rounds are matched by check type and target content, never by id. "
    "Normalization: hyphens/underscores -> spaces, collapse whitespace, strip punctuation at both ends, lowercase. "
    "Elements match if kind and normalized label are equal; states additionally need equal owner-object labels; "
    "relations need the same type and matching endpoints; explanation targets compare the normalized sentence. "
    "Exact matches are paired one to one. Unmatched pairs with the same check and target type whose texts differ "
    "by exactly one word, or whose stop-word-free word sets have Jaccard >= 0.5 (retrieval stop-word list), are "
    "listed for manual review (one to one, greedy by similarity) and not decided automatically. "
    "persisted = exact matches; resolved = earlier findings neither matched nor pending; new = later findings "
    "neither matched nor pending. Explanation-sentence findings are counted separately from graph findings."
)

_PUNCT_EDGES = re.compile(r"^[\W_]+|[\W_]+$")
_WORD = re.compile(r"[a-z0-9]+")


def normalize_label(text: str) -> str:
    text = re.sub(r"[-_]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = _PUNCT_EDGES.sub("", text)
    return text.lower()


def _words(text: str) -> list[str]:
    return _WORD.findall(text)


def _one_word_apart(a: list[str], b: list[str]) -> bool:
    if abs(len(a) - len(b)) > 1 or a == b:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    short, long_ = (a, b) if len(a) < len(b) else (b, a)
    return any(long_[:i] + long_[i + 1:] == short for i in range(len(long_)))


def text_similarity(a: str, b: str) -> float | None:
    """Similarity of two normalized texts if they are near (but not equal), else None."""
    if a == b:
        return None
    wa, wb = _words(a), _words(b)
    sa, sb = set(wa) - STOPWORDS, set(wb) - STOPWORDS
    jaccard = len(sa & sb) / len(sa | sb) if sa | sb else 0.0
    if _one_word_apart(wa, wb) or jaccard >= 0.5:
        return max(jaccard, 0.5)
    return None


# --------------------------------------------------------------------------- descriptors

def _element_descriptors(output: dict[str, Any]) -> dict[str, tuple]:
    graph = output["graph"]
    objects = {o["id"]: o for o in graph["objects"]}
    found: dict[str, tuple] = {}
    for o in graph["objects"]:
        found[o["id"]] = ("object", normalize_label(o["label"]))
    for p in graph["processes"]:
        found[p["id"]] = ("process", normalize_label(p["label"]))
    for s in graph["states"]:
        owner = objects.get(s["owner_object_id"])
        found[s["id"]] = ("state", normalize_label(s["label"]),
                          normalize_label(owner["label"]) if owner else f"<unknown owner {s['owner_object_id']}>")
    return found


def target_descriptor(output: dict[str, Any], target_id: str) -> tuple:
    if target_id == "graph":
        return ("graph",)
    if target_id.startswith("explanation:"):
        try:
            sentence = output["explanation"][int(target_id.split(":", 1)[1])]["sentence"]
        except (IndexError, ValueError):
            return ("unknown", target_id)
        return ("explanation", normalize_label(sentence))
    elements = _element_descriptors(output)
    if target_id in elements:
        return elements[target_id]
    for rel in output["graph"]["relations"]:
        if rel["id"] == target_id:
            return ("relation", rel["type"],
                    elements.get(rel["source_id"], ("unknown", rel["source_id"])),
                    elements.get(rel["target_id"], ("unknown", rel["target_id"])))
    return ("unknown", target_id)


def _element_near(a: tuple, b: tuple) -> float | None:
    """Similarity if element descriptors a and b are near (not equal), else None."""
    if a[0] != b[0] or a[0] == "unknown" or a == b:
        return None
    if a[0] == "state":
        parts = [(a[1], b[1]), (a[2], b[2])]
        sims = []
        for x, y in parts:
            if x == y:
                sims.append(1.0)
            else:
                s = text_similarity(x, y)
                if s is None:
                    return None
                sims.append(s)
        return sum(sims) / len(sims)
    return text_similarity(a[1], b[1])


def descriptor_near(a: tuple, b: tuple) -> float | None:
    if a[0] != b[0] or a == b:
        return None
    if a[0] == "relation":
        if a[1] != b[1]:
            return None
        sims = []
        for x, y in ((a[2], b[2]), (a[3], b[3])):
            if x == y:
                sims.append(1.0)
            else:
                s = _element_near(x, y)
                if s is None:
                    return None
                sims.append(s)
        return sum(sims) / len(sims)
    if a[0] == "explanation":
        return text_similarity(a[1], b[1])
    return _element_near(a, b)


def category(descriptor: tuple) -> str:
    return "explanation" if descriptor[0] == "explanation" else "graph"


# --------------------------------------------------------------------------- transitions

def compare_rounds(prev_output: dict[str, Any], prev_findings: list[dict[str, Any]],
                   next_output: dict[str, Any], next_findings: list[dict[str, Any]]) -> dict[str, Any]:
    """Classify the findings of two consecutive rounds (see module docstring)."""
    prev = [(f, (f["check"], target_descriptor(prev_output, f["target_id"]))) for f in prev_findings]
    nxt = [(f, (f["check"], target_descriptor(next_output, f["target_id"]))) for f in next_findings]

    # exact matches, one to one
    remaining_next = list(range(len(nxt)))
    persisted, unmatched_prev = [], []
    for i, (_, sig) in enumerate(prev):
        j = next((j for j in remaining_next if nxt[j][1] == sig), None)
        if j is None:
            unmatched_prev.append(i)
        else:
            remaining_next.remove(j)
            persisted.append((i, j))

    # pending pairs, one to one, greedy by similarity
    candidates = []
    for i in unmatched_prev:
        for j in remaining_next:
            (check_a, desc_a), (check_b, desc_b) = prev[i][1], nxt[j][1]
            if check_a != check_b:
                continue
            sim = descriptor_near(desc_a, desc_b)
            if sim is not None:
                candidates.append((sim, i, j))
    pending, used_i, used_j = [], set(), set()
    for sim, i, j in sorted(candidates, key=lambda c: (-c[0], c[1], c[2])):
        if i in used_i or j in used_j:
            continue
        used_i.add(i)
        used_j.add(j)
        pending.append((sim, i, j))
    resolved = [i for i in unmatched_prev if i not in used_i]
    new = [j for j in remaining_next if j not in used_j]

    def describe(item: tuple[dict[str, Any], tuple]) -> dict[str, Any]:
        finding, (check, desc) = item
        return {"target_id": finding["target_id"], "check": check, "action": finding["action"],
                "source": finding.get("source"), "target": list(desc)}

    counts: dict[str, Counter] = {"graph": Counter(), "explanation": Counter()}
    for i, _ in persisted:
        counts[category(prev[i][1][1])]["persisted"] += 1
    for i in resolved:
        counts[category(prev[i][1][1])]["resolved"] += 1
    for j in new:
        counts[category(nxt[j][1][1])]["new"] += 1
    for _, i, _j in pending:
        counts[category(prev[i][1][1])]["pending"] += 1
    return {
        "counts": {k: {n: v.get(n, 0) for n in ("persisted", "resolved", "new", "pending")} for k, v in counts.items()},
        "new_by_check": dict(Counter(nxt[j][1][0] for j in new)),
        "new": [describe(nxt[j]) for j in new],
        "resolved": [describe(prev[i]) for i in resolved],
        "pending_review": [{"similarity": round(sim, 3), "previous": describe(prev[i]), "next": describe(nxt[j])}
                           for sim, i, j in pending],
    }
