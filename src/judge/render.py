"""Render explanation and graph content as plain text for the judge (deterministic).

Only the content of an output is rendered: never a condition name, a run id, a
reasoning trace or a reference answer.
"""

from __future__ import annotations

from typing import Any

# Plain-language reading of each relation type; {s} = source, {t} = target, rendered labels.
RELATION_READINGS = {
    "consumption": "The process {t} uses up {s}.",
    "result": "The process {s} creates {t}.",
    "effect": "The process {s} changes {t}.",
    "instrument": "{s} enables the process {t} without being changed by it.",
    "input_state": "The process {t} takes {owner_s} out of the state {s_label}.",
    "output_state": "The process {s} puts {owner_t} into the state {t_label}.",
    "invocation": "The process {s} triggers the process {t}.",
    "aggregation": "{t} is a part of {s}.",
    "exhibition": "{s} has the attribute or operation {t}.",
    "generalization": "{t} is a kind of {s}.",
}


def _q(text: str) -> str:
    return f"“{text}”"


class GraphText:
    """Lookup of a graph's elements for rendering."""

    def __init__(self, graph: dict[str, Any]) -> None:
        self.graph = graph
        self.objects = {o["id"]: o for o in graph["objects"]}
        self.processes = {p["id"]: p for p in graph["processes"]}
        self.states = {s["id"]: s for s in graph["states"]}
        self.relations = {r["id"]: r for r in graph["relations"]}

    def owner_label(self, state: dict[str, Any]) -> str:
        owner = self.objects.get(state["owner_object_id"])
        return owner["label"] if owner else state["owner_object_id"]

    def element(self, element_id: str) -> str:
        """Short reference to an element, as used inside relation readings."""
        if element_id in self.states:
            s = self.states[element_id]
            return f"{_q(s['label'])} (a state of {_q(self.owner_label(s))})"
        for table in (self.objects, self.processes):
            if element_id in table:
                return _q(table[element_id]["label"])
        return _q(element_id)

    def element_item(self, element_id: str) -> str:
        """An element as a judge item."""
        if element_id in self.objects:
            return f"Object: {_q(self.objects[element_id]['label'])}"
        if element_id in self.processes:
            return f"Process: {_q(self.processes[element_id]['label'])}"
        s = self.states[element_id]
        return f"State {_q(s['label'])} of the object {_q(self.owner_label(s))}"

    def relation_reading(self, rel: dict[str, Any]) -> str:
        values = {"s": self.element(rel["source_id"]), "t": self.element(rel["target_id"])}
        src, tgt = self.states.get(rel["source_id"]), self.states.get(rel["target_id"])
        values["owner_s"] = _q(self.owner_label(src)) if src else values["s"]
        values["s_label"] = _q(src["label"]) if src else values["s"]
        values["owner_t"] = _q(self.owner_label(tgt)) if tgt else values["t"]
        values["t_label"] = _q(tgt["label"]) if tgt else values["t"]
        return RELATION_READINGS[rel["type"]].format(**values)

    def relation_item(self, rel: dict[str, Any]) -> str:
        arrow = f"{self.element(rel['source_id'])} —{rel['type']}→ {self.element(rel['target_id'])}"
        return f"Relation: {arrow}\nReading: {self.relation_reading(rel)}"

    def path(self, path: list[str], answer_element_id: str | None) -> str:
        """The support path as a numbered chain of sentences."""
        if not path:
            return "(empty path)"
        lines = [f"Start: {self.element(path[0])}."]
        for step, index in enumerate(range(1, len(path) - 1, 2), 1):
            rel = self.relations.get(path[index])
            if rel is None:
                lines.append(f"{step}. (unknown step {path[index]})")
                continue
            lines.append(f"{step}. {self.relation_reading(rel)}")
        end = answer_element_id or path[-1]
        lines.append(f"End (the element that stands for the selected option): {self.element(end)}.")
        return "\n".join(lines)

    def as_text(self) -> str:
        """The whole graph as text (for coverage judgments)."""
        lines = ["Elements:"]
        lines += [f"- {self.element_item(i)}" for i in list(self.objects) + list(self.processes) + list(self.states)]
        lines.append("Relations:")
        lines += [f"- {self.relation_reading(r)}" for r in self.graph["relations"]]
        return "\n".join(lines)


def explanation_text(output: dict[str, Any]) -> str:
    """Explanation sentences, plus the graph if the output has one."""
    sentences = "\n".join(f"- {s['sentence']}" for s in output["explanation"]) or "(no sentences)"
    text = f"Sentences:\n{sentences}"
    if "graph" in output:
        text += "\n\nGraph:\n" + GraphText(output["graph"]).as_text()
    return text
