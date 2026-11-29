"""C3: Evidence, OPM Reasoning and Verification agents with bounded repair (Chapter 4, Algorithm 1).

Round 0: Evidence Agent -> Reasoning Agent -> deterministic validators + Verification Agent.
The complete round-0 output is stored; it is condition C4.
Repair rounds b = 1..B (B from the config, default 2) run while findings remain:
an Evidence Agent repair call if there are add_evidence findings, a Reasoning
Agent repair call, then validators and Verification Agent again.

Stop reasons (checked after every round):
* accepted: the Verification Agent's output was valid and no findings remain;
* verifier_invalid: the Verification Agent's output was invalid and the
  validators found nothing, so the round could not be fully verified. The final
  output is this round's output;
* budget_exhausted: B repair rounds used and findings remain;
* no_progress: a round produced the same findings as the previous round, compared
  as the set of (target_id, check, action);
* repair_invalid: a Reasoning Agent repair output was invalid. The final output
  is then the last valid round;
* invalid_output: the round-0 Evidence or Reasoning output was invalid. The
  question is invalid.

Further decisions (agreed with the author, 2026-11-29):
* An invalid Verification Agent output leaves that round with only the
  validator findings. An invalid Evidence Agent repair output keeps the previous
  evidence. Every invalid output stays in the trace.
* Validator issues become findings: citations -> add_evidence, endpoint types and
  unique ids -> revise_relation, state ownership -> reattach_state, isolated
  elements -> remove_element, support path and answer element -> revise_answer_link,
  question quotes and grounding rules -> revise_grounding. The exception is
  "passages without citation", which becomes add_evidence.
* The verifier sees the cited passages' text, the Evidence Agent's notes
  (selected ids + own-words contributions) and the ids of unselected passages.
  It does not see the unselected passages' text.
* The Evidence Agent's selection only grows across rounds.

Passage text is never written to the trace: only identifiers, the agents' own
words and flags from a check for copied wording.
"""

from __future__ import annotations

import json
import re
from typing import Any

from agents.base import (PROMPTS_DIR, Condition, ModelConfig, OnCall, PromptFile, QuestionResult, call_record,
                         format_options, format_passages, load_schema)
from agents.single_call import parse_structured_output
from evidence_graph.validate import validate_graph
from experiment.inputs import EvidencePassage, Question
from llm.client import LLMClient, LLMRequest

DEFAULT_BUDGET = 2
COPY_WORDS = 8  # an own-words text sharing this many consecutive words with a passage is flagged

ACTIONS = ("add_evidence", "revise_relation", "reattach_state", "remove_element", "revise_answer_link",
           "revise_grounding")


# --------------------------------------------------------------------------- deterministic findings

def provided_passage_issues(output: dict[str, Any], provided: set[str]) -> list[dict[str, Any]]:
    """C3-only check: every citation must be one of the passages given to the Reasoning Agent this round."""
    issues = []
    for index, sentence in enumerate(output.get("explanation", [])):
        for pid in sentence["passage_ids"]:
            if pid not in provided:
                issues.append({"id": f"explanation:{index}", "problem": "passage_not_provided", "passage_id": pid})
    graph = output.get("graph", {})
    for key in ("objects", "processes", "states", "relations"):
        for item in graph.get(key, []):
            for pid in item["passage_ids"]:
                if pid not in provided:
                    issues.append({"id": item["id"], "problem": "passage_not_provided", "passage_id": pid})
    return issues


def _action_for(check: str, problem: str) -> str:
    if check in ("citation_validity", "provided_passages"):
        return "add_evidence"
    if check in ("endpoint_types", "unique_ids"):
        return "revise_relation"
    if check == "state_ownership":
        return "reattach_state"
    if check == "connectivity":
        return "remove_element" if problem == "isolated_element" else "revise_answer_link"
    if check == "grounding_rules" and problem == "passages_without_citation":
        return "add_evidence"
    if check in ("question_quotes", "grounding_rules"):
        return "revise_grounding"
    return "revise_relation"


def validator_findings(validation: dict[str, Any], provided_issues: list[dict[str, Any]]) -> list[dict[str, Any]]:
    findings = []
    issues = [(name, issue) for name, check in validation["checks"].items() for issue in check["issues"]]
    issues += [("provided_passages", issue) for issue in provided_issues]
    for check, issue in issues:
        detail = {k: v for k, v in issue.items() if k not in ("id", "problem")}
        findings.append({
            "target_id": issue["id"] if issue["id"] is not None else "graph",
            "check": check,
            "problem": issue["problem"] + (f" {json.dumps(detail, sort_keys=True)}" if detail else ""),
            "action": _action_for(check, issue["problem"]),
            "source": "validator",
        })
    return findings


def finding_key(findings: list[dict[str, Any]]) -> frozenset[tuple[str, str, str]]:
    return frozenset((f["target_id"], f["check"], f["action"]) for f in findings)


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def longest_shared_run(a: str, b: str) -> int:
    """Length of the longest run of consecutive words shared by ``a`` and ``b``."""
    wa, wb = _words(a), _words(b)
    best, prev = 0, [0] * (len(wb) + 1)
    for x in wa:
        cur = [0] * (len(wb) + 1)
        for j, y in enumerate(wb, 1):
            if x == y:
                cur[j] = prev[j - 1] + 1
                best = max(best, cur[j])
        prev = cur
    return best


# --------------------------------------------------------------------------- agents

class _Role:
    """One agent: prompt files, schema, request building and a logged, parsed call."""

    def __init__(self, condition: "C3Agent", label: str, prompt_dir: str, schema_file: str, schema_name: str,
                 user_files: tuple[str, ...]) -> None:
        self.condition, self.label, self.schema_name = condition, label, schema_name
        self.prompt_dir, self.schema_file = prompt_dir, schema_file
        self.system = PromptFile.load(PROMPTS_DIR / prompt_dir / "system.md")
        self.users = {name: PromptFile.load(PROMPTS_DIR / prompt_dir / f"{name}.md") for name in user_files}
        self.schema, self.schema_sha256 = load_schema(schema_file)

    def provenance(self) -> dict[str, Any]:
        files = {"system": self.system, **self.users}
        return {
            "prompt_files": {k: {"path": f"prompts/{self.prompt_dir}/{pf.path.name}", "sha256": pf.sha256}
                             for k, pf in files.items()},
            "schema": {"path": f"schemas/{self.schema_file}", "name": self.schema_name, "sha256": self.schema_sha256},
        }

    def call(self, user: str, values: dict[str, str], *, question_id: str, round_: int,
             on_call: OnCall) -> dict[str, Any]:
        config = self.condition.config
        request = LLMRequest(model=config.model, reasoning_effort=config.reasoning_effort,
                             max_output_tokens=config.max_output_tokens, system_prompt=self.system.render({}),
                             user_prompt=self.users[user].render(values), schema_name=self.schema_name,
                             schema=self.schema)
        response = self.condition.client.complete(request)
        parsed = parse_structured_output(response, self.schema)
        on_call(call_record(condition=self.condition.name, question_id=question_id, round_=round_,
                            agent=f"{self.label}{'' if user == 'user' else '_repair'}", request=request,
                            response=response, prompt_files={"system": self.system, "user": self.users[user]},
                            schema_sha256=self.schema_sha256,
                            parse={"valid": parsed["valid"], "reason": parsed["reason"]}))
        return parsed


class C3Agent(Condition):
    name = "C3"

    def __init__(self, config: ModelConfig, client: LLMClient) -> None:
        super().__init__(config, client)
        self.budget = int(config.options.get("repair_budget", DEFAULT_BUDGET))
        self.evidence = _Role(self, "evidence", "c3_evidence", "c3_evidence.schema.json", "c3_evidence",
                              ("user", "user_repair"))
        self.reasoning = _Role(self, "reasoning", "c3_reasoning", "c3_reasoning.schema.json",
                               "c3_reasoning_answer_with_evidence_linked_opm_graph", ("user", "user_repair"))
        self.verification = _Role(self, "verification", "c3_verification", "c3_verification.schema.json",
                                  "c3_verification", ("user",))

    def provenance(self) -> dict[str, Any]:
        return {"repair_budget": self.budget,
                "agents": {r.label: r.provenance() for r in (self.evidence, self.reasoning, self.verification)}}

    # ----------------------------------------------------------------- helpers

    @staticmethod
    def _key_findings(evidence: dict[str, Any]) -> str:
        if not evidence["key_findings"]:
            return "(none listed)"
        return "\n".join(f'- {f["id"]}: "{f["question_quote"]}"' for f in evidence["key_findings"])

    @staticmethod
    def _copy_flags(evidence: dict[str, Any], texts: dict[str, str]) -> list[dict[str, Any]]:
        flags = []
        own_words = [(p["passage_id"], p["contribution"]) for p in evidence["relevant_passages"]]
        own_words += [(pid, r["note"]) for r in evidence["gap_responses"] for pid in r["passage_ids"]]
        for pid, text in own_words:
            if pid in texts:
                run = longest_shared_run(text, texts[pid])
                if run >= COPY_WORDS:
                    flags.append({"passage_id": pid, "shared_consecutive_words": run})
        return flags

    def _verify(self, question: Question, output: dict[str, Any], validator_list: list[dict[str, Any]],
                passages: list[EvidencePassage], selected: list[str], notes: dict[str, str], *,
                round_: int, on_call: OnCall) -> dict[str, Any]:
        texts = {p.passage_id: p.text for p in passages}
        cited = []
        for item in output["explanation"] + [i for k in ("objects", "processes", "states", "relations")
                                             for i in output["graph"][k]]:
            for pid in item["passage_ids"]:
                if pid not in cited:
                    cited.append(pid)
        cited_blocks = [f"[{pid}]\n{texts[pid]}" if pid in texts else f"[{pid}]\n(not one of the available passages)"
                        for pid in cited]
        validator_text = ("All structural checks passed." if not validator_list else "\n".join(
            f"- {f['target_id']} · {f['check']} · {f['problem']}" for f in validator_list))
        values = {
            "question": question.question,
            "options": format_options(question),
            "output": json.dumps(output, indent=2, ensure_ascii=False),
            "cited_passages": "\n\n".join(cited_blocks) if cited_blocks else "(no passages cited)",
            "selected_notes": "\n".join(f"- {pid}: {notes.get(pid, '')}" for pid in selected) or "(none selected)",
            "unselected_ids": ", ".join(p.passage_id for p in passages if p.passage_id not in selected) or "(none)",
            "validator_results": validator_text,
        }
        return self.verification.call("user", values, question_id=question.id, round_=round_, on_call=on_call)

    def _check(self, question: Question, output: dict[str, Any], passages: list[EvidencePassage],
               selected: list[str], notes: dict[str, str], *, round_: int, on_call: OnCall) -> dict[str, Any]:
        """Validators + Verification Agent on one Reasoning output."""
        eq = {p.passage_id for p in passages}
        validation = validate_graph(output["graph"], answer=output["answer"], stem=question.question,
                                    allowed_passages=eq)
        provided = provided_passage_issues(output, set(selected))
        from_validators = validator_findings(validation, provided)
        verifier = self._verify(question, output, from_validators, passages, selected, notes,
                                round_=round_, on_call=on_call)
        known = {i["id"] for k in ("objects", "processes", "states", "relations") for i in output["graph"][k]}
        from_verifier = []
        if verifier["valid"]:
            for f in verifier["output"]["findings"]:
                from_verifier.append({**f, "source": "verifier", "target_known": f["target_id"] in known})
        return {
            "validation": validation,
            "provided_passage_issues": provided,
            "verifier_valid": verifier["valid"],
            "verifier_invalid_reason": verifier["reason"],
            "accept": verifier["output"]["accept"] if verifier["valid"] else None,
            "findings": from_validators + from_verifier,
        }

    # ----------------------------------------------------------------- controller

    def run_question(self, question: Question, passages: list[EvidencePassage], on_call: OnCall) -> QuestionResult:
        qid = question.id
        texts = {p.passage_id: p.text for p in passages}
        by_id = {p.passage_id: p for p in passages}
        base = {"question": question.question, "options": format_options(question)}
        rounds: list[dict[str, Any]] = []
        n_calls = 0

        def counted(record: dict[str, Any]) -> None:
            nonlocal n_calls
            n_calls += 1
            on_call(record)

        def result(final: dict[str, Any] | None, stop: str, invalid_reason: str | None = None) -> QuestionResult:
            output = final["output"] if final else None
            return QuestionResult(
                question_id=qid, answer=output["answer"] if output else None,
                validity="valid" if output else "invalid", invalid_reason=invalid_reason, output=output,
                n_calls=n_calls,
                extra={"stop_reason": stop, "budget": self.budget,
                       "final_round": final["round"] if final else None,
                       "repair_rounds_used": max((r["round"] for r in rounds), default=0),
                       "rounds": rounds})

        # round 0: evidence
        ev = self.evidence.call("user", {**base, "passages": format_passages(passages)},
                                question_id=qid, round_=0, on_call=counted)
        if not ev["valid"]:
            rounds.append({"round": 0, "evidence": {"valid": False, "reason": ev["reason"]}})
            return result(None, "invalid_output", f"evidence: {ev['reason']}")
        evidence = ev["output"]
        selected = [p.passage_id for p in passages
                    if p.passage_id in {r["passage_id"] for r in evidence["relevant_passages"]}]
        notes = {r["passage_id"]: r["contribution"] for r in evidence["relevant_passages"]}
        evidence_record = {"valid": True, "selected": list(selected),
                           "unknown_ids": sorted({r["passage_id"] for r in evidence["relevant_passages"]} - set(texts)),
                           "copy_flags": self._copy_flags(evidence, texts)}

        def reasoning_values() -> dict[str, str]:
            chosen = [by_id[pid] for pid in selected]
            return {**base, "tested_concept": evidence["tested_concept"],
                    "key_findings": self._key_findings(evidence),
                    "passages": format_passages(chosen) if chosen else "(no passages were selected)"}

        # round 0: reasoning
        rs = self.reasoning.call("user", reasoning_values(), question_id=qid, round_=0, on_call=counted)
        if not rs["valid"]:
            rounds.append({"round": 0, "evidence": evidence_record, "reasoning_valid": False,
                           "reasoning_invalid_reason": rs["reason"]})
            return result(None, "invalid_output", f"reasoning: {rs['reason']}")
        output = rs["output"]
        check = self._check(question, output, passages, selected, notes, round_=0, on_call=counted)
        current = {"round": 0, "evidence": evidence_record, "reasoning_valid": True, "output": output,
                   "answer": output["answer"], "provided_passages": list(selected), **check,
                   "n_findings": len(check["findings"])}
        rounds.append(current)
        findings = check["findings"]

        def clean_stop() -> str:
            return "accepted" if current["verifier_valid"] else "verifier_invalid"

        for b in range(1, self.budget + 1):
            if not findings:
                return result(current, clean_stop())
            # evidence repair for add_evidence findings
            evidence_round: dict[str, Any] | None = None
            add_ev = [f for f in findings if f["action"] == "add_evidence"]
            responses: list[dict[str, Any]] = []
            if add_ev:
                requests = "\n".join(f"- target_id `{f['target_id']}` ({f['check']}): {f['problem']}" for f in add_ev)
                er = self.evidence.call("user_repair", {**base, "passages": format_passages(passages),
                                                        "previous_evidence": json.dumps(evidence, indent=2,
                                                                                        ensure_ascii=False),
                                                        "evidence_requests": requests},
                                        question_id=qid, round_=b, on_call=counted)
                if er["valid"]:
                    new = er["output"]
                    responses = new["gap_responses"]
                    wanted = {r["passage_id"] for r in new["relevant_passages"]}
                    wanted |= {pid for r in responses for pid in r["passage_ids"]}
                    added = [p.passage_id for p in passages if p.passage_id in wanted and p.passage_id not in selected]
                    selected = [p.passage_id for p in passages if p.passage_id in set(selected) | set(added)]
                    notes.update({r["passage_id"]: r["contribution"] for r in new["relevant_passages"]})
                    evidence = {**new, "relevant_passages": [
                        {"passage_id": pid, "contribution": notes.get(pid, "")} for pid in selected]}
                    evidence_round = {"valid": True, "selected": list(selected), "added": added,
                                      "gap_responses": responses, "unknown_ids": sorted(wanted - set(texts)),
                                      "copy_flags": self._copy_flags(new, texts)}
                else:
                    evidence_round = {"valid": False, "reason": er["reason"], "selected": list(selected)}
            # reasoning repair
            request_lines = "\n".join(f"- target_id `{f['target_id']}` · check {f['check']} · action {f['action']}: "
                                      f"{f['problem']}" for f in findings)
            response_text = ""
            if responses:
                response_text = "## Evidence analyst's responses to the add_evidence requests\n\n" + "\n".join(
                    f"- `{r['target_id']}`: {r['outcome']}"
                    + (f" ({', '.join(r['passage_ids'])})" if r["passage_ids"] else "") + f". {r['note']}"
                    for r in responses)
            elif add_ev:
                response_text = ("## Evidence analyst's responses to the add_evidence requests\n\n"
                                 "The evidence analyst gave no usable response; no passages were added.")
            rr = self.reasoning.call("user_repair", {**reasoning_values(),
                                                     "previous_output": json.dumps(output, indent=2,
                                                                                   ensure_ascii=False),
                                                     "repair_requests": request_lines,
                                                     "evidence_responses": response_text},
                                     question_id=qid, round_=b, on_call=counted)
            if not rr["valid"]:
                rounds.append({"round": b, "evidence": evidence_round, "reasoning_valid": False,
                               "reasoning_invalid_reason": rr["reason"]})
                return result(current, "repair_invalid")
            output = rr["output"]
            check = self._check(question, output, passages, selected, notes, round_=b, on_call=counted)
            current = {"round": b, "evidence": evidence_round, "reasoning_valid": True, "output": output,
                       "answer": output["answer"], "provided_passages": list(selected), **check,
                       "n_findings": len(check["findings"])}
            rounds.append(current)
            if finding_key(check["findings"]) == finding_key(findings) and check["findings"]:
                return result(current, "no_progress")
            findings = check["findings"]
        return result(current, clean_stop() if not findings else "budget_exhausted")
