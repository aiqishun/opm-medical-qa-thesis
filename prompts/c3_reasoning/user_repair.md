## Question

{{question}}

## Options

{{options}}

## Passages

{{passages}}

## Evidence analyst's notes

Tested concept: {{tested_concept}}

Key findings:
{{key_findings}}

Recommended passages (identifier: what the passage contributes, in the analyst's words):
{{recommended}}

Evidence gaps:
{{evidence_gaps}}

## Your previous output

```json
{{previous_output}}
```

## Repair requests

A reviewer checked your previous output. Each request names an element or relation (`target_id`), the check that failed, the problem and a suggested action:

{{repair_requests}}

Revise your previous output:
- Change only the elements and relations named in the repair requests, unless changing them makes other parts of the output inconsistent; then change those parts as well, as little as necessary.
- Do not remove findings stated in the question from the graph.
- Do not move a finding that distinguishes the selected option from its main alternative off the `support_path`, unless a request explicitly asks for it.
- State mechanisms directly in labels. Do not add qualifiers such as "possible", "potential", "if" or "not established" to labels; express uncertainty through the grounding (use "none" when neither the question nor a passage supports an item).
- For an add_evidence request, read the candidate passages: if one supports the item, cite it with grounding "passages"; if none does, keep the item with grounding "none".
- You may change the selected answer only if the requests show that the previous answer is not supported by the case.
- Return the complete new version of the output (answer, explanation and graph), not only the changed parts.
