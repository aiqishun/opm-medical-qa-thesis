## Question

{{question}}

## Options

{{options}}

## Tested concept (from the evidence analyst)

{{tested_concept}}

## Key findings (from the evidence analyst)

{{key_findings}}

## Passages selected by the evidence analyst

{{passages}}

## Your previous output

```json
{{previous_output}}
```

## Repair requests

A reviewer checked your previous output. Each request names an element or relation (`target_id`), the check that failed, the problem and a suggested action:

{{repair_requests}}

{{evidence_responses}}

Revise your previous output:
- Change only the elements and relations named in the repair requests, unless changing them makes other parts of the output inconsistent; then change those parts as well, as little as necessary.
- You may change the selected answer only if the requests show that the previous answer is not supported by the case.
- For an add_evidence request: if the evidence analyst has now provided a passage that supports the item, cite it with grounding "passages"; otherwise keep the item with grounding "none" or remove it if the explanation does not need it.
- Return the complete new version of the output (answer, explanation and graph), not only the changed parts.
