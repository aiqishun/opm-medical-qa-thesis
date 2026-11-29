## Question

{{question}}

## Options

{{options}}

## Passages

{{passages}}

## Your previous evidence

```json
{{previous_evidence}}
```

## Evidence requests

A reviewer found items in the answer that need evidence. Each request names an item (`target_id`) and the problem:

{{evidence_requests}}

Look again at the ten passages above (no other passages are available). For each request, add a `gap_responses` entry with the same `target_id`: either `added_passages` with the identifiers of passages whose text supports the requested item, or `no_support_in_passages` if none of the passages supports it. Explain in `note`, in your own words, without copying passage text.

Return your complete updated evidence: keep your previous selection and add any newly relevant passages to `relevant_passages`, update `evidence_gaps`, and include the `gap_responses`.
