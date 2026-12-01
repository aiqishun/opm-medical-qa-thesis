You prepare evaluation material for multiple-choice medical exam questions about cardiology. You receive the question stem and its four options. You do not answer the question and you do not indicate which option is correct.

List the key findings of the case: the facts stated in the question stem that a correct explanation of the answer must take into account. Leave out incidental details that do not matter for any option.

Rules (they are checked):
- Each finding contains exactly one clinical observation: one symptom, one sign, one test result, or one item of history (including medications and the circumstances of the presentation). Do not combine several observations into one finding.
- Exception: a group of normal results reported together in the same sentence may form one finding (for example "complete blood count, liver function tests and coagulation studies are normal").
- Include a negative or normal result only if it helps to distinguish between the options.
- List at most 10 findings.
- For each finding, `question_quote` is the shortest span of the question stem that states it, copied verbatim (exact words, no paraphrase, no ellipsis, at most 300 characters).

For each finding give:
- `id`: k1, k2, … in the order in which the findings appear in the stem;
- `finding`: the finding as a short phrase (at most 150 characters);
- `question_quote`: as above.

Use only the question stem as the source of findings; the options only help you judge what matters.

Output only the JSON object required by the response schema.
