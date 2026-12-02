# Decision: cross-check of the judge with a non-OpenAI model (DeepSeek)

Recorded 2026-12-02 22:05 JST, before the cross-check was run and before any
DeepSeek output was seen. When this was decided, the frozen judge's test
results and its agreement with the author's manual evaluation
(`experiments/scores/test_v1/manual_agreement.*`) were already known.

## Purpose

This is a post hoc check of the judge's validity: do the judge's conclusions
depend on the vendor of the judge model? The frozen judge (gpt-6.2-astra,
OpenAI) stays unchanged and remains the judge of record. No frozen
configuration or reported result changes. The cross-check is reported as an
exploratory sensitivity analysis.

## Model and API

- DeepSeek's OpenAI-compatible Chat Completions endpoint, base URL
  `https://api.deepseek.com`.
- The API key is read only from the environment variable `DEEPSEEK_API_KEY`.
  It is never printed, logged or committed.
- Model: `deepseek-v4-pro`.
- Thinking mode stays at the API default, which is enabled with default effort
  "high" according to the API documentation. Neither `thinking` nor
  `reasoning_effort` is sent.
- `response_format = {"type": "json_object"}`.
- Nothing else is sent:
  - no `temperature`, `top_p` or other sampling parameter;
  - no `max_tokens`, so the API default applies (64K in thinking mode).
- The model name returned by the API is recorded for every call.

## Prompts

- The frozen support and restatement prompts are used unchanged: the system
  prompts (sha256 `2327c58a…` and `0fef26ad…`) and the user prompts.
- The only change is one paragraph appended to the end of each system prompt.
  It is needed for two reasons:
  - DeepSeek's JSON mode requires the prompt itself to ask for JSON;
  - without an API that enforces the schema, the "response schema" that the
    frozen prompt refers to ("Output only the JSON object required by the
    response schema.") has to be stated in the prompt.

  The paragraph contains the task's frozen schema file verbatim, so the fields
  and allowed values are exactly those of the original schema.
- The appended text for support is shown below. It starts with a newline, so a
  blank line separates it from the frozen prompt. The restatement text is the
  same except that it embeds the restatement schema, whose labels are
  `correct` and `incorrect`.

  ```text
  Response format: output a single JSON object and nothing else. The response schema is the following JSON Schema; use exactly these fields and, for "label", exactly one of the listed values.
  {
    "type": "object",
    "additionalProperties": false,
    "required": [
      "label",
      "reason"
    ],
    "properties": {
      "label": {
        "type": "string",
        "enum": [
          "supported",
          "partially_supported",
          "not_supported"
        ]
      },
      "reason": {
        "type": "string",
        "maxLength": 200,
        "description": "One short sentence (at most 200 characters)."
      }
    }
  }
  Example of the format (placeholders in angle brackets): {"label": "<label>", "reason": "<one sentence>"}
  ```

  | Task | sha256 of the appended text | sha256 of the modified system prompt |
  |---|---|---|
  | support | `58c1f5e15d38850a0ded96942cad304a2c4849fdf3f7469b01a0e09bf531cad4` | `fd2cd3629e1ba78b85b34700d493d8a793034824e0c62d402636e7e714fcbe62` |
  | restatement | `d29d12d2381bb131d198ef5317a6d565990f1f31a851b0894b62a9e4cdcea37c` | `d3a8e6a38961e9f76d9dfce8751798ff435fb8598e6447b3da62920c3262d4e4` |

- These hashes are pinned in `configs/judge_crosscheck_deepseek.json`.
  `scripts/run_judge_crosscheck.py` refuses to call the API if the prompts
  differ from them.

## Inputs

- Only the 166 rows of the manual-evaluation sample
  (`experiments/manual_eval_keys/test_v1.json`): 136 support items and 30
  restatement items.
- The inputs (stem, options, item, cited passages) are rendered with the
  frozen judge's code.
- Each rendered input must reproduce the row's frozen judge input sha256,
  which covers the task, the frozen system prompt and the user prompt. A dry
  run reproduced 166 of 166.
- No file under `evaluator_only/` is read.

## Validation and retries

- Each returned JSON object is validated locally against the frozen schema.
- An output is invalid if:
  - the content is empty;
  - the content is not JSON;
  - it violates the schema, for example with a reason longer than 200
    characters;
  - the finish reason is anything other than `stop`.
- Content problems are never retried. A call is retried at most once, and only
  after a network error or a rate-limit error (HTTP 429). A call that still
  fails is recorded as invalid (`api_error`).
- Two safeguards protect the single run against a configuration or account
  error. Neither makes a judgment call. Both were added before the run (see
  git history).
  - Before the run, the model must appear in the API's model list
    (`GET /models`).
  - If the API rejects a request itself (HTTP 400, 401, 402, 403, 404 or 422),
    no further calls are started and the run is recorded as aborted. In that
    case no judgment exists, and the author decides how to proceed.

## Records

- The run is written once to `experiments/judge_crosscheck/<run_id>/`.
- No textbook text is stored:
  - prompts are stored only as sha256;
  - the reasoning text (`reasoning_content`) is not stored; only its length
    and token count are kept;
  - in the returned content, any run of 12 or more consecutive words from a
    cited passage is replaced by a marker.

## Comparison (`scripts/score_judge_crosscheck.py`)

1. DeepSeek vs the author:
   - support, three classes and binary (supported vs other): raw agreement,
     Cohen's kappa and the confusion matrix;
   - restatement: raw agreement and kappa (with the matrix).
2. DeepSeek vs gpt-6.2-astra: the same measures.
3. Three-way comparison:
   - the number of rows where all three agree;
   - the rows where only DeepSeek agrees with the author;
   - the rows where only astra agrees with the author;
   - the rows where the two models agree against the author, and the rows
     where all three differ.

   Among the 23 rows the author labelled partially_supported or
   not_supported: how many DeepSeek labels supported, compared with astra's
   11. This shows whether astra's lenience is specific to OpenAI.
4. The number of invalid outputs, the actual cost and the returned model
   names.
5. Every DeepSeek–author disagreement: row id, item text, both labels and
   DeepSeek's reason.

Every measure is reported twice: for all rows, and without S001, S007, S022,
S024 and S032. Invalid rows are left out of the agreement statistics (n = rows
used). For comparison, astra's agreement with the author is also reported on
the same rows.

## Cost and timing

- Hard cap: 3 USD. Before each call, a reservation at peak prices must fit
  under the cap.
- The run happens outside DeepSeek's peak hours, when prices are half. Peak
  hours are 01:00–04:00 and 06:00–10:00 UTC on weekdays, which is 10:00–13:00
  and 15:00–19:00 JST. The script refuses to start in peak hours.
- Prices: https://api-docs.deepseek.com/quick_start/pricing, checked
  2026-12-02.

## Commitments

「不根据结果修改 prompt，不重跑。」

The results will not lead to any change in the prompts (including the appended
paragraph), the model or the parameters, and the run will not be repeated.
Invalid outputs are reported as they are. The cross-check changes no frozen
configuration and no reported result.
