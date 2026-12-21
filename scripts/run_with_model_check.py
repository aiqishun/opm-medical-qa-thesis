#!/usr/bin/env python3
"""Experiment 2: run an API script and stop once a response names another model.

    python3 scripts/run_with_model_check.py scripts/run_condition.py --condition C1 --split test ...
    python3 scripts/run_with_model_check.py scripts/run_judge.py --run ... --max-cost-usd ...

Decided in docs/decisions/2026-12-21_experiment2.md (decision 10 and
proposal 5): at run time, the model id returned by the API is checked against
Experiment 1, and the run stops if it differs. The expected ids are those that
every response of Experiment 1 and of the pilot steps named (``EXPECTED``).

The script imports the target and calls its ``main`` with a client that wraps
the real one (``ModelCheckingClient``). Nothing in the target changes, so the
frozen judge and runner code stay as they are.

- A response that names the expected model is passed on unchanged.
- The first response that names another model is passed on marked as an API
  failure (``ok`` false, error type ``ModelMismatch``), with everything else
  kept (output, tokens, model, id). The target records it like any API failure
  and makes no plan, prediction or judgment from it; its cost is counted.
- After that, no request is sent: every further call returns at once as an API
  failure of type ``NotSentAfterModelMismatch``, without tokens. The target then
  finishes its loop without calling the API, and this script exits with
  status 4. What to do next is the author's decision.
"""

from __future__ import annotations

import dataclasses
import importlib
import sys
import threading
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from llm.client import LLMClient, LLMRequest, LLMResponse, OpenAIResponsesClient  # noqa: E402

RECORD = "docs/decisions/2026-12-21_experiment2.md (decision 10)"
EXPECTED = {  # target script -> the model every response named in Experiment 1 and on the pilot
    "plan_retrieval_queries.py": "gpt-6.2-sol",
    "run_condition.py": "gpt-6.2-sol",
    "judge_retrieval_relevance.py": "gpt-6.2-astra",
    "run_judge.py": "gpt-6.2-astra",
}
STOPPED = 4


class ModelCheckingClient:
    """Pass responses through while they name ``expected``; stop sending after the first that does not."""

    def __init__(self, inner: LLMClient, expected: str) -> None:
        self.inner = inner
        self.expected = expected
        self.lock = threading.Lock()
        self.checked = 0
        self.mismatch: dict[str, Any] | None = None
        self.not_sent = 0

    def complete(self, request: LLMRequest) -> LLMResponse:
        with self.lock:
            if self.mismatch is not None:
                self.not_sent += 1
                return LLMResponse(ok=False, raw_text=None, response_model=None, response_id=None, status=None,
                                   incomplete_reason=None, input_tokens=None, output_tokens=None,
                                   reasoning_tokens=None, cached_input_tokens=None, latency_s=0.0,
                                   total_latency_s=0.0, attempts=0,
                                   error={"type": "NotSentAfterModelMismatch",
                                          "message": f"not sent: an earlier response named {self.mismatch['model']!r}, "
                                                     f"not {self.expected!r} ({RECORD})"})
        response = self.inner.complete(request)
        if not response.ok:
            return response
        with self.lock:
            self.checked += 1
            if response.response_model == self.expected:
                return response
            if self.mismatch is None:
                self.mismatch = {"model": response.response_model, "response_id": response.response_id}
        return dataclasses.replace(response, ok=False, error={
            "type": "ModelMismatch",
            "message": f"the response names the model {response.response_model!r}, not {self.expected!r}; "
                       f"the run stops ({RECORD})"})


def main(argv: list[str] | None = None,
         client_factory: Callable[[], LLMClient] = OpenAIResponsesClient) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if argv else 2
    target = Path(argv[0])
    if target.name not in EXPECTED or target.resolve() != (ROOT / "scripts" / target.name).resolve():
        print(f"error: the target must be one of scripts/{', scripts/'.join(EXPECTED)}", file=sys.stderr)
        return 2
    expected = EXPECTED[target.name]
    module = importlib.import_module(target.stem)
    clients: list[ModelCheckingClient] = []

    def checked_factory() -> LLMClient:
        client = ModelCheckingClient(client_factory(), expected)
        clients.append(client)
        return client

    code = module.main(argv[1:], client_factory=checked_factory)
    mismatches = [c for c in clients if c.mismatch is not None]
    if mismatches:
        found = mismatches[0].mismatch
        print(f"model check: STOPPED. A response named {found['model']!r} (response id {found['response_id']}), "
              f"not {expected!r}. It is recorded as an API failure; {sum(c.not_sent for c in clients)} later "
              f"call(s) were not sent ({RECORD}).", file=sys.stderr)
        return STOPPED
    print(f"model check: {sum(c.checked for c in clients)} response(s), all named {expected!r}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
