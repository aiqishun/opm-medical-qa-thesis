"""Cross-check of the frozen judge with DeepSeek (offline: fake SDK client, fake data)."""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from decimal import Decimal
from types import SimpleNamespace

import httpx
import openai
import pytest

import make_manual_eval_sheet
import run_judge_crosscheck as rc
import score_judge_crosscheck as sc
from tests.test_c1_condition import SECRET_PASSAGE_TEXT, fake_data  # noqa: F401  (fixture)
from tests.test_judge import GOLD_SENTINEL, _run_judge, judged_runs  # noqa: F401  (fixture)

openpyxl = pytest.importorskip("openpyxl")

SECRET_KEY = "sk-test-SECRET-KEY-0123456789"
REASONING_SENTINEL = "REASONING-SENTINEL"
OFF_PEAK = datetime(2026, 12, 2, 13, 0, tzinfo=timezone.utc)   # Wednesday 22:00 JST
PEAK = datetime(2026, 12, 2, 2, 0, tzinfo=timezone.utc)        # Wednesday 11:00 JST
REQ = httpx.Request("POST", "https://api.deepseek.com/chat/completions")


def _config(tmp_path, judge="deepseek", **overrides):
    config = json.loads((rc.ROOT / f"configs/judge_crosscheck_{judge}.json").read_text())
    config.pop("status", None)  # the kept Gemini code is still exercised; the real config is not run
    config.update({"workers": 2, "retry_wait_s": 0, "balance_wait_s": 0, **overrides})
    path = tmp_path / f"crosscheck_config_{judge}.json"
    path.write_text(json.dumps(config))
    return config, path


def _response(content, finish_reason="stop", reasoning=REASONING_SENTINEL + " " + SECRET_PASSAGE_TEXT):
    usage = SimpleNamespace(prompt_tokens=1000, prompt_cache_hit_tokens=200, prompt_cache_miss_tokens=800,
                            completion_tokens=500, completion_tokens_details=SimpleNamespace(reasoning_tokens=400))
    message = SimpleNamespace(content=content, reasoning_content=reasoning)
    return SimpleNamespace(id="chatcmpl-fake", model="deepseek-v4-pro-fake", system_fingerprint="fp_fake",
                           choices=[SimpleNamespace(finish_reason=finish_reason, message=message)], usage=usage)


class FakeSDK:
    """Stands in for openai.OpenAI: records every create() call; ``script`` returns a response or raises."""

    def __init__(self, script, listed=("deepseek-flash", "deepseek-v4-pro")):
        self.calls = []
        self.script = script
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.models = SimpleNamespace(list=lambda: [SimpleNamespace(id=m) for m in listed])

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return self.script(kwargs, len(self.calls))


# --------------------------------------------------------------------------- units

def test_redaction_replaces_long_passage_runs_only():
    passage = ("Pulmonary hypertension leads to right ventricular pressure overload, hypertrophy and eventually "
               "right-sided heart failure with peripheral edema and hepatic congestion.")
    quote12 = ("As the passage says, right ventricular pressure overload, hypertrophy and eventually right-sided "
               "heart failure with peripheral EDEMA follows.")
    text, spans = rc.redact_passage_text(quote12, [passage], 12)
    assert spans == 1 and "hypertrophy" not in text and rc.REDACTED in text and text.startswith("As the passage")
    short = "It mentions right ventricular pressure overload, hypertrophy and eventually right-sided heart failure."
    assert rc.redact_passage_text(short, [passage], 12) == (short, 0)  # 11 words: kept
    assert rc.redact_passage_text(None, [passage], 12) == (None, 0)


def test_price_schedule_matches_the_documented_peak_hours():
    config = json.loads((rc.ROOT / "configs/judge_crosscheck_deepseek.json").read_text())
    at = lambda *a: datetime(*a, tzinfo=timezone.utc)  # noqa: E731
    assert rc.price_period(config, at(2026, 12, 2, 1, 0)) == "peak"       # 10:00 JST
    assert rc.price_period(config, at(2026, 12, 2, 3, 59)) == "peak"      # 12:59 JST
    assert rc.price_period(config, at(2026, 12, 2, 4, 0)) == "off_peak"   # 13:00 JST
    assert rc.price_period(config, at(2026, 12, 2, 6, 0)) == "peak"       # 15:00 JST
    assert rc.price_period(config, at(2026, 12, 2, 10, 0)) == "off_peak"  # 19:00 JST
    assert rc.price_period(config, at(2026, 12, 5, 2, 0)) == "off_peak"   # Saturday
    usage = {"prompt_tokens": 1_000_000, "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 1_000_000,
             "completion_tokens": 1_000_000}
    assert rc.call_cost(config, "off_peak", usage) == pytest.approx(0.66 + 1.98)
    assert rc.call_cost(config, "peak", usage) == pytest.approx(2 * (0.66 + 1.98))


def test_client_sends_only_allowed_parameters_and_retries_only_network_errors(tmp_path):
    config, _ = _config(tmp_path)
    ok = json.dumps({"label": "supported", "reason": "Fine."})

    def flaky(kwargs, n):
        if n == 1:
            raise openai.APIConnectionError(request=REQ)
        return _response(ok)
    sdk = FakeSDK(flaky)
    result = rc.DeepSeekChatClient(config, sdk_client=sdk, secret=SECRET_KEY).complete("deepseek-v4-pro", "S json", "U")
    assert result.ok and result.attempts == 2 and len(sdk.calls) == 2
    assert result.reasoning == {"returned": True, "chars": len(REASONING_SENTINEL + " " + SECRET_PASSAGE_TEXT),
                                "stored": False}
    for kwargs in sdk.calls:
        assert set(kwargs) == {"model", "messages", "response_format"}
        assert kwargs["response_format"] == {"type": "json_object"}
        assert [m["role"] for m in kwargs["messages"]] == ["system", "user"]

    def server_error(kwargs, n):
        raise openai.InternalServerError(f"boom, your api key: {SECRET_KEY}", body=None,
                                         response=httpx.Response(500, request=REQ))
    sdk = FakeSDK(server_error)
    result = rc.DeepSeekChatClient(config, sdk_client=sdk, secret=SECRET_KEY).complete("m", "S", "U")
    assert not result.ok and result.attempts == 1 and len(sdk.calls) == 1  # 5xx: not retried
    assert SECRET_KEY not in json.dumps(result.error) and "[redacted]" in result.error["message"]

    def rate_limited(kwargs, n):
        raise openai.RateLimitError("slow down", body=None, response=httpx.Response(429, request=REQ))
    sdk = FakeSDK(rate_limited)
    result = rc.DeepSeekChatClient(config, sdk_client=sdk, secret=SECRET_KEY).complete("m", "S", "U")
    assert not result.ok and result.attempts == 2 and len(sdk.calls) == 2  # one retry, then give up


def test_three_way_and_leniency_counts():
    def row(r, a, j, d):
        return {"row": r, "task": "support", "author": a, "astra": j, "deepseek": d, "excluded_in_sensitivity": False}
    s, p, n = "supported", "partially_supported", "not_supported"
    rows = [row("S1", s, s, s), row("S2", p, s, p), row("S3", p, p, s), row("S4", n, s, s), row("S5", n, s, p),
            row("S6", s, s, None)]
    assert sc.three_way(rows, "support_three_class") == {
        "n": 5, "all_three_agree": 1, "only_deepseek_agrees_with_author": 1, "only_astra_agrees_with_author": 1,
        "models_agree_author_differs": 1, "all_three_differ": 1}
    assert sc.three_way(rows, "support_binary") == {
        "n": 5, "all_three_agree": 1, "only_deepseek_agrees_with_author": 2, "only_astra_agrees_with_author": 1,
        "models_agree_author_differs": 1, "all_three_differ": 0}
    lenient = sc.leniency(rows)
    assert lenient["author_partially_or_not__model_supported"] == {
        "rows": 4, "deepseek_valid": 4, "deepseek": 2, "astra": 3, "astra_on_deepseek_valid_rows": 3, "both": 1}
    assert lenient["author_supported__model_other"] == {
        "rows": 2, "deepseek_valid": 1, "deepseek": 0, "astra": 0, "astra_on_deepseek_valid_rows": 0, "both": 0}


# --------------------------------------------------------------------------- end to end

def _sheet_and_key(judged_runs, tmp_path):  # noqa: F811
    c2, c3 = judged_runs["c2"], judged_runs["c3"]
    assert make_manual_eval_sheet.main(
        ["--run", f"COND-ALPHA={c2}", "--run", f"COND-BETA={c3}:fewest", "--run", f"COND-GAMMA={c3}:round0",
         "--questions", "2", "--question-items", "3", "--seed", "4",
         "--sheet-dir", str(tmp_path / "sheets"), "--key-dir", str(tmp_path / "keys")]) == 0
    return tmp_path / "keys/test_v1.json", tmp_path / "sheets/test_v1_manual_eval.xlsx"


def _deepseek_script(kwargs, n):
    system, user = (m["content"] for m in kwargs["messages"])
    if n == 1:
        return _response("this is not json")  # a content problem: invalid, never retried
    if "restate" in system:
        return _response(json.dumps({"label": "correct", "reason": "Stated in the stem."}))
    pid = re.search(r"\[([^\]\n]+)\]\n", user).group(1)
    return _response(json.dumps({"label": "partially_supported",
                                 "reason": f"It quotes {SECRET_PASSAGE_TEXT} {pid} only in part."}))


def _main(judged_runs, key, config_path, out, sdk, *extra, now=OFF_PEAK, balances=None):  # noqa: F811
    balances = list(balances or [])
    return rc.main(["--key", str(key), "--config", str(config_path), "--out-dir", str(out), "--allow-dirty",
                    "--runs-dir", str(judged_runs["c2"].parent), "--runs-dir", str(judged_runs["c3"].parent), *extra],
                   client_factory=lambda c, s: rc.DeepSeekChatClient(c, sdk_client=sdk, secret=s),
                   balance_reader=lambda c, s: balances.pop(0) if balances else None, now=lambda: now)


def _pin_runner_clock(monkeypatch, when):
    """The runner's datetime.now() returns ``when``: each call's request_started_at, and so its price period, no
    longer depends on the time the tests run."""

    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls.fromtimestamp(when.timestamp(), tz)

    monkeypatch.setattr(rc, "datetime", FixedDatetime)


@pytest.mark.parametrize(("period", "clock"), [("off_peak", OFF_PEAK), ("peak", PEAK)], ids=["off_peak", "peak"])
def test_crosscheck_end_to_end(judged_runs, tmp_path, monkeypatch, period, clock):  # noqa: F811
    monkeypatch.setenv("DEEPSEEK_API_KEY", SECRET_KEY)
    _pin_runner_clock(monkeypatch, clock)
    key_path, sheet = _sheet_and_key(judged_runs, tmp_path)
    key = json.loads(key_path.read_text())
    config, config_path = _config(tmp_path, redact_ngram=2)
    sdk = FakeSDK(_deepseek_script)
    out = tmp_path / "crosscheck"

    # peak hours: refused before any call
    assert _main(judged_runs, key_path, config_path, out, sdk, now=PEAK) == 2 and not sdk.calls
    # a changed prompt (hash lock): refused before any call
    (tmp_path / "bad").mkdir()
    bad, bad_path = _config(tmp_path / "bad")
    bad["expected_sha256"]["support"]["system_prompt"] = "0" * 64
    bad_path.write_text(json.dumps(bad))
    assert _main(judged_runs, key_path, bad_path, out, sdk) == 2 and not sdk.calls

    balances = [{"is_available": True, "total": {"USD": Decimal("10.00")}},
                {"is_available": True, "total": {"USD": Decimal("9.50")}}]
    allow_peak = ["--allow-peak"] if period == "peak" else []
    assert _main(judged_runs, key_path, config_path, out, sdk, *allow_peak, now=clock, balances=balances) == 0
    [run_dir] = list(out.iterdir())
    manifest = json.loads((run_dir / "manifest.json").read_text())
    complete = json.loads((run_dir / "complete.json").read_text())
    records = [json.loads(p.read_text()) for p in sorted((run_dir / "calls").glob("*.json"))]

    # every key row called exactly once, with the frozen input
    assert sorted(r["input_sha256"] for r in records) == sorted(r["judge_input_sha256"] for r in key["rows"])
    assert len(sdk.calls) == len(key["rows"])
    from judge.caller import JudgeConfig, JudgeTask
    jc = JudgeConfig.load(rc.ROOT / "configs/judge.json")
    frozen_system = {t: JudgeTask(t, jc).system.render({}) for t in rc.TASKS}
    for kwargs in sdk.calls:
        system = kwargs["messages"][0]["content"]
        task = "restatement" if "restate" in system else "support"
        assert system == frozen_system[task] + manifest["prompts"][task]["appended_text"]
        assert set(kwargs) == {"model", "messages", "response_format"} and kwargs["model"] == "deepseek-v4-pro"
    user_hashes = {rc.sha256_text(k["messages"][1]["content"]) for k in sdk.calls}
    assert {r["user_prompt_sha256"] for r in records} == user_hashes
    assert manifest["prompts"]["support"]["appended_text_sha256"] == config["expected_sha256"]["support"]["appended_text"]

    # invalid content is recorded, not retried; the returned model name is recorded
    invalid = [r for r in records if not r["parse"]["valid"]]
    assert invalid and all(r["parse"]["reason"].startswith("json_decode_error") and r["attempts"] == 1
                           for r in invalid)
    assert complete["invalid"] == len(invalid) and complete["models_returned"] == {"deepseek-v4-pro-fake": len(records)}
    assert complete["reasoning_returned"] == len(records) and complete["balance"]["spent"] == {"USD": "0.50"}
    # each call is priced by the period of its own start time
    assert [r["price_period"] for r in records] == [
        rc.price_period(config, datetime.fromisoformat(r["request_started_at"])) for r in records]
    assert {r["price_period"] for r in records} == {period}  # the pinned clock reached every call
    assert complete["cost_usd"] == pytest.approx(sum(rc.call_cost(config, r["price_period"], r["usage"])
                                                     for r in records), abs=1e-4)

    # nothing secret or copyrighted is stored
    text = "\n".join(p.read_text() for p in run_dir.rglob("*.json"))
    for word in (SECRET_KEY, SECRET_PASSAGE_TEXT, REASONING_SENTINEL, GOLD_SENTINEL):
        assert word not in text
    redacted = [r for r in records if r["redacted_passage_spans"]["reason"]]
    assert redacted and all(rc.REDACTED in r["judgment"]["reason"] for r in redacted)

    # scoring: author = frozen judge except one flipped support row
    from score_judge import _read_calls
    code, _, [judge_run] = _run_judge(judged_runs)
    assert code == 0
    astra = {r["row"]: _read_calls(judge_run)[r["judge_input_sha256"]]["judgment"]["label"] for r in key["rows"]}
    flip = next(r for r in astra if r.startswith("S"))
    author = dict(astra, **{flip: "not_supported" if astra[flip] != "not_supported" else "supported"})
    wb = openpyxl.load_workbook(sheet)
    for name in ("support", "question"):
        header = [c.value for c in wb[name][1]]
        for cells in wb[name].iter_rows(min_row=2):
            cells[header.index("label")].value = author[cells[0].value]
    wb.save(sheet.with_name("test_v1_manual_eval_annotated.xlsx"))
    scores = tmp_path / "scores"
    assert sc.main(["--crosscheck-run", str(run_dir), "--judge-run", str(judge_run), "--key", str(key_path),
                    "--exclude", flip, "--out-dir", str(scores)]) == 0
    result = json.loads((scores / "judge_crosscheck_deepseek.json").read_text())
    rows = result["rows"]
    valid = [r for r in rows if r["deepseek"] is not None]
    assert result["deepseek_run"]["invalid"] == len(rows) - len(valid) == len(invalid)
    ds_author = result["all_rows"]["agreement"]["deepseek_vs_author"]
    assert ds_author["support_three_class"]["agree"] == sum(
        r["deepseek"] == r["author"] for r in valid if r["task"] == "support")
    assert ds_author["support_three_class"]["n"] + ds_author["restatement"]["n"] == len(valid)
    for j, counts in result["all_rows"]["three_way"].items():
        assert sum(v for k, v in counts.items() if k != "n") == counts["n"]
    assert len(result["disagreements_deepseek_vs_author"]) == sum(r["deepseek"] != r["author"] for r in valid)
    assert {r["row"] for r in result["invalid_rows"]} == {r["row"] for r in rows if r["deepseek"] is None}
    out_text = (scores / "judge_crosscheck_deepseek.json").read_text() + (scores / "judge_crosscheck_deepseek.md").read_text()
    assert SECRET_PASSAGE_TEXT not in out_text and SECRET_KEY not in out_text


def test_crosscheck_stops_at_the_cost_cap(judged_runs, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("DEEPSEEK_API_KEY", SECRET_KEY)
    key_path, _ = _sheet_and_key(judged_runs, tmp_path)
    _, config_path = _config(tmp_path, max_cost_usd=0.1)  # below one call's reservation
    sdk = FakeSDK(_deepseek_script)
    out = tmp_path / "crosscheck"
    assert _main(judged_runs, key_path, config_path, out, sdk) == 0
    [run_dir] = list(out.iterdir())
    complete = json.loads((run_dir / "complete.json").read_text())
    assert not sdk.calls and complete["calls"] == 0 and complete["stopped_at_cost_cap"]


def test_crosscheck_refuses_an_unlisted_model(judged_runs, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("DEEPSEEK_API_KEY", SECRET_KEY)
    key_path, _ = _sheet_and_key(judged_runs, tmp_path)
    _, config_path = _config(tmp_path)
    sdk = FakeSDK(_deepseek_script, listed=("deepseek-flash",))
    out = tmp_path / "crosscheck"
    assert _main(judged_runs, key_path, config_path, out, sdk) == 2
    assert not sdk.calls and not out.exists()


def test_crosscheck_aborts_when_the_request_itself_is_rejected(judged_runs, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("DEEPSEEK_API_KEY", SECRET_KEY)
    key_path, _ = _sheet_and_key(judged_runs, tmp_path)
    _, config_path = _config(tmp_path, workers=1)

    def rejected(kwargs, n):
        raise openai.BadRequestError("response_format is not supported", body=None,
                                     response=httpx.Response(400, request=REQ))
    sdk = FakeSDK(rejected)
    out = tmp_path / "crosscheck"
    assert _main(judged_runs, key_path, config_path, out, sdk) == 0
    [run_dir] = list(out.iterdir())
    complete = json.loads((run_dir / "complete.json").read_text())
    assert len(sdk.calls) == 1 and complete["calls"] == 1 and complete["planned_calls"] > 1
    assert complete["aborted"].startswith("HTTP 400") and not complete["stopped_at_cost_cap"]
    assert complete["invalid_reasons"] == {"api_error": 1}


def test_matrix_header_names_the_raters():
    import manual_agreement
    a = manual_agreement.agreement([("supported", "supported")], sc.SUPPORT_LABELS)
    assert manual_agreement._matrix_md(a, sc.SUPPORT_LABELS)[0].startswith("| manual \\ judge |")  # unchanged
    assert manual_agreement._matrix_md(a, sc.SUPPORT_LABELS, "astra", "deepseek")[0].startswith("| astra \\ deepseek |")


# --------------------------------------------------------------------------- Gemini

genai_errors = pytest.importorskip("google.genai.errors")
THOUGHT_SENTINEL = "THOUGHT-SENTINEL"
GEMINI_KEY = "AIzaFAKE-GEMINI-KEY-0123456789abcdefghijk"


def _gemini_response(text, finish="STOP", thought=THOUGHT_SENTINEL + " " + SECRET_PASSAGE_TEXT):
    parts = ([SimpleNamespace(text=thought, thought=True)] if thought else []) + \
            ([SimpleNamespace(text=text, thought=None)] if text is not None else [])
    usage = SimpleNamespace(prompt_token_count=1000, cached_content_token_count=100, candidates_token_count=60,
                            thoughts_token_count=400, total_token_count=1460)
    candidate = SimpleNamespace(content=SimpleNamespace(parts=parts), finish_reason=SimpleNamespace(value=finish))
    return SimpleNamespace(candidates=[candidate], usage_metadata=usage, model_version="gemini-3.8-flash-fake",
                           response_id="gem-fake", prompt_feedback=None)


def _client_error(code, status="RESOURCE_EXHAUSTED"):
    body = {"error": {"code": code, "message": f"{status} for key {GEMINI_KEY}", "status": status}}
    return (genai_errors.ClientError if code < 500 else genai_errors.ServerError)(code, body)


class FakeGemini:
    """Stands in for genai.Client: models.generate_content(model, contents, config) and models.get(model)."""

    def __init__(self, script, known=True):
        self.calls, self.script, self.known = [], script, known
        self.models = SimpleNamespace(generate_content=self._generate, get=self._get)

    def _get(self, model):
        if not self.known:
            raise _client_error(404, "NOT_FOUND")
        return SimpleNamespace(name=f"models/{model}")

    def _generate(self, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config, "t": time.monotonic()})
        return self.script(self.calls[-1], len(self.calls))


def _gemini(config, sdk):
    return rc.GeminiClient(config, sdk_client=sdk, secret=GEMINI_KEY)


def test_both_judges_get_the_same_prompt_text():
    ds = json.loads((rc.ROOT / "configs/judge_crosscheck_deepseek.json").read_text())
    gm = json.loads((rc.ROOT / "configs/judge_crosscheck_gemini.json").read_text())
    assert gm["appendix_template"] == ds["appendix_template"] and gm["expected_sha256"] == ds["expected_sha256"]
    assert gm["decision_record"] == ds["decision_record"] and gm["thinking_level"] == "medium"


def test_gemini_request_retries_pacing_and_no_thought_text(tmp_path):
    config, _ = _config(tmp_path, "gemini", min_interval_s=0.05)
    schema = json.loads((rc.ROOT / "schemas/judge_support.schema.json").read_text())
    ok = json.dumps({"label": "supported", "reason": "Fine."})
    sdk = FakeGemini(lambda call, n: _gemini_response(ok))
    client = _gemini(config, sdk)
    client.output_mode = "json_schema"
    result = client.complete("gemini-3.8-flash", "SYS json", "USR", schema)
    assert result.ok and result.content == ok and result.finish_reason == "stop"
    assert result.model == "gemini-3.8-flash-fake" and result.usage["thinking_tokens"] == 400
    assert result.reasoning["returned"] and THOUGHT_SENTINEL not in json.dumps(result.reasoning)
    [call] = sdk.calls
    assert call["model"] == "gemini-3.8-flash" and call["contents"] == "USR"
    assert call["config"] == {"system_instruction": "SYS json", "thinking_config": {"thinking_level": "medium"},
                              "response_mime_type": "application/json", "response_json_schema": schema}
    client.output_mode = "json"
    client.complete("gemini-3.8-flash", "SYS json", "USR", schema)
    assert "response_json_schema" not in sdk.calls[-1]["config"]
    assert sdk.calls[-1]["t"] - sdk.calls[-2]["t"] >= 0.05  # paced
    # cost: (1000 - 100) input + 100 cached + (60 + 400) output at the configured prices
    assert rc.call_cost(config, "standard", result.usage) == pytest.approx((900 * 0.75 + 100 * 0.075 + 460 * 3.75) / 1e6)

    def flaky(call, n):
        if n == 1:
            raise httpx.ConnectError("network down")
        return _gemini_response(ok)
    sdk = FakeGemini(flaky)
    assert _gemini(config, sdk).complete("m", "S", "U").attempts == 2 and len(sdk.calls) == 2
    for code, expected_calls in ((429, 2), (500, 1), (503, 1), (400, 1)):
        sdk = FakeGemini(lambda call, n, code=code: (_ for _ in ()).throw(_client_error(code)))
        result = _gemini(config, sdk).complete("m", "S", "U")
        assert not result.ok and result.error["status_code"] == code and len(sdk.calls) == expected_calls
        assert GEMINI_KEY not in json.dumps(result.error) and GEMINI_KEY not in json.dumps(result.attempt_errors)


def test_gemini_output_mode_probe(tmp_path):
    config, _ = _config(tmp_path, "gemini", min_interval_s=0)
    schemas = {t: json.loads((rc.ROOT / f"schemas/judge_{t}.schema.json").read_text()) for t in rc.TASKS}
    probe_ok = json.dumps({"label": "correct", "reason": "configuration check"})
    sdk = FakeGemini(lambda call, n: _gemini_response(probe_ok, thought=None))
    mode, probes = _gemini(config, sdk).choose_output_mode("gemini-3.8-flash", schemas)
    assert mode == "json_schema" and [p["accepted"] for p in probes] == [True, True]
    assert all(c["config"]["system_instruction"] == rc.PROBE_SYSTEM and c["contents"] == rc.PROBE_USER for c in sdk.calls)

    def no_schema(call, n):
        if "response_json_schema" in call["config"]:
            raise _client_error(400, "INVALID_ARGUMENT")
        return _gemini_response(probe_ok, thought=None)
    mode, probes = _gemini(config, FakeGemini(no_schema)).choose_output_mode("gemini-3.8-flash", schemas)
    assert mode == "json" and [(p["mode"], p["accepted"]) for p in probes] == [
        ("json_schema", False), ("json", True), ("json", True)]
    overloaded = FakeGemini(lambda call, n: (_ for _ in ()).throw(_client_error(503, "UNAVAILABLE")))
    assert _gemini(config, overloaded).choose_output_mode("gemini-3.8-flash", schemas)[0] is None


def _gemini_script(fail_from=None, flag=None):
    def script(call, n):
        system, user = call["config"]["system_instruction"], call["contents"]
        if system == rc.PROBE_SYSTEM:
            return _gemini_response(json.dumps({"label": "correct", "reason": "configuration check"}), thought=None)
        if fail_from is not None and n >= fail_from and not flag.get("lifted"):
            raise _client_error(429)  # quota exhausted
        if "restate" in system:
            return _gemini_response(json.dumps({"label": "incorrect", "reason": "Adds a cause."}))
        pid = re.search(r"\[([^\]\n]+)\]\n", user).group(1)
        return _gemini_response(json.dumps({"label": "supported", "reason": "x" * 201 if pid.endswith("1") else
                                            f"Says {SECRET_PASSAGE_TEXT} {pid}."}))
    return script


def _gmain(judged_runs, key, config_path, out, sdk, *extra):  # noqa: F811
    return rc.main(["--key", str(key), "--config", str(config_path), "--out-dir", str(out), "--allow-dirty",
                    "--runs-dir", str(judged_runs["c2"].parent), "--runs-dir", str(judged_runs["c3"].parent), *extra],
                   client_factory=lambda c, s: rc.GeminiClient(c, sdk_client=sdk, secret=s), now=lambda: PEAK)


def test_gemini_end_to_end_same_prompts_as_deepseek(judged_runs, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("DEEPSEEK_API_KEY", SECRET_KEY)
    monkeypatch.setenv("GEMINI_API_KEY", GEMINI_KEY)
    key_path, _ = _sheet_and_key(judged_runs, tmp_path)
    _, ds_path = _config(tmp_path, "deepseek", redact_ngram=2)
    assert _main(judged_runs, key_path, ds_path, tmp_path / "ds", FakeSDK(_deepseek_script)) == 0
    _, gm_path = _config(tmp_path, "gemini", redact_ngram=2, min_interval_s=0)
    assert _gmain(judged_runs, key_path, gm_path, tmp_path / "gm", FakeGemini(_gemini_script(), known=False)) == 2
    sdk = FakeGemini(_gemini_script())
    assert _gmain(judged_runs, key_path, gm_path, tmp_path / "gm", sdk) == 0  # peak hours do not apply to Gemini
    [ds_run], [gm_run] = list((tmp_path / "ds").iterdir()), list((tmp_path / "gm").iterdir())
    manifest = json.loads((gm_run / "manifest.json").read_text())
    complete = json.loads((gm_run / "complete.json").read_text())
    assert manifest["output_mode"] == "json_schema" and manifest["sdk"]["name"] == "google-genai"
    assert [p["accepted"] for p in manifest["output_mode_probe"]] == [True, True]
    assert "response_json_schema" in manifest["parameters_sent"]["config"] and complete["balance"] is None

    def prompts(run):
        return {r["input_sha256"]: (r["system_prompt_sha256"], r["user_prompt_sha256"])
                for r in (json.loads(p.read_text()) for p in (run / "calls").glob("*.json"))}
    assert prompts(gm_run) == prompts(ds_run)  # identical prompt text for every row
    records = [json.loads(p.read_text()) for p in sorted((gm_run / "calls").glob("*.json"))]
    assert {r["model_returned"] for r in records} == {"gemini-3.8-flash-fake"}
    assert complete["thinking_used"] == len(records) and complete["invalid_reasons"].get("schema_violation", 0) >= 0
    judged = [c for c in sdk.calls if c["config"]["system_instruction"] != rc.PROBE_SYSTEM]
    assert all(c["config"]["response_json_schema"]["properties"]["label"]["enum"] for c in judged)
    text = "\n".join(p.read_text() for p in gm_run.rglob("*.json"))
    for word in (GEMINI_KEY, SECRET_PASSAGE_TEXT, THOUGHT_SENTINEL, GOLD_SENTINEL):
        assert word not in text


def test_gemini_quota_abort_then_resume(judged_runs, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("GEMINI_API_KEY", GEMINI_KEY)
    key_path, _ = _sheet_and_key(judged_runs, tmp_path)
    _, gm_path = _config(tmp_path, "gemini", workers=1, min_interval_s=0)
    flag = {}
    sdk = FakeGemini(_gemini_script(fail_from=5, flag=flag))  # probes are calls 1-2; judgments 1-2 succeed
    out = tmp_path / "gm"
    assert _gmain(judged_runs, key_path, gm_path, out, sdk) == 0
    [run_dir] = list(out.iterdir())
    complete = json.loads((run_dir / "complete.json").read_text())
    assert complete["aborted"].startswith("HTTP 429") and complete["calls"] == 3
    first = [json.loads(p.read_text()) for p in sorted((run_dir / "calls").glob("*.json"))]
    done = {r["input_sha256"] for r in first if r["api_ok"]}
    assert len(done) == 2 and sum(not r["api_ok"] for r in first) == 1

    flag["lifted"] = True
    before = len(sdk.calls)
    assert _gmain(judged_runs, key_path, gm_path, out, sdk, "--resume", str(run_dir)) == 0
    resume = json.loads((run_dir / "resumes/01.json").read_text())
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert resume["calls"] == len(manifest["rows"]) - 2 and not resume["aborted"]
    resumed_users = [rc.sha256_text(c["contents"]) for c in sdk.calls[before:]]
    first_users = {r["input_sha256"]: r["user_prompt_sha256"] for r in first if r["api_ok"]}
    assert not set(resumed_users) & set(first_users.values())  # rows with output are never called again
    records = [json.loads(p.read_text()) for p in (run_dir / "calls").glob("*.json")]
    assert {r["input_sha256"] for r in records if r["api_ok"]} == {r["input_sha256"] for r in manifest["rows"]}
    assert all(r.get("resume") == 1 for r in records if r["call_index"] > 3)


def test_summary_counts_failed_calls():
    failed = {"model_returned": None, "finish_reason": None, "price_period": "standard", "reasoning": {"stored": False},
              "attempts": 2, "api_ok": False, "redacted_passage_spans": {"raw_text": 0, "reason": 0}, "usage": {}}
    ok = dict(failed, model_returned="m", finish_reason="stop", api_ok=True, usage={"prompt_tokens": 3})
    summary = rc.summarize_calls([failed, ok])
    assert summary["models_returned"] == {"(none)": 1, "m": 1} and summary["api_errors"] == 1
    json.dumps(summary, sort_keys=True)  # serializable with sorted keys


# --------------------------------------------------------------------------- three-judge panel

def test_majority_rule_is_the_median_and_matches_the_binary_majority():
    import itertools

    import score_judge_panel as sp
    s, p, n = "supported", "partially_supported", "not_supported"
    assert sp.majority_label([s, p, n], "support") == p           # all differ: middle label
    assert sp.majority_label([s, s, n], "support") == s
    assert sp.majority_label([n, p, n], "support") == n
    assert sp.majority_label([s, None, s], "support") is None      # complete cases only
    assert sp.majority_label(["correct", "incorrect", "correct"], "restatement") == "correct"
    for labels in itertools.product((s, p, n), repeat=3):          # binary(median) == majority of binaries
        binaries = [sc.binary(x) for x in labels]
        assert sc.binary(sp.majority_label(list(labels), "support")) == max(set(binaries), key=binaries.count)


def test_panel_end_to_end(judged_runs, tmp_path, monkeypatch):  # noqa: F811
    import score_judge_panel as sp
    from score_judge import _read_calls
    monkeypatch.setenv("DEEPSEEK_API_KEY", SECRET_KEY)
    monkeypatch.setenv("GEMINI_API_KEY", GEMINI_KEY)
    key_path, sheet = _sheet_and_key(judged_runs, tmp_path)
    key = json.loads(key_path.read_text())
    _, ds_path = _config(tmp_path, "deepseek", redact_ngram=2)
    assert _main(judged_runs, key_path, ds_path, tmp_path / "ds", FakeSDK(_deepseek_script)) == 0
    _, gm_path = _config(tmp_path, "gemini", redact_ngram=2, min_interval_s=0)
    assert _gmain(judged_runs, key_path, gm_path, tmp_path / "gm", FakeGemini(_gemini_script())) == 0
    code, _, [judge_run] = _run_judge(judged_runs)
    assert code == 0
    astra = {r["row"]: _read_calls(judge_run)[r["judge_input_sha256"]]["judgment"]["label"] for r in key["rows"]}
    flip = next(r for r in astra if r.startswith("S"))
    author = dict(astra, **{flip: "not_supported" if astra[flip] != "not_supported" else "supported"})
    wb = openpyxl.load_workbook(sheet)
    for name in ("support", "question"):
        header = [c.value for c in wb[name][1]]
        for cells in wb[name].iter_rows(min_row=2):
            cells[header.index("label")].value = author[cells[0].value]
    wb.save(sheet.with_name("test_v1_manual_eval_annotated.xlsx"))
    [ds_run], [gm_run] = list((tmp_path / "ds").iterdir()), list((tmp_path / "gm").iterdir())
    out = tmp_path / "scores"
    assert sp.main(["--judge-run", str(judge_run), "--crosscheck", f"deepseek={ds_run}", "--crosscheck",
                    f"gemini={gm_run}", "--key", str(key_path), "--exclude", flip, "--out-dir", str(out)]) == 0
    result = json.loads((out / "judge_panel.json").read_text())
    assert result["identical_prompts_across_crosscheck_judges"] is True
    rows = result["rows"]
    # every judge vs the author: agreement counts follow from the per-row labels
    for judge in ("astra", "deepseek", "gemini"):
        a = result["all_rows"]["per_judge_vs_author"][judge]["support_three_class"]
        rows_valid = [r for r in rows if r["task"] == "support" and r[judge] is not None]
        assert (a["n"], a["agree"]) == (len(rows_valid), sum(r[judge] == r["author"] for r in rows_valid))
    pair = result["all_rows"]["pairwise"]["deepseek_vs_gemini"]["restatement"]
    both = [r for r in rows if r["task"] == "restatement" and r["deepseek"] and r["gemini"]]
    assert (pair["n"], pair["agree"]) == (len(both), sum(r["deepseek"] == r["gemini"] for r in both))
    maj = result["all_rows"]["majority_vs_author"]["support_three_class"]
    common = [r for r in rows if r["task"] == "support" and all(r[j] for j in ("astra", "deepseek", "gemini"))]
    assert (maj["n"], maj["agree"]) == (len(common), sum(r["majority"] == r["author"] for r in common))
    lenient = result["all_rows"]["leniency"]["author_partially_or_not__judge_supported"]
    other = [r for r in rows if r["task"] == "support" and r["author"] != "supported"]
    assert lenient["rows"] == len(other)
    assert lenient["gemini"]["count"] == sum(r["gemini"] == "supported" for r in other)
    assert result["excluding_discussed_rows"]["per_judge_vs_author"]["astra"]["support_three_class"]["n"] == \
        result["all_rows"]["per_judge_vs_author"]["astra"]["support_three_class"]["n"] - 1
    assert result["judges"]["gemini"]["output_mode"] == "json_schema"
    assert result["judges"]["deepseek"]["models_returned"] == {"deepseek-v4-pro-fake": len(key["rows"])}
    text = (out / "judge_panel.json").read_text() + (out / "judge_panel.md").read_text()
    for word in (SECRET_PASSAGE_TEXT, SECRET_KEY, GEMINI_KEY, THOUGHT_SENTINEL, REASONING_SENTINEL):
        assert word not in text


def test_gemini_config_is_marked_not_run_and_refused(judged_runs, tmp_path, monkeypatch):  # noqa: F811
    real = json.loads((rc.ROOT / "configs/judge_crosscheck_gemini.json").read_text())
    assert real["status"] == "not_run" and "HTTP 402" in real["status_note"]
    monkeypatch.setenv("GEMINI_API_KEY", GEMINI_KEY)
    key_path, _ = _sheet_and_key(judged_runs, tmp_path)
    _, gm_path = _config(tmp_path, "gemini", status="not_run", status_note="cancelled")
    sdk = FakeGemini(_gemini_script())
    assert _gmain(judged_runs, key_path, gm_path, tmp_path / "gm", sdk, "--dry-run") == 0  # dry run still allowed
    assert _gmain(judged_runs, key_path, gm_path, tmp_path / "gm", sdk) == 2
    assert not sdk.calls and not (tmp_path / "gm").exists()
