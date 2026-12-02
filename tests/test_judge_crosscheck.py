"""Cross-check of the frozen judge with DeepSeek (offline: fake SDK client, fake data)."""

from __future__ import annotations

import json
import re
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


def _config(tmp_path, **overrides):
    config = json.loads((rc.ROOT / "configs/judge_crosscheck_deepseek.json").read_text())
    config.update({"workers": 2, "retry_wait_s": 0, "balance_wait_s": 0, **overrides})
    path = tmp_path / "crosscheck_config.json"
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
    assert result.reasoning_chars == len(REASONING_SENTINEL + " " + SECRET_PASSAGE_TEXT)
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


def test_crosscheck_end_to_end(judged_runs, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("DEEPSEEK_API_KEY", SECRET_KEY)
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
    assert _main(judged_runs, key_path, config_path, out, sdk, balances=balances) == 0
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
    assert complete["cost_usd"] == pytest.approx(len(records) * rc.call_cost(config, "off_peak", records[0]["usage"]),
                                                 abs=1e-4)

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
