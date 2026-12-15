import json

import httpx
import pytest

from text2sql_evals import ports
from text2sql_evals.adapters.cache import CachedModelClient, ResponseCache
from text2sql_evals.adapters.openai_compat import (
    MissingApiKey,
    ModelCallFailed,
    OpenAICompatClient,
)
from text2sql_evals.core.types import Usage

KEY_ENV = "T2S_TEST_API_KEY"
SECRET = "sk-test-SECRET-value"


@pytest.fixture(autouse=True)
def api_key(monkeypatch):
    monkeypatch.setenv(KEY_ENV, SECRET)


def ok_response(text="SELECT 1", usage=None):
    usage = usage if usage is not None else {"prompt_tokens": 1000, "completion_tokens": 500}
    return httpx.Response(200, json={"choices": [{"message": {"content": text}}], "usage": usage})


def make_client(handler, sleeps=None, **kwargs):
    sleeps = sleeps if sleeps is not None else []
    return OpenAICompatClient(
        base_url="https://example.test/api/v1",
        api_key_env=KEY_ENV,
        model="qwen/test-7b",
        price_in_per_m=0.1,
        price_out_per_m=0.2,
        transport=httpx.MockTransport(handler),
        sleep=sleeps.append,
        **kwargs,
    )


def test_exceptions_live_in_ports_and_are_reexported():
    assert ports.ModelCallFailed is ModelCallFailed
    assert ports.MissingApiKey is MissingApiKey


def test_request_shape():
    seen = []

    def handler(request):
        seen.append(request)
        return ok_response()

    make_client(handler).complete("write sql")
    (request,) = seen
    assert request.method == "POST"
    assert str(request.url) == "https://example.test/api/v1/chat/completions"
    assert request.headers["authorization"] == f"Bearer {SECRET}"
    body = json.loads(request.content)
    assert body["model"] == "qwen/test-7b"
    assert body["temperature"] == 0
    assert body["messages"] == [{"role": "user", "content": "write sql"}]
    # Strict providers (Gemini) reject unknown fields: provider options come only from extra_body.
    assert set(body) == {"model", "messages", "temperature", "max_tokens"}


def test_cost_computed_from_prices_when_provider_gives_none():
    text, usage = make_client(lambda r: ok_response("SELECT 2")).complete("p")
    assert text == "SELECT 2"
    assert usage.prompt_tokens == 1000
    assert usage.completion_tokens == 500
    assert usage.cost_usd == pytest.approx(1000 * 0.1 / 1e6 + 500 * 0.2 / 1e6)


def test_cost_taken_from_provider_when_present():
    usage_json = {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.0123}
    _, usage = make_client(lambda r: ok_response(usage=usage_json)).complete("p")
    assert usage.cost_usd == 0.0123


def test_429_then_200_sleeps_once_honouring_retry_after():
    responses = iter([httpx.Response(429, headers={"Retry-After": "3"}), ok_response()])
    sleeps = []
    text, _ = make_client(lambda r: next(responses), sleeps).complete("p")
    assert text == "SELECT 1"
    assert sleeps == [3.0]


def test_backoff_is_exponential_and_capped():
    sleeps = []
    client = make_client(lambda r: httpx.Response(500), sleeps, max_retries=7)
    with pytest.raises(ModelCallFailed):
        client.complete("p")
    assert sleeps == [1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 30.0]


def test_six_consecutive_500s_raise_model_call_failed():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(500, text="upstream down")

    sleeps = []
    with pytest.raises(ModelCallFailed):
        make_client(handler, sleeps).complete("p")
    assert len(calls) == 6
    assert len(sleeps) == 5


def test_client_errors_do_not_retry_and_never_leak_the_key():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(401, json={"error": {"message": "bad credentials"}})

    sleeps = []
    with pytest.raises(ModelCallFailed) as info:
        make_client(handler, sleeps).complete("p")
    assert len(calls) == 1
    assert sleeps == []
    assert "401" in str(info.value)
    assert SECRET not in str(info.value)
    assert SECRET not in repr(info.value)


def test_transport_error_is_retried():
    state = {"n": 0}

    def handler(request):
        state["n"] += 1
        if state["n"] == 1:
            raise httpx.ConnectError("network drop")
        return ok_response()

    sleeps = []
    text, _ = make_client(handler, sleeps).complete("p")
    assert text == "SELECT 1"
    assert sleeps == [1.0]


def test_200_with_error_body_is_retried():
    responses = iter([httpx.Response(200, json={"error": {"message": "upstream"}}), ok_response()])
    sleeps = []
    text, _ = make_client(lambda r: next(responses), sleeps).complete("p")
    assert text == "SELECT 1"
    assert len(sleeps) == 1


def test_missing_key_fails_at_construction_naming_the_variable(monkeypatch):
    monkeypatch.delenv(KEY_ENV)
    with pytest.raises(MissingApiKey) as info:
        make_client(lambda r: ok_response())
    assert KEY_ENV in str(info.value)
    assert SECRET not in str(info.value)


def test_empty_key_counts_as_missing(monkeypatch):
    monkeypatch.setenv(KEY_ENV, "")
    with pytest.raises(MissingApiKey):
        make_client(lambda r: ok_response())


class CountingClient:
    def __init__(self):
        self.calls = 0

    def complete(self, prompt):
        self.calls += 1
        return f"answer to {prompt}", Usage(10, 5, 0.001)


def test_cached_client_second_identical_call_skips_the_model(tmp_path):
    inner = CountingClient()
    cached = CachedModelClient(inner, ResponseCache(tmp_path / "c.jsonl"), "m1")
    first = cached.complete("q")
    second = cached.complete("q")
    assert inner.calls == 1
    assert first == second == ("answer to q", Usage(10, 5, 0.001))


def test_cached_client_makes_no_http_request_on_second_call(tmp_path):
    requests = []

    def handler(request):
        requests.append(1)
        return ok_response()

    cached = CachedModelClient(make_client(handler), ResponseCache(tmp_path / "c.jsonl"), "m1")
    cached.complete("q")
    cached.complete("q")
    assert len(requests) == 1


def test_cache_survives_a_new_instance_and_keys_on_model_id(tmp_path):
    path = tmp_path / "c.jsonl"
    CachedModelClient(CountingClient(), ResponseCache(path), "m1").complete("q")
    inner = CountingClient()
    reopened = ResponseCache(path)
    CachedModelClient(inner, reopened, "m1").complete("q")
    assert inner.calls == 0
    CachedModelClient(inner, reopened, "m2").complete("q")
    assert inner.calls == 1


def test_cache_ignores_a_truncated_last_line(tmp_path):
    path = tmp_path / "c.jsonl"
    cache = ResponseCache(path)
    cache.put("k", "text", Usage(1, 2, 0.5))
    with path.open("a", encoding="utf-8") as fh:
        fh.write('{"key": "broken", "te')
    reopened = ResponseCache(path)
    assert reopened.get("k") == ("text", Usage(1, 2, 0.5))
    assert reopened.get("broken") is None


class FixedClient:
    def complete(self, prompt):
        return "SELECT 1", Usage(1, 1, 0.0)


def test_cache_never_stores_the_prompt_or_key(tmp_path):
    path = tmp_path / "c.jsonl"
    CachedModelClient(FixedClient(), ResponseCache(path), "m1").complete("secret prompt text")
    content = path.read_text(encoding="utf-8")
    assert "secret prompt text" not in content
    assert SECRET not in content


def test_extra_body_is_merged_into_the_request():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return ok_response()

    make_client(handler, extra_body={"reasoning": {"enabled": False}}).complete("p")
    assert seen[0]["reasoning"] == {"enabled": False}
    assert seen[0]["temperature"] == 0  # the harness's own fields are not overridden
