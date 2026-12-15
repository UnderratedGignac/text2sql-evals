"""OpenAI-compatible chat-completions client (OpenRouter, Groq, DashScope, DeepSeek, Ollama)."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import replace

import httpx

from text2sql_evals.core.types import Usage
from text2sql_evals.ports import MissingApiKey, ModelCallFailed

__all__ = ["MissingApiKey", "ModelCallFailed", "OpenAICompatClient"]

_BACKOFF_START_S = 1.0
_BACKOFF_CAP_S = 30.0
_RETRYABLE_STATUS = {408, 409, 425, 429}


class _Retry(Exception):
    """Internal: this attempt failed in a way worth retrying."""

    def __init__(self, reason: str, retry_after: float | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.retry_after = retry_after


def _retry_after_seconds(response: httpx.Response) -> float | None:
    raw = response.headers.get("retry-after")
    try:
        return min(float(raw), _BACKOFF_CAP_S * 2) if raw is not None else None
    except ValueError:
        return None


class OpenAICompatClient:
    def __init__(
        self,
        base_url: str,
        api_key_env: str,
        model: str,
        price_in_per_m: float,
        price_out_per_m: float,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        timeout_s: float = 120.0,
        max_retries: int = 5,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        extra_body: dict | None = None,
    ) -> None:
        key = os.environ.get(api_key_env, "")
        if not key:
            raise MissingApiKey(f"environment variable {api_key_env} is not set")
        self._key = key
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._model = model
        self._price_in = price_in_per_m
        self._price_out = price_out_per_m
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._max_retries = max_retries
        self._extra_body = dict(extra_body or {})
        self._sleep = sleep
        self._http = httpx.Client(transport=transport, timeout=timeout_s)

    def complete(self, prompt: str) -> tuple[str, Usage]:
        body = {
            **self._extra_body,  # provider options such as reasoning; the fields below win
            "model": self._model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
        }
        delay = _BACKOFF_START_S
        last_reason = "unknown"
        for attempt in range(self._max_retries + 1):
            try:
                return self._attempt(body)
            except _Retry as retry:
                last_reason = retry.reason
                if attempt == self._max_retries:
                    break
                wait = retry.retry_after if retry.retry_after is not None else delay
                self._sleep(wait)
                delay = min(delay * 2, _BACKOFF_CAP_S)
        raise ModelCallFailed(
            f"model {self._model}: gave up after {self._max_retries + 1} attempts ({last_reason})"
        )

    def _attempt(self, body: dict) -> tuple[str, Usage]:
        try:
            response = self._http.post(
                self._url, json=body, headers={"Authorization": f"Bearer {self._key}"}
            )
        except httpx.TransportError as exc:
            raise _Retry(f"network error: {type(exc).__name__}") from None
        status = response.status_code
        if status in _RETRYABLE_STATUS or status >= 500:
            raise _Retry(f"HTTP {status}", _retry_after_seconds(response))
        if status >= 400:
            # Never echo headers; the body is the provider's error text only.
            raise ModelCallFailed(f"model {self._model}: HTTP {status}: {response.text[:200]}")
        try:
            data = response.json()
            choice = data["choices"][0]
            text = choice["message"]["content"] or ""
        except (ValueError, KeyError, IndexError, TypeError):
            raise _Retry("malformed or error response body") from None
        if not text.strip():
            # A blocked or empty answer is a provider failure, never a wrong answer.
            raise _Retry("empty reply")
        stop = choice.get("finish_reason")
        usage = self._usage(data.get("usage") or {})
        return text, replace(usage, finish_reason=stop if isinstance(stop, str) else "")

    def _usage(self, usage: dict) -> Usage:
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        # Some providers (Gemma on the Gemini API) leave reasoning tokens out of completion_tokens
        # but count them in total_tokens; they are generated text all the same.
        total_tokens = int(usage.get("total_tokens") or 0)
        completion_tokens = max(completion_tokens, total_tokens - prompt_tokens)
        cost = usage.get("cost")
        if not isinstance(cost, int | float):
            cost = (
                prompt_tokens * self._price_in + completion_tokens * self._price_out
            ) / 1_000_000
        return Usage(prompt_tokens, completion_tokens, float(cost))
