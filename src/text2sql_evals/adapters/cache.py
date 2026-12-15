"""Append-only JSONL response cache keyed by (model id, full prompt)."""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path

from text2sql_evals.core.types import Usage
from text2sql_evals.ports import ModelClient


def cache_key(model_id: str, prompt: str) -> str:
    return hashlib.sha256((model_id + "\n" + prompt).encode("utf-8")).hexdigest()


class ResponseCache:
    """Stores only the hash key, the response text and its usage: never prompts or keys."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._entries: dict[str, tuple[str, Usage]] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                    if not row["text"].strip():
                        continue  # an empty reply is never a valid cached answer
                    self._entries[row["key"]] = (
                        row["text"],
                        Usage(
                            row["prompt_tokens"],
                            row["completion_tokens"],
                            row["cost_usd"],
                            row.get("finish_reason", ""),
                        ),
                    )
                except (ValueError, KeyError, TypeError):
                    continue  # a truncated or corrupt line is skipped, not fatal

    def get(self, key: str) -> tuple[str, Usage] | None:
        with self._lock:
            return self._entries.get(key)

    def put(self, key: str, text: str, usage: Usage) -> None:
        if not text.strip():
            return
        row = {
            "key": key,
            "text": text,
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "cost_usd": usage.cost_usd,
            "finish_reason": usage.finish_reason,
        }
        with self._lock:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(row) + "\n")
            self._entries[key] = (text, usage)


class CachedModelClient:
    def __init__(self, inner: ModelClient, cache: ResponseCache, model_id: str) -> None:
        self._inner = inner
        self._cache = cache
        self._model_id = model_id

    def complete(self, prompt: str) -> tuple[str, Usage]:
        key = cache_key(self._model_id, prompt)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        text, usage = self._inner.complete(prompt)
        self._cache.put(key, text, usage)
        return text, usage
