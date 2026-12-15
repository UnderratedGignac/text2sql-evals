"""Ports: the interfaces the core and app layers depend on. Adapters implement them."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from text2sql_evals.core.types import (
    Case,
    DbSchema,
    ExecResult,
    Outcome,
    RunSummary,
    Usage,
)


class MissingApiKey(Exception):
    """The environment variable holding the API key is unset or empty."""


class ModelCallFailed(Exception):
    """A model call failed after retries. The case is left pending, never scored wrong."""


@runtime_checkable
class ModelClient(Protocol):
    def complete(self, prompt: str) -> tuple[str, Usage]: ...


@runtime_checkable
class Clock(Protocol):
    def now(self) -> float: ...


@runtime_checkable
class SqlExecutor(Protocol):
    def execute(self, db_id: str, sql: str) -> ExecResult: ...


@runtime_checkable
class SchemaProvider(Protocol):
    def schema(self, db_id: str) -> DbSchema: ...

    def find_values(
        self, db_id: str, tables: list[str], terms: list[str], limit: int = 3
    ) -> dict[tuple[str, str], list[str]]: ...


@runtime_checkable
class CaseRepository(Protocol):
    def load(self, set_name: str) -> list[Case]: ...


@runtime_checkable
class RunStore(Protocol):
    def completed_ids(self) -> set[str]: ...

    def append(self, o: Outcome) -> None: ...

    def load_outcomes(self) -> list[Outcome]: ...

    def write_config(self, cfg: dict) -> None: ...

    def write_summary(self, s: RunSummary) -> None: ...
