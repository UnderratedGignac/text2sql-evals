"""Domain types. Pure data: no I/O."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    id: str
    set: str
    db_id: str
    question: str
    evidence: str
    gold_sql: str
    difficulty: str
    split: str
    reviewed: bool


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    finish_reason: str = ""  # the provider's stop reason ("stop", "length", ...); "" if unknown


@dataclass(frozen=True)
class ExecResult:
    rows: list[tuple] | None
    error: str | None
    timed_out: bool = False


@dataclass(frozen=True)
class Prediction:
    sql: str
    raw_text: str
    usage: Usage
    latency_s: float
    attempts: int


@dataclass(frozen=True)
class Outcome:
    case_id: str
    difficulty: str
    predicted_sql: str
    correct: bool
    valid: bool
    error: str | None
    failure: str | None
    latency_s: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    attempts: int
    gold_invalid: bool


@dataclass(frozen=True)
class Column:
    name: str
    type: str
    samples: tuple[str, ...]


@dataclass(frozen=True)
class Table:
    name: str
    ddl: str
    columns: tuple[Column, ...]


@dataclass(frozen=True)
class DbSchema:
    db_id: str
    tables: tuple[Table, ...]


@dataclass(frozen=True)
class RunSummary:
    n_scored: int
    n_gold_invalid: int
    n_unreviewed: int
    accuracy: float
    ci_low: float
    ci_high: float
    valid_rate: float
    by_difficulty: dict[str, float]
    p50_latency_s: float
    p95_latency_s: float
    total_cost_usd: float
    cost_per_100_usd: float
    prompt_tokens: int
    completion_tokens: int
    failures: dict[str, int]
