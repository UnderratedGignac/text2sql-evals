"""Read-only SQL guard: predicted SQL is untrusted model output."""

from __future__ import annotations

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError


def check_sql(sql: str) -> str | None:
    """Return a rejection reason, or ``None`` if ``sql`` is a single SELECT/WITH query."""
    if not sql or not sql.strip():
        return "empty"
    try:
        statements = [s for s in sqlglot.parse(sql, read="sqlite") if s is not None]
    except SqlglotError:
        return "unparseable"
    if not statements:
        return "empty"
    if len(statements) > 1:
        return "multiple_statements"
    if not isinstance(statements[0], exp.Query):
        return "not_a_select"
    return None
