"""Read-only SQL guard: predicted SQL is untrusted model output.

The primary check parses with sqlglot. sqlglot rejects some valid SQLite (for example an
arithmetic expression in ``LIMIT``); rejecting those would score correct answers as wrong, so a
conservative lexical check covers the case where parsing fails. The database connection is
read-only as well, so the guard is defence in depth, not the only barrier.
"""

from __future__ import annotations

import re

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

# String literals, quoted identifiers and comments: blanked out before lexical checks.
_QUOTED_OR_COMMENT = re.compile(
    r"""'(?:[^']|'')*'|"(?:[^"]|"")*"|`[^`]*`|\[[^\]]*\]|--[^\n]*|/\*.*?\*/""", re.DOTALL
)
_STARTS_LIKE_QUERY = re.compile(r"(?:SELECT|WITH)\b", re.IGNORECASE)
_WRITE_KEYWORDS = re.compile(
    r"\b(?:INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX|ANALYZE)\b",
    re.IGNORECASE,
)


def _lexical_check(sql: str) -> str | None:
    body = _QUOTED_OR_COMMENT.sub(" ", sql).strip().rstrip(";").strip()
    if ";" in body:
        return "multiple_statements"
    if not _STARTS_LIKE_QUERY.match(body) or _WRITE_KEYWORDS.search(body):
        return "not_a_select"
    depth = 0
    for char in body:
        depth += (char == "(") - (char == ")")
        if depth < 0:
            break
    if depth != 0:
        return "unparseable"
    return None


def check_sql(sql: str) -> str | None:
    """Return a rejection reason, or ``None`` if ``sql`` is a single SELECT/WITH query."""
    if not sql or not sql.strip():
        return "empty"
    try:
        statements = [s for s in sqlglot.parse(sql, read="sqlite") if s is not None]
    except SqlglotError:
        return _lexical_check(sql)
    if not statements:
        return "empty"
    if len(statements) > 1:
        return "multiple_statements"
    if not isinstance(statements[0], exp.Query):
        return "not_a_select"
    return None
