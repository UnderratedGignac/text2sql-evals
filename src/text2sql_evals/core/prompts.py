"""Prompt rendering and SQL extraction from raw model text. Pure functions."""

from __future__ import annotations

import re

from text2sql_evals.core.types import DbSchema

# Reasoning shown inline: <think> (Qwen, DeepSeek) or <thought> (Gemma).
_TAG = r"(?:think|thought)"
_THINK_BLOCK = re.compile(rf"<{_TAG}>.*?</{_TAG}>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN_UNCLOSED = re.compile(rf"<{_TAG}>.*\Z", re.DOTALL | re.IGNORECASE)
_THINK_LONE_CLOSE = re.compile(rf"\A.*?</{_TAG}>", re.DOTALL | re.IGNORECASE)
# Fence opener: a language word then a newline, or `sql` with the query on the same line.
_OPEN = r"```[ \t]*(?:\w*[ \t]*\r?\n|(?:sql|sqlite)\b[ \t]*)?"
# A closed fence, or an unclosed one at the end of the text (truncated reply).
_FENCE = re.compile(_OPEN + r"(.*?)(?:```|\Z)", re.DOTALL | re.IGNORECASE)
# Closed fences only: what the fallback may take from anywhere in the reply.
_CLOSED_FENCE = re.compile(_OPEN + r"(.*?)```", re.DOTALL | re.IGNORECASE)
# SELECT, or WITH followed by `name AS` (so the prose word "with" does not start a query).
_SQL_START = re.compile(r"\bSELECT\b|\bWITH\s+(?:RECURSIVE\s+)?\S+\s+AS\b", re.IGNORECASE)


def schema_to_text(schema: DbSchema) -> str:
    """Each table's DDL followed by ``-- samples: col: v1, v2`` lines for columns with samples."""
    blocks = []
    for table in schema.tables:
        lines = [table.ddl.strip()]
        for column in table.columns:
            if column.samples:
                lines.append(f"-- samples: {column.name}: {', '.join(column.samples)}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _fill(template: str, values: dict[str, str]) -> str:
    """Single-pass substitution so placeholder-looking text inside values is left alone."""
    pattern = re.compile(r"\{(" + "|".join(map(re.escape, values)) + r")\}")
    return pattern.sub(lambda m: values[m.group(1)], template)


def render_prompt(template: str, schema_text: str, question: str, evidence: str) -> str:
    evidence_block = f"Hint: {evidence}\n" if evidence.strip() else ""
    return _fill(
        template,
        {"schema": schema_text, "question": question, "evidence_block": evidence_block},
    )


def render_retry(template: str, base_prompt: str, sql: str, error: str) -> str:
    return _fill(template, {"base_prompt": base_prompt, "sql": sql, "error": error})


def _clean(candidate: str) -> str:
    return candidate.strip().rstrip(";").strip()


def extract_sql(text: str) -> str:
    """Pull the SQL out of model text: drops reasoning, prefers the last fenced block.

    When the answer part holds no SQL (a reasoning tag that never closed, or a query written
    only inside the tags), the last closed fenced block anywhere in the reply is used instead.
    Unfenced prose and unfinished blocks are never taken from reasoning, so a reply cut off
    mid-thought stays empty and is reported as truncated.
    """
    answer = _THINK_BLOCK.sub("", text)
    answer = _THINK_OPEN_UNCLOSED.sub("", answer)
    answer = _THINK_LONE_CLOSE.sub("", answer)
    fences = _FENCE.findall(answer)
    if fences:
        sql = _clean(fences[-1])
    else:
        start = _SQL_START.search(answer)
        sql = _clean(answer[start.start() :]) if start else ""
    if sql:
        return sql
    closed = _CLOSED_FENCE.findall(text)
    return _clean(closed[-1]) if closed else ""
