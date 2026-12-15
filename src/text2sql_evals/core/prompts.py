"""Prompt rendering and SQL extraction from raw model text. Pure functions."""

from __future__ import annotations

import re

from text2sql_evals.core.types import DbSchema

# Reasoning shown inline: <think> (Qwen, DeepSeek) or <thought> (Gemma).
_TAG = r"(?:think|thought)"
_THINK_BLOCK = re.compile(rf"<{_TAG}>.*?</{_TAG}>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN_UNCLOSED = re.compile(rf"<{_TAG}>.*\Z", re.DOTALL | re.IGNORECASE)
_THINK_LONE_CLOSE = re.compile(rf"\A.*?</{_TAG}>", re.DOTALL | re.IGNORECASE)
# A closed fence, or an unclosed one at the end of the text (truncated reply).
_FENCE = re.compile(r"```[ \t]*\w*[ \t]*\r?\n(.*?)(?:```|\Z)", re.DOTALL)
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


def extract_sql(text: str) -> str:
    """Pull the SQL out of model text: drops reasoning, prefers the last fenced block."""
    text = _THINK_BLOCK.sub("", text)
    text = _THINK_OPEN_UNCLOSED.sub("", text)
    text = _THINK_LONE_CLOSE.sub("", text)
    fences = _FENCE.findall(text)
    if fences:
        candidate = fences[-1]
    else:
        start = _SQL_START.search(text)
        if start is None:
            return ""
        candidate = text[start.start() :]
    return candidate.strip().rstrip(";").strip()
