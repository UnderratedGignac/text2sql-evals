"""Heuristic failure categories for wrong predictions. Pure functions over SQL text."""

from __future__ import annotations

from collections import Counter

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

CATEGORIES = (
    "syntax_error",
    "unknown_table",
    "unknown_column",
    "timeout",
    "guard_rejected",
    "truncated",
    "wrong_table",
    "wrong_join",
    "wrong_filter",
    "wrong_aggregation",
    "wrong_projection",
    "other",
)


def _sql(node: exp.Expression) -> str:
    return node.sql(dialect="sqlite", normalize=True)


def _parse(sql: str) -> exp.Expression | None:
    try:
        return sqlglot.parse_one(sql, read="sqlite")
    except SqlglotError:
        return None


def _resolve_aliases(tree: exp.Expression) -> exp.Expression:
    """Rewrite ``T1.col`` as ``table.col`` so alias choice does not look like a difference."""
    tree = tree.copy()
    aliases = {t.alias_or_name.lower(): t.name.lower() for t in tree.find_all(exp.Table)}
    for column in tree.find_all(exp.Column):
        qualifier = column.table
        if qualifier and qualifier.lower() in aliases:
            column.set("table", exp.to_identifier(aliases[qualifier.lower()]))
    return tree


def _tables(tree: exp.Expression) -> set[str]:
    cte_names = {c.alias.lower() for c in tree.find_all(exp.CTE)}
    return {t.name.lower() for t in tree.find_all(exp.Table)} - cte_names


def _joins(tree: exp.Expression) -> list[str]:
    conditions = []
    for join in tree.find_all(exp.Join):
        on = join.args.get("on")
        using = join.args.get("using")
        if on is not None:
            conditions.append(_sql(on))
        elif using:
            conditions.append("using:" + ",".join(sorted(_sql(u) for u in using)))
    return sorted(conditions)


def _aggregates(tree: exp.Expression) -> Counter:
    return Counter(agg.key for agg in tree.find_all(exp.AggFunc))


def _filters(tree: exp.Expression) -> list[str]:
    nodes = [*tree.find_all(exp.Where), *tree.find_all(exp.Having)]
    return sorted(_sql(n) for n in nodes)


def _projection(tree: exp.Expression) -> list[str]:
    selects = tree.selects if isinstance(tree, exp.Query) else []
    return [_sql(s.this if isinstance(s, exp.Alias) else s) for s in selects]


def classify_failure(
    gold_sql: str,
    pred_sql: str,
    exec_error: str | None,
    timed_out: bool,
    guard_reason: str | None,
    truncated: bool = False,
) -> str:
    """Return exactly one category from ``CATEGORIES`` for a wrong prediction."""
    if truncated:  # the reply hit max_tokens before any SQL: a budget problem, not a rule breach
        return "truncated"
    if guard_reason:
        return "guard_rejected"
    if timed_out:
        return "timeout"
    if exec_error:
        message = exec_error.lower()
        if "no such table" in message:
            return "unknown_table"
        if "no such column" in message:
            return "unknown_column"
        if "syntax error" in message or "incomplete input" in message:
            return "syntax_error"

    pred = _parse(pred_sql)
    if pred is None:
        return "syntax_error"
    gold = _parse(gold_sql)
    if gold is None:
        return "other"

    gold, pred = _resolve_aliases(gold), _resolve_aliases(pred)
    if _tables(gold) != _tables(pred):
        return "wrong_table"
    if _joins(gold) != _joins(pred):
        return "wrong_join"
    if _aggregates(gold) != _aggregates(pred):
        return "wrong_aggregation"
    if _filters(gold) != _filters(pred):
        return "wrong_filter"
    if _projection(gold) != _projection(pred):
        return "wrong_projection"
    return "other"
