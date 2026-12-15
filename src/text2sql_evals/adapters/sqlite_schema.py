"""Schema and sample-value lookups over read-only SQLite connections."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Callable
from pathlib import Path

from text2sql_evals.adapters.sqlite_exec import open_readonly
from text2sql_evals.core.types import Column, DbSchema, Table

_MAX_SAMPLE_CHARS = 60


def _quote(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _is_text(declared_type: str) -> bool:
    """SQLite's TEXT affinity rule: the declared type contains CHAR, CLOB or TEXT."""
    upper = declared_type.upper()
    return any(token in upper for token in ("CHAR", "CLOB", "TEXT"))


def _like_pattern(term: str) -> str:
    escaped = term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


class SqliteSchemaProvider:
    def __init__(
        self,
        db_path: Callable[[str], Path],
        samples_per_column: int = 3,
        timeout_s: float = 30.0,
    ) -> None:
        self._db_path = db_path
        self._samples = samples_per_column
        self._timeout_s = timeout_s
        self._lock = threading.Lock()
        self._schemas: dict[str, DbSchema] = {}
        self._value_cache: dict[tuple[str, str, str, str], list[str]] = {}

    def schema(self, db_id: str) -> DbSchema:
        with self._lock:
            cached = self._schemas.get(db_id)
        if cached is not None:
            return cached
        schema = self._read_schema(db_id)
        with self._lock:
            return self._schemas.setdefault(db_id, schema)

    def _read_schema(self, db_id: str) -> DbSchema:
        conn, _ = open_readonly(self._db_path(db_id), self._timeout_s)
        try:
            rows = conn.execute(
                "SELECT name, sql FROM sqlite_master "
                "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
            tables = []
            for name, ddl in rows:
                columns = []
                for _, col_name, col_type, *_rest in conn.execute(
                    f"PRAGMA table_info({_quote(name)})"
                ).fetchall():
                    samples = self._sample(conn, name, col_name) if _is_text(col_type) else ()
                    columns.append(Column(col_name, col_type, samples))
                tables.append(Table(name=name, ddl=ddl or "", columns=tuple(columns)))
            return DbSchema(db_id=db_id, tables=tuple(tables))
        finally:
            conn.close()

    def _sample(self, conn: sqlite3.Connection, table: str, column: str) -> tuple[str, ...]:
        col = _quote(column)
        try:
            rows = conn.execute(
                f"SELECT DISTINCT {col} FROM {_quote(table)} "
                f"WHERE {col} IS NOT NULL AND {col} != '' ORDER BY {col} LIMIT ?",
                (self._samples,),
            ).fetchall()
        except sqlite3.Error:
            return ()
        return tuple(str(r[0])[:_MAX_SAMPLE_CHARS] for r in rows)

    def find_values(
        self, db_id: str, tables: list[str], terms: list[str], limit: int = 3
    ) -> dict[tuple[str, str], list[str]]:
        usable = [t for t in dict.fromkeys(terms) if len(t) >= 3]
        if not usable:
            return {}
        wanted = {t.lower() for t in tables}
        found: dict[tuple[str, str], list[str]] = {}
        conn, _ = open_readonly(self._db_path(db_id), self._timeout_s)
        try:
            for table in self.schema(db_id).tables:
                if table.name.lower() not in wanted:
                    continue
                for column in table.columns:
                    if not _is_text(column.type):
                        continue
                    values: list[str] = []
                    for term in usable:
                        for value in self._matches(conn, db_id, table.name, column.name, term):
                            if value not in values:
                                values.append(value)
                    if values:
                        found[(table.name, column.name)] = values[:limit]
        finally:
            conn.close()
        return found

    def _matches(
        self, conn: sqlite3.Connection, db_id: str, table: str, column: str, term: str
    ) -> list[str]:
        key = (db_id, table, column, term)
        with self._lock:
            cached = self._value_cache.get(key)
        if cached is not None:
            return cached
        col = _quote(column)
        try:
            rows = conn.execute(
                f"SELECT DISTINCT {col} FROM {_quote(table)} "
                f"WHERE {col} LIKE ? ESCAPE '\\' ORDER BY {col} LIMIT 10",
                (_like_pattern(term),),
            ).fetchall()
        except sqlite3.Error:
            return []  # not cached: a timeout must not poison later lookups
        values = [str(r[0])[:_MAX_SAMPLE_CHARS] for r in rows]
        with self._lock:
            self._value_cache[key] = values
        return values
