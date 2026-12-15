"""Read-only SQLite executor with a wall-clock timeout and a row cap."""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Callable
from pathlib import Path

from text2sql_evals.core.types import ExecResult

_PROGRESS_EVERY_N_OPS = 1000


class Deadline:
    """Aborts a running statement once the deadline passes (via sqlite's progress handler)."""

    def __init__(self, timeout_s: float) -> None:
        self._deadline = time.monotonic() + timeout_s
        self.expired = False

    def __call__(self) -> int:
        if time.monotonic() > self._deadline:
            self.expired = True
            return 1  # non-zero aborts the statement with "interrupted"
        return 0


def open_readonly(path: Path, timeout_s: float) -> tuple[sqlite3.Connection, Deadline]:
    """A fresh read-only connection (one per call, so callers are thread-safe)."""
    if not path.exists():
        raise FileNotFoundError(f"database not found: {path}")
    uri = path.resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.execute("PRAGMA query_only = ON")
    deadline = Deadline(timeout_s)
    conn.set_progress_handler(deadline, _PROGRESS_EVERY_N_OPS)
    return conn, deadline


class SqliteExecutor:
    def __init__(
        self,
        db_path: Callable[[str], Path],
        timeout_s: float = 30.0,
        max_rows: int = 100_000,
    ) -> None:
        self._db_path = db_path
        self._timeout_s = timeout_s
        self._max_rows = max_rows

    def execute(self, db_id: str, sql: str) -> ExecResult:
        conn, deadline = open_readonly(self._db_path(db_id), self._timeout_s)
        try:
            cursor = conn.execute(sql)
            rows = cursor.fetchmany(self._max_rows + 1)
        except sqlite3.Error as exc:
            if deadline.expired:
                return ExecResult(rows=None, error="timeout", timed_out=True)
            return ExecResult(rows=None, error=str(exc))
        finally:
            conn.close()
        if len(rows) > self._max_rows:
            return ExecResult(rows=None, error="row_cap_exceeded")
        return ExecResult(rows=[tuple(r) for r in rows], error=None)
