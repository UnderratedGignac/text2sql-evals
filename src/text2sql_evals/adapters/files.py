"""JSONL case files and the on-disk run folder."""

from __future__ import annotations

import json
import threading
from dataclasses import asdict
from pathlib import Path

from text2sql_evals.core.types import Case, Outcome, RunSummary


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def write_cases_jsonl(path: Path, cases: list[Case]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for case in cases:
            fh.write(json.dumps(asdict(case), ensure_ascii=False) + "\n")


class JsonlCaseRepository:
    """Reads ``root/<set>/cases.jsonl``."""

    def __init__(self, root: Path) -> None:
        self._root = root

    def load(self, set_name: str) -> list[Case]:
        path = self._root / set_name / "cases.jsonl"
        if not path.exists():
            raise FileNotFoundError(
                f"no cases file for set '{set_name}' at {path} "
                "(run `t2s download` for bird or `t2s build-payments-db` for payments)"
            )
        with path.open(encoding="utf-8") as fh:
            return [Case(**json.loads(line)) for line in fh if line.strip()]


class FileRunStore:
    """A run folder: ``config.json``, ``results.jsonl`` (one Outcome per line), ``summary.json``."""

    def __init__(self, run_dir: Path) -> None:
        self._dir = run_dir
        self._results = run_dir / "results.jsonl"
        self._lock = threading.Lock()
        run_dir.mkdir(parents=True, exist_ok=True)

    def completed_ids(self) -> set[str]:
        return {o.case_id for o in self.load_outcomes()}

    def append(self, o: Outcome) -> None:
        with self._lock, self._results.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(asdict(o), ensure_ascii=False) + "\n")

    def load_outcomes(self) -> list[Outcome]:
        if not self._results.exists():
            return []
        by_id: dict[str, Outcome] = {}
        for line in self._results.read_text(encoding="utf-8").splitlines():
            try:
                outcome = Outcome(**json.loads(line))
            except (ValueError, TypeError):
                continue  # a line cut short by a crash is ignored; that case is rerun
            by_id[outcome.case_id] = outcome
        return list(by_id.values())

    def write_config(self, cfg: dict) -> None:
        _write_json(self._dir / "config.json", cfg)

    def write_summary(self, s: RunSummary) -> None:
        _write_json(self._dir / "summary.json", asdict(s))
