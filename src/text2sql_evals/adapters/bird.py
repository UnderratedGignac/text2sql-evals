"""BIRD Mini-Dev: download, conversion to cases, and export in the official script's format."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import tempfile
import tomllib
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import httpx

from text2sql_evals.adapters.files import write_cases_jsonl
from text2sql_evals.core.splits import assign_splits
from text2sql_evals.core.types import Case, Outcome

log = logging.getLogger(__name__)

_REQUIRED_FIELDS = ("question_id", "db_id", "question", "SQL", "difficulty")
_SEPARATOR = "\t----- bird -----\t"
_DB_ID = re.compile(r"[A-Za-z0-9_]+")


class ChecksumMismatch(Exception):
    """A downloaded file does not match its pinned size or digest."""


@dataclass(frozen=True)
class BirdSource:
    url: str
    filename: str
    size_bytes: int
    sha256: str
    md5: str


def load_sources(path: Path | None = None) -> dict[str, BirdSource]:
    path = path or Path(__file__).with_name("bird_sources.toml")
    with path.open("rb") as fh:
        raw = tomllib.load(fh)
    return {name: BirdSource(**entry) for name, entry in raw.items()}


# ---- conversion -----------------------------------------------------------------------------


def convert_bird(records: list[dict]) -> list[Case]:
    """Map Mini-Dev records to cases, keeping file order. ``split`` is set later."""
    cases = []
    for record in records:
        for field in _REQUIRED_FIELDS:
            if field not in record:
                raise ValueError(
                    f"BIRD record {record.get('question_id', '?')}: missing field '{field}'"
                )
        cases.append(
            Case(
                id=f"bird-{record['question_id']}",
                set="bird",
                db_id=record["db_id"],
                question=record["question"],
                evidence=record.get("evidence") or "",
                gold_sql=record["SQL"],
                difficulty=record["difficulty"],
                split="test",
                reviewed=True,
            )
        )
    return cases


def bird_db_path(root: Path) -> Callable[[str], Path]:
    return lambda db_id: root / "dev_databases" / db_id / f"{db_id}.sqlite"


# ---- export for BIRD's official evaluation script -------------------------------------------
# The official script pairs the i-th prediction with the i-th line of the gold file, so the
# three exports below must list exactly the same cases in the same order.


def _exported(cases: list[Case], outcomes: list[Outcome]) -> list[tuple[Case, Outcome]]:
    by_id = {o.case_id: o for o in outcomes}
    return [
        (case, by_id[case.id])
        for case in cases
        if case.id in by_id and not by_id[case.id].gold_invalid
    ]


def to_bird_predictions(cases: list[Case], outcomes: list[Outcome]) -> dict[str, str]:
    """``{question_id: "<sql>\\t----- bird -----\\t<db_id>"}`` in case order."""
    return {
        case.id.removeprefix("bird-"): f"{outcome.predicted_sql}{_SEPARATOR}{case.db_id}"
        for case, outcome in _exported(cases, outcomes)
    }


def _one_line(sql: str) -> str:
    return sql.replace("\r", " ").replace("\n", " ").replace("\t", " ")


def to_bird_gold(cases: list[Case], outcomes: list[Outcome]) -> str:
    """The gold file: one ``<sql>\\t<db_id>`` line per exported case."""
    lines = [f"{_one_line(c.gold_sql)}\t{c.db_id}" for c, _ in _exported(cases, outcomes)]
    return "\n".join(lines) + ("\n" if lines else "")


def to_bird_difficulty(cases: list[Case], outcomes: list[Outcome]) -> str:
    """The per-row difficulty file the official script reads (JSON lines)."""
    lines = [json.dumps({"difficulty": c.difficulty}) for c, _ in _exported(cases, outcomes)]
    return "\n".join(lines) + ("\n" if lines else "")


# ---- download -------------------------------------------------------------------------------


def _digests(path: Path) -> tuple[int, str, str]:
    sha, md5, size = hashlib.sha256(), hashlib.md5(), 0
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            sha.update(chunk)
            md5.update(chunk)
            size += len(chunk)
    return size, sha.hexdigest(), md5.hexdigest()


def _check(path: Path, source: BirdSource) -> str:
    """Raise ChecksumMismatch unless ``path`` matches every pinned value; return its sha256."""
    size, sha256, md5 = _digests(path)
    problems = []
    if source.size_bytes and size != source.size_bytes:
        problems.append(f"size expected {source.size_bytes}, got {size}")
    if source.sha256 and sha256 != source.sha256.lower():
        problems.append(f"sha256 expected {source.sha256}, got {sha256}")
    if source.md5 and md5 != source.md5.lower():
        problems.append(f"md5 expected {source.md5}, got {md5}")
    if problems:
        raise ChecksumMismatch(f"{source.filename}: " + "; ".join(problems))
    return sha256


def _fetch(source: BirdSource, folder: Path, client: httpx.Client) -> Path:
    """Download into ``folder`` unless an already verified copy is there."""
    target = folder / source.filename
    if target.exists():
        try:
            _check(target, source)
            return target
        except ChecksumMismatch:
            target.unlink()
    folder.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    log.info("downloading %s (%d bytes) from %s", source.filename, source.size_bytes, source.url)
    with client.stream("GET", source.url) as response:
        response.raise_for_status()
        with partial.open("wb") as fh:
            for chunk in response.iter_bytes(1 << 20):
                fh.write(chunk)
    try:
        sha256 = _check(partial, source)
    except ChecksumMismatch:
        partial.unlink()
        raise
    partial.replace(target)
    if not source.sha256:
        log.info(
            "%s verified by md5/size; pin sha256 = %s in bird_sources.toml", source.filename, sha256
        )
    return target


def _extract_databases(archive: zipfile.ZipFile, dest: Path, wanted: set[str]) -> set[str]:
    """Copy ``<db_id>/<db_id>.sqlite`` for the wanted databases; recurse into nested zips."""
    found: set[str] = set()
    for name in archive.namelist():
        parts = PurePosixPath(name).parts
        if not parts or parts[0] == "__MACOSX" or parts[-1].startswith("._") or name.endswith("/"):
            continue
        lower = name.lower()
        if lower.endswith(".sqlite") and len(parts) >= 2:
            db_id = PurePosixPath(name).stem
            if db_id in wanted and parts[-2] == db_id and _DB_ID.fullmatch(db_id):
                out = dest / "dev_databases" / db_id / f"{db_id}.sqlite"
                out.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(name) as src, out.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                found.add(db_id)
        elif lower.endswith(".zip") and "database" in lower:
            with tempfile.TemporaryFile() as tmp:
                with archive.open(name) as src:
                    shutil.copyfileobj(src, tmp)
                tmp.seek(0)
                with zipfile.ZipFile(tmp) as nested:
                    found |= _extract_databases(nested, dest, wanted - found)
    return found


def download_bird(
    dest: Path,
    *,
    sources: dict[str, BirdSource] | None = None,
    transport: httpx.BaseTransport | None = None,
    dev_total: int = 100,
    seed: int = 7,
    only_ids: set[str] | None = None,
) -> None:
    """Fetch and verify the questions and databases, then write ``dest/cases.jsonl`` and the DBs.

    Nothing is written to ``dest`` (beyond the verified downloads) unless both files verify.
    ``only_ids`` limits which databases are extracted to those the listed cases use (every case
    is still written to ``cases.jsonl``), so CI can cache a few megabytes instead of the lot.
    """
    sources = sources or load_sources()
    folder = dest / "_downloads"
    with httpx.Client(transport=transport, follow_redirects=True, timeout=300.0) as client:
        questions = _fetch(sources["questions"], folder, client)
        databases = _fetch(sources["databases"], folder, client)

    lines = questions.read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines if line.strip()]
    cases = assign_splits(convert_bird(records), dev_total=dev_total, seed=seed)

    wanted = {c.db_id for c in cases if only_ids is None or c.id in only_ids}
    with zipfile.ZipFile(databases) as archive:
        found = _extract_databases(archive, dest, wanted)
    if wanted - found:
        raise FileNotFoundError(
            f"databases missing from {databases.name}: {sorted(wanted - found)}"
        )
    write_cases_jsonl(dest / "cases.jsonl", cases)
