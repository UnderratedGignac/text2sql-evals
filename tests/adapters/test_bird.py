import hashlib
import io
import json
import sqlite3
import tomllib
import zipfile
from pathlib import Path

import httpx
import pytest

from text2sql_evals.adapters.bird import (
    BirdSource,
    ChecksumMismatch,
    bird_db_path,
    convert_bird,
    download_bird,
    load_sources,
    to_bird_difficulty,
    to_bird_gold,
    to_bird_predictions,
)
from text2sql_evals.adapters.files import JsonlCaseRepository
from text2sql_evals.core.types import Outcome

RECORDS = [
    {
        "question_id": 0,
        "db_id": "shop",
        "question": "How many items?",
        "evidence": "items = rows",
        "SQL": "SELECT COUNT(*) FROM items",
        "difficulty": "simple",
    },
    {
        "question_id": 1,
        "db_id": "shop",
        "question": "Priciest item?",
        "evidence": "",
        "SQL": "SELECT name\nFROM items ORDER BY price DESC LIMIT 1",
        "difficulty": "moderate",
    },
    {
        "question_id": 2,
        "db_id": "zoo",
        "question": "Animals per cage?",
        "evidence": None,
        "SQL": "SELECT cage, COUNT(*) FROM animals GROUP BY cage",
        "difficulty": "challenging",
    },
]


def outcome(case_id, sql, **over):
    base = dict(
        case_id=case_id,
        difficulty="simple",
        predicted_sql=sql,
        correct=True,
        valid=True,
        error=None,
        failure=None,
        latency_s=0.1,
        prompt_tokens=1,
        completion_tokens=1,
        cost_usd=0.0,
        attempts=1,
        gold_invalid=False,
    )
    base.update(over)
    return Outcome(**base)


# ---- conversion and export ------------------------------------------------------------------


def test_convert_maps_fields_and_ids():
    cases = convert_bird(RECORDS)
    first = cases[0]
    assert first.id == "bird-0"
    assert (first.set, first.db_id, first.question) == ("bird", "shop", "How many items?")
    assert first.evidence == "items = rows"
    assert first.gold_sql == "SELECT COUNT(*) FROM items"
    assert (first.difficulty, first.reviewed) == ("simple", True)
    assert [c.id for c in cases] == ["bird-0", "bird-1", "bird-2"]
    assert [c.difficulty for c in cases] == ["simple", "moderate", "challenging"]


def test_convert_turns_missing_evidence_into_empty_string():
    assert convert_bird(RECORDS)[2].evidence == ""


def test_convert_names_the_missing_field():
    broken = [{k: v for k, v in RECORDS[0].items() if k != "SQL"}]
    with pytest.raises(ValueError, match=r"SQL.*0|0.*SQL"):
        convert_bird(broken)


def test_to_bird_predictions_format_and_order():
    cases = convert_bird(RECORDS)
    outcomes = [outcome("bird-2", "SELECT 2"), outcome("bird-0", "SELECT 0")]
    predictions = to_bird_predictions(cases, outcomes)
    assert list(predictions) == ["0", "2"]  # file order of the cases, keyed by question id
    assert predictions["0"] == "SELECT 0\t----- bird -----\tshop"
    assert predictions["2"] == "SELECT 2\t----- bird -----\tzoo"


def test_to_bird_predictions_skips_gold_invalid_and_missing_outcomes():
    cases = convert_bird(RECORDS)
    outcomes = [outcome("bird-0", "SELECT 0", gold_invalid=True), outcome("bird-1", "SELECT 1")]
    assert list(to_bird_predictions(cases, outcomes)) == ["1"]


def test_to_bird_gold_is_one_line_per_exported_case_in_the_same_order():
    cases = convert_bird(RECORDS)
    outcomes = [outcome("bird-0", "SELECT 0"), outcome("bird-1", "SELECT 1")]
    gold = to_bird_gold(cases, outcomes)
    lines = gold.splitlines()
    assert lines == [
        "SELECT COUNT(*) FROM items\tshop",
        "SELECT name FROM items ORDER BY price DESC LIMIT 1\tshop",  # newline flattened
    ]
    assert len(lines) == len(to_bird_predictions(cases, outcomes))


def test_to_bird_difficulty_lines_match_the_exported_cases():
    cases = convert_bird(RECORDS)
    outcomes = [outcome("bird-0", "SELECT 0"), outcome("bird-2", "SELECT 2")]
    lines = to_bird_difficulty(cases, outcomes).splitlines()
    assert [json.loads(line) for line in lines] == [
        {"difficulty": "simple"},
        {"difficulty": "challenging"},
    ]


# ---- sources file ---------------------------------------------------------------------------


def test_shipped_sources_pin_both_downloads():
    sources = load_sources()
    assert set(sources) == {"questions", "databases"}
    for source in sources.values():
        assert source.url.startswith("https://")
        assert source.size_bytes > 0
        assert source.sha256 or source.md5
    assert sources["questions"].sha256 == (
        "926af2a0d1b47e5d0d15a7aa8a34d4721007f4550a881555b6a89496b54a2606"
    )
    assert "bird_mini_dev" in sources["questions"].url
    assert sources["databases"].md5 == "04b4af221c9186361f09b16abfd917ec"


def test_sources_file_is_valid_toml():
    path = Path(__import__("text2sql_evals.adapters.bird", fromlist=["x"]).__file__)
    with path.with_name("bird_sources.toml").open("rb") as fh:
        assert tomllib.load(fh)


# ---- download -------------------------------------------------------------------------------


def sqlite_bytes(tmp_path: Path, name: str) -> bytes:
    path = tmp_path / f"{name}-src.sqlite"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE t (a)")
    con.execute("INSERT INTO t VALUES (1)")
    con.commit()
    con.close()
    return path.read_bytes()


def make_zip(tmp_path: Path, *, nested: bool = False) -> bytes:
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as zf:
        zf.writestr("dev_databases/shop/shop.sqlite", sqlite_bytes(tmp_path, "shop"))
        zf.writestr("dev_databases/zoo/zoo.sqlite", sqlite_bytes(tmp_path, "zoo"))
        zf.writestr("dev_databases/shop/database_description/items.csv", "col,desc\n")
        zf.writestr("dev_databases/unused/unused.sqlite", b"not needed")
    outer = io.BytesIO()
    with zipfile.ZipFile(outer, "w") as zf:
        zf.writestr("__MACOSX/dev_databases/shop/._shop.sqlite", b"junk")
        if nested:
            zf.writestr("dev_20240627/dev_databases.zip", inner.getvalue())
        else:
            with zipfile.ZipFile(inner) as src:
                for member in src.namelist():
                    zf.writestr(f"dev_20240627/{member}", src.read(member))
    return outer.getvalue()


def jsonl_bytes() -> bytes:
    return ("\n".join(json.dumps(r) for r in RECORDS) + "\n").encode("utf-8")


def sources_for(questions: bytes, databases: bytes) -> dict[str, BirdSource]:
    return {
        "questions": BirdSource(
            url="https://files.test/q.jsonl",
            filename="q.jsonl",
            size_bytes=len(questions),
            sha256=hashlib.sha256(questions).hexdigest(),
            md5="",
        ),
        "databases": BirdSource(
            url="https://files.test/dev.zip",
            filename="dev.zip",
            size_bytes=len(databases),
            sha256="",
            md5=hashlib.md5(databases).hexdigest(),
        ),
    }


class Server:
    def __init__(self, questions: bytes, databases: bytes):
        self.files = {"/q.jsonl": questions, "/dev.zip": databases}
        self.requests: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request.url.path)
        return httpx.Response(200, content=self.files[request.url.path])


@pytest.mark.parametrize("nested", [False, True])
def test_download_writes_cases_splits_and_databases(tmp_path, nested):
    questions, databases = jsonl_bytes(), make_zip(tmp_path, nested=nested)
    dest = tmp_path / "bird"
    download_bird(
        dest,
        sources=sources_for(questions, databases),
        transport=httpx.MockTransport(Server(questions, databases)),
        dev_total=1,
    )
    cases = JsonlCaseRepository(tmp_path).load("bird")
    assert [c.id for c in cases] == ["bird-0", "bird-1", "bird-2"]
    assert sum(c.split == "dev" for c in cases) == 1
    for db_id in ("shop", "zoo"):
        path = bird_db_path(dest)(db_id)
        assert path == dest / "dev_databases" / db_id / f"{db_id}.sqlite"
        con = sqlite3.connect(path)
        assert con.execute("SELECT a FROM t").fetchall() == [(1,)]
        con.close()
    assert not (dest / "dev_databases" / "unused").exists()  # only databases the cases use


def test_download_rejects_a_checksum_mismatch_and_writes_nothing(tmp_path):
    questions, databases = jsonl_bytes(), make_zip(tmp_path)
    sources = sources_for(questions, databases)
    tampered = Server(questions + b"x", databases)
    dest = tmp_path / "bird"
    with pytest.raises(ChecksumMismatch):
        download_bird(dest, sources=sources, transport=httpx.MockTransport(tampered), dev_total=1)
    assert not (dest / "cases.jsonl").exists()
    assert not (dest / "_downloads" / "q.jsonl").exists()  # the bad file is not kept


def test_download_rejects_a_wrong_md5(tmp_path):
    questions, databases = jsonl_bytes(), make_zip(tmp_path)
    sources = sources_for(questions, databases)
    sources["databases"] = BirdSource(**{**sources["databases"].__dict__, "md5": "0" * 32})
    with pytest.raises(ChecksumMismatch, match="dev.zip"):
        download_bird(
            tmp_path / "bird",
            sources=sources,
            transport=httpx.MockTransport(Server(questions, databases)),
            dev_total=1,
        )


def test_download_does_not_refetch_verified_files(tmp_path):
    questions, databases = jsonl_bytes(), make_zip(tmp_path)
    server = Server(questions, databases)
    kwargs = dict(
        sources=sources_for(questions, databases),
        transport=httpx.MockTransport(server),
        dev_total=1,
    )
    download_bird(tmp_path / "bird", **kwargs)
    first = len(server.requests)
    download_bird(tmp_path / "bird", **kwargs)
    assert first == 2
    assert len(server.requests) == 2


def test_download_fails_loudly_when_a_database_is_missing_from_the_zip(tmp_path):
    questions = jsonl_bytes()
    only_shop = io.BytesIO()
    with zipfile.ZipFile(only_shop, "w") as zf:
        zf.writestr("dev_databases/shop/shop.sqlite", sqlite_bytes(tmp_path, "shop"))
    databases = only_shop.getvalue()
    with pytest.raises(FileNotFoundError, match="zoo"):
        download_bird(
            tmp_path / "bird",
            sources=sources_for(questions, databases),
            transport=httpx.MockTransport(Server(questions, databases)),
            dev_total=1,
        )


def test_download_can_extract_only_the_databases_a_slice_needs(tmp_path):
    questions, databases = jsonl_bytes(), make_zip(tmp_path)
    dest = tmp_path / "bird"
    download_bird(
        dest,
        sources=sources_for(questions, databases),
        transport=httpx.MockTransport(Server(questions, databases)),
        dev_total=1,
        only_ids={"bird-0"},
    )
    assert bird_db_path(dest)("shop").exists()
    assert not bird_db_path(dest)("zoo").exists()
    assert len(JsonlCaseRepository(tmp_path).load("bird")) == 3  # every case is still listed
