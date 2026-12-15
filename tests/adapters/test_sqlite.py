import sqlite3
import time
from pathlib import Path

import pytest

from text2sql_evals.adapters.sqlite_exec import SqliteExecutor
from text2sql_evals.adapters.sqlite_schema import SqliteSchemaProvider
from text2sql_evals.ports import SchemaProvider, SqlExecutor

ENDLESS = (
    "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT count(*) FROM r"
)


def count_items(path: Path) -> int:
    con = sqlite3.connect(path)
    try:
        return con.execute("SELECT count(*) FROM items").fetchone()[0]
    finally:
        con.close()


def test_adapters_satisfy_ports(db_path):
    assert isinstance(SqliteExecutor(db_path), SqlExecutor)
    assert isinstance(SqliteSchemaProvider(db_path), SchemaProvider)


def test_select_returns_rows_for_path_with_space(db_path, shop_path):
    assert " " in str(shop_path)
    result = SqliteExecutor(db_path).execute("shop", "SELECT id, name FROM items WHERE id <= 2")
    assert result.error is None
    assert result.timed_out is False
    assert sorted(result.rows) == [(1, "Blue Pen"), (2, "Desk Lamp")]


def test_write_is_blocked_and_data_unchanged(db_path, shop_path):
    before = count_items(shop_path)
    result = SqliteExecutor(db_path).execute("shop", "DELETE FROM items")
    assert result.rows is None
    assert result.error
    assert count_items(shop_path) == before


def test_insert_and_ddl_are_blocked(db_path, shop_path):
    executor = SqliteExecutor(db_path)
    assert executor.execute("shop", "INSERT INTO items VALUES (99,'x',1,'y')").error
    assert executor.execute("shop", "DROP TABLE items").error
    assert count_items(shop_path) == 7


def test_endless_query_times_out(db_path):
    start = time.monotonic()
    result = SqliteExecutor(db_path, timeout_s=1).execute("shop", ENDLESS)
    elapsed = time.monotonic() - start
    assert result.timed_out is True
    assert result.rows is None
    assert elapsed < 10


def test_row_cap_is_an_error(db_path):
    result = SqliteExecutor(db_path, max_rows=2).execute("shop", "SELECT id FROM items")
    assert result.rows is None
    assert result.error == "row_cap_exceeded"


def test_row_cap_boundary_is_allowed(db_path):
    result = SqliteExecutor(db_path, max_rows=7).execute("shop", "SELECT id FROM items")
    assert result.error is None
    assert len(result.rows) == 7


def test_bad_column_reports_sqlite_message(db_path):
    result = SqliteExecutor(db_path).execute("shop", "SELECT nope FROM items")
    assert result.rows is None
    assert "no such column" in result.error


def test_missing_database_file_is_loud(tmp_path):
    executor = SqliteExecutor(lambda db_id: tmp_path / "absent.sqlite")
    with pytest.raises(FileNotFoundError):
        executor.execute("shop", "SELECT 1")


def test_executor_is_thread_safe(db_path):
    from concurrent.futures import ThreadPoolExecutor

    executor = SqliteExecutor(db_path)
    with ThreadPoolExecutor(4) as pool:
        results = list(
            pool.map(lambda _: executor.execute("shop", "SELECT count(*) FROM items"), range(16))
        )
    assert all(r.rows == [(7,)] for r in results)


def test_schema_lists_tables_with_ddl(db_path):
    schema = SqliteSchemaProvider(db_path).schema("shop")
    assert schema.db_id == "shop"
    names = {t.name for t in schema.tables}
    assert names == {"items", "orders"}
    items = next(t for t in schema.tables if t.name == "items")
    assert items.ddl.startswith("CREATE TABLE items")
    assert [c.name for c in items.columns] == ["id", "name", "price", "category"]
    assert [c.type for c in items.columns] == ["INTEGER", "TEXT", "REAL", "TEXT"]


def test_schema_samples_distinct_non_null_text_only(db_path):
    schema = SqliteSchemaProvider(db_path, samples_per_column=3).schema("shop")
    items = next(t for t in schema.tables if t.name == "items")
    by_name = {c.name: c for c in items.columns}
    name_samples = by_name["name"].samples
    assert 1 <= len(name_samples) <= 3
    assert len(set(name_samples)) == len(name_samples)
    category_samples = by_name["category"].samples
    assert None not in category_samples
    assert set(category_samples) <= {"stationery", "furniture"}
    assert by_name["id"].samples == ()
    assert by_name["price"].samples == ()


def test_schema_is_deterministic_across_instances(db_path):
    first = SqliteSchemaProvider(db_path).schema("shop")
    second = SqliteSchemaProvider(db_path).schema("shop")
    assert first == second


def test_find_values_matches_text_columns_case_insensitively(db_path):
    found = SqliteSchemaProvider(db_path).find_values("shop", ["items"], ["pen"])
    assert found == {("items", "name"): ["Blue Pen"]}


def test_find_values_skips_short_terms_and_other_tables(db_path):
    provider = SqliteSchemaProvider(db_path)
    assert provider.find_values("shop", ["items"], ["pe"]) == {}
    assert provider.find_values("shop", ["orders"], ["pen"]) == {}


def test_find_values_respects_limit(db_path):
    found = SqliteSchemaProvider(db_path).find_values("shop", ["items"], ["ati"], limit=1)
    assert found == {("items", "category"): ["stationery"]}
