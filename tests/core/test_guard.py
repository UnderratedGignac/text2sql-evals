import pytest

from text2sql_evals.core.guard import check_sql


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1",
        "select a from t where b='x; y'",  # semicolon inside a string literal
        "WITH c AS (SELECT 1) SELECT * FROM c",
        "SELECT 1 UNION SELECT 2",
        "SELECT 1;",  # a single trailing semicolon is fine
    ],
)
def test_allowed(sql):
    assert check_sql(sql) is None


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM t",
        "WITH c AS (SELECT 1) DELETE FROM t",
        "SELECT 1; DROP TABLE t",
        "PRAGMA writable_schema=1",
        "ATTACH 'x.db' AS x",
        "",
        "not sql at all",
    ],
)
def test_rejected(sql):
    assert check_sql(sql) is not None


def test_reasons_are_specific():
    assert check_sql("") == "empty"
    assert check_sql("SELECT 1; SELECT 2") == "multiple_statements"
    assert check_sql("DELETE FROM t") == "not_a_select"
    assert check_sql("SELECT FROM WHERE (") == "unparseable"
