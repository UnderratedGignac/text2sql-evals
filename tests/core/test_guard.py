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


# Valid SQLite that sqlglot cannot parse (an arithmetic expression in LIMIT). The guard must not
# reject it as "unparseable": that would score correct answers as wrong, unlike BIRD's script.
UNPARSEABLE_BY_SQLGLOT = (
    "SELECT AVG(a) FROM (SELECT a FROM t ORDER BY a "
    "LIMIT 2 - (SELECT COUNT(*) FROM t) % 2 OFFSET (SELECT (COUNT(*) - 1) / 2 FROM t))"
)


def test_valid_sqlite_that_sqlglot_cannot_parse_is_allowed():
    assert check_sql(UNPARSEABLE_BY_SQLGLOT) is None
    assert check_sql(UNPARSEABLE_BY_SQLGLOT + ";") is None


def test_fallback_ignores_semicolons_and_keywords_inside_strings_and_comments():
    sql = (
        "SELECT 'a; DROP TABLE t', \"delete\" FROM t -- ; DELETE FROM t\n"
        "ORDER BY a LIMIT 2 - (SELECT COUNT(*) FROM t) % 2"
    )
    assert check_sql(sql) is None


def test_fallback_still_rejects_a_second_statement():
    assert check_sql(UNPARSEABLE_BY_SQLGLOT + "; DROP TABLE t") == "multiple_statements"


def test_fallback_still_rejects_writes_and_non_selects():
    write_inside = (
        "WITH c AS (SELECT 1) DELETE FROM t "
        "WHERE a IN (SELECT a FROM t LIMIT 2 - (SELECT COUNT(*) FROM t) % 2)"
    )
    assert check_sql(write_inside) == "not_a_select"
    assert check_sql("DELETE FROM t WHERE a < 2 - (SELECT 1) % 2") == "not_a_select"
    assert check_sql("PRAGMA writable_schema = 1 - (SELECT 1) % 2") == "not_a_select"


def test_garbage_that_is_not_sql_is_still_rejected():
    assert check_sql("(((") is not None
    assert check_sql("hello world") is not None
