from text2sql_evals.core.failures import classify_failure


def classify(gold, pred, exec_error=None, timed_out=False, guard_reason=None):
    return classify_failure(gold, pred, exec_error, timed_out, guard_reason)


def test_guard_rejected():
    assert classify("SELECT 1", "DELETE FROM t", guard_reason="not_a_select") == "guard_rejected"


def test_timeout():
    assert classify("SELECT 1", "SELECT 1", timed_out=True) == "timeout"


def test_unknown_table():
    assert classify("SELECT a FROM t", "SELECT a FROM x", "no such table: x") == "unknown_table"


def test_unknown_column():
    assert classify("SELECT a FROM t", "SELECT y FROM t", "no such column: y") == "unknown_column"


def test_syntax_error_from_message():
    assert classify("SELECT 1", "SELEC 1", 'near "SELEC": syntax error') == "syntax_error"
    assert classify("SELECT 1", "SELECT (", "incomplete input") == "syntax_error"


def test_syntax_error_from_unparseable_prediction():
    assert classify("SELECT a FROM t", "SELECT FROM WHERE (") == "syntax_error"


def test_wrong_table():
    assert classify("SELECT a FROM t", "SELECT a FROM u") == "wrong_table"


def test_wrong_join():
    gold = "SELECT a.x FROM a JOIN b ON a.id = b.a_id"
    pred = "SELECT a.x FROM a JOIN b ON a.id = b.other_id"
    assert classify(gold, pred) == "wrong_join"


def test_alias_differences_alone_are_not_a_join_error():
    gold = "SELECT T1.x FROM a AS T1 JOIN b AS T2 ON T1.id = T2.a_id ORDER BY T1.x"
    pred = "SELECT a.x FROM a JOIN b ON a.id = b.a_id ORDER BY a.x DESC"
    assert classify(gold, pred) == "other"


def test_wrong_aggregation():
    assert classify("SELECT COUNT(a) FROM t", "SELECT SUM(a) FROM t") == "wrong_aggregation"


def test_wrong_filter():
    assert classify("SELECT a FROM t WHERE b=1", "SELECT a FROM t WHERE b=2") == "wrong_filter"


def test_wrong_having_is_a_filter_error():
    gold = "SELECT a FROM t GROUP BY a HAVING COUNT(*) > 1"
    pred = "SELECT a FROM t GROUP BY a HAVING COUNT(*) > 2"
    assert classify(gold, pred) == "wrong_filter"


def test_wrong_projection():
    assert classify("SELECT a FROM t", "SELECT b FROM t") == "wrong_projection"


def test_identical_looking_sql_is_other():
    assert classify("SELECT a FROM t", "SELECT a FROM t") == "other"
    assert classify("SELECT a FROM t", "select A from T") == "other"


def test_cte_names_are_not_tables():
    gold = "WITH c AS (SELECT a FROM t) SELECT a FROM c"
    pred = "WITH d AS (SELECT a FROM t) SELECT a FROM d"
    assert classify(gold, pred) != "wrong_table"


def test_truncated_reply_is_its_own_category():
    from text2sql_evals.core.failures import CATEGORIES

    assert "truncated" in CATEGORIES
    result = classify_failure("SELECT 1", "", "guard: empty", False, "empty", truncated=True)
    assert result == "truncated"
