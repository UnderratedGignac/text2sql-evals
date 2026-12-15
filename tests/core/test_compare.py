from text2sql_evals.core.compare import results_match


def test_order_ignored():
    assert results_match([(1,), (2,)], [(2,), (1,)])


def test_duplicates_ignored():
    assert results_match([(1,), (1,)], [(1,)])  # BIRD uses set()


def test_null_equals_null():
    assert results_match([(None, "a")], [(None, "a")])


def test_int_float_equal():
    assert results_match([(1,)], [(1.0,)])  # Python set semantics, as BIRD


def test_different_values():
    assert not results_match([(1,)], [(2,)])


def test_extra_column_differs():
    assert not results_match([(1,)], [(1, 2)])


def test_both_empty():
    assert results_match([], [])
