import sqlite3
from collections import Counter
from pathlib import Path

import pytest

from text2sql_evals.adapters.files import JsonlCaseRepository
from text2sql_evals.adapters.sqlite_exec import SqliteExecutor
from text2sql_evals.core.guard import check_sql
from text2sql_evals.core.splits import assign_splits
from text2sql_evals.payments.generator import build_payments_db

REPO = Path(__file__).resolve().parents[1]
TABLES = {
    "customers": 500,
    "accounts": 700,
    "merchants": 120,
    "payments": 8000,
    "refunds": 400,
    "providers": 60,
    "claims": 1500,
    "claim_lines": 4000,
}
APPROXIMATE = {"refunds", "claim_lines"}  # the spec says "about" for these two


@pytest.fixture(scope="module")
def payments_db(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("payments") / "payments.sqlite"
    build_payments_db(path)
    return path


def query(path: Path, sql: str):
    con = sqlite3.connect(path)
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


def dump(path: Path) -> str:
    con = sqlite3.connect(path)
    try:
        return "\n".join(con.iterdump())
    finally:
        con.close()


def test_same_seed_gives_an_identical_database(tmp_path):
    build_payments_db(tmp_path / "a.sqlite", seed=7)
    build_payments_db(tmp_path / "b.sqlite", seed=7)
    assert dump(tmp_path / "a.sqlite") == dump(tmp_path / "b.sqlite")


def test_different_seed_gives_a_different_database(tmp_path):
    build_payments_db(tmp_path / "a.sqlite", seed=7)
    build_payments_db(tmp_path / "b.sqlite", seed=8)
    assert dump(tmp_path / "a.sqlite") != dump(tmp_path / "b.sqlite")


def test_rebuilding_over_an_existing_file_replaces_it(tmp_path):
    path = tmp_path / "p.sqlite"
    build_payments_db(path)
    build_payments_db(path)
    assert query(path, "SELECT COUNT(*) FROM customers") == [(500,)]


@pytest.mark.parametrize(("table", "expected"), sorted(TABLES.items()))
def test_table_row_counts(payments_db, table, expected):
    (count,) = query(payments_db, f"SELECT COUNT(*) FROM {table}")[0]
    if table in APPROXIMATE:
        assert expected * 0.9 <= count <= expected * 1.1
    else:
        assert count == expected


def test_all_eight_tables_exist(payments_db):
    names = {r[0] for r in query(payments_db, "SELECT name FROM sqlite_master WHERE type='table'")}
    assert names == set(TABLES)


def test_foreign_keys_are_declared_and_hold(payments_db):
    declared = {
        table: query(payments_db, f"PRAGMA foreign_key_list({table})")
        for table in ("accounts", "payments", "refunds", "claims", "claim_lines")
    }
    assert all(declared.values())
    assert query(payments_db, "PRAGMA foreign_key_check") == []


def test_dirt_nulls_currencies_status_codes_and_refunds(payments_db):
    (nulls,) = query(payments_db, "SELECT COUNT(*) FROM merchants WHERE category IS NULL")[0]
    assert 3 <= nulls <= 9  # about 5% of 120
    assert {r[0] for r in query(payments_db, "SELECT DISTINCT currency FROM payments")} == {
        "USD", "EUR", "LBP",
    }
    assert {r[0] for r in query(payments_db, "SELECT DISTINCT status FROM payments")} == set("PSFR")
    assert query(payments_db, "SELECT COUNT(*) FROM refunds WHERE payment_id NOT IN "
                 "(SELECT payment_id FROM payments)") == [(0,)]
    # reversed payments exist both with and without a refund
    with_refund = query(payments_db, "SELECT COUNT(DISTINCT p.payment_id) FROM payments p "
                        "JOIN refunds r ON r.payment_id = p.payment_id WHERE p.status = 'R'")
    without = query(payments_db, "SELECT COUNT(*) FROM payments p WHERE p.status = 'R' AND "
                    "NOT EXISTS (SELECT 1 FROM refunds r WHERE r.payment_id = p.payment_id)")
    assert with_refund[0][0] > 0
    assert without[0][0] > 0


def test_payment_currency_matches_its_account_currency(payments_db):
    assert query(payments_db, "SELECT COUNT(*) FROM payments p JOIN accounts a "
                 "ON a.account_id = p.account_id WHERE a.currency != p.currency") == [(0,)]


def test_some_claims_have_a_billed_amount_that_differs_from_their_lines(payments_db):
    rows = query(
        payments_db,
        "SELECT COUNT(*) FROM claims c WHERE c.billed_amount != "
        "(SELECT SUM(quantity * unit_price) FROM claim_lines l WHERE l.claim_id = c.claim_id)",
    )
    assert 10 <= rows[0][0] <= 100


# ---- the question set --------------------------------------------------------------------

@pytest.fixture(scope="module")
def cases():
    return JsonlCaseRepository(REPO / "data").load("payments")


def test_fifty_cases_with_the_expected_ids_and_difficulty_mix(cases):
    assert [c.id for c in cases] == [f"pay-{i:03d}" for i in range(1, 51)]
    assert Counter(c.difficulty for c in cases) == {"simple": 15, "moderate": 20, "challenging": 15}


def test_split_is_ten_dev_forty_test_and_reproducible_from_the_seed(cases):
    assert Counter(c.split for c in cases) == {"dev": 10, "test": 40}
    assert assign_splits(cases, dev_total=10, seed=7) == cases


def test_cases_are_unreviewed_and_have_no_evidence(cases):
    assert all(c.reviewed is False for c in cases)
    assert all(c.evidence == "" for c in cases)
    assert all(c.set == "payments" and c.db_id == "payments" for c in cases)


def test_questions_and_gold_queries_are_unique(cases):
    assert len({c.question for c in cases}) == 50
    assert len({" ".join(c.gold_sql.split()) for c in cases}) == 50


def test_every_gold_query_is_allowed_executes_and_returns_rows(cases, payments_db):
    executor = SqliteExecutor(lambda db_id: payments_db, timeout_s=10)
    for case in cases:
        assert check_sql(case.gold_sql) is None, case.id
        result = executor.execute("payments", case.gold_sql)
        assert result.error is None, f"{case.id}: {result.error}"
        assert result.rows, f"{case.id} returned no rows"
