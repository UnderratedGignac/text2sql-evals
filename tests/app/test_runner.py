import pytest

from text2sql_evals.adapters.files import FileRunStore
from text2sql_evals.adapters.sqlite_exec import SqliteExecutor
from text2sql_evals.app.runner import run_eval
from text2sql_evals.core.types import Case, Prediction, Usage
from text2sql_evals.ports import MissingApiKey, ModelCallFailed

GOLD = "SELECT id FROM items WHERE id <= 2"


def make_case(case_id, gold=GOLD, difficulty="simple", reviewed=True):
    return Case(
        id=case_id, set="shop", db_id="shop", question=f"question {case_id}", evidence="",
        gold_sql=gold, difficulty=difficulty, split="test", reviewed=reviewed,
    )


class FakePipeline:
    """Answers from a dict case_id -> SQL, or raises the exception stored for that id."""

    def __init__(self, answers):
        self.answers = answers
        self.calls = []

    def predict(self, case):
        self.calls.append(case.id)
        answer = self.answers[case.id]
        if isinstance(answer, Exception):
            raise answer
        return Prediction(answer, answer, Usage(10, 2, 0.001), 0.25, 1)


@pytest.fixture
def executor(db_path):
    return SqliteExecutor(db_path, timeout_s=5)


def by_id(store):
    return {o.case_id: o for o in store.load_outcomes()}


def test_correct_wrong_guard_error_and_gold_invalid_each_get_the_right_outcome(
    executor, tmp_path
):
    cases = [
        make_case("correct"),
        make_case("wrong", difficulty="moderate"),
        make_case("guarded"),
        make_case("errors"),
        make_case("badgold", gold="SELECT nope FROM items"),
    ]
    pipeline = FakePipeline({
        "correct": "SELECT id FROM items WHERE id <= 2 ORDER BY id DESC",  # order is irrelevant
        "wrong": "SELECT id FROM items WHERE id <= 3",
        "guarded": "DELETE FROM items",
        "errors": "SELECT zzz FROM items",
        "badgold": "SELECT 1",
    })
    store = FileRunStore(tmp_path / "run")
    summary = run_eval(cases, pipeline, executor, store, workers=1)
    outcomes = by_id(store)

    correct = outcomes["correct"]
    assert (correct.correct, correct.valid, correct.failure, correct.error) == (
        True, True, None, None,
    )
    assert (correct.latency_s, correct.prompt_tokens, correct.completion_tokens) == (0.25, 10, 2)
    assert (correct.cost_usd, correct.attempts, correct.difficulty) == (0.001, 1, "simple")

    wrong = outcomes["wrong"]
    assert (wrong.correct, wrong.valid, wrong.failure) == (False, True, "wrong_filter")

    guarded = outcomes["guarded"]
    assert (guarded.correct, guarded.valid, guarded.failure) == (False, False, "guard_rejected")
    assert guarded.error

    errors = outcomes["errors"]
    assert (errors.correct, errors.valid, errors.failure) == (False, False, "unknown_column")
    assert "no such column" in errors.error

    bad = outcomes["badgold"]
    assert bad.gold_invalid is True
    assert bad.correct is False
    assert "badgold" not in pipeline.calls  # no model spend on an unscorable case

    assert summary.n_scored == 4
    assert summary.n_gold_invalid == 1
    assert summary.accuracy == pytest.approx(1 / 4)
    assert summary.failures == {"wrong_filter": 1, "guard_rejected": 1, "unknown_column": 1}


def test_gold_that_exceeds_the_row_cap_is_gold_invalid(db_path, tmp_path):
    executor = SqliteExecutor(db_path, max_rows=2)
    store = FileRunStore(tmp_path / "run")
    run_eval([make_case("big", gold="SELECT id FROM items")], FakePipeline({"big": "SELECT 1"}),
             executor, store, workers=1)
    assert by_id(store)["big"].gold_invalid is True


def test_gold_that_times_out_is_gold_invalid(db_path, tmp_path):
    endless = (
        "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT count(*) FROM r"
    )
    executor = SqliteExecutor(db_path, timeout_s=1)
    store = FileRunStore(tmp_path / "run")
    run_eval([make_case("slow", gold=endless)], FakePipeline({"slow": "SELECT 1"}), executor,
             store, workers=1)
    assert by_id(store)["slow"].gold_invalid is True


def test_predicted_sql_that_hangs_becomes_a_timeout_and_the_run_continues(db_path, tmp_path):
    endless = (
        "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT count(*) FROM r"
    )
    executor = SqliteExecutor(db_path, timeout_s=1)
    store = FileRunStore(tmp_path / "run")
    pipeline = FakePipeline({"hang": endless, "fine": GOLD})
    run_eval([make_case("hang"), make_case("fine")], pipeline, executor, store, workers=1)
    outcomes = by_id(store)
    assert outcomes["hang"].failure == "timeout"
    assert outcomes["hang"].correct is False
    assert outcomes["fine"].correct is True


def test_unreviewed_cases_are_counted(executor, tmp_path):
    cases = [make_case("a", reviewed=False), make_case("b"), make_case("c", reviewed=False)]
    pipeline = FakePipeline({"a": GOLD, "b": GOLD, "c": GOLD})
    summary = run_eval(cases, pipeline, executor, FileRunStore(tmp_path / "run"), workers=1)
    assert summary.n_unreviewed == 2


def test_model_failure_leaves_the_case_pending_and_a_rerun_completes_only_it(executor, tmp_path):
    cases = [make_case("c1"), make_case("c2"), make_case("c3")]
    store = FileRunStore(tmp_path / "run")
    flaky = FakePipeline({"c1": GOLD, "c2": ModelCallFailed("429s"), "c3": GOLD})
    pending = []
    first = run_eval(cases, flaky, executor, store, workers=1, pending=pending)
    assert store.completed_ids() == {"c1", "c3"}
    assert pending == ["c2"]
    assert first.n_scored == 2  # the failed call is not scored as a wrong answer

    healthy = FakePipeline({"c1": GOLD, "c2": GOLD, "c3": GOLD})
    second = run_eval(cases, healthy, executor, FileRunStore(tmp_path / "run"), workers=1)
    assert healthy.calls == ["c2"]
    assert second.n_scored == 3
    assert second.accuracy == 1.0


def test_missing_api_key_stops_the_run_and_records_nothing_for_that_case(executor, tmp_path):
    store = FileRunStore(tmp_path / "run")
    pipeline = FakePipeline({"c1": MissingApiKey("environment variable K is not set")})
    with pytest.raises(MissingApiKey, match="K"):
        run_eval([make_case("c1")], pipeline, executor, store, workers=1)
    assert store.completed_ids() == set()


def test_run_aborts_after_too_many_consecutive_model_failures(executor, tmp_path):
    cases = [make_case(f"c{i}") for i in range(12)]
    pipeline = FakePipeline({c.id: ModelCallFailed("network down") for c in cases})
    pending = []
    run_eval(cases, pipeline, executor, FileRunStore(tmp_path / "run"), workers=1,
             pending=pending, abort_after_failures=3)
    assert len(pipeline.calls) <= 4
    assert len(pending) >= 3


def test_four_workers_give_the_same_outcomes_as_one(executor, tmp_path):
    answers, cases = {}, []
    for i in range(12):
        cases.append(make_case(f"c{i:02d}"))
        answers[f"c{i:02d}"] = GOLD if i % 3 else "SELECT id FROM items WHERE id <= 3"
    one, four = FileRunStore(tmp_path / "w1"), FileRunStore(tmp_path / "w4")
    run_eval(cases, FakePipeline(answers), executor, one, workers=1)
    run_eval(cases, FakePipeline(answers), executor, four, workers=4)
    assert sorted(one.load_outcomes(), key=lambda o: o.case_id) == sorted(
        four.load_outcomes(), key=lambda o: o.case_id
    )


def test_reply_cut_off_by_max_tokens_is_scored_as_truncated_not_as_a_guard_rejection(
    executor, tmp_path
):
    class Truncating:
        def predict(self, case):
            return Prediction("", "<thought>never finished", Usage(10, 1024, 0.0, "length"), 0.5, 1)

    store = FileRunStore(tmp_path / "run")
    run_eval([make_case("a")], Truncating(), executor, store, workers=1)
    outcome = by_id(store)["a"]
    assert not outcome.correct
    assert outcome.failure == "truncated"
    assert outcome.error.startswith("truncated")
