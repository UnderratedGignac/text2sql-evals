import pytest

from text2sql_evals.core.metrics import percentile, summarize, wilson_interval
from text2sql_evals.core.types import Outcome


def outcome(case_id, difficulty="simple", correct=True, valid=True, failure=None,
            latency=1.0, cost=0.01, gold_invalid=False, ptok=100, ctok=10):
    return Outcome(
        case_id=case_id, difficulty=difficulty, predicted_sql="SELECT 1", correct=correct,
        valid=valid, error=None, failure=failure, latency_s=latency, prompt_tokens=ptok,
        completion_tokens=ctok, cost_usd=cost, attempts=1, gold_invalid=gold_invalid,
    )


def test_wilson_interval_half():
    low, high = wilson_interval(50, 100)
    assert low == pytest.approx(0.4038, abs=5e-5)
    assert high == pytest.approx(0.5962, abs=5e-5)


def test_wilson_interval_empty():
    assert wilson_interval(0, 0) == (0.0, 0.0)


def test_percentile_median_interpolates():
    assert percentile([1, 2, 3, 4], 50) == 2.5


def test_percentile_p95():
    assert percentile([1, 2, 3, 4], 95) == pytest.approx(3.85)


def test_percentile_empty_is_zero():
    assert percentile([], 50) == 0.0


def test_percentile_unsorted_input():
    assert percentile([4, 1, 3, 2], 50) == 2.5


def test_summarize_excludes_gold_invalid():
    outcomes = [
        outcome("a", "simple", True, latency=1.0, cost=0.01),
        outcome("b", "simple", True, latency=2.0, cost=0.02),
        outcome("c", "moderate", False, failure="wrong_join", latency=3.0, cost=0.03),
        outcome("d", "simple", False, valid=False, failure="syntax_error", latency=99.0,
                cost=9.0, gold_invalid=True),
    ]
    s = summarize(outcomes, n_unreviewed=5)
    assert s.n_scored == 3
    assert s.n_gold_invalid == 1
    assert s.n_unreviewed == 5
    assert s.accuracy == pytest.approx(2 / 3)
    assert s.by_difficulty == {"simple": 1.0, "moderate": 0.0}
    assert s.failures == {"wrong_join": 1}
    assert s.valid_rate == 1.0
    assert s.total_cost_usd == pytest.approx(0.06)
    assert s.cost_per_100_usd == pytest.approx(s.total_cost_usd / 3 * 100)
    assert s.p50_latency_s == 2.0
    assert s.p95_latency_s < 4.0  # the excluded 99 s case does not leak in
    assert s.prompt_tokens == 300
    assert s.completion_tokens == 30
    assert s.ci_low < s.accuracy < s.ci_high


def test_summarize_empty():
    s = summarize([])
    assert s.n_scored == 0
    assert s.accuracy == 0.0
    assert (s.ci_low, s.ci_high) == (0.0, 0.0)
    assert s.cost_per_100_usd == 0.0
    assert s.by_difficulty == {}
