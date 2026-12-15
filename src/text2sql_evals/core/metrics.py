"""Accuracy confidence intervals, percentiles and the run summary."""

from __future__ import annotations

import math
from collections import Counter

from text2sql_evals.core.types import Outcome, RunSummary


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion; ``(0.0, 0.0)`` when ``n == 0``."""
    if n <= 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def percentile(values: list[float], q: float) -> float:
    """Percentile with linear interpolation (numpy's default); ``0.0`` for an empty list."""
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q / 100
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def summarize(outcomes: list[Outcome], n_unreviewed: int = 0) -> RunSummary:
    """Aggregate outcomes; ``gold_invalid`` ones are excluded from every rate, latency, cost."""
    scored = [o for o in outcomes if not o.gold_invalid]
    n = len(scored)
    n_correct = sum(o.correct for o in scored)
    ci_low, ci_high = wilson_interval(n_correct, n)

    by_difficulty: dict[str, float] = {}
    for difficulty in dict.fromkeys(o.difficulty for o in scored):
        group = [o for o in scored if o.difficulty == difficulty]
        by_difficulty[difficulty] = sum(o.correct for o in group) / len(group)

    failures = Counter(o.failure for o in scored if not o.correct and o.failure)
    latencies = [o.latency_s for o in scored]
    total_cost = sum(o.cost_usd for o in scored)

    return RunSummary(
        n_scored=n,
        n_gold_invalid=len(outcomes) - n,
        n_unreviewed=n_unreviewed,
        accuracy=n_correct / n if n else 0.0,
        ci_low=ci_low,
        ci_high=ci_high,
        valid_rate=sum(o.valid for o in scored) / n if n else 0.0,
        by_difficulty=by_difficulty,
        p50_latency_s=percentile(latencies, 50),
        p95_latency_s=percentile(latencies, 95),
        total_cost_usd=total_cost,
        cost_per_100_usd=total_cost / n * 100 if n else 0.0,
        prompt_tokens=sum(o.prompt_tokens for o in scored),
        completion_tokens=sum(o.completion_tokens for o in scored),
        failures=dict(failures),
    )
