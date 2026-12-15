"""Markdown report, run comparison and the regression check. Pure formatting over outcomes."""

from __future__ import annotations

from text2sql_evals.core.types import Case, Outcome, RunSummary

Run = tuple[str, str, RunSummary, list[Outcome], list[Case]]

_DIFFICULTIES = ("simple", "moderate", "challenging")
_MAX_EXAMPLES = 5
_MAX_LISTED_IDS = 20
_HEADER = (
    "| Setup | Set | Accuracy (95% CI) | Simple | Moderate | Challenging | Valid SQL | "
    "p50 / p95 latency | Cost /100 q | Total cost |"
)


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _money(value: float) -> str:
    return f"${value:.4f}" if value < 1 else f"${value:.2f}"


def _row(setup: str, set_name: str, s: RunSummary) -> str:
    cells = [
        setup,
        set_name,
        f"{_pct(s.accuracy)} [{_pct(s.ci_low)}, {_pct(s.ci_high)}]",
        *(_pct(s.by_difficulty[d]) if d in s.by_difficulty else "-" for d in _DIFFICULTIES),
        _pct(s.valid_rate),
        f"{s.p50_latency_s:.1f} s / {s.p95_latency_s:.1f} s",
        _money(s.cost_per_100_usd),
        _money(s.total_cost_usd),
    ]
    return "| " + " | ".join(cells) + " |"


def _failure_table(runs: list[Run]) -> list[str]:
    labels = [f"{setup} / {set_name}" for setup, set_name, *_ in runs]
    categories = sorted({c for _, _, s, _, _ in runs for c in s.failures})
    if not categories:
        return ["No failures recorded.", ""]
    lines = ["| Failure category | " + " | ".join(labels) + " |"]
    lines.append("|---|" + "---|" * len(labels))
    for category in categories:
        counts = [str(s.failures.get(category, 0)) for _, _, s, _, _ in runs]
        lines.append(f"| {category} | " + " | ".join(counts) + " |")
    return [*lines, ""]


def _examples(runs: list[Run]) -> list[str]:
    """Up to five failures, preferring one per category, in a deterministic order."""
    candidates = []
    for setup, set_name, _, outcomes, cases in runs:
        by_id = {c.id: c for c in cases}
        for outcome in sorted(outcomes, key=lambda o: o.case_id):
            if not outcome.correct and not outcome.gold_invalid and outcome.case_id in by_id:
                candidates.append((setup, set_name, by_id[outcome.case_id], outcome))
    chosen, seen = [], set()
    for candidate in sorted(candidates, key=lambda c: (c[3].failure or "", c[0], c[3].case_id)):
        if (candidate[3].failure or "other") not in seen:
            seen.add(candidate[3].failure or "other")
            chosen.append(candidate)
    for candidate in candidates:
        if len(chosen) >= _MAX_EXAMPLES:
            break
        if candidate not in chosen:
            chosen.append(candidate)
    lines = []
    for setup, set_name, case, outcome in chosen[:_MAX_EXAMPLES]:
        lines += [
            f"**{setup} / {set_name} / {case.id}** ({outcome.failure or 'other'})",
            "",
            f"Question: {case.question}",
            "",
            "```sql",
            f"-- gold\n{case.gold_sql}",
            f"-- predicted\n{outcome.predicted_sql or '(no SQL produced)'}",
            "```",
            "",
        ]
    return lines


def render_report(runs: list[Run]) -> str:
    lines = ["# Results", "", _HEADER, "|---|---|---|---|---|---|---|---|---|---|"]
    lines += [_row(setup, set_name, summary) for setup, set_name, summary, _, _ in runs]
    lines += [
        "",
        "Differences inside the confidence intervals are not claims.",
        "",
        "## Failure categories",
        "",
        *_failure_table(runs),
        "Failure categories are heuristic labels from comparing the parsed gold and predicted "
        "SQL; none are human-confirmed.",
        "",
        "## Example failures",
        "",
        *(_examples(runs) or ["None.", ""]),
        "## Data quality",
        "",
    ]
    for setup, set_name, summary, outcomes, _ in runs:
        invalid = sorted(o.case_id for o in outcomes if o.gold_invalid)
        listed = ", ".join(invalid[:_MAX_LISTED_IDS]) + (
            " ..." if len(invalid) > _MAX_LISTED_IDS else ""
        )
        lines += [
            f"**{setup} / {set_name}**",
            "",
            f"- Unreviewed cases: {summary.n_unreviewed}",
            f"- Gold-invalid cases excluded: {summary.n_gold_invalid}"
            + (f" ({listed})" if invalid else ""),
            "",
        ]
    return "\n".join(lines)


def _scored(outcomes: list[Outcome]) -> dict[str, Outcome]:
    return {o.case_id: o for o in outcomes if not o.gold_invalid}


def render_compare(a: list[Outcome], b: list[Outcome]) -> str:
    """Accuracy delta over the cases scored in both runs, with the flipped case ids."""
    left, right = _scored(a), _scored(b)
    common = sorted(left.keys() & right.keys())
    n = len(common)
    acc_a = sum(left[i].correct for i in common) / n if n else 0.0
    acc_b = sum(right[i].correct for i in common) / n if n else 0.0
    regressed = [i for i in common if left[i].correct and not right[i].correct]
    fixed = [i for i in common if not left[i].correct and right[i].correct]
    return "\n".join(
        [
            f"Compared on {n} common scored cases.",
            f"Accuracy A: {_pct(acc_a)}, B: {_pct(acc_b)}, "
            f"delta {(acc_b - acc_a) * 100:+.1f} points.",
            f"Regressed (correct -> wrong): {', '.join(regressed) or 'none'}",
            f"Fixed (wrong -> correct): {', '.join(fixed) or 'none'}",
            "",
        ]
    )


def check_regression(
    baseline: dict[str, bool], current: list[Outcome], max_regressions: int = 2
) -> list[str]:
    """Ids that were correct in the baseline and are not correct now (sorted).

    A baseline-correct case with no outcome in ``current`` counts too: a run that could not
    finish must not pass the gate. ``max_regressions`` is the caller's tolerance (the gate fails
    when more ids than that come back); it is accepted here so the threshold travels with the check.
    """
    now = {o.case_id: o for o in current}
    return sorted(
        case_id
        for case_id, was_correct in baseline.items()
        if was_correct and not (case_id in now and now[case_id].correct)
    )
