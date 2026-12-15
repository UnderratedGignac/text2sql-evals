"""Resumable, concurrent evaluation runner."""

from __future__ import annotations

import logging
from concurrent.futures import Future, ThreadPoolExecutor, as_completed

from text2sql_evals.app.pipelines import Pipeline
from text2sql_evals.core.compare import results_match
from text2sql_evals.core.failures import classify_failure
from text2sql_evals.core.guard import check_sql
from text2sql_evals.core.metrics import summarize
from text2sql_evals.core.types import Case, Outcome, RunSummary
from text2sql_evals.ports import ModelCallFailed, RunStore, SqlExecutor

log = logging.getLogger(__name__)


def _gold_invalid(case: Case, error: str) -> Outcome:
    return Outcome(
        case_id=case.id, difficulty=case.difficulty, predicted_sql="", correct=False, valid=False,
        error=f"gold: {error}", failure=None, latency_s=0.0, prompt_tokens=0,
        completion_tokens=0, cost_usd=0.0, attempts=0, gold_invalid=True,
    )


def _evaluate(case: Case, pipeline: Pipeline, executor: SqlExecutor) -> Outcome:
    """Score one case. Raises ModelCallFailed / MissingApiKey when the model is unavailable."""
    gold = executor.execute(case.db_id, case.gold_sql)
    if gold.error is not None or gold.rows is None:
        return _gold_invalid(case, gold.error or "no rows")

    prediction = pipeline.predict(case)
    guard_reason = check_sql(prediction.sql)
    truncated = guard_reason == "empty" and prediction.usage.finish_reason == "length"
    if truncated:
        rows, error, timed_out = None, "truncated: reply reached max_tokens before any SQL", False
    elif guard_reason is not None:
        rows, error, timed_out = None, f"guard: {guard_reason}", False
    else:
        result = executor.execute(case.db_id, prediction.sql)
        rows, error, timed_out = result.rows, result.error, result.timed_out

    valid = rows is not None
    correct = valid and results_match(gold.rows, rows)
    failure = None
    if not correct:
        failure = classify_failure(
            case.gold_sql, prediction.sql, error, timed_out, guard_reason, truncated=truncated
        )
    return Outcome(
        case_id=case.id,
        difficulty=case.difficulty,
        predicted_sql=prediction.sql,
        correct=correct,
        valid=valid,
        error=error,
        failure=failure,
        latency_s=prediction.latency_s,
        prompt_tokens=prediction.usage.prompt_tokens,
        completion_tokens=prediction.usage.completion_tokens,
        cost_usd=prediction.usage.cost_usd,
        attempts=prediction.attempts,
        gold_invalid=False,
    )


def run_eval(
    cases: list[Case],
    pipeline: Pipeline,
    executor: SqlExecutor,
    store: RunStore,
    workers: int = 4,
    *,
    pending: list[str] | None = None,
    abort_after_failures: int = 10,
) -> RunSummary:
    """Evaluate every case not already in ``store``; only this (the calling) thread writes to it.

    A case whose model call failed after retries is left out of the store (it is never scored as
    wrong) and its id is appended to ``pending``, so a rerun resumes it. ``MissingApiKey`` stops
    the run at once; ``abort_after_failures`` consecutive model failures stop it too, because the
    provider is evidently unreachable.
    """
    done = store.completed_ids()
    todo = [c for c in cases if c.id not in done]
    consecutive_failures = 0

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures: dict[Future[Outcome], Case] = {
            pool.submit(_evaluate, case, pipeline, executor): case for case in todo
        }
        try:
            for future in as_completed(futures):
                case = futures[future]
                try:
                    outcome = future.result()
                except ModelCallFailed as exc:
                    log.warning("case %s left pending: %s", case.id, exc)
                    if pending is not None:
                        pending.append(case.id)
                    consecutive_failures += 1
                    if consecutive_failures >= abort_after_failures:
                        log.error("stopping: %d model calls in a row failed", consecutive_failures)
                        break
                    continue
                consecutive_failures = 0
                store.append(outcome)
        finally:
            for future in futures:
                future.cancel()

    return summarize(
        store.load_outcomes(), n_unreviewed=sum(1 for c in cases if not c.reviewed)
    )
