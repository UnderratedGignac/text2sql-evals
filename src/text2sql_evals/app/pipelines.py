"""The four setups' pipelines, composed from ports: S1/S4 full schema, S2 linked, S3 retry."""

from __future__ import annotations

from dataclasses import replace
from typing import Protocol

from text2sql_evals.app.config import SetupConfig
from text2sql_evals.app.linking import extract_terms, select_schema
from text2sql_evals.core.guard import check_sql
from text2sql_evals.core.prompts import extract_sql, render_prompt, render_retry, schema_to_text
from text2sql_evals.core.types import Case, DbSchema, Prediction, Usage
from text2sql_evals.ports import Clock, ModelClient, SchemaProvider, SqlExecutor

_MAX_SAMPLES_WITH_MATCHES = 5
_GUARD_MESSAGES = {
    "empty": "no SQL query was found in your reply",
    "multiple_statements": "only a single SELECT statement is allowed",
    "not_a_select": "only SELECT queries are allowed (no writes, PRAGMA or ATTACH)",
    "unparseable": "the SQL could not be parsed",
}


class Pipeline(Protocol):
    def predict(self, case: Case) -> Prediction: ...


class _SchemaPromptPipeline:
    """One model call per case; subclasses decide which schema text goes into the prompt."""

    def __init__(
        self,
        model: ModelClient,
        schemas: SchemaProvider,
        template: str,
        clock: Clock,
        use_evidence: bool,
    ) -> None:
        self._model = model
        self._schemas = schemas
        self._template = template
        self._clock = clock
        self._use_evidence = use_evidence

    def _schema_for(self, case: Case) -> DbSchema:
        return self._schemas.schema(case.db_id)

    def build_prompt(self, case: Case) -> str:
        evidence = case.evidence if self._use_evidence else ""
        schema_text = schema_to_text(self._schema_for(case))
        return render_prompt(self._template, schema_text, case.question, evidence)

    def predict(self, case: Case) -> Prediction:
        prompt = self.build_prompt(case)
        started = self._clock.now()
        text, usage = self._model.complete(prompt)
        latency = self._clock.now() - started
        return Prediction(extract_sql(text), text, usage, latency, attempts=1)


class FullSchemaPipeline(_SchemaPromptPipeline):
    """S1 and S4: the whole schema in the prompt."""


class LinkedSchemaPipeline(_SchemaPromptPipeline):
    """S2: only the relevant tables, plus sample values that match the question."""

    def _schema_for(self, case: Case) -> DbSchema:
        evidence = case.evidence if self._use_evidence else ""
        chosen = select_schema(self._schemas.schema(case.db_id), case.question, evidence)
        terms = extract_terms(case.question, evidence)
        matches = self._schemas.find_values(case.db_id, [t.name for t in chosen.tables], terms)
        tables = []
        for table in chosen.tables:
            columns = []
            for column in table.columns:
                found = matches.get((table.name, column.name))
                if found:
                    merged = dict.fromkeys([*found, *column.samples])
                    column = replace(
                        column, samples=tuple(merged)[:_MAX_SAMPLES_WITH_MATCHES]
                    )
                columns.append(column)
            tables.append(replace(table, columns=tuple(columns)))
        return replace(chosen, tables=tuple(tables))


class RetryPipeline:
    """S3: S2 plus one retry, only when the first SQL is rejected or fails to execute."""

    def __init__(
        self,
        inner: LinkedSchemaPipeline,
        executor: SqlExecutor,
        model: ModelClient,
        retry_template: str,
        clock: Clock,
    ) -> None:
        self._inner = inner
        self._executor = executor
        self._model = model
        self._retry_template = retry_template
        self._clock = clock

    def _first_error(self, case: Case, sql: str) -> str | None:
        reason = check_sql(sql)
        if reason is not None:
            return _GUARD_MESSAGES.get(reason, f"the SQL was rejected ({reason})")
        return self._executor.execute(case.db_id, sql).error

    def predict(self, case: Case) -> Prediction:
        first = self._inner.predict(case)
        error = self._first_error(case, first.sql)
        if error is None:
            return first
        prompt = render_retry(
            self._retry_template, self._inner.build_prompt(case), first.sql, error
        )
        started = self._clock.now()
        text, usage = self._model.complete(prompt)
        latency = self._clock.now() - started
        return Prediction(
            sql=extract_sql(text),
            raw_text=text,
            usage=Usage(
                first.usage.prompt_tokens + usage.prompt_tokens,
                first.usage.completion_tokens + usage.completion_tokens,
                first.usage.cost_usd + usage.cost_usd,
            ),
            latency_s=first.latency_s + latency,
            attempts=2,
        )


def build_pipeline(
    cfg: SetupConfig,
    model: ModelClient,
    schemas: SchemaProvider,
    executor: SqlExecutor,
    clock: Clock,
) -> Pipeline:
    if cfg.pipeline == "full":
        return FullSchemaPipeline(model, schemas, cfg.template, clock, cfg.use_evidence)
    linked = LinkedSchemaPipeline(model, schemas, cfg.template, clock, cfg.use_evidence)
    if cfg.pipeline == "linked":
        return linked
    if cfg.retry_template is None:
        raise ValueError(f"setup {cfg.id}: pipeline 'linked_retry' needs a retry_template")
    return RetryPipeline(linked, executor, model, cfg.retry_template, clock)
