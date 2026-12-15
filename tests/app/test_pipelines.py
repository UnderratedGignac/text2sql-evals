from text2sql_evals.app.config import SetupConfig
from text2sql_evals.app.linking import extract_terms, select_schema
from text2sql_evals.app.pipelines import (
    FullSchemaPipeline,
    LinkedSchemaPipeline,
    RetryPipeline,
    build_pipeline,
)
from text2sql_evals.core.types import Case, Column, DbSchema, ExecResult, Table, Usage


def table(name, *columns, extra_ddl=""):
    cols = ", ".join(f"{c} {t}" for c, t in columns)
    ddl = f"CREATE TABLE {name} ({cols}{extra_ddl})"
    return Table(name, ddl, tuple(Column(c, t, ()) for c, t in columns))


PAYMENTS = table(
    "payments", ("id", "INTEGER"), ("merchant_id", "INTEGER"), ("amount", "REAL"),
    ("status", "TEXT"), extra_ddl=", FOREIGN KEY (merchant_id) REFERENCES merchants(id)",
)
MERCHANTS = table("merchants", ("id", "INTEGER"), ("name", "TEXT"), ("category", "TEXT"))
PROVIDERS = table("providers", ("id", "INTEGER"), ("name", "TEXT"), ("country", "TEXT"))
CLAIMS = table(
    "claims", ("id", "INTEGER"), ("provider_id", "INTEGER"), ("billed", "REAL"),
    extra_ddl=", FOREIGN KEY (provider_id) REFERENCES providers(id)",
)
SCHEMA = DbSchema("pay", (PAYMENTS, MERCHANTS, PROVIDERS, CLAIMS))


def make_case(question="total payments per merchant", evidence="", db_id="pay"):
    return Case(
        id="c1", set="payments", db_id=db_id, question=question, evidence=evidence,
        gold_sql="SELECT 1", difficulty="simple", split="test", reviewed=True,
    )


class FakeSchemas:
    def __init__(self, schema=SCHEMA, values=None):
        self._schema = schema
        self._values = values or {}
        self.find_calls = []

    def schema(self, db_id):
        return self._schema

    def find_values(self, db_id, tables, terms, limit=3):
        self.find_calls.append((list(tables), list(terms)))
        return self._values


class ScriptedModel:
    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def complete(self, prompt):
        self.prompts.append(prompt)
        return self.replies.pop(0), Usage(100, 20, 0.001)


class FakeClock:
    """Each reading advances by ``step`` seconds, so one model call measures exactly one step."""

    def __init__(self, step=0.5):
        self._t = 0.0
        self._step = step

    def now(self):
        self._t += self._step
        return self._t


class FakeExecutor:
    def __init__(self, results):
        self._results = results  # sql -> ExecResult
        self.calls = []

    def execute(self, db_id, sql):
        self.calls.append(sql)
        return self._results.get(sql, ExecResult(rows=[(1,)], error=None))


TEMPLATE = "SCHEMA:\n{schema}\n{evidence_block}Q: {question}"
RETRY_TEMPLATE = "{base_prompt}\nPREVIOUS: {sql}\nERROR: {error}"


# ---- linking ---------------------------------------------------------------------------------

def test_select_schema_keeps_payments_and_drops_providers():
    chosen = select_schema(SCHEMA, "total payments per merchant", "")
    names = [t.name for t in chosen.tables]
    assert "payments" in names
    assert "providers" not in names
    assert "claims" not in names


def test_select_schema_keeps_all_columns_of_chosen_tables():
    chosen = select_schema(SCHEMA, "total payments per merchant", "")
    kept = next(t for t in chosen.tables if t.name == "payments")
    assert kept == PAYMENTS


def test_select_schema_uses_evidence_tokens():
    chosen = select_schema(
        SCHEMA, "How much was billed?", "billed refers to claims.billed", max_tables=1
    )
    assert [t.name for t in chosen.tables] == ["claims"]


def test_select_schema_pulls_in_foreign_key_neighbours():
    chosen = select_schema(SCHEMA, "claims billed above 100", "")
    assert {t.name for t in chosen.tables} == {"claims", "providers"}


def test_select_schema_returns_everything_when_nothing_matches():
    assert select_schema(SCHEMA, "xyzzy plugh", "") == SCHEMA


def test_select_schema_respects_max_tables():
    chosen = select_schema(SCHEMA, "payments merchants providers claims", "", max_tables=2)
    assert len(chosen.tables) == 2


def test_select_schema_is_deterministic():
    first = select_schema(SCHEMA, "payments claims", "")
    assert first == select_schema(SCHEMA, "payments claims", "")


def test_extract_terms_puts_quoted_phrases_first_and_caps_the_count():
    terms = extract_terms("Which payments came from 'Acme Corp' in Lebanon?", "status = 'S'", 4)
    assert terms[0] == "Acme Corp"
    assert len(terms) <= 4
    assert len(set(terms)) == len(terms)
    assert all(len(t) >= 3 for t in terms)


# ---- S1 / S4 ---------------------------------------------------------------------------------

def test_full_pipeline_prompt_has_every_table_ddl_and_the_evidence():
    model = ScriptedModel(["```sql\nSELECT 1;\n```"])
    pipe = FullSchemaPipeline(model, FakeSchemas(), TEMPLATE, FakeClock(), use_evidence=True)
    prediction = pipe.predict(make_case(evidence="amount is in cents"))
    prompt = model.prompts[0]
    for t in SCHEMA.tables:
        assert t.ddl in prompt
    assert "Hint: amount is in cents" in prompt
    assert prediction.sql == "SELECT 1"
    assert prediction.attempts == 1
    assert prediction.usage == Usage(100, 20, 0.001)


def test_full_pipeline_omits_evidence_when_disabled():
    model = ScriptedModel(["SELECT 1"])
    pipe = FullSchemaPipeline(model, FakeSchemas(), TEMPLATE, FakeClock(), use_evidence=False)
    pipe.predict(make_case(evidence="amount is in cents"))
    assert "amount is in cents" not in model.prompts[0]
    assert "Hint:" not in model.prompts[0]


def test_latency_is_measured_with_the_clock_around_the_model_call():
    model = ScriptedModel(["SELECT 1"])
    pipe = FullSchemaPipeline(model, FakeSchemas(), TEMPLATE, FakeClock(step=0.5), True)
    assert pipe.predict(make_case()).latency_s == 0.5


# ---- S2 --------------------------------------------------------------------------------------

def test_linked_pipeline_prompt_has_only_selected_tables_and_matched_values():
    schemas = FakeSchemas(values={("merchants", "name"): ["Acme Corp"]})
    model = ScriptedModel(["SELECT 1"])
    pipe = LinkedSchemaPipeline(model, schemas, TEMPLATE, FakeClock(), use_evidence=True)
    pipe.predict(make_case("total payments per merchant named Acme"))
    prompt = model.prompts[0]
    assert PAYMENTS.ddl in prompt
    assert PROVIDERS.ddl not in prompt
    assert CLAIMS.ddl not in prompt
    assert "-- samples: name: Acme Corp" in prompt
    searched_tables, _ = schemas.find_calls[0]
    assert "providers" not in searched_tables
    assert "payments" in searched_tables


# ---- S3 --------------------------------------------------------------------------------------

def retry_pipeline(model, executor, clock=None):
    clock = clock or FakeClock(0.5)
    inner = LinkedSchemaPipeline(model, FakeSchemas(), TEMPLATE, clock, use_evidence=True)
    return RetryPipeline(inner, executor, model, RETRY_TEMPLATE, clock)


def test_retry_calls_the_model_twice_when_the_first_sql_errors():
    model = ScriptedModel(["SELECT nope FROM payments", "SELECT amount FROM payments"])
    executor = FakeExecutor({"SELECT nope FROM payments": ExecResult(None, "no such column: nope")})
    prediction = retry_pipeline(model, executor).predict(make_case())
    assert len(model.prompts) == 2
    assert "no such column: nope" in model.prompts[1]
    assert "SELECT nope FROM payments" in model.prompts[1]
    assert prediction.sql == "SELECT amount FROM payments"
    assert prediction.attempts == 2
    assert prediction.usage == Usage(200, 40, 0.002)
    assert prediction.latency_s == 1.0


def test_retry_calls_the_model_once_when_the_first_sql_executes():
    model = ScriptedModel(["SELECT amount FROM payments"])
    prediction = retry_pipeline(model, FakeExecutor({})).predict(make_case())
    assert len(model.prompts) == 1
    assert prediction.attempts == 1
    assert prediction.latency_s == 0.5


def test_retry_happens_at_most_once():
    model = ScriptedModel(["SELECT a FROM x", "SELECT b FROM y", "SELECT c FROM z"])
    executor = FakeExecutor(
        {s: ExecResult(None, "no such table") for s in ("SELECT a FROM x", "SELECT b FROM y")}
    )
    prediction = retry_pipeline(model, executor).predict(make_case())
    assert len(model.prompts) == 2
    assert prediction.sql == "SELECT b FROM y"


def test_retry_on_guard_rejection_never_executes_the_rejected_sql():
    model = ScriptedModel(["```sql\nDELETE FROM payments\n```", "SELECT amount FROM payments"])
    executor = FakeExecutor({})
    prediction = retry_pipeline(model, executor).predict(make_case())
    assert "DELETE FROM payments" not in executor.calls
    assert len(model.prompts) == 2
    assert "only SELECT queries are allowed" in model.prompts[1]
    assert "DELETE FROM payments" in model.prompts[1]
    assert prediction.attempts == 2


def test_retry_when_the_reply_has_no_sql_at_all():
    model = ScriptedModel(["I am not sure.", "SELECT amount FROM payments"])
    prediction = retry_pipeline(model, FakeExecutor({})).predict(make_case())
    assert len(model.prompts) == 2
    assert prediction.sql == "SELECT amount FROM payments"


def test_retry_does_not_retry_a_wrong_result_it_cannot_see():
    model = ScriptedModel(["SELECT 42"])
    prediction = retry_pipeline(model, FakeExecutor({})).predict(make_case())
    assert len(model.prompts) == 1
    assert prediction.attempts == 1


# ---- build_pipeline --------------------------------------------------------------------------

def make_cfg(pipeline):
    return SetupConfig(
        id="X", model="m", base_url="u", api_key_env="K", pipeline=pipeline, template=TEMPLATE,
        retry_template=RETRY_TEMPLATE if pipeline == "linked_retry" else None,
        price_in_per_m=0.0, price_out_per_m=0.0,
    )


def test_build_pipeline_dispatches_on_the_setup():
    args = (ScriptedModel([]), FakeSchemas(), FakeExecutor({}), FakeClock())
    assert isinstance(build_pipeline(make_cfg("full"), *args), FullSchemaPipeline)
    assert isinstance(build_pipeline(make_cfg("linked"), *args), LinkedSchemaPipeline)
    assert isinstance(build_pipeline(make_cfg("linked_retry"), *args), RetryPipeline)
