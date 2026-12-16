from pathlib import Path

from text2sql_evals.core.prompts import extract_sql, render_prompt, render_retry, schema_to_text
from text2sql_evals.core.types import Column, DbSchema, Table

PROMPTS = Path(__file__).resolve().parents[2] / "prompts"


def test_extract_strips_think_and_fence():
    text = "<think>use t</think>\n```sql\nSELECT a FROM t;\n```"
    assert extract_sql(text) == "SELECT a FROM t"


def test_extract_takes_last_fenced_block():
    text = "First try:\n```sql\nSELECT 1\n```\nBetter:\n```sql\nSELECT 2;\n```"
    assert extract_sql(text) == "SELECT 2"


def test_extract_from_prose():
    assert extract_sql("Here you go: SELECT 1;") == "SELECT 1"


def test_extract_with_query_in_plain_fence():
    text = "```\nWITH c AS (SELECT 1) SELECT * FROM c\n```"
    assert extract_sql(text) == "WITH c AS (SELECT 1) SELECT * FROM c"


def test_extract_no_sql_is_empty():
    assert extract_sql("I cannot answer that question.") == ""
    assert extract_sql("") == ""


def test_extract_ignores_sql_inside_think():
    text = "<think>maybe SELECT 99 FROM nowhere</think>\nSELECT 1 FROM t"
    assert extract_sql(text) == "SELECT 1 FROM t"


def test_extract_lone_closing_think_tag():
    assert extract_sql("reasoning with SELECT 7 inside</think>\nSELECT 1;") == "SELECT 1"


def test_extract_unclosed_fence_from_truncated_reply():
    assert extract_sql("```sql\nSELECT a FROM t") == "SELECT a FROM t"


def test_extract_prose_word_with_is_not_a_cte():
    assert extract_sql("A query with a join: SELECT 1 FROM t") == "SELECT 1 FROM t"


def test_extract_keeps_inner_semicolons_strips_trailing():
    assert extract_sql("```sql\nSELECT 'a;b';;\n```") == "SELECT 'a;b'"


def test_render_prompt_without_evidence_has_no_hint():
    out = render_prompt("{schema}\n{evidence_block}Q: {question}", "CREATE TABLE t(a)", "why?", "")
    assert "Hint:" not in out
    assert out == "CREATE TABLE t(a)\nQ: why?"


def test_render_prompt_evidence_appears_once():
    out = render_prompt("{schema}\n{evidence_block}Q: {question}", "S", "why?", "a means b")
    assert out.count("Hint: a means b") == 1
    assert out.count("a means b") == 1


def test_render_prompt_does_not_reinterpret_placeholders_in_values():
    out = render_prompt("{schema}|{question}", "S{question}", "Q", "")
    assert out == "S{question}|Q"


def test_render_retry_fills_all_placeholders():
    template = "{base_prompt}\nSQL: {sql}\nERR: {error}"
    out = render_retry(template, "BASE", "SELECT x", "no such column: x")
    assert out == "BASE\nSQL: SELECT x\nERR: no such column: x"


def test_schema_to_text_lists_ddl_then_samples():
    schema = DbSchema(
        db_id="shop",
        tables=(
            Table(
                name="items",
                ddl="CREATE TABLE items (id INTEGER, name TEXT)",
                columns=(
                    Column("id", "INTEGER", ()),
                    Column("name", "TEXT", ("Blue Pen", "Red Pen")),
                ),
            ),
            Table(name="t2", ddl="CREATE TABLE t2 (x INT)", columns=(Column("x", "INT", ()),)),
        ),
    )
    text = schema_to_text(schema)
    assert "CREATE TABLE items (id INTEGER, name TEXT)" in text
    assert "-- samples: name: Blue Pen, Red Pen" in text
    assert "-- samples: id" not in text
    assert (
        text.index("CREATE TABLE items")
        < text.index("-- samples: name")
        < text.index("CREATE TABLE t2")
    )


def test_shipped_templates_have_their_placeholders():
    base = (PROMPTS / "base.txt").read_text(encoding="utf-8")
    for placeholder in ("{schema}", "{question}", "{evidence_block}"):
        assert base.count(placeholder) == 1
    retry = (PROMPTS / "retry.txt").read_text(encoding="utf-8")
    for placeholder in ("{base_prompt}", "{sql}", "{error}"):
        assert retry.count(placeholder) == 1


def test_extract_ignores_sql_inside_thought_tags():
    # Gemma returns its reasoning inline as <thought>...</thought> before the answer.
    text = "<thought>maybe SELECT 99 FROM nowhere</thought>SELECT 1 FROM t"
    assert extract_sql(text) == "SELECT 1 FROM t"


def test_extract_drops_an_unclosed_thought_block():
    text = "SELECT 2 FROM t\n<thought>should I add LIMIT? SELECT 3"
    assert extract_sql(text) == "SELECT 2 FROM t"


# Replies that hold a finished SQL block, but where stripping the reasoning left no SQL.
# Each used to come back empty and was scored as a guard rejection, not as the model's answer.


def test_extract_recovers_sql_from_a_thought_that_never_closes():
    text = "<thought>Join orders to customers.\n```sql\nSELECT a FROM t;\n```"
    assert extract_sql(text) == "SELECT a FROM t"


def test_extract_recovers_sql_written_only_inside_the_thought():
    text = "<thought>Final query:\n```sql\nSELECT a FROM t\n```</thought>\nDone."
    assert extract_sql(text) == "SELECT a FROM t"


def test_extract_recovers_sql_before_a_stray_closing_tag():
    text = "```sql\nSELECT a FROM t\n```\n</thought>"
    assert extract_sql(text) == "SELECT a FROM t"


def test_extract_one_line_fence_drops_the_backticks():
    assert extract_sql("```sql SELECT a FROM t```") == "SELECT a FROM t"


def test_extract_fallback_ignores_unfenced_sql_in_reasoning():
    # Prose inside the reasoning is a draft, not an answer.
    assert extract_sql("<thought>maybe SELECT 99 FROM nowhere</thought>I am not sure.") == ""


def test_extract_reply_cut_off_inside_reasoning_stays_empty():
    # An unfinished block must stay empty so the runner can label the reply as truncated.
    assert extract_sql("<thought>Draft:\n```sql\nSELECT a FROM") == ""
