"""Deterministic keyword schema linking: tables are pruned, columns are not (recall stays high)."""

from __future__ import annotations

import re
from dataclasses import replace

from text2sql_evals.core.types import DbSchema

_STOPWORDS = frozenset(
    """a about above after all also an and any are as at be been before between both but by can
    did do does each for from had has have how if in into is it its list me more most name names
    not number of on one only or other our per show than that the their them then there these
    they this those to total under up was were what when where which who whom whose why will with
    would you your give tell find get many much list""".split()
)
_REFERENCES = re.compile(r"REFERENCES\s+[\"`\[]?(\w+)", re.IGNORECASE)
_QUOTED = re.compile(r"""(?<!\w)'([^']+)'(?!\w)|(?<!\w)"([^"]+)"(?!\w)""")


def _stem(word: str) -> str:
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        return word[:-1]
    return word


def _split(text: str) -> list[str]:
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    return re.findall(r"[a-z0-9]+", spaced.lower())


def _tokens(text: str) -> list[str]:
    return [w for w in _split(text) if len(w) >= 3 and w not in _STOPWORDS]


def _name_words(name: str) -> set[str]:
    return {_stem(w) for w in _split(name)}


def select_schema(
    schema: DbSchema, question: str, evidence: str, max_tables: int = 6
) -> DbSchema:
    """Keep the ``max_tables`` best-matching tables with all columns; all tables if none match."""
    tokens = {_stem(t) for t in _tokens(question) + _tokens(evidence)}
    scores = []
    for index, table in enumerate(schema.tables):
        table_words = _name_words(table.name)
        column_words = set().union(*(_name_words(c.name) for c in table.columns))
        score = 2 * len(tokens & table_words) + len(tokens & (column_words - table_words))
        if score > 0:
            scores.append((-score, index))
    if not scores:
        return schema

    chosen = {index for _, index in sorted(scores)[:max_tables]}
    by_name = {t.name.lower(): i for i, t in enumerate(schema.tables)}
    # Pull in foreign-key neighbours (join tables the question never names) while there is room.
    for index in sorted(chosen):
        if len(chosen) >= max_tables:
            break
        table = schema.tables[index]
        referenced = {n.lower() for n in _REFERENCES.findall(table.ddl)}
        linked = {by_name[n] for n in referenced if n in by_name}
        linked |= {
            i
            for i, other in enumerate(schema.tables)
            if any(n.lower() == table.name.lower() for n in _REFERENCES.findall(other.ddl))
        }
        for neighbour in sorted(linked - chosen):
            if len(chosen) < max_tables:
                chosen.add(neighbour)
    return replace(schema, tables=tuple(schema.tables[i] for i in sorted(chosen)))


def extract_terms(question: str, evidence: str, max_terms: int = 8) -> list[str]:
    """Candidate cell values to look up: quoted phrases, then proper nouns, then long words."""
    terms: list[str] = []

    def add(term: str) -> None:
        term = term.strip()
        if len(term) >= 3 and term.lower() not in {t.lower() for t in terms}:
            terms.append(term)

    for text in (question, evidence):
        for single, double in _QUOTED.findall(text):
            add(single or double)
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9'-]*", question)
    for word in words[1:]:
        if word[0].isupper() and word.lower() not in _STOPWORDS:
            add(word)
    plain = {t for t in _tokens(question) + _tokens(evidence)}
    for token in sorted(plain, key=lambda t: (-len(t), t)):
        add(token)
    return terms[:max_terms]
