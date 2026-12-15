import json
import random
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from text2sql_evals.adapters.files import FileRunStore, JsonlCaseRepository, write_cases_jsonl
from text2sql_evals.app.config import SetupConfig, load_setups
from text2sql_evals.core.splits import assign_splits
from text2sql_evals.core.types import Case, Outcome, RunSummary
from text2sql_evals.ports import CaseRepository, RunStore

REPO = Path(__file__).resolve().parents[1]


def make_cases(counts: dict[str, int], set_name: str = "bird") -> list[Case]:
    cases = []
    for difficulty, n in counts.items():
        for i in range(n):
            cases.append(
                Case(
                    id=f"{set_name}-{difficulty[:3]}-{i:03d}", set=set_name, db_id="db",
                    question=f"q {difficulty} {i}", evidence="", gold_sql="SELECT 1",
                    difficulty=difficulty, split="test", reviewed=True,
                )
            )
    return cases


def dev_ids(cases):
    return {c.id for c in cases if c.split == "dev"}


def make_outcome(case_id="c1", **over):
    base = dict(
        case_id=case_id, difficulty="simple", predicted_sql="SELECT 1", correct=True, valid=True,
        error=None, failure=None, latency_s=0.5, prompt_tokens=10, completion_tokens=2,
        cost_usd=0.001, attempts=1, gold_invalid=False,
    )
    base.update(over)
    return Outcome(**base)


# ---- assign_splits -------------------------------------------------------------------------

def test_assign_splits_stratified_on_bird_shape():
    cases = make_cases({"simple": 300, "moderate": 150, "challenging": 50})
    out = assign_splits(cases, dev_total=100, seed=7)
    dev = [c for c in out if c.split == "dev"]
    assert len(dev) == 100
    assert Counter(c.difficulty for c in dev) == {"simple": 60, "moderate": 30, "challenging": 10}
    assert {c.split for c in out} == {"dev", "test"}


def test_assign_splits_is_deterministic_and_seed_sensitive():
    cases = make_cases({"simple": 300, "moderate": 150, "challenging": 50})
    first = dev_ids(assign_splits(cases, 100, 7))
    assert first == dev_ids(assign_splits(cases, 100, 7))
    assert first != dev_ids(assign_splits(cases, 100, 8))


def test_assign_splits_ignores_input_order_and_keeps_it_in_output():
    cases = make_cases({"simple": 30, "moderate": 15, "challenging": 5})
    shuffled = cases[:]
    random.Random(1).shuffle(shuffled)
    assert dev_ids(assign_splits(cases, 10, 7)) == dev_ids(assign_splits(shuffled, 10, 7))
    assert [c.id for c in assign_splits(shuffled, 10, 7)] == [c.id for c in shuffled]


def test_assign_splits_payments_shape():
    cases = make_cases({"simple": 15, "moderate": 20, "challenging": 15}, "payments")
    out = assign_splits(cases, dev_total=10, seed=7)
    assert len(dev_ids(out)) == 10
    assert Counter(c.difficulty for c in out if c.split == "dev") == {
        "simple": 3, "moderate": 4, "challenging": 3,
    }


def test_assign_splits_largest_remainder_hits_the_total_exactly():
    cases = make_cases({"a": 7, "b": 7, "c": 6})
    assert len(dev_ids(assign_splits(cases, 10, 7))) == 10


def test_assign_splits_overwrites_stale_split_labels():
    cases = [replace(c, split="dev") for c in make_cases({"simple": 10})]
    assert len(dev_ids(assign_splits(cases, 3, 7))) == 3


def test_assign_splits_rejects_impossible_dev_total():
    with pytest.raises(ValueError):
        assign_splits(make_cases({"simple": 3}), dev_total=5, seed=7)


# ---- file stores -----------------------------------------------------------------------------

def test_case_repository_roundtrip(tmp_path):
    cases = make_cases({"simple": 2, "moderate": 1})
    cases = [replace(cases[0], question="Quelle est la somme? \u00e9\u00e8 \"q\"")] + cases[1:]
    write_cases_jsonl(tmp_path / "bird" / "cases.jsonl", cases)
    repo = JsonlCaseRepository(tmp_path)
    assert isinstance(repo, CaseRepository)
    assert repo.load("bird") == cases


def test_case_repository_missing_file_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="bird"):
        JsonlCaseRepository(tmp_path).load("bird")


def test_run_store_roundtrips_outcomes_and_resumes(tmp_path):
    run_dir = tmp_path / "runs" / "r1"
    store = FileRunStore(run_dir)
    assert isinstance(store, RunStore)
    assert store.completed_ids() == set()
    a, b = make_outcome("a"), make_outcome("b", correct=False, failure="wrong_join", error="x")
    store.append(a)
    store.append(b)
    reopened = FileRunStore(run_dir)
    assert reopened.completed_ids() == {"a", "b"}
    assert reopened.load_outcomes() == [a, b]


def test_run_store_skips_a_truncated_last_line(tmp_path):
    store = FileRunStore(tmp_path / "r")
    store.append(make_outcome("a"))
    with (tmp_path / "r" / "results.jsonl").open("a", encoding="utf-8") as fh:
        fh.write('{"case_id": "b", "diffi')
    assert FileRunStore(tmp_path / "r").completed_ids() == {"a"}


def test_run_store_writes_config_and_summary(tmp_path):
    store = FileRunStore(tmp_path / "r")
    store.write_config({"setup": "S1", "model": "m"})
    summary = RunSummary(
        n_scored=2, n_gold_invalid=0, n_unreviewed=0, accuracy=0.5, ci_low=0.1, ci_high=0.9,
        valid_rate=1.0, by_difficulty={"simple": 0.5}, p50_latency_s=1.0, p95_latency_s=2.0,
        total_cost_usd=0.1, cost_per_100_usd=5.0, prompt_tokens=10, completion_tokens=5,
        failures={"wrong_join": 1},
    )
    store.write_summary(summary)
    assert json.loads((tmp_path / "r" / "config.json").read_text("utf-8")) == {
        "setup": "S1", "model": "m",
    }
    written = json.loads((tmp_path / "r" / "summary.json").read_text("utf-8"))
    assert written["accuracy"] == 0.5
    assert written["failures"] == {"wrong_join": 1}


# ---- setups config ---------------------------------------------------------------------------

SAMPLE_TOML = """
[S1]
model = "vendor/small"
base_url = "https://example.test/v1"
api_key_env = "SOME_KEY"
pipeline = "full"
template = "t.txt"
price_in_per_m = 0.1
price_out_per_m = 0.2

[S3]
model = "vendor/small"
base_url = "https://example.test/v1"
api_key_env = "SOME_KEY"
pipeline = "linked_retry"
template = "t.txt"
retry_template = "r.txt"
price_in_per_m = 0.1
price_out_per_m = 0.2
use_evidence = false
extra_body = { reasoning = { enabled = false } }
"""


def write_setups(tmp_path, toml=SAMPLE_TOML):
    (tmp_path / "t.txt").write_text("BASE {schema}", encoding="utf-8")
    (tmp_path / "r.txt").write_text("RETRY {base_prompt}", encoding="utf-8")
    path = tmp_path / "setups.toml"
    path.write_text(toml, encoding="utf-8")
    return path


def test_load_setups_parses_and_reads_templates(tmp_path):
    setups = load_setups(write_setups(tmp_path))
    assert set(setups) == {"S1", "S3"}
    s1 = setups["S1"]
    assert isinstance(s1, SetupConfig)
    assert (s1.id, s1.model, s1.pipeline) == ("S1", "vendor/small", "full")
    assert s1.template == "BASE {schema}"
    assert s1.retry_template is None
    assert s1.use_evidence is True
    assert s1.extra_body == {}
    s3 = setups["S3"]
    assert s3.pipeline == "linked_retry"
    assert s3.retry_template == "RETRY {base_prompt}"
    assert s3.use_evidence is False
    assert s3.extra_body == {"reasoning": {"enabled": False}}
    assert s3.price_in_per_m == 0.1


def test_load_setups_rejects_unknown_pipeline(tmp_path):
    bad = SAMPLE_TOML.replace('pipeline = "full"', 'pipeline = "magic"')
    with pytest.raises(ValueError, match=r"S1.*pipeline.*magic"):
        load_setups(write_setups(tmp_path, bad))


def test_load_setups_requires_retry_template_for_retry_pipeline(tmp_path):
    bad = SAMPLE_TOML.replace('retry_template = "r.txt"\n', "")
    with pytest.raises(ValueError, match=r"S3.*retry_template"):
        load_setups(write_setups(tmp_path, bad))


def test_load_setups_names_a_missing_field(tmp_path):
    bad = SAMPLE_TOML.replace('model = "vendor/small"\n', "", 1)
    with pytest.raises(ValueError, match=r"S1.*model"):
        load_setups(write_setups(tmp_path, bad))


def test_shipped_setups_match_the_spec_and_the_budget():
    setups = load_setups(REPO / "setups.toml")
    assert list(setups) == ["S1", "S2", "S3", "S4"]
    assert [s.pipeline for s in setups.values()] == ["full", "linked", "linked_retry", "full"]
    assert setups["S1"].model == setups["S2"].model == setups["S3"].model
    assert setups["S4"].model != setups["S1"].model
    assert all(s.api_key_env == "OPENROUTER_API_KEY" for s in setups.values())
    assert all(s.base_url == "https://openrouter.ai/api/v1" for s in setups.values())
    assert setups["S3"].retry_template
    # Global constraint: all four setups over 550 cases at ~3k prompt + 200 output tokens < $5.
    total = sum(
        550 * (3000 * s.price_in_per_m + 200 * s.price_out_per_m) / 1e6 for s in setups.values()
    )
    assert total < 5.0


def test_max_tokens_defaults_to_1024_and_can_be_set_per_setup(tmp_path):
    toml = SAMPLE_TOML.replace('use_evidence = false', 'use_evidence = false\nmax_tokens = 8192')
    setups = load_setups(write_setups(tmp_path, toml))
    assert setups["S1"].max_tokens == 1024
    assert setups["S3"].max_tokens == 8192
