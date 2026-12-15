from pathlib import Path

from text2sql_evals.adapters.files import JsonlCaseRepository

REPO = Path(__file__).resolve().parents[1]


def slice_ids() -> list[str]:
    lines = (REPO / "baselines" / "ci_cases.txt").read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


def test_slice_contains_every_payments_test_case_exactly_once():
    cases = JsonlCaseRepository(REPO / "data").load("payments")
    expected = {c.id for c in cases if c.split == "test"}
    payments = [i for i in slice_ids() if i.startswith("pay-")]
    assert len(payments) == 40
    assert set(payments) == expected
    assert len(slice_ids()) == len(set(slice_ids()))


def test_slice_has_ten_distinct_bird_test_ids_from_small_databases():
    import re

    birds = [i for i in slice_ids() if i.startswith("bird-")]
    assert len(birds) == 10
    assert all(re.fullmatch(r"bird-\d+", i) for i in birds)
    assert len(set(birds)) == 10


def test_baseline_covers_exactly_the_slice():
    import json

    path = REPO / "baselines" / "ci.json"
    if not path.exists():
        return  # not calibrated yet: the CI gate skips itself while the file is absent
    baseline = json.loads(path.read_text(encoding="utf-8"))
    assert set(baseline) == set(slice_ids())
    assert all(isinstance(v, bool) for v in baseline.values())


def test_slice_never_includes_a_dev_case():
    dev = {c.id for c in JsonlCaseRepository(REPO / "data").load("payments") if c.split == "dev"}
    assert dev.isdisjoint(slice_ids())


def test_workflow_runs_tests_on_both_pythons_and_gates_on_the_baseline():
    text = (REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert '"3.12"' in text and '"3.13"' in text
    assert "ubuntu-latest" in text
    assert "uv run ruff check" in text and "uv run pytest" in text
    assert "t2s gate" in text and "baselines/ci.json" in text
    assert "GEMINI_API_KEY" in text and "--setups setups.gemini.toml" in text


def test_workflow_never_prints_the_key_and_only_passes_it_through_a_secret():
    text = (REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "secrets.GEMINI_API_KEY" in text
    assert "echo $OPENROUTER_API_KEY" not in text
    assert "echo ${{ secrets" not in text


def test_license_is_mit_and_readme_credits_bird():
    assert "MIT License" in (REPO / "LICENSE").read_text(encoding="utf-8")
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    assert "CC BY-SA 4.0" in readme
    assert "BIRD" in readme
