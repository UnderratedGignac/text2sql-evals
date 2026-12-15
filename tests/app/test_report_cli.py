import json
import shutil
from pathlib import Path

import pytest

from text2sql_evals.adapters.clock import SystemClock
from text2sql_evals.adapters.files import FileRunStore, write_cases_jsonl
from text2sql_evals.app.report import check_regression, render_compare, render_report
from text2sql_evals.cli import Deps, main
from text2sql_evals.core.metrics import summarize
from text2sql_evals.core.types import Case, Outcome, Usage
from text2sql_evals.ports import Clock

SECRET = "sk-test-SECRET-do-not-leak"


def make_case(
    case_id,
    difficulty="simple",
    question=None,
    gold="SELECT id FROM items WHERE id <= 2",
    reviewed=True,
    set_name="payments",
):
    return Case(
        id=case_id,
        set=set_name,
        db_id="payments",
        question=question or f"question {case_id}",
        evidence="",
        gold_sql=gold,
        difficulty=difficulty,
        split="test",
        reviewed=reviewed,
    )


def make_outcome(
    case_id,
    correct=True,
    failure=None,
    difficulty="simple",
    sql="SELECT 1",
    gold_invalid=False,
    cost=0.001,
    latency=1.0,
):
    return Outcome(
        case_id=case_id,
        difficulty=difficulty,
        predicted_sql=sql,
        correct=correct,
        valid=True,
        error=None,
        failure=failure,
        latency_s=latency,
        prompt_tokens=10,
        completion_tokens=2,
        cost_usd=cost,
        attempts=1,
        gold_invalid=gold_invalid,
    )


def make_run(setup="S1", set_name="payments"):
    cases = [
        make_case("c1", "simple"),
        make_case("c2", "moderate", reviewed=False),
        make_case("c3", "challenging"),
        make_case("c4", "simple"),
        make_case("c5", "simple"),
    ]
    outcomes = [
        make_outcome("c1"),
        make_outcome("c2", False, "wrong_join", "moderate", "SELECT wrong2"),
        make_outcome("c3", False, "wrong_filter", "challenging", "SELECT wrong3"),
        make_outcome("c4", False, "wrong_table", "simple", "SELECT wrong4"),
        make_outcome("c5", gold_invalid=True),
    ]
    summary = summarize(outcomes, n_unreviewed=1)
    return (setup, set_name, summary, outcomes, cases)


# ---- report -------------------------------------------------------------------------------


def test_report_has_the_table_header_and_the_confidence_sentence():
    report = render_report([make_run("S1"), make_run("S2", "bird")])
    assert (
        "| Setup | Set | Accuracy (95% CI) | Simple | Moderate | Challenging | Valid SQL | "
        "p50 / p95 latency | Cost /100 q | Total cost |"
    ) in report
    assert "Differences inside the confidence intervals are not claims." in report
    assert "| S1 | payments |" in report
    assert "| S2 | bird |" in report


def test_report_formats_accuracy_with_its_interval():
    report = render_report([make_run()])
    assert "25.0%" in report  # 1 of 4 scored
    assert "[" in report and "]" in report


def test_report_lists_failure_categories_and_examples():
    report = render_report([make_run()])
    for category in ("wrong_join", "wrong_filter", "wrong_table"):
        assert category in report
    assert "question c3" in report
    assert "SELECT wrong3" in report
    assert "SELECT id FROM items WHERE id <= 2" in report  # the gold


def test_report_shows_at_most_five_examples():
    cases = [make_case(f"c{i}") for i in range(12)]
    outcomes = [make_outcome(f"c{i}", False, "other", sql=f"SELECT bad{i}") for i in range(12)]
    run = ("S1", "payments", summarize(outcomes), outcomes, cases)
    report = render_report([run])
    assert sum(f"SELECT bad{i}" in report for i in range(12)) == 5


def test_report_states_unreviewed_and_gold_invalid_counts():
    report = render_report([make_run()])
    assert "Unreviewed cases: 1" in report
    assert "Gold-invalid cases excluded: 1 (c5)" in report


def test_report_says_failure_labels_are_heuristic():
    assert "heuristic" in render_report([make_run()]).lower()


# ---- compare and regression ---------------------------------------------------------------


def test_compare_reports_delta_regressions_and_fixes():
    a = [
        make_outcome("c1"),
        make_outcome("c2"),
        make_outcome("c3", False, "other"),
        make_outcome("c4", False, "other"),
    ]
    b = [
        make_outcome("c1"),
        make_outcome("c2", False, "other"),
        make_outcome("c3"),
        make_outcome("c4", False, "other"),
    ]
    text = render_compare(a, b)
    assert "Regressed (correct -> wrong): c2" in text
    assert "Fixed (wrong -> correct): c3" in text
    assert "0.0 points" in text or "+0.0" in text


def test_compare_only_counts_cases_scored_in_both_runs():
    a = [make_outcome("c1"), make_outcome("c2")]
    b = [make_outcome("c1")]
    assert "Compared on 1 common" in render_compare(a, b)


def test_check_regression_returns_ids_that_flipped_to_wrong():
    baseline = {"c1": True, "c2": True, "c3": True, "c4": True, "c5": False}
    current = [
        make_outcome("c1"),
        make_outcome("c2", False, "other"),
        make_outcome("c3", False, "other"),
        make_outcome("c4", False, "other"),
        make_outcome("c5", False, "other"),
    ]
    assert check_regression(baseline, current) == ["c2", "c3", "c4"]


def test_check_regression_ignores_cases_that_were_wrong_in_the_baseline():
    baseline = {"c1": False}
    assert check_regression(baseline, [make_outcome("c1", False, "other")]) == []


def test_check_regression_counts_a_case_that_did_not_run():
    assert check_regression({"c1": True}, []) == ["c1"]


# ---- CLI ---------------------------------------------------------------------------------


class FakeModel:
    def __init__(self, reply="```sql\nSELECT id FROM items WHERE id <= 2\n```"):
        self.reply = reply
        self.prompts = []

    def complete(self, prompt):
        self.prompts.append(prompt)
        return self.reply, Usage(10, 5, 0.002)


@pytest.fixture
def workspace(tmp_path, shop_path, monkeypatch):
    """A data root with a payments set over the fixture database, plus a setups file."""
    monkeypatch.setenv("T2S_FAKE_KEY", SECRET)
    data = tmp_path / "data"
    (data / "payments").mkdir(parents=True)
    shutil.copy(shop_path, data / "payments" / "payments.sqlite")
    cases = [
        make_case("pay-001"),
        make_case("pay-002"),
        make_case("pay-003", "moderate", gold="SELECT id FROM items WHERE id <= 3"),
        make_case("pay-004", "challenging", gold="SELECT id FROM items WHERE id <= 4"),
    ]
    write_cases_jsonl(data / "payments" / "cases.jsonl", cases)
    (tmp_path / "t.txt").write_text("{schema}\n{evidence_block}Q: {question}\n", encoding="utf-8")
    (tmp_path / "setups.toml").write_text(
        '[S1]\nmodel = "fake/model"\nbase_url = "https://example.test/v1"\n'
        'api_key_env = "T2S_FAKE_KEY"\npipeline = "full"\ntemplate = "t.txt"\n'
        "price_in_per_m = 0.1\nprice_out_per_m = 0.2\n",
        encoding="utf-8",
    )
    return tmp_path


def run_cli(workspace, *args, model=None):
    deps = Deps(model_factory=lambda cfg: model or FakeModel())
    return main(
        [
            "run",
            "--setup",
            "S1",
            "--set",
            "payments",
            "--setups",
            str(workspace / "setups.toml"),
            "--data-root",
            str(workspace / "data"),
            *args,
        ],
        deps=deps,
    )


def test_run_writes_the_three_run_files_without_leaking_any_secret(workspace):
    run_dir = workspace / "out" / "r1"
    code = run_cli(workspace, "--split", "test", "--run-dir", str(run_dir), "--no-cache")
    assert code == 0
    for name in ("config.json", "results.jsonl", "summary.json"):
        assert (run_dir / name).exists(), name
    config_text = (run_dir / "config.json").read_text(encoding="utf-8")
    assert "sk-" not in config_text
    assert SECRET not in config_text
    config = json.loads(config_text)
    for key in (
        "setup",
        "model",
        "set",
        "split",
        "template_sha256",
        "cases_sha256",
        "git_commit",
        "harness_version",
        "started_at_utc",
    ):
        assert key in config, key
    assert config["setup"] == "S1"
    assert config["model"] == "fake/model"
    assert len(config["template_sha256"]) == 64
    assert len(config["cases_sha256"]) == 64
    results = [
        json.loads(line) for line in (run_dir / "results.jsonl").read_text("utf-8").splitlines()
    ]
    assert len(results) == 4
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["n_scored"] == 4
    assert summary["accuracy"] == pytest.approx(0.5)  # pay-003 and pay-004's gold differ


def test_run_resumes_instead_of_repeating_finished_cases(workspace):
    run_dir = str(workspace / "out" / "r1")
    first = FakeModel()
    run_cli(workspace, "--split", "test", "--run-dir", run_dir, "--no-cache", model=first)
    second = FakeModel()
    assert (
        run_cli(workspace, "--split", "test", "--run-dir", run_dir, "--no-cache", model=second) == 0
    )
    assert len(first.prompts) == 4
    assert second.prompts == []


def test_run_limit_and_ids_file(workspace):
    limited = workspace / "out" / "limited"
    run_cli(workspace, "--split", "test", "--limit", "2", "--run-dir", str(limited), "--no-cache")
    assert len((limited / "results.jsonl").read_text("utf-8").splitlines()) == 2

    ids = workspace / "ids.txt"
    ids.write_text("pay-004\n# a comment\npay-002\n", encoding="utf-8")
    sliced = workspace / "out" / "sliced"
    run_cli(
        workspace, "--split", "test", "--ids-file", str(ids), "--run-dir", str(sliced), "--no-cache"
    )
    done = {
        json.loads(line)["case_id"]
        for line in (sliced / "results.jsonl").read_text("utf-8").splitlines()
    }
    assert done == {"pay-002", "pay-004"}


def test_run_requires_an_explicit_split(workspace):
    with pytest.raises(SystemExit) as info:
        run_cli(workspace, "--run-dir", str(workspace / "out" / "x"))
    assert info.value.code == 2


def test_run_with_a_missing_key_fails_fast_naming_the_variable(workspace, monkeypatch, capsys):
    monkeypatch.delenv("T2S_FAKE_KEY")
    run_dir = workspace / "out" / "nokey"
    code = main(
        [
            "run",
            "--setup",
            "S1",
            "--set",
            "payments",
            "--split",
            "test",
            "--no-cache",
            "--setups",
            str(workspace / "setups.toml"),
            "--data-root",
            str(workspace / "data"),
            "--run-dir",
            str(run_dir),
        ],
    )
    assert code == 2
    err = capsys.readouterr().err
    assert "T2S_FAKE_KEY" in err
    assert not (run_dir / "results.jsonl").exists()


def test_run_with_an_unknown_setup_lists_the_known_ones(workspace, capsys):
    code = main(
        [
            "run",
            "--setup",
            "S9",
            "--set",
            "payments",
            "--split",
            "test",
            "--setups",
            str(workspace / "setups.toml"),
            "--data-root",
            str(workspace / "data"),
        ],
        deps=Deps(model_factory=lambda cfg: FakeModel()),
    )
    assert code == 2
    assert "S1" in capsys.readouterr().err


def test_run_with_a_missing_database_says_how_to_build_it(workspace, capsys):
    (workspace / "data" / "payments" / "payments.sqlite").unlink()
    code = run_cli(
        workspace, "--split", "test", "--run-dir", str(workspace / "out" / "y"), "--no-cache"
    )
    assert code == 2
    assert "build-payments-db" in capsys.readouterr().err


def test_report_compare_gate_and_export_commands(workspace, capsys, tmp_path):
    run_a, run_b = workspace / "out" / "a", workspace / "out" / "b"
    run_cli(workspace, "--split", "test", "--run-dir", str(run_a), "--no-cache")
    run_cli(
        workspace,
        "--split",
        "test",
        "--run-dir",
        str(run_b),
        "--no-cache",
        model=FakeModel("```sql\nSELECT id FROM items\n```"),
    )
    capsys.readouterr()

    data = str(workspace / "data")
    assert main(["report", str(run_a), str(run_b), "--data-root", data]) == 0
    out = capsys.readouterr().out
    assert "| Setup | Set | Accuracy (95% CI)" in out
    assert "S1" in out

    assert main(["compare", str(run_a), str(run_b)]) == 0
    assert "Regressed" in capsys.readouterr().out

    baseline = workspace / "baseline.json"
    baseline.write_text(json.dumps({"pay-001": True, "pay-002": True}), encoding="utf-8")
    assert main(["gate", str(run_a), "--baseline", str(baseline)]) == 0
    assert main(["gate", str(run_b), "--baseline", str(baseline)]) == 0  # 2 regressions: allowed
    baseline.write_text(
        json.dumps({"pay-001": True, "pay-002": True, "pay-003": True, "pay-004": True}),
        encoding="utf-8",
    )
    # run_a has pay-003/pay-004 wrong, so those are "regressions" against this baseline
    assert main(["gate", str(run_a), "--baseline", str(baseline)]) == 0
    assert main(["gate", str(run_b), "--baseline", str(baseline)]) == 1


def test_gate_exits_1_for_three_regressions_and_0_for_two(tmp_path, capsys):
    def write_run(name, flips):
        store = FileRunStore(tmp_path / name)
        for i in range(1, 6):
            store.append(
                make_outcome(
                    f"c{i}", correct=i not in flips, failure=None if i not in flips else "other"
                )
            )
        return str(tmp_path / name)

    baseline = tmp_path / "ci.json"
    baseline.write_text(json.dumps({f"c{i}": True for i in range(1, 6)}), encoding="utf-8")
    assert main(["gate", write_run("two", {2, 3}), "--baseline", str(baseline)]) == 0
    assert main(["gate", write_run("three", {2, 3, 4}), "--baseline", str(baseline)]) == 1
    assert "c2" in capsys.readouterr().out


def test_gate_accepts_several_run_dirs_and_a_custom_tolerance(tmp_path):
    for name, ids in (("one", ("c1", "c2")), ("two", ("c3", "c4"))):
        store = FileRunStore(tmp_path / name)
        for case_id in ids:
            store.append(make_outcome(case_id, correct=False, failure="other"))
    baseline = tmp_path / "ci.json"
    baseline.write_text(json.dumps({f"c{i}": True for i in range(1, 5)}), encoding="utf-8")
    runs = [str(tmp_path / "one"), str(tmp_path / "two")]
    assert main(["gate", *runs, "--baseline", str(baseline)]) == 1
    assert main(["gate", *runs, "--baseline", str(baseline), "--max-regressions", "4"]) == 0


def test_export_bird_writes_predictions_gold_and_difficulty(tmp_path, capsys):
    data = tmp_path / "data"
    cases = [make_case("bird-0", set_name="bird"), make_case("bird-1", "moderate", set_name="bird")]
    write_cases_jsonl(data / "bird" / "cases.jsonl", cases)
    store = FileRunStore(tmp_path / "run")
    store.append(make_outcome("bird-0", sql="SELECT 0"))
    store.append(make_outcome("bird-1", sql="SELECT 1", difficulty="moderate"))
    out = tmp_path / "pred.json"
    assert main(["export-bird", str(tmp_path / "run"), str(out), "--data-root", str(data)]) == 0
    predictions = json.loads(out.read_text(encoding="utf-8"))
    assert predictions == {
        "0": "SELECT 0\t----- bird -----\tpayments",
        "1": "SELECT 1\t----- bird -----\tpayments",
    }
    assert len((tmp_path / "pred.gold.sql").read_text("utf-8").splitlines()) == 2
    assert len((tmp_path / "pred.difficulty.jsonl").read_text("utf-8").splitlines()) == 2


def test_build_payments_db_command(tmp_path):
    target = tmp_path / "p.sqlite"
    assert main(["build-payments-db", "--out", str(target)]) == 0
    assert target.exists() and target.stat().st_size > 0


def test_system_clock_is_monotonic_and_a_clock():
    clock = SystemClock()
    assert isinstance(clock, Clock)
    first = clock.now()
    assert clock.now() >= first


def test_the_entry_point_exists():
    assert callable(main)
    assert (
        Path(__file__)
        .resolve()
        .parents[2]
        .joinpath("pyproject.toml")
        .read_text("utf-8")
        .count('t2s = "text2sql_evals.cli:main"')
        == 1
    )


def test_download_command_forwards_the_slice_ids(tmp_path, monkeypatch, capsys):
    seen = {}

    def fake_download(dest, **kwargs):
        seen["dest"], seen["only_ids"] = dest, kwargs.get("only_ids")
        write_cases_jsonl(dest / "cases.jsonl", [make_case("bird-0", set_name="bird")])

    monkeypatch.setattr("text2sql_evals.cli.download_bird", fake_download)
    ids = tmp_path / "ids.txt"
    ids.write_text("bird-0\n# comment\npay-001\n", encoding="utf-8")
    assert main(["download", "--data-root", str(tmp_path), "--ids-file", str(ids)]) == 0
    assert seen["dest"] == tmp_path / "bird"
    assert seen["only_ids"] == {"bird-0", "pay-001"}
    assert "1 cases" in capsys.readouterr().out
