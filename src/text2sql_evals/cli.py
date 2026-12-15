"""``t2s``: the command-line driving adapter. It wires adapters to the app layer."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import httpx

from text2sql_evals import __version__
from text2sql_evals.adapters.bird import (
    ChecksumMismatch,
    bird_db_path,
    download_bird,
    to_bird_difficulty,
    to_bird_gold,
    to_bird_predictions,
)
from text2sql_evals.adapters.cache import CachedModelClient, ResponseCache
from text2sql_evals.adapters.clock import SystemClock
from text2sql_evals.adapters.files import FileRunStore, JsonlCaseRepository
from text2sql_evals.adapters.openai_compat import OpenAICompatClient
from text2sql_evals.adapters.sqlite_exec import SqliteExecutor
from text2sql_evals.adapters.sqlite_schema import SqliteSchemaProvider
from text2sql_evals.app.config import SetupConfig, load_setups
from text2sql_evals.app.pipelines import build_pipeline
from text2sql_evals.app.report import check_regression, render_compare, render_report
from text2sql_evals.app.runner import run_eval
from text2sql_evals.core.metrics import summarize
from text2sql_evals.core.types import Outcome
from text2sql_evals.payments.generator import build_payments_db
from text2sql_evals.ports import Clock, MissingApiKey, ModelClient

EXIT_OK, EXIT_FAILED, EXIT_USAGE, EXIT_INCOMPLETE = 0, 1, 2, 3


@dataclass
class Deps:
    """Seams for tests: a model factory replaces the real HTTP client."""

    model_factory: Callable[[SetupConfig], ModelClient] | None = None
    clock: Clock = field(default_factory=SystemClock)


def _err(message: str) -> None:
    print(message, file=sys.stderr)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _git(*args: str) -> str | None:
    try:
        done = subprocess.run(["git", *args], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def _db_resolver(set_name: str, data_root: Path) -> Callable[[str], Path]:
    if set_name == "bird":
        return bird_db_path(data_root / "bird")
    return lambda db_id: data_root / "payments" / f"{db_id}.sqlite"


def _build_model(cfg: SetupConfig, args: argparse.Namespace) -> ModelClient:
    client = OpenAICompatClient(
        base_url=cfg.base_url,
        api_key_env=cfg.api_key_env,
        model=cfg.model,
        price_in_per_m=cfg.price_in_per_m,
        price_out_per_m=cfg.price_out_per_m,
        extra_body=cfg.extra_body,
        max_tokens=cfg.max_tokens,
    )
    if args.no_cache:
        return client
    return CachedModelClient(client, ResponseCache(args.cache_dir / "responses.jsonl"), cfg.model)


def _read_ids(path: Path) -> set[str]:
    lines = (line.strip() for line in path.read_text(encoding="utf-8").splitlines())
    return {line for line in lines if line and not line.startswith("#")}


def _run_config(cfg: SetupConfig, args: argparse.Namespace, n_cases: int) -> dict:
    """Everything needed to reproduce a run. Never contains an environment value."""
    cases_file = args.data_root / args.set / "cases.jsonl"
    return {
        "setup": cfg.id,
        "model": cfg.model,
        "base_url": cfg.base_url,
        "pipeline": cfg.pipeline,
        "set": args.set,
        "split": args.split,
        "n_cases": n_cases,
        "use_evidence": cfg.use_evidence,
        "extra_body": cfg.extra_body,
        "max_tokens": cfg.max_tokens,
        "price_in_per_m": cfg.price_in_per_m,
        "price_out_per_m": cfg.price_out_per_m,
        "temperature": 0.0,
        "workers": args.workers,
        "sql_timeout_s": args.timeout,
        "template_sha256": _sha256_text(cfg.template),
        "retry_template_sha256": _sha256_text(cfg.retry_template) if cfg.retry_template else None,
        "cases_sha256": hashlib.sha256(cases_file.read_bytes()).hexdigest(),
        "git_commit": _git("rev-parse", "HEAD") or "unknown",
        "git_dirty": bool(_git("status", "--porcelain")),
        "harness_version": __version__,
        "started_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def _cmd_run(args: argparse.Namespace, deps: Deps) -> int:
    try:
        setups = load_setups(args.setups)
    except (FileNotFoundError, ValueError) as exc:
        _err(f"error: {exc}")
        return EXIT_USAGE
    if args.setup not in setups:
        _err(f"error: unknown setup '{args.setup}'; known setups: {', '.join(setups)}")
        return EXIT_USAGE
    cfg = setups[args.setup]

    try:
        cases = JsonlCaseRepository(args.data_root).load(args.set)
    except FileNotFoundError as exc:
        _err(f"error: {exc}")
        return EXIT_USAGE
    cases = [c for c in cases if c.split == args.split]
    if args.ids_file:
        wanted = _read_ids(args.ids_file)
        cases = [c for c in cases if c.id in wanted]
    if args.limit:
        cases = cases[: args.limit]
    if not cases:
        _err(f"error: no {args.set} cases selected for split '{args.split}'")
        return EXIT_USAGE

    resolver = _db_resolver(args.set, args.data_root)
    missing = sorted({resolver(c.db_id) for c in cases if not resolver(c.db_id).exists()})
    if missing:
        hint = "t2s build-payments-db" if args.set == "payments" else "t2s download"
        _err(f"error: database file(s) not found, e.g. {missing[0]}. Run `{hint}` first.")
        return EXIT_USAGE

    try:
        model = deps.model_factory(cfg) if deps.model_factory else _build_model(cfg, args)
    except MissingApiKey as exc:
        _err(f"error: {exc}")
        return EXIT_USAGE

    executor = SqliteExecutor(resolver, timeout_s=args.timeout)
    schemas = SqliteSchemaProvider(resolver, timeout_s=args.timeout)
    pipeline = build_pipeline(cfg, model, schemas, executor, deps.clock)

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = args.run_dir or Path("runs") / f"{stamp}_{cfg.id}_{args.set}"
    store = FileRunStore(run_dir)
    if not (run_dir / "config.json").exists():  # a resumed run keeps its original config
        store.write_config(_run_config(cfg, args, len(cases)))

    pending: list[str] = []
    try:
        summary = run_eval(cases, pipeline, executor, store, args.workers, pending=pending)
    except MissingApiKey as exc:
        _err(f"error: {exc}")
        return EXIT_USAGE
    store.write_summary(summary)

    low, high = summary.ci_low * 100, summary.ci_high * 100
    print(
        f"{cfg.id} {args.set}/{args.split}: accuracy {summary.accuracy * 100:.1f}% "
        f"[{low:.1f}%, {high:.1f}%] on {summary.n_scored} cases, "
        f"cost ${summary.total_cost_usd:.4f}, run folder {run_dir}"
    )
    if summary.n_unreviewed:
        _err(f"note: {summary.n_unreviewed} unreviewed case(s); not publishable until reviewed")
    if pending:
        _err(
            f"{len(pending)} case(s) are still pending after model errors (e.g. {pending[0]}); "
            "rerun the same command with the same --run-dir to resume"
        )
        return EXIT_INCOMPLETE
    return EXIT_OK


def _load_outcomes(run_dir: Path) -> list[Outcome] | None:
    if not (run_dir / "results.jsonl").exists():
        _err(f"error: no results.jsonl in {run_dir}")
        return None
    return FileRunStore(run_dir).load_outcomes()


def _cmd_report(args: argparse.Namespace) -> int:
    repo = JsonlCaseRepository(args.data_root)
    runs = []
    for run_dir in args.runs:
        outcomes = _load_outcomes(run_dir)
        if outcomes is None:
            return EXIT_USAGE
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        cases = repo.load(config["set"])
        ran = {o.case_id for o in outcomes}
        unreviewed = sum(1 for c in cases if c.id in ran and not c.reviewed)
        summary = summarize(outcomes, n_unreviewed=unreviewed)
        runs.append((config["setup"], config["set"], summary, outcomes, cases))
    text = render_report(runs)
    if args.out:
        args.out.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {args.out}")
    else:
        print(text)
    return EXIT_OK


def _cmd_compare(args: argparse.Namespace) -> int:
    first, second = _load_outcomes(args.run_a), _load_outcomes(args.run_b)
    if first is None or second is None:
        return EXIT_USAGE
    print(render_compare(first, second))
    return EXIT_OK


def _cmd_gate(args: argparse.Namespace) -> int:
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    merged: dict[str, Outcome] = {}
    for run_dir in args.runs:
        outcomes = _load_outcomes(run_dir)
        if outcomes is None:
            return EXIT_USAGE
        merged.update({o.case_id: o for o in outcomes})
    regressions = check_regression(baseline, list(merged.values()), args.max_regressions)
    expected = sum(1 for was_correct in baseline.values() if was_correct)
    print(
        f"{len(regressions)} regression(s) out of {expected} baseline-correct cases "
        f"(allowed: {args.max_regressions})"
    )
    if regressions:
        print("regressed: " + ", ".join(regressions))
    return EXIT_FAILED if len(regressions) > args.max_regressions else EXIT_OK


def _cmd_export_bird(args: argparse.Namespace) -> int:
    outcomes = _load_outcomes(args.run_dir)
    if outcomes is None:
        return EXIT_USAGE
    try:
        cases = JsonlCaseRepository(args.data_root).load("bird")
    except FileNotFoundError as exc:
        _err(f"error: {exc}")
        return EXIT_USAGE
    predictions = to_bird_predictions(cases, outcomes)
    args.out.write_text(
        json.dumps(predictions, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n"
    )
    args.out.with_suffix(".gold.sql").write_text(
        to_bird_gold(cases, outcomes), encoding="utf-8", newline="\n"
    )
    args.out.with_suffix(".difficulty.jsonl").write_text(
        to_bird_difficulty(cases, outcomes), encoding="utf-8", newline="\n"
    )
    print(f"exported {len(predictions)} predictions to {args.out} (+ .gold.sql, .difficulty.jsonl)")
    return EXIT_OK


def _cmd_download(args: argparse.Namespace) -> int:
    dest = args.dest or args.data_root / "bird"
    only_ids = _read_ids(args.ids_file) if args.ids_file else None
    try:
        download_bird(dest, only_ids=only_ids)
    except (ChecksumMismatch, FileNotFoundError, httpx.HTTPError) as exc:
        _err(f"error: {exc}")
        return EXIT_FAILED
    cases = JsonlCaseRepository(dest.parent).load(dest.name)
    dev = sum(c.split == "dev" for c in cases)
    print(f"{len(cases)} cases ({dev} dev / {len(cases) - dev} test) in {dest}")
    return EXIT_OK


def _cmd_build_payments_db(args: argparse.Namespace) -> int:
    target = args.out or args.data_root / "payments" / "payments.sqlite"
    build_payments_db(target, seed=args.seed)
    print(f"built {target}")
    return EXIT_OK


def _parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-root", type=Path, default=Path("data"), help="default: data")

    parser = argparse.ArgumentParser(prog="t2s", description="Text-to-SQL evaluation harness.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("download", parents=[common], help="fetch BIRD Mini-Dev (verified)")
    p.add_argument("--dest", type=Path, help="default: <data-root>/bird")
    p.add_argument("--ids-file", type=Path, help="extract only the databases these cases use")

    p = sub.add_parser("build-payments-db", parents=[common], help="build the synthetic database")
    p.add_argument("--out", type=Path, help="default: <data-root>/payments/payments.sqlite")
    p.add_argument("--seed", type=int, default=7)

    p = sub.add_parser("run", parents=[common], help="run a setup over a split")
    p.add_argument("--setup", required=True)
    p.add_argument("--set", required=True, choices=["bird", "payments"])
    p.add_argument("--split", required=True, choices=["dev", "test"])
    p.add_argument("--limit", type=int, help="only the first N selected cases")
    p.add_argument("--ids-file", type=Path, help="only case ids listed here (one per line)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--run-dir", type=Path, help="default: runs/<timestamp>_<setup>_<set>")
    p.add_argument("--setups", type=Path, default=Path("setups.toml"))
    p.add_argument("--timeout", type=float, default=30.0, help="per-query SQL timeout, seconds")
    p.add_argument(
        "--no-cache", action="store_true", help="do not read or write the response cache"
    )
    p.add_argument("--cache-dir", type=Path, default=Path(".cache"))

    p = sub.add_parser("report", parents=[common], help="markdown report for run folders")
    p.add_argument("runs", type=Path, nargs="+", metavar="RUN_DIR")
    p.add_argument("--out", type=Path, help="write to this file instead of stdout")

    p = sub.add_parser("compare", help="accuracy delta and flipped cases between two runs")
    p.add_argument("run_a", type=Path, metavar="RUN_A")
    p.add_argument("run_b", type=Path, metavar="RUN_B")

    p = sub.add_parser("gate", help="exit 1 if too many baseline-correct cases regressed")
    p.add_argument("runs", type=Path, nargs="+", metavar="RUN_DIR")
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--max-regressions", type=int, default=2)

    p = sub.add_parser("export-bird", parents=[common], help="predictions for BIRD's script")
    p.add_argument("run_dir", type=Path, metavar="RUN_DIR")
    p.add_argument("out", type=Path, metavar="OUT.json")
    return parser


def main(argv: list[str] | None = None, *, deps: Deps | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    args = _parser().parse_args(argv)
    deps = deps or Deps()
    handlers = {
        "download": _cmd_download,
        "build-payments-db": _cmd_build_payments_db,
        "report": _cmd_report,
        "compare": _cmd_compare,
        "gate": _cmd_gate,
        "export-bird": _cmd_export_bird,
    }
    if args.command == "run":
        return _cmd_run(args, deps)
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
