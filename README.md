# text2sql-evals

An evaluation harness that answers one question with numbers: **which model and prompt setup
writes correct SQL, at what cost and speed, and where does it fail?**

It runs fixed test cases through four setups, scores every prediction with execution accuracy
computed exactly as BIRD's official script does, and reports accuracy with confidence intervals,
latency, cost and failure categories. A CI gate blocks regressions.

## Status

The harness is built and tested (`uv run pytest`). **Full runs on the free Gemma setup
(`setups.gemini.toml`) are in progress**, so the results table below is still empty on purpose.
It fills in once those runs finish. Nothing here is a claim until a run folder backs it.

Two alternative setups files exist for people without a paid key: `setups.free.toml` (an
OpenRouter `:free` model, 50 requests per day) and `setups.gemini.toml` (a Gemini model through
Google's OpenAI-compatible endpoint). Both use different models from `setups.toml`, so their
numbers are not comparable with the table below.

## Results

| Setup | Set | Accuracy (95% CI) | Simple | Moderate | Challenging | Valid SQL | p50 / p95 latency | Cost /100 q | Total cost |
|---|---|---|---|---|---|---|---|---|---|
| S1 | bird | pending | | | | | | | |
| S2 | bird | pending | | | | | | | |
| S3 | bird | pending | | | | | | | |
| S4 | bird | pending | | | | | | | |
| S1 | payments | pending | | | | | | | |
| S2 | payments | pending | | | | | | | |
| S3 | payments | pending | | | | | | | |
| S4 | payments | pending | | | | | | | |

Differences inside the confidence intervals are not claims.

## What is compared

| Id | Model | Pipeline |
|---|---|---|
| S1 | small Qwen (`qwen/qwen3.5-9b`) | full schema DDL + question (+ BIRD evidence hint) |
| S2 | same small model | schema linking: only the relevant tables, plus sample values that match the question |
| S3 | same small model | S2 plus one self-correction retry when the SQL fails to run |
| S4 | strong hosted model (`deepseek/deepseek-v3.2`) | same as S1 |

The point: how close does engineering (S2, S3) bring a small model to a big one (S4)? Setups,
prices and the cost estimate live in [`setups.toml`](setups.toml). All runs use temperature 0,
one sample per question, reasoning switched off, and go through OpenRouter.

## Test sets

- **BIRD Mini-Dev (SQLite), 2026 update**: 500 questions over 11 databases, from the Hugging Face
  dataset `birdsql/bird_mini_dev` pinned to commit `5b256b5…`
  ([`bird_sources.toml`](src/text2sql_evals/adapters/bird_sources.toml)). **Its difficulty mix is
  460 challenging / 32 moderate / 8 simple.** BIRD's own README still shows the older 30 / 50 / 20
  split, so scores here are not comparable with results on the earlier Mini-Dev release. Split by a
  fixed seed, stratified by difficulty: 100 dev / 400 test. The BIRD evidence hint is included in
  the prompt, as in BIRD's standard setting.
- **Payments** (this repository, MIT): a synthetic payments and claims database built by a
  seeded generator ([`generator.py`](src/text2sql_evals/payments/generator.py)), with deliberate
  dirt: NULL categories, three currencies, reversed payments, refunds, billing mismatches. 50
  questions in plain business English with gold SQL, split 10 dev / 40 test.
  All 50 gold queries were reviewed on 2026-12-16 and their `reviewed` flags set: each was run
  and checked against its question for ties under `LIMIT`, NULL handling, duplicate customer
  names, values at filter thresholds, and the treatment of reversed and refunded payments. None
  needed a change. Reports show the count of unreviewed cases.

Prompts are tuned on the dev split only. Published numbers come from the test split.

## Method

- **Execution accuracy**: gold and predicted SQL are executed, and results compare equal when
  their *sets* of rows are equal. This is `set(predicted) == set(gold)`, the same rule as BIRD's
  `evaluation_ex.py`. One full BIRD run is checked against the official script
  (`t2s export-bird`) before results are published.
- **Confidence intervals**: Wilson 95% interval on every accuracy.
- **Valid-SQL rate**, **latency** (wall-clock of the model calls; p50 and p95), **tokens and cost**
  (provider-reported where available, otherwise from the price table).
- **Failure categories** for each wrong answer: syntax error, unknown table or column, timeout,
  guard rejection, and, for wrong results, wrong table / join / filter / aggregation /
  projection. The last group is a heuristic that compares the parsed SQL (via `sqlglot`); treat it
  as a guide, not a verdict.
- **Untrusted SQL**: predicted SQL runs on a read-only SQLite connection, must be a single
  `SELECT`/`WITH` statement, and is subject to a timeout (30 s) and a row cap (100,000).
- **Gold SQL that fails** is marked invalid, excluded from every denominator and listed in the
  report.
- **API failures are never scored as wrong answers.** A case whose model call failed stays
  pending and a rerun resumes it.
- **CI regression gate**: on pull requests with an API key available, the cheapest setup runs
  a fixed 50-question slice and fails if more than 2 questions that the committed baseline
  answered correctly are now wrong. Hosted models are not fully deterministic even at
  temperature 0, so the threshold is in questions, not points. The gate runs S1 from
  `setups.gemini.toml` (`gemma-4-26b-a4b-it` through the Gemini API; its free tier is enough).
  *The baseline is not calibrated yet. A first calibration (2026-12-15) was discarded: it was built
  while empty and truncated model replies were being scored as wrong answers (fixed in
  `e9d545c`). Until `baselines/ci.json` exists the gate is skipped. Calibrate it with the fixed
  harness.*

## Limitations

- **Contamination**: BIRD is public and may be in a model's training data. Scores on it are not
  a clean measure of generalisation. The payments set is new, but small.
- **Small samples**: 40 payments test questions give wide intervals. Read the interval first.
- **One sample per question** at temperature 0, on hosted models that can still vary between runs.
- **Latency** comes from live calls. A rerun that hits the response cache reports near-zero
  latency for those calls, so quote latency from a first, uncached run only.
- **Synthetic data** is not real data: it tests SQL generation over messy-but-clean-room tables,
  not the quirks of any production database.
- Failure labels for wrong results are heuristic and not human-confirmed.

## Reproduce

```bash
uv sync
export OPENROUTER_API_KEY=...        # never committed, never logged

uv run t2s download                  # BIRD Mini-Dev, checksum-verified, into data/bird (ignored by git)
uv run t2s build-payments-db         # data/payments/payments.sqlite

uv run t2s run --setup S1 --set bird --split dev --limit 20     # smoke test, tune on dev only
uv run t2s run --setup S2 --set payments --split test
uv run t2s report runs/<run-folder>...                           # markdown table + failures
uv run t2s compare runs/<a> runs/<b>
uv run t2s export-bird runs/<bird-run> pred.json                 # for BIRD's official script
```

Each run folder `runs/<timestamp>_<setup>_<set>/` holds `config.json` (setup, model, prompt and
case-file hashes, git commit, harness version; never any key), `results.jsonl` and
`summary.json`. Runs are resumable: rerun the same command with the same `--run-dir`.

## Layout

Hexagonal: `core/` is pure logic with no I/O (types, result comparison, SQL guard, metrics, failure
classifier, prompt text); `ports.py` defines the interfaces; `adapters/` implements them (SQLite,
OpenAI-compatible HTTP client, files, BIRD download); `app/` composes pipelines, the runner and the
report; `cli.py` drives it all.

## Licence and attribution

The code is MIT licensed (see `LICENSE`).

The BIRD benchmark data used here is **CC BY-SA 4.0**. Credit: Li et al., *Can LLM Already Serve as
A Database Interface? A BIg Bench for Large-Scale Database Grounded Text-to-SQLs* (NeurIPS 2023),
and the BIRD Mini-Dev set from [bird-bench/mini_dev](https://github.com/bird-bench/mini_dev) and
[Hugging Face](https://huggingface.co/datasets/birdsql/bird_mini_dev). The data is downloaded to
your machine by `t2s download` and is never committed to this repository; anything derived from it
keeps its licence.
