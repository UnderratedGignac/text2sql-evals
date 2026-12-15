"""Deterministic dev/test split, stratified by difficulty."""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import replace

from text2sql_evals.core.types import Case


def assign_splits(cases: list[Case], dev_total: int, seed: int) -> list[Case]:
    """Label exactly ``dev_total`` cases ``dev`` and the rest ``test``.

    Each difficulty gets its proportional share of dev cases (largest remainder), and the
    choice depends only on the seed and the case ids, never on input order. The output keeps
    the input order.
    """
    if not 0 <= dev_total <= len(cases):
        raise ValueError(f"dev_total={dev_total} is not between 0 and {len(cases)} cases")

    strata: dict[str, list[Case]] = defaultdict(list)
    for case in cases:
        strata[case.difficulty].append(case)

    exact = {d: dev_total * len(members) / len(cases) for d, members in strata.items()}
    quota = {d: int(value) for d, value in exact.items()}
    by_remainder = sorted(strata, key=lambda d: (-(exact[d] - quota[d]), d))
    for difficulty in by_remainder[: dev_total - sum(quota.values())]:
        quota[difficulty] += 1

    rng = random.Random(seed)
    dev_ids: set[str] = set()
    for difficulty in sorted(strata):
        ids = sorted(c.id for c in strata[difficulty])
        dev_ids.update(rng.sample(ids, quota[difficulty]))

    return [replace(c, split="dev" if c.id in dev_ids else "test") for c in cases]
