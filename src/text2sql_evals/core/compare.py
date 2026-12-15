"""Result comparison with the semantics of BIRD's official evaluation script."""

from __future__ import annotations


def results_match(gold: list[tuple], pred: list[tuple]) -> bool:
    """Set equality of result rows: order and duplicates are ignored (BIRD uses ``set``)."""
    return set(gold) == set(pred)
