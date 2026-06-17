"""Metrics comparing a corrupted generation against the clean baseline."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def kl_divergence(p, q, eps: float = 1e-9) -> float:
    """KL(p || q) in nats over two probability vectors. Robust to zeros via ``eps``."""
    p = np.asarray(p, dtype=np.float64) + eps
    q = np.asarray(q, dtype=np.float64) + eps
    p /= p.sum()
    q /= q.sum()
    return float(np.sum(p * np.log(p / q)))


@dataclass
class DiffMetrics:
    n_tokens: int
    first_divergence: int | None  # token index of first mismatch, None if identical
    n_diverged: int               # positions differing over the overlapping length
    frac_diverged: float
    identical: bool


def token_diff(clean: list[int], corrupt: list[int]) -> DiffMetrics:
    n = min(len(clean), len(corrupt))
    first = None
    diverged = 0
    for i in range(n):
        if clean[i] != corrupt[i]:
            diverged += 1
            if first is None:
                first = i
    # length mismatch counts as divergence too
    diverged += abs(len(clean) - len(corrupt))
    total = max(len(clean), len(corrupt))
    return DiffMetrics(
        n_tokens=total,
        first_divergence=first,
        n_diverged=diverged,
        frac_diverged=diverged / total if total else 0.0,
        identical=diverged == 0,
    )
