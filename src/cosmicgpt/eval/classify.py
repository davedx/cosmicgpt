"""Failure-mode taxonomy classifier.

Maps a corrupted run onto the qualitative outcome categories from DESIGN.md
("silent-correct → subtle-wrong → repetition → garbage → NaN → crash"). The
hallucination/refusal categories from the design need a semantic model and aren't
detectable on a char-level GPT, so they're omitted here rather than faked.
"""

from __future__ import annotations

from enum import Enum


class FailureMode(str, Enum):
    SILENT_CORRECT = "silent_correct"  # output identical to baseline
    SUBTLE_WRONG = "subtle_wrong"      # diverges, but stays text-like
    REPETITION = "repetition"          # collapses into a loop / stuck token
    GARBAGE = "garbage"                # mostly diverged, no longer coherent
    NAN_GARBAGE = "nan_garbage"        # a NaN/Inf cascade drove the corruption
    CRASH = "crash"                    # the run raised / hung


def _max_run(ids: list[int]) -> int:
    best = run = 0
    prev = None
    for t in ids:
        run = run + 1 if t == prev else 1
        best = max(best, run)
        prev = t
    return best


def _cycle_fraction(ids: list[int]) -> float:
    """Largest fraction of positions explained by a short repeating period (1..4)."""
    best = 0.0
    n = len(ids)
    for p in range(1, 5):
        if n <= p:
            continue
        matches = sum(1 for i in range(p, n) if ids[i] == ids[i - p])
        best = max(best, matches / (n - p))
    return best


def classify(generated: list[int], *, identical: bool, frac_diverged: float,
             crashed: bool, nonfinite: bool) -> FailureMode:
    """Classify the *generated* (post-prompt) corrupt tokens into a failure mode."""
    if crashed:
        return FailureMode.CRASH
    if identical:
        return FailureMode.SILENT_CORRECT
    if generated and (_max_run(generated) >= max(8, 0.3 * len(generated))
                      or _cycle_fraction(generated) >= 0.7):
        return FailureMode.REPETITION
    if nonfinite and frac_diverged >= 0.3:
        return FailureMode.NAN_GARBAGE
    if frac_diverged >= 0.5:
        return FailureMode.GARBAGE
    return FailureMode.SUBTLE_WRONG
