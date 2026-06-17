"""Fault scheduler: turn a radiation environment into a Poisson timeline of faults.

Event arrivals are a Poisson process with rate λ = flux.event_rate(total_bits). The
mission window is the wall-clock time to generate the sequence
(``max_step * seconds_per_token``), so a run models *what hits one inference pass*.
An optional burst window (solar flare / SAA pass) raises λ over a sub-interval —
time-varying λ(t) via superposition of a baseline process and an extra burst process.

Each arrival is mapped to a token step and assigned a (kind, region) drawn from a fault
mix weighted toward weights (the largest memory cross-section).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..faults.types import FaultEvent, FaultKind, Region
from ..model.sites import FaultRegistry
from .flux import FluxModel

# (kind, region, weight) — relative likelihood of each fault type per upset.
DEFAULT_MIX: list[tuple[FaultKind, Region, float]] = [
    (FaultKind.SEU, Region.WEIGHT, 0.55),
    (FaultKind.MBU, Region.WEIGHT, 0.12),
    (FaultKind.STUCK_AT, Region.WEIGHT, 0.08),
    (FaultKind.SEL, Region.WEIGHT, 0.02),
    (FaultKind.SEU, Region.KV_CACHE, 0.12),
    (FaultKind.SET, Region.ACTIVATION, 0.08),
    (FaultKind.SEFI, Region.ACTIVATION, 0.03),
]


@dataclass
class Mission:
    """Duck-typed mission spec (config.Mission mirrors these fields)."""

    orbit: str = "LEO"
    base_upset_rate_bit_day: float = 1.0e-6  # ~1250 km constellation median; see flux.py
    flux_multiplier: float = 1.0
    seconds_per_token: float = 0.01
    duration_s: float | None = None          # default: generation wall-time
    burst_window_s: tuple[float, float] | None = None
    burst_scale: float = 1.0
    mix: list[tuple[FaultKind, Region, float]] = field(default_factory=lambda: list(DEFAULT_MIX))


def _poisson_times(lam: float, duration: float, rng: np.random.Generator,
                   offset: float = 0.0) -> list[float]:
    if lam <= 0 or duration <= 0:
        return []
    n = int(rng.poisson(lam * duration))
    return [offset + float(t) for t in rng.uniform(0.0, duration, size=n)]


def _draw_fault(rng: np.random.Generator, mix) -> tuple[FaultKind, Region]:
    weights = np.array([w for *_, w in mix], dtype=float)
    weights /= weights.sum()
    i = int(rng.choice(len(mix), p=weights))
    kind, region, _ = mix[i]
    return kind, region


@dataclass
class Schedule:
    events: list[FaultEvent]
    lam: float           # baseline events/sec
    duration_s: float
    expected: float      # baseline expected event count (lam * duration)


def schedule_events(mission: Mission, registry: FaultRegistry, adapter, *,
                    max_step: int, rng: np.random.Generator) -> Schedule:
    flux = FluxModel(mission.base_upset_rate_bit_day, mission.orbit, mission.flux_multiplier)
    lam = flux.event_rate(adapter.total_bits())
    duration = mission.duration_s or (max_step * mission.seconds_per_token)

    mix = getattr(mission, "mix", None) or DEFAULT_MIX
    times = _poisson_times(lam, duration, rng)
    if mission.burst_window_s and mission.burst_scale > 1.0:
        t0, t1 = mission.burst_window_s
        times += _poisson_times(lam * (mission.burst_scale - 1.0), max(0.0, t1 - t0), rng, offset=t0)
    times.sort()

    events: list[FaultEvent] = []
    for t in times:
        step = min(int(t / mission.seconds_per_token), max_step - 1)
        kind, region = _draw_fault(rng, mix)
        ev = registry.sample_event(
            rng, kind, max_step=max_step, seed=int(rng.integers(0, 2**31)), region=region
        )
        # Pin the fault to its scheduled mission moment.
        ev.token_step = max(1, step) if region is Region.KV_CACHE else step
        events.append(ev)

    return Schedule(events=events, lam=lam, duration_s=duration, expected=lam * duration)
