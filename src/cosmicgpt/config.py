"""Minimal scenario schema for the walking skeleton.

Later stages extend this with orbit/flux presets, mission timelines, mitigation
flags, etc. (ARCHITECTURE.md §4-5).
"""

from __future__ import annotations

import pathlib

import yaml
from pydantic import BaseModel, Field


class Mission(BaseModel):
    """Radiation environment for the scheduler (scaled-physical flux model)."""

    orbit: str = "LEO"  # LEO | SAA | POLAR | GEO | INTERPLANETARY | SOLAR_STORM
    base_upset_rate_bit_day: float = 1.0e-6  # ~1250 km constellation median; see flux.py
    flux_multiplier: float = 1.0
    seconds_per_token: float = 0.01
    duration_s: float | None = None
    burst_window_s: tuple[float, float] | None = None
    burst_scale: float = 1.0


class Scenario(BaseModel):
    name: str = "walking_skeleton"
    prompt: str = "the "
    max_new_tokens: int = 200
    model_seed: int = 1337
    gen_seed: int = 0
    fault_seed: int = 42
    n_flips: int = Field(1, description="number of independent faults to inject")
    fault_kind: str = Field("SEU", description="SEU | MBU | STUCK_AT | SEL | SET | SEFI")
    region: str | None = Field(None, description="override region: weight | activation | kv_cache")
    mission: Mission | None = Field(None, description="if set, faults come from the flux scheduler")
    checkpoint: str | None = None

    @classmethod
    def load(cls, path: str | pathlib.Path) -> "Scenario":
        data = yaml.safe_load(pathlib.Path(path).read_text()) or {}
        return cls(**data)
