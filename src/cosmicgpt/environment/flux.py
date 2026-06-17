"""Scaled-physical flux model: environment -> bit-upset event rate.

    rate_per_bit_per_sec = base_upset_rate_bit_day / 86400 * orbit_scale * flux_multiplier
    event_rate (lambda)  = rate_per_bit_per_sec * model_total_bits

``base_upset_rate_bit_day`` is a single representative figure from space-radiation
literature for commodity DRAM/SRAM (default ~1e-7 upsets·bit⁻¹·day⁻¹); orbit presets and
an optional manual multiplier scale it. The model's bit count comes from the adapter, so
the rate tracks whatever model is loaded.
"""

from __future__ import annotations

from dataclasses import dataclass

from .presets import get_orbit

SECONDS_PER_DAY = 86_400.0


@dataclass
class FluxModel:
    base_upset_rate_bit_day: float = 1.0e-7
    orbit: str = "LEO"
    flux_multiplier: float = 1.0

    def scale(self) -> float:
        return get_orbit(self.orbit).scale * self.flux_multiplier

    def rate_per_bit_per_sec(self) -> float:
        return self.base_upset_rate_bit_day / SECONDS_PER_DAY * self.scale()

    def event_rate(self, total_bits: int) -> float:
        """Expected upsets per second (Poisson lambda) for a model of ``total_bits``."""
        return self.rate_per_bit_per_sec() * total_bits
