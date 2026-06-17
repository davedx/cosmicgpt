"""Scaled-physical flux model: environment -> bit-upset event rate.

    rate_per_bit_per_sec = base_upset_rate_bit_day / 86400 * orbit_scale * flux_multiplier
    event_rate (lambda)  = rate_per_bit_per_sec * model_total_bits

``base_upset_rate_bit_day`` is a single representative SEU figure for commodity
DRAM/SRAM; orbit presets and an optional manual multiplier scale it. The model's bit
count comes from the adapter, so the rate tracks whatever model is loaded.

v1 calibration: the default (~1e-6 upsets·bit⁻¹·day⁻¹) is crudely set to the *median*
of the target constellation's 500–2000 km band (~1250 km), which sits deeper in the
inner proton belt than typical low-LEO (~400 km, ~1e-7), blending the 30° and
sun-synchronous inclinations into one number. It is a single hard-coded constant, NOT a
function of altitude/inclination — an order-of-magnitude placeholder, not flight-validated.
See DESIGN.md for the (deferred) orbit-resolved flux model.
"""

from __future__ import annotations

from dataclasses import dataclass

from .presets import get_orbit

SECONDS_PER_DAY = 86_400.0


@dataclass
class FluxModel:
    # ~1250 km median of the 500–2000 km constellation band (see module docstring).
    base_upset_rate_bit_day: float = 1.0e-6
    orbit: str = "LEO"
    flux_multiplier: float = 1.0

    def scale(self) -> float:
        return get_orbit(self.orbit).scale * self.flux_multiplier

    def rate_per_bit_per_sec(self) -> float:
        return self.base_upset_rate_bit_day / SECONDS_PER_DAY * self.scale()

    def event_rate(self, total_bits: int) -> float:
        """Expected upsets per second (Poisson lambda) for a model of ``total_bits``."""
        return self.rate_per_bit_per_sec() * total_bits
