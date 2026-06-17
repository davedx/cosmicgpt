"""Orbit / space-weather presets.

Each preset is a dimensionless ``scale`` multiplier on the baseline per-bit upset rate
(see ``flux.py``). These are *illustrative* order-of-magnitude factors, not validated
flight data — the scaled-physical decision in DESIGN.md/ARCHITECTURE.md §5 is to ground
the model in one published baseline rate and scale it by environment, not to model
device physics. Refine against literature later (an open question in DESIGN.md).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OrbitPreset:
    name: str
    scale: float  # multiplier on the baseline upset rate
    note: str


ORBITS: dict[str, OrbitPreset] = {
    "LEO": OrbitPreset("LEO", 1.0, "Low Earth Orbit — shielded by the magnetosphere; baseline."),
    "SAA": OrbitPreset("SAA", 300.0, "South Atlantic Anomaly pass — trapped-proton spike."),
    "POLAR": OrbitPreset("POLAR", 12.0, "Polar / SSO — open field lines at the cusps."),
    "GEO": OrbitPreset("GEO", 8.0, "Geostationary — above the belts, more GCR."),
    "INTERPLANETARY": OrbitPreset("INTERPLANETARY", 50.0, "Deep space — full galactic cosmic-ray flux."),
    "SOLAR_STORM": OrbitPreset("SOLAR_STORM", 1.0e4, "Solar particle event — orders-of-magnitude burst."),
}


def get_orbit(name: str) -> OrbitPreset:
    key = name.upper()
    if key not in ORBITS:
        raise KeyError(f"unknown orbit '{name}'. Known: {', '.join(ORBITS)}")
    return ORBITS[key]
