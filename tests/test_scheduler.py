"""Tests for the flux model + Poisson scheduler (step 3)."""

import numpy as np

from cosmicgpt.config import Mission, Scenario
from cosmicgpt.environment.flux import FluxModel
from cosmicgpt.environment.presets import ORBITS, get_orbit
from cosmicgpt.environment.scheduler import schedule_events
from cosmicgpt.eval.runner import run_scenario
from cosmicgpt.model.adapter import ModelAdapter
from cosmicgpt.model.sites import FaultRegistry


def _setup():
    a = ModelAdapter.build(seed=1337, n_layer=2, n_head=2, n_embd=32, block_size=128)
    return a, FaultRegistry(a)


def test_flux_rate_scales_with_orbit_and_bits():
    leo = FluxModel(1e-7, "LEO")
    storm = FluxModel(1e-7, "SOLAR_STORM")
    assert storm.rate_per_bit_per_sec() > leo.rate_per_bit_per_sec()
    # event rate is linear in total bits
    assert leo.event_rate(2_000) == 2 * leo.event_rate(1_000)
    # storm/leo ratio equals the preset scale ratio
    ratio = storm.event_rate(1_000) / leo.event_rate(1_000)
    assert abs(ratio - get_orbit("SOLAR_STORM").scale) < 1e-6


def test_orbit_scale_ordering():
    s = {k: v.scale for k, v in ORBITS.items()}
    assert s["LEO"] < s["GEO"] < s["SAA"] < s["SOLAR_STORM"]


def test_schedule_is_deterministic_and_ordered():
    a, reg = _setup()
    m = Mission(orbit="SOLAR_STORM", seconds_per_token=0.01)
    s1 = schedule_events(m, reg, a, max_step=100, rng=np.random.default_rng(7))
    s2 = schedule_events(m, reg, a, max_step=100, rng=np.random.default_rng(7))
    steps1 = [e.token_step for e in s1.events]
    assert steps1 == [e.token_step for e in s2.events]      # deterministic
    assert steps1 == sorted(steps1)                          # ordered in time
    assert all(0 <= (st or 0) < 100 for st in steps1)        # within range


def test_higher_flux_yields_more_faults_on_average():
    a, reg = _setup()
    rng = np.random.default_rng(0)
    leo = sum(len(schedule_events(Mission(orbit="LEO", flux_multiplier=1e5), reg, a,
                                  max_step=100, rng=rng).events) for _ in range(5))
    storm = sum(len(schedule_events(Mission(orbit="SOLAR_STORM", flux_multiplier=1e5), reg, a,
                                    max_step=100, rng=rng).events) for _ in range(5))
    assert storm > leo


def test_burst_window_adds_events():
    a, reg = _setup()
    base = Mission(orbit="LEO", flux_multiplier=1e6, duration_s=1.0)
    burst = Mission(orbit="LEO", flux_multiplier=1e6, duration_s=1.0,
                    burst_window_s=(0.0, 1.0), burst_scale=10.0)
    rng = np.random.default_rng(3)
    n_base = sum(len(schedule_events(base, reg, a, max_step=100, rng=rng).events) for _ in range(5))
    n_burst = sum(len(schedule_events(burst, reg, a, max_step=100, rng=rng).events) for _ in range(5))
    assert n_burst > n_base


def test_mission_scenario_end_to_end():
    sc = Scenario(prompt="the ", max_new_tokens=80, fault_seed=1,
                  mission=Mission(orbit="SOLAR_STORM", flux_multiplier=10.0))
    r1 = run_scenario(sc)
    r2 = run_scenario(sc)
    assert r1.corrupt_ids == r2.corrupt_ids            # deterministic
    assert r1.schedule_summary and "orbit=SOLAR_STORM" in r1.schedule_summary
