"""Tests for the SEE taxonomy injection mechanisms (step 2)."""

import numpy as np
import torch

from cosmicgpt.config import Scenario
from cosmicgpt.eval.runner import run_scenario
from cosmicgpt.faults.injector import FaultInjector
from cosmicgpt.faults.types import FaultKind, Persistence, Region
from cosmicgpt.model.adapter import ModelAdapter
from cosmicgpt.model.sites import FaultRegistry


def _adapter():
    return ModelAdapter.build(seed=1337, n_layer=2, n_head=2, n_embd=32, block_size=128)


def test_registry_enumerates_weight_and_activation_targets():
    reg = FaultRegistry(_adapter())
    assert any("weight" in t for t in reg.weight_targets())
    acts = reg.activation_targets()
    assert "lm_head" in acts            # logits are reachable as an activation site
    assert any(t.endswith(".mlp") for t in acts)


def test_sel_zeros_entire_tensor():
    a = _adapter()
    reg = FaultRegistry(a)
    ev = reg.sample_event(np.random.default_rng(0), FaultKind.SEL, max_step=10, seed=1)
    FaultInjector(a, [ev]).arm()
    target = dict(a.model.named_parameters())[ev.site.target]
    assert torch.count_nonzero(target).item() == 0


def test_stuck_at_forces_bit_level():
    a = _adapter()
    name = "transformer.wte.weight"  # lm_head.weight is tied to this
    ev_site_index = (0, 0)
    from cosmicgpt.faults.bitops import set_float_bit
    t = dict(a.model.named_parameters())[name].data
    before = float(t[ev_site_index].item())
    expected = set_float_bit(before, 5, 1)
    from cosmicgpt.faults.types import FaultEvent, FaultSite
    ev = FaultEvent(
        kind=FaultKind.STUCK_AT,
        site=FaultSite(Region.WEIGHT, name, ev_site_index, 5),
        persistence=Persistence.PERMANENT,
        stuck_level=1,
    )
    FaultInjector(a, [ev]).arm()
    assert float(t[ev_site_index].item()) == expected


def test_set_activation_hook_fires_only_at_its_step():
    a = _adapter()
    from cosmicgpt.faults.types import FaultEvent, FaultSite
    ev = FaultEvent(
        kind=FaultKind.SET,
        site=FaultSite(Region.ACTIVATION, "lm_head"),
        persistence=Persistence.TRANSIENT,
        token_step=3,
        seed=7,
    )
    inj = FaultInjector(a, [ev])
    with inj.armed():
        a.generate("the ", 10, seed=0, step_hook=inj.begin_step)
    assert len(inj.log) == 1  # fired exactly once, at step 3


def test_sefi_produces_nonfinite_record():
    a = _adapter()
    from cosmicgpt.faults.types import FaultEvent, FaultSite
    ev = FaultEvent(
        kind=FaultKind.SEFI,
        site=FaultSite(Region.ACTIVATION, "transformer.h.0.mlp"),
        persistence=Persistence.TRANSIENT,
        token_step=2,
        seed=7,
    )
    inj = FaultInjector(a, [ev])
    with inj.armed():
        a.generate("the ", 8, seed=0, step_hook=inj.begin_step)
    assert inj.log and inj.log[0].became_nonfinite


def test_run_is_deterministic():
    sc = Scenario(fault_kind="MBU", n_flips=10, max_new_tokens=60, fault_seed=42)
    r1 = run_scenario(sc)
    r2 = run_scenario(sc)
    assert r1.corrupt_ids == r2.corrupt_ids
    assert r1.metrics.n_diverged == r2.metrics.n_diverged
