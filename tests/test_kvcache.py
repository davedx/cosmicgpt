"""Tests for the KV cache (step 2b): correctness, then corruptibility."""

import numpy as np
import torch

from cosmicgpt.config import Scenario
from cosmicgpt.eval.runner import run_scenario
from cosmicgpt.faults.injector import FaultInjector
from cosmicgpt.faults.types import FaultEvent, FaultKind, FaultSite, Persistence, Region
from cosmicgpt.model.adapter import ModelAdapter
from cosmicgpt.model.sites import FaultRegistry


def _adapter():
    return ModelAdapter.build(seed=1337, n_layer=3, n_head=2, n_embd=32, block_size=128)


def test_cache_matches_full_recompute():
    """The KV cache is a pure optimization: it must produce identical tokens."""
    a = _adapter()
    cached = a.generate("the ", 80, seed=0, use_cache=True)
    recompute = a.generate("the ", 80, seed=0, use_cache=False)
    assert cached == recompute


def test_kv_targets_cover_every_layer_and_both_buffers():
    reg = FaultRegistry(_adapter())
    targets = reg.kv_targets()
    assert "kv.0.k" in targets and "kv.0.v" in targets
    assert len([t for t in targets if t.endswith(".k")]) == 3  # one per layer


def test_kv_fault_persists_and_diverges():
    """A single transient strike on the cache should bite, unlike a SET without a cache.

    It corrupts a past cached entry once, but because the cache is reused the effect
    propagates to many later tokens.
    """
    a = _adapter()
    clean = a.generate("the cosmic ray ", 80, seed=0)

    ev = FaultEvent(
        kind=FaultKind.SEFI,  # NaN into the cache => guaranteed strong effect
        site=FaultSite(Region.KV_CACHE, "kv.0.k"),
        persistence=Persistence.SESSION,
        token_step=5,
        seed=3,
    )
    inj = FaultInjector(a.clone(), [ev])
    with inj.armed():
        corrupt = inj.adapter.generate(
            "the cosmic ray ", 80, seed=0,
            step_hook=inj.begin_step, cache_hook=inj.on_cache,
        )
    assert corrupt != clean
    assert inj.log and inj.log[0].became_nonfinite
    # the fault fires once...
    assert sum(1 for r in inj.log) == 1


def test_kv_fault_fires_only_once():
    a = _adapter()
    ev = FaultEvent(
        kind=FaultKind.SEU,
        site=FaultSite(Region.KV_CACHE, "kv.1.v"),
        persistence=Persistence.SESSION,
        token_step=4,
        seed=9,
    )
    inj = FaultInjector(a, [ev])
    with inj.armed():
        a.generate("the ", 30, seed=0, step_hook=inj.begin_step, cache_hook=inj.on_cache)
    assert len(inj.log) == 1


def test_kv_region_via_scenario():
    sc = Scenario(fault_kind="SEU", region="kv_cache", n_flips=6,
                  max_new_tokens=80, fault_seed=1, prompt="the ")
    r1 = run_scenario(sc)
    r2 = run_scenario(sc)
    assert r1.corrupt_ids == r2.corrupt_ids          # deterministic
    assert all(i.event.site.region is Region.KV_CACHE for i in r1.injections)
