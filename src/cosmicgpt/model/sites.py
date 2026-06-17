"""FaultSite registry — enumerates the addressable targets a fault can hit.

Weights come from ``named_parameters``. Activation targets are the *modules* whose
outputs we can intercept with a forward hook: attention, MLP, LayerNorms, the blocks,
and crucially ``lm_head`` (whose output *is* the logits, so corrupting it models a
logits/output-distribution upset).
"""

from __future__ import annotations

import numpy as np
import torch.nn as nn

from ..faults.types import (
    KIND_REGION,
    FaultEvent,
    FaultKind,
    FaultSite,
    Persistence,
    Region,
)
from .nanogpt import MLP, Block, CausalSelfAttention

# Module classes whose outputs are interesting activation fault sites.
_ACTIVATION_CLASSES = (CausalSelfAttention, MLP, Block, nn.LayerNorm)


class FaultRegistry:
    def __init__(self, adapter):
        self.adapter = adapter
        self.model = adapter.model

    def weight_targets(self) -> list[str]:
        return [n for n, _ in self.model.named_parameters()]

    def activation_targets(self) -> list[str]:
        names = [
            n
            for n, m in self.model.named_modules()
            if isinstance(m, _ACTIVATION_CLASSES)
        ]
        names.append("lm_head")  # output logits
        return names

    def kv_targets(self) -> list[str]:
        # one cache buffer per (layer, which) — e.g. "kv.2.k"
        n_layer = self.model.config.n_layer
        return [f"kv.{i}.{w}" for i in range(n_layer) for w in ("k", "v")]

    # --- sampling ---------------------------------------------------------
    def random_site(self, rng: np.random.Generator, kind: FaultKind,
                    region: Region) -> FaultSite:
        if region is Region.WEIGHT:
            return self._random_weight_site(rng, kind)
        if region is Region.KV_CACHE:
            return FaultSite(region=Region.KV_CACHE, target=rng.choice(self.kv_targets()))
        return self._random_activation_site(rng)

    def _random_weight_site(self, rng, kind) -> FaultSite:
        params = dict(self.model.named_parameters())
        name = rng.choice(self.weight_targets())
        t = params[name]
        if kind is FaultKind.SEL:
            # Latch-up disables a whole region; no element/bit needed.
            return FaultSite(region=Region.WEIGHT, target=name)
        index = tuple(int(rng.integers(0, s)) for s in t.shape)
        bit = int(rng.integers(0, t.element_size() * 8))
        return FaultSite(region=Region.WEIGHT, target=name, index=index, bit=bit)

    def _random_activation_site(self, rng) -> FaultSite:
        name = rng.choice(self.activation_targets())
        # index/bit resolved at runtime inside the hook (shape depends on seq len).
        return FaultSite(region=Region.ACTIVATION, target=name)

    def sample_event(
        self,
        rng: np.random.Generator,
        kind: FaultKind,
        *,
        max_step: int,
        seed: int,
        region: Region | None = None,
    ) -> FaultEvent:
        region = region or KIND_REGION[kind]
        site = self.random_site(rng, kind, region)
        # Default persistence per kind.
        if kind in (FaultKind.SET,):
            persistence = Persistence.TRANSIENT
        elif kind in (FaultKind.STUCK_AT, FaultKind.SEL):
            persistence = Persistence.PERMANENT
        else:
            persistence = Persistence.SESSION

        # Weight faults load at t=0; activation/KV faults fire at a token step.
        # KV faults need at least one prior cached entry, so they start at step 1.
        if region is Region.ACTIVATION:
            token_step = int(rng.integers(0, max(1, max_step)))
        elif region is Region.KV_CACHE:
            token_step = int(rng.integers(1, max(2, max_step)))
        else:
            token_step = None

        return FaultEvent(
            kind=kind,
            site=site,
            persistence=persistence,
            n_bits=int(rng.integers(2, 5)) if kind is FaultKind.MBU else 1,
            token_step=token_step,
            stuck_level=int(rng.integers(0, 2)),
            seed=seed,
        )
