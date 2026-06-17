"""Injector: turns ``FaultEvent``s into concrete mutations and runtime hooks.

Three mechanisms, dispatched by region:

* **Weight faults** mutate parameter memory once, at arm time (or a scheduled step);
  they persist for the run.
* **Activation faults** register forward hooks that perturb a module's output *during*
  a forward pass, gated on the current step. Hooking ``lm_head`` corrupts the logits.
* **KV-cache faults** mutate a cached key/value entry in place via a per-step cache
  hook. Because the cache is reused, a single transient strike *persists* and affects
  every later token that attends to it.

The mechanism itself (flip / multi-flip / stuck / NaN / zero) is shared across regions
and selected by ``FaultKind``. The generate loop calls :meth:`begin_step` and
:meth:`on_cache`; use :meth:`armed` to guarantee hook cleanup.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field

import numpy as np
import torch

from ..model.adapter import ModelAdapter
from .bitops import flip_tensor_bit_, set_tensor_bit_
from .types import FaultEvent, FaultKind, Persistence, Region


@dataclass
class InjectionResult:
    event: FaultEvent
    detail: str
    became_nonfinite: bool = False

    def describe(self) -> str:
        return f"[{self.event.kind.value}/{self.event.site.region.value}] {self.detail}"


@dataclass
class FaultInjector:
    adapter: ModelAdapter
    events: list[FaultEvent]
    log: list[InjectionResult] = field(default_factory=list)
    current_step: int = -1
    _handles: list = field(default_factory=list)
    _weight_by_step: dict = field(default_factory=dict)
    _kv_by_step: dict = field(default_factory=dict)

    # --- lifecycle --------------------------------------------------------
    def arm(self) -> None:
        # Bucket runtime faults by step so per-step dispatch is O(due faults), not
        # O(all faults) — high-flux runs can schedule thousands of events.
        for ev in self.events:
            region = ev.site.region
            if region is Region.WEIGHT:
                if ev.token_step is None:
                    self._apply_weight(ev)
                else:
                    self._weight_by_step.setdefault(ev.token_step, []).append(ev)
            elif region is Region.ACTIVATION:
                self._register_activation_hook(ev)
            elif region is Region.KV_CACHE:
                self._kv_by_step.setdefault(ev.token_step, []).append(ev)

    def begin_step(self, step: int) -> None:
        self.current_step = step
        for ev in self._weight_by_step.get(step, ()):
            self._apply_weight(ev)

    def on_cache(self, step: int, cache) -> None:
        for ev in self._kv_by_step.get(step, ()):
            self._corrupt_cache(ev, cache, step)

    def disarm(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    @contextlib.contextmanager
    def armed(self):
        self.arm()
        try:
            yield self
        finally:
            self.disarm()

    # --- shared corruption mechanism (activation + KV) -------------------
    def _apply_mechanism(self, flat: torch.Tensor, ev: FaultEvent,
                         rng: np.random.Generator, where: str) -> tuple[str, bool]:
        """Corrupt a flattened tensor in place per ``ev.kind``. Returns (detail, nonfinite)."""
        n = flat.numel()
        kind = ev.kind
        if kind is FaultKind.SEL:
            with torch.no_grad():
                flat.zero_()
            return f"latch-up: zeroed {where} ({n} elems)", False
        if kind is FaultKind.SEFI:
            idx = int(rng.integers(0, n))
            k = min(8, n - idx)
            with torch.no_grad():
                flat[idx : idx + k] = float("nan")
            return f"NaN injected into {where} ({k} elems @flat {idx})", True
        if kind is FaultKind.STUCK_AT:
            idx, bit = int(rng.integers(0, n)), int(rng.integers(0, 32))
            old, new, region = set_tensor_bit_(flat, idx, bit, ev.stuck_level)
            return (f"stuck bit {bit} ({region}) of {where}[{idx}] -> {ev.stuck_level}: "
                    f"{old:.4g} -> {new:.4g}", False)
        # SEU / SET / MBU: one or more correlated flips
        count = ev.n_bits if kind is FaultKind.MBU else 1
        idx0, bit = int(rng.integers(0, n)), int(rng.integers(0, 32))
        first = None
        for off in range(count):
            idx = min(idx0 + off, n - 1)
            old, new, region = flip_tensor_bit_(flat, idx, bit)
            if first is None:
                first = (idx, region, old, new)
        extra = f" (+{count - 1} adjacent)" if count > 1 else ""
        return (f"flipped bit {bit} ({first[1]}) of {where}[{first[0]}]{extra}: "
                f"{first[2]:.4g} -> {first[3]:.4g}", False)

    # --- weight mechanisms ------------------------------------------------
    def _param(self, name: str) -> torch.Tensor:
        return dict(self.adapter.model.named_parameters())[name].data

    def _apply_weight(self, ev: FaultEvent) -> None:
        t = self._param(ev.site.target)
        if ev.kind is FaultKind.SEL:
            with torch.no_grad():
                t.zero_()
            self._record(ev, f"latch-up: zeroed entire tensor {ev.site.target} ({t.numel()} elems)")
            return
        flat = t.view(-1)
        base = int(np.ravel_multi_index(ev.site.index, t.shape))
        if ev.kind is FaultKind.STUCK_AT:
            old, new, region = set_tensor_bit_(flat, base, ev.site.bit, ev.stuck_level)
            self._record(ev, f"stuck bit {ev.site.bit} ({region}) of {ev.site.target}"
                              f"[{base}] -> {ev.stuck_level}: {old:.4g} -> {new:.4g}")
        else:  # SEU or MBU
            count = ev.n_bits if ev.kind is FaultKind.MBU else 1
            first = None
            for off in range(count):
                idx = min(base + off, flat.numel() - 1)
                old, new, region = flip_tensor_bit_(flat, idx, ev.site.bit)
                if first is None:
                    first = (idx, region, old, new)
            extra = f" (+{count - 1} adjacent)" if count > 1 else ""
            self._record(ev, f"flipped bit {ev.site.bit} ({first[1]}) of {ev.site.target}"
                              f"[{first[0]}]{extra}: {first[2]:.4g} -> {first[3]:.4g}")

    # --- activation mechanisms -------------------------------------------
    def _register_activation_hook(self, ev: FaultEvent) -> None:
        module = dict(self.adapter.model.named_modules())[ev.site.target]
        self._handles.append(module.register_forward_hook(self._make_hook(ev)))

    def _active_now(self, ev: FaultEvent) -> bool:
        ts = ev.token_step or 0
        if ev.persistence is Persistence.TRANSIENT:
            return self.current_step == ts
        return self.current_step >= ts

    def _make_hook(self, ev: FaultEvent):
        def hook(module, inputs, output):
            if not isinstance(output, torch.Tensor) or not self._active_now(ev):
                return output
            out = output.contiguous().clone()  # contiguous so view(-1) shares storage
            detail, nonfinite = self._apply_mechanism(
                out.view(-1), ev, np.random.default_rng(ev.seed),
                f"{ev.site.target} output @step {self.current_step}",
            )
            self._record(ev, detail, nonfinite)
            return out

        return hook

    # --- KV-cache mechanism ----------------------------------------------
    def _corrupt_cache(self, ev: FaultEvent, cache, step: int) -> None:
        _, layer_s, which = ev.site.target.split(".")
        layer = int(layer_s)
        buf = cache.k[layer] if which == "k" else cache.v[layer]
        if buf is None:
            return
        detail, nonfinite = self._apply_mechanism(
            buf.view(-1), ev, np.random.default_rng(ev.seed),
            f"cache {ev.site.target} @step {step} (len {buf.size(2)})",
        )
        self._record(ev, detail, nonfinite)

    # --- logging ----------------------------------------------------------
    def _record(self, ev: FaultEvent, detail: str, nonfinite: bool = False) -> None:
        # Persistent activation faults would log every step; keep only the first.
        if ev.site.region is Region.ACTIVATION and any(r.event is ev for r in self.log):
            return
        self.log.append(InjectionResult(event=ev, detail=detail, became_nonfinite=nonfinite))
