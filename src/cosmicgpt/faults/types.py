"""The Single-Event-Effect (SEE) taxonomy as data.

Each ``FaultEvent`` says *what* kind of radiation effect, *where* it lands
(``FaultSite``), how long it lasts, and (for runtime faults) which generation step
it fires on. The injector turns these into concrete mutations / forward hooks.

See DESIGN.md §"Single Event Effects" for the physical meaning of each kind.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Region(str, Enum):
    WEIGHT = "weight"          # persistent parameter memory
    ACTIVATION = "activation"  # transient intermediate (incl. lm_head -> logits)
    KV_CACHE = "kv_cache"      # cached keys/values; corruption persists across steps


class FaultKind(str, Enum):
    SEU = "SEU"            # single bit flip
    MBU = "MBU"            # multi-bit upset: several spatially-correlated flips
    STUCK_AT = "STUCK_AT"  # a cell stuck at 0/1 (cumulative damage)
    SEL = "SEL"            # latch-up: a whole memory region goes dead
    SET = "SET"            # transient glitch in a computed activation
    SEFI = "SEFI"          # functional interrupt: NaN/garbage cascade


class Persistence(str, Enum):
    TRANSIENT = "transient"   # one forward pass / one token step
    SESSION = "session"       # from its step until end of run
    PERMANENT = "permanent"   # re-asserted every step (survives scrubbing, later)


# Which region each kind acts on.
KIND_REGION = {
    FaultKind.SEU: Region.WEIGHT,
    FaultKind.MBU: Region.WEIGHT,
    FaultKind.STUCK_AT: Region.WEIGHT,
    FaultKind.SEL: Region.WEIGHT,
    FaultKind.SET: Region.ACTIVATION,
    FaultKind.SEFI: Region.ACTIVATION,
}


@dataclass(frozen=True)
class FaultSite:
    """Where a fault lands.

    ``index``/``bit`` are ``None`` for activation faults whose tensor shape is only
    known at runtime (resolved inside the forward hook) and for region-wide faults
    like SEL.
    """

    region: Region
    target: str                       # parameter name or module name
    index: tuple[int, ...] | None = None
    bit: int | None = None


@dataclass
class FaultEvent:
    kind: FaultKind
    site: FaultSite
    persistence: Persistence
    n_bits: int = 1               # >1 for MBU
    token_step: int | None = None  # generation step it fires on (None = at load)
    stuck_level: int = 0           # for STUCK_AT: force bit to 0 or 1
    seed: int = 0                  # for resolving runtime randomness deterministically
