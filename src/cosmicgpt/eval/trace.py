"""RunTrace — the per-step record the visualization layer consumes.

Metrics rows are too lossy to plot from, so a run also emits a ``RunTrace``: enough
per-step detail to reconstruct *what happened over time* (token divergence, per-step KL,
which faults landed when) without re-running inference. Persisted as JSON so every chart
is regenerable offline (ARCHITECTURE.md §10.1).
"""

from __future__ import annotations

import json
import pathlib

from pydantic import BaseModel


class StepRecord(BaseModel):
    token_step: int
    sim_time: float          # seconds into the (mission) timeline
    clean_token: int
    corrupt_token: int
    diverged: bool
    kl: float                # KL(clean || corrupt) over the output distribution, nats
    events_applied: int      # faults that landed at this step
    cumulative_events: int
    event_labels: list[str] = []  # short "[KIND/region]" tags for annotation


class RunTrace(BaseModel):
    scenario_id: str
    seed: int
    condition: dict
    clean_text: str
    corrupt_text: str
    failure_mode: str
    first_divergence_step: int | None
    time_to_failure_s: float | None
    steps: list[StepRecord]

    def save(self, path: str | pathlib.Path) -> pathlib.Path:
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2))
        return path

    @classmethod
    def load(cls, path: str | pathlib.Path) -> "RunTrace":
        return cls.model_validate(json.loads(pathlib.Path(path).read_text()))
