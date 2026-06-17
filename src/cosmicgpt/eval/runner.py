"""ExperimentRunner — baseline vs. corrupted generation.

1. Build a clean nanoGPT, generate a traced baseline.
2. Clone it, get faults (manual kind/region, or the flux scheduler), arm the injector
   (weight mutations + activation hooks + KV-cache hooks), regenerate with the *same*
   generation seed so any difference is attributable to the faults.
3. Diff the streams, assemble a per-step ``RunTrace``, and classify the failure mode.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..config import Scenario
from ..environment.scheduler import schedule_events
from ..faults.injector import FaultInjector, InjectionResult
from ..faults.types import FaultKind, Region
from ..model.adapter import ModelAdapter
from ..model.sites import FaultRegistry
from .classify import FailureMode, classify
from .metrics import DiffMetrics, kl_divergence, token_diff
from .trace import RunTrace, StepRecord

DEFAULT_SECONDS_PER_TOKEN = 0.01


@dataclass
class RunResult:
    scenario: Scenario
    clean_ids: list[int]
    corrupt_ids: list[int]
    clean_text: str
    corrupt_text: str
    metrics: DiffMetrics
    failure_mode: FailureMode
    trace: RunTrace
    injections: list[InjectionResult] = field(default_factory=list)
    crashed: bool = False
    error: str | None = None
    schedule_summary: str | None = None


def run_scenario(scenario: Scenario) -> RunResult:
    clean = ModelAdapter.build(seed=scenario.model_seed, checkpoint=scenario.checkpoint)
    clean_ids, clean_steps = clean.generate_traced(
        scenario.prompt, scenario.max_new_tokens, seed=scenario.gen_seed
    )
    prompt_len = len(clean.encode(scenario.prompt) or [0])

    corrupt = clean.clone()
    registry = FaultRegistry(corrupt)
    rng = np.random.default_rng(scenario.fault_seed)

    summary = None
    if scenario.mission is not None:
        sched = schedule_events(
            scenario.mission, registry, corrupt, max_step=scenario.max_new_tokens, rng=rng
        )
        events = sched.events
        summary = (f"orbit={scenario.mission.orbit} λ={sched.lam:.3g}/s "
                   f"over {sched.duration_s:.3g}s → E[faults]={sched.expected:.3g}, "
                   f"sampled={len(events)}")
    else:
        kind = FaultKind(scenario.fault_kind)
        region = Region(scenario.region) if scenario.region else None
        events = [
            registry.sample_event(
                rng, kind, max_step=scenario.max_new_tokens,
                seed=int(rng.integers(0, 2**31)), region=region,
            )
            for _ in range(scenario.n_flips)
        ]

    injector = FaultInjector(corrupt, events)
    crashed, error = False, None
    corrupt_ids, corrupt_steps = clean_ids, clean_steps
    try:
        with injector.armed():
            corrupt_ids, corrupt_steps = corrupt.generate_traced(
                scenario.prompt, scenario.max_new_tokens,
                seed=scenario.gen_seed, step_hook=injector.begin_step,
                cache_hook=injector.on_cache,
            )
    except Exception as exc:  # SEL/SEFI can drive a hard failure — record, don't propagate
        crashed, error = True, f"{type(exc).__name__}: {exc}"

    metrics = token_diff(clean_ids, corrupt_ids)
    nonfinite = any(r.became_nonfinite for r in injector.log)
    generated = corrupt_ids[prompt_len:]
    failure_mode = classify(
        generated, identical=metrics.identical, frac_diverged=metrics.frac_diverged,
        crashed=crashed, nonfinite=nonfinite,
    )

    spt = scenario.mission.seconds_per_token if scenario.mission else DEFAULT_SECONDS_PER_TOKEN
    trace = _build_trace(
        scenario, clean.decode(clean_ids), corrupt.decode(corrupt_ids),
        clean_steps, corrupt_steps, injector.log, failure_mode, spt,
    )

    return RunResult(
        scenario=scenario,
        clean_ids=clean_ids,
        corrupt_ids=corrupt_ids,
        clean_text=clean.decode(clean_ids),
        corrupt_text=corrupt.decode(corrupt_ids),
        metrics=metrics,
        failure_mode=failure_mode,
        trace=trace,
        injections=injector.log,
        crashed=crashed,
        error=error,
        schedule_summary=summary,
    )


def _build_trace(scenario, clean_text, corrupt_text, clean_steps, corrupt_steps,
                 injections, failure_mode, spt) -> RunTrace:
    # Bucket faults by the step they landed on (load-time weight faults -> step 0).
    by_step: dict[int, list[str]] = {}
    for r in injections:
        ts = r.event.token_step if r.event.token_step is not None else 0
        by_step.setdefault(ts, []).append(f"[{r.event.kind.value}/{r.event.site.region.value}]")

    steps: list[StepRecord] = []
    cumulative = 0
    first_div = None
    n = min(len(clean_steps), len(corrupt_steps))
    for k in range(n):
        c_tok, c_probs = clean_steps[k]
        x_tok, x_probs = corrupt_steps[k]
        labels = by_step.get(k, [])
        cumulative += len(labels)
        diverged = c_tok != x_tok
        if diverged and first_div is None:
            first_div = k
        steps.append(StepRecord(
            token_step=k, sim_time=k * spt, clean_token=c_tok, corrupt_token=x_tok,
            diverged=diverged, kl=kl_divergence(c_probs, x_probs),
            events_applied=len(labels), cumulative_events=cumulative, event_labels=labels,
        ))

    condition = {
        "orbit": scenario.mission.orbit if scenario.mission else None,
        "kind": None if scenario.mission else scenario.fault_kind,
        "region": None if scenario.mission else scenario.region,
        "n_faults": len(injections),
    }
    return RunTrace(
        scenario_id=scenario.name, seed=scenario.fault_seed, condition=condition,
        clean_text=clean_text, corrupt_text=corrupt_text,
        failure_mode=failure_mode.value, first_divergence_step=first_div,
        time_to_failure_s=(first_div * spt) if first_div is not None else None,
        steps=steps,
    )
