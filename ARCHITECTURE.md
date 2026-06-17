# CosmicGPT — Technical / Architecture Proposal

Companion to [DESIGN.md](DESIGN.md). This document proposes the concrete technical
shape of the simulator: stack, module layout, data flow, key interfaces, and how the
two locked decisions (nanoGPT backend, scaled-physical flux model) are realized.

## 1. Stack

- **Language:** Python 3.11+.
- **ML:** PyTorch (nanoGPT is PyTorch). No training in scope — inference only; we load
  a pretrained nanoGPT checkpoint (e.g. char-level tiny-Shakespeare).
- **Config:** Pydantic models + YAML scenario files. Pydantic gives validation and
  typed config objects; YAML keeps experiments declarative and diffable.
- **CLI:** Typer (or argparse) — `cosmicgpt run scenario.yaml`.
- **Numerics / analysis:** NumPy, pandas for results; matplotlib for sensitivity plots.
- **Testing:** pytest. Determinism is a first-class test target.
- **Packaging:** `src/` layout, `pyproject.toml`, installable as `cosmicgpt`.

Deliberately lightweight: no web service, no DB. Results are Parquet/CSV + PNG on disk.
A dashboard is a later, optional layer.

## 2. The central idea: a hookable inference engine

Everything depends on being able to **read and mutate model state at well-defined
points during a forward pass**. nanoGPT is a plain `nn.Module`, which gives us three
complementary injection mechanisms:

1. **Weight injection (persistent):** mutate `model.state_dict()` tensors in place
   before / between forward passes. This models corrupted weights in memory.
2. **Activation injection (transient):** register PyTorch **forward hooks** on chosen
   submodules (attention, MLP, LayerNorm). The hook perturbs the output tensor of that
   op for the current pass only.
3. **Logits / sampler injection:** wrap the generation loop so we can corrupt the
   logits tensor, the RNG state, or the KV cache between token steps.

This means we do **not** fork nanoGPT's model code. We wrap it. The adapter owns the
generation loop so it can interleave fault scheduling with token generation.

```
ModelAdapter (wraps nanoGPT)
  ├─ named, addressable fault sites  → FaultSite registry
  ├─ forward hooks for activations
  ├─ owns the token-by-token generate() loop
  └─ exposes: weights, activations, kv_cache, logits, rng_state
```

## 3. Module layout

```
src/cosmicgpt/
  model/
    nanogpt.py         # vendored/imported nanoGPT GPT module
    adapter.py         # ModelAdapter: hookable wrapper + generate loop
    sites.py           # FaultSite registry: enumerate addressable targets
  faults/
    types.py           # SEU, MBU, SET, SEFI, SEL, StuckAt dataclasses
    injector.py        # applies a FaultEvent to live model state
    bitops.py          # float/int bit-flip primitives (FP32/FP16/BF16/INT8)
  environment/
    flux.py            # scaled-physical rate model (upsets·bit⁻¹·day⁻¹ → λ)
    presets.py         # orbit presets: LEO/GEO/SAA/solar-storm
    scheduler.py       # Poisson timeline → ordered FaultEvent stream
  mitigations/
    ecc.py             # SECDED single-correct/double-detect wrapper
    voting.py          # TMR / N-way re-inference + majority vote
    scrubbing.py       # periodic weight refresh from clean copy
    guards.py          # NaN/Inf clamps, repetition/perplexity gates
  eval/
    runner.py          # ExperimentRunner: baseline vs corrupted, N trials
    metrics.py         # token-diff, KL, embedding sim, time-to-failure
    classify.py        # failure-mode taxonomy classifier
    trace.py           # per-step RunTrace recorder (the data viz consumes)
  viz/
    diffview.py        # token-level clean-vs-corrupted diff rendering
    timeline.py        # degradation-over-time plots (two time axes)
    compare.py         # cross-condition small-multiples & heatmaps
    report.py          # assembles a self-contained HTML report
    dashboard.py       # optional Streamlit app over saved RunTraces
  config.py            # Pydantic scenario schema
  cli.py               # Typer entrypoint
scenarios/             # YAML experiment definitions
tests/
```

## 4. Core data model

```python
# faults/types.py
class FaultSite(BaseModel):
    region: Literal["weights","activation","kv_cache","logits","rng","embedding"]
    tensor: str              # e.g. "transformer.h.3.attn.c_attn.weight"
    index: tuple[int, ...]   # element within the tensor
    bit: int                 # bit position within the element's encoding

class FaultEvent(BaseModel):
    t: float                 # sim-time (seconds) of the event
    token_step: int | None   # generation step it lands on (resolved at runtime)
    kind: Literal["SEU","MBU","SET","SEFI","SEL","STUCK_AT"]
    site: FaultSite
    persistence: Literal["transient","session","permanent"]
    n_bits: int = 1          # >1 for MBU (spatially correlated)
```

The **scheduler** produces an ordered `list[FaultEvent]`; the **injector** consumes
events and applies them to the adapter's live state at the right moment. Decoupling
"when/where" (scheduler) from "how to mutate" (injector) keeps the fault model and the
numeric mechanics independent.

## 5. Flux model (the scaled-physical decision, concretely)

```python
# environment/flux.py
rate_per_bit_per_sec = base_upset_rate_bit_day / 86400 * orbit.scale
total_rate = rate_per_bit_per_sec * model.total_bits        # λ for Poisson
```

- `base_upset_rate_bit_day` — a single DRAM/SRAM figure. **v1**: crudely set to ~1e-6,
  the median of the target constellation's 500–2000 km band (~1250 km); a hard-coded
  constant, not yet a function of altitude/inclination.
- `orbit.scale` — a dimensionless multiplier per preset, relative to that baseline
  (LEO≈1, SAA pass≫1, GEO, solar-storm bursts). Presets live in `presets.py`.
- Bursts (SPE/solar flare, SAA pass) modeled as a **time-varying λ(t)** — a piecewise
  or modulated Poisson process over a mission timeline.
- `model.total_bits` comes straight from the adapter (params × dtype width), so the
  rate scales automatically with whatever model is loaded.

An `abstract` mode bypasses the physics and takes `events_per_n_tokens` directly, for
controlled sensitivity sweeps.

## 6. Data flow per trial

```
scenario.yaml ─► Config ─► ExperimentRunner
                              │
          ┌───────────────────┼────────────────────┐
          ▼                   ▼                    ▼
   build flux λ        load nanoGPT          fix seeds
          │            (clean copy kept)          │
          ▼                                        ▼
   Scheduler ─► [FaultEvent…]            ┌─ baseline generate() ─► clean tokens
                     │                   │
                     ▼                   └─ corrupted generate():
            Injector + Adapter              at each token step, apply due events
                     │                      via weight/hook/logit injection
                     ▼                                 │
                 corrupted tokens ◄────────────────────┘
                     │
                     ▼
   Metrics (clean vs corrupted) ─► Classifier ─► row in results table
```

Run N trials (different fault seeds, same prompt) → aggregate → sensitivity curves and
per-site heatmaps.

## 7. Determinism

Critical, since baseline-vs-corrupted comparison is meaningless without it:

- Single master seed per trial → derives model RNG, sampler RNG, and the scheduler's
  Poisson stream.
- Baseline and corrupted runs share the **same** sampler seed, so any output difference
  is attributable to injected faults, not sampling noise.
- A `FaultEvent` list is serializable: a trial can be saved and **replayed exactly**.
- Greedy-decode mode available to remove sampling entirely when isolating effects.

## 8. Mitigations as wrappers

Each mitigation is a decorator around the adapter or generate loop, toggled in config —
so we measure cost/benefit by diffing runs with it on vs. off:

- **ECC** — intercept reads of a protected region; correct 1-bit, flag/fail 2-bit.
- **Voting/TMR** — run generation k times (or k model copies), majority-vote per token.
- **Scrubbing** — periodically overwrite weights from the retained clean copy.
- **Guards** — clamp NaN/Inf activations; perplexity/repetition gating on output.

## 9. Output & metrics

- Per-trial row: scenario id, seed, events, first-divergent-token, edit distance,
  output-distribution KL, embedding similarity, failure class, crashed?, time-to-failure.
- Aggregate: fault-rate vs corruption curves; **per-tensor / per-bit-position
  vulnerability heatmaps**; mitigation cost/benefit tables.
- Persisted as Parquet + matplotlib PNGs under `runs/<scenario>/<timestamp>/`.

## 10. Visualization & "clear examples"

The goal here is to make results *legible*: show concretely what a given condition did
to the model's output, and how that changes over time. This rests on one new piece of
infrastructure plus three view types and a report assembler.

### 10.1 The enabling data structure: `RunTrace`

Metrics rows are too lossy to visualize from. The runner additionally emits a
**`RunTrace`** — a per-step record of everything needed to reconstruct what happened:

```python
class StepRecord(BaseModel):
    token_step: int
    sim_time: float                # seconds into the mission timeline
    clean_token: int
    corrupt_token: int
    diverged: bool
    events_applied: list[FaultEvent]   # faults that landed at/before this step
    cumulative_events: int
    step_metrics: dict[str, float]     # per-step KL, logit shift, perplexity, NaN flag

class RunTrace(BaseModel):
    scenario_id: str
    seed: int
    condition: dict                # orbit preset, flux, mitigation flags
    clean_text: str
    corrupt_text: str
    steps: list[StepRecord]
```

`RunTrace` is serialized (JSON/Parquet) alongside the metrics row, so **every chart is
regenerable offline** from saved runs without re-running inference. This cleanly
separates *simulation* from *presentation* — the viz layer only ever reads traces.

### 10.2 View type A — token-level diff ("clear examples")

The concrete "here's what it produced" artifact. Renders clean vs. corrupted output
**side by side with per-token highlighting**: unchanged tokens neutral, diverged tokens
colored, and on hover/annotation the fault(s) responsible (`flipped bit 30 of
exponent in h.3.mlp.c_fc.weight`). Garbage/NaN/repetition runs get badges. This is the
screenshot that communicates the result in one glance. Output: HTML fragment (rich,
interactive) + a plain-text fallback for terminals/logs.

### 10.3 View type B — degradation over time (the key request)

There are **two distinct time axes**, and we visualize both:

1. **Intra-generation time** — within a single `generate()` call. A line/strip chart of
   a corruption metric (divergence rate, per-step KL, perplexity) across token steps,
   with **fault events marked on the axis**. Shows the moment a transient hit lands and
   how KV-cache corruption compounds downstream. A "divergence raster" (one row, one
   cell per token, colored clean→garbage) reads like a filmstrip of the output rotting.

2. **Mission time** — re-run the same prompt at intervals along a mission timeline while
   **permanent stuck-at faults and total-ionizing-dose accumulate**. Plot output quality
   vs. elapsed mission days. Pair it with a **filmstrip of the actual generated text** at
   t = 0h, 6h, 1d, 1wk … so you literally watch the satellite's output degrade over its
   lifetime. This is the headline narrative artifact.

For bursty conditions (SAA pass, solar storm) the timeline overlays λ(t) so spikes in
corruption line up visibly with flux spikes.

### 10.4 View type C — comparison across conditions

To answer "what happened under *different* conditions," small-multiples and aggregates:

- **Condition grid** — same prompt, one panel per orbit/flux/mitigation; degradation
  curves overlaid or as small multiples for direct visual comparison.
- **Sensitivity heatmaps** — fault-rate × fault-site → corruption (from §9), now as a
  first-class visual.
- **Mitigation cost/benefit** — quality-retained vs. condition, with/without each
  mitigation, as grouped bars.

### 10.5 Report assembler & dashboard

- **`viz/report.py`** stitches the above into a **single self-contained HTML file** per
  run (and per scenario-sweep): condition summary at top, the token diff, the two
  timeline views, then the comparison grid. Self-contained = inlined CSS + base64 PNGs,
  so it's emailable and archivable. This is the default deliverable of every run.
- **`viz/dashboard.py`** is an optional **Streamlit** app that loads saved `RunTrace`s
  and lets you scrub the mission-time slider, pick conditions, and step through tokens
  interactively. Optional because it reads the same artifacts the static report does —
  no extra simulation coupling.

### 10.6 Integration into the architecture

- The **runner** gains a `RunTrace` recorder (`eval/trace.py`) — its only new
  responsibility; it stays focused on running trials.
- The **viz/** package is strictly **downstream and read-only**: trace in → image/HTML
  out. It imports nothing from `model/`, `faults/`, or `environment/`, so visualization
  can evolve without touching the simulation core.
- The **CLI** gains `cosmicgpt report <run-dir>` (regenerate views from saved traces)
  and `cosmicgpt dashboard <runs-dir>`, plus `--report/--no-report` on `run`.
- Scenarios can declare a `mission_timeline` (sample points + duration) that tells the
  runner to produce the View-B mission-time series, not just a single generation.

## 11. Build order (maps to DESIGN roadmap)

1. **[done] Walking skeleton:** load nanoGPT, `generate()`, a single random weight
   bit-flip via `bitops` + injector, token-diff metric, one hardcoded scenario.
2. **[done] SEE taxonomy + activation injection:** `faults/types.py` (SEU/MBU/STUCK_AT/
   SEL/SET/SEFI), `model/sites.py` registry, forward-hook activation injection (logits
   reached via `lm_head`), step-gated transient/session/permanent persistence.
   *Finding: transient SET is mostly masked until KV-cache injection exists — see below.*
   RNG injection still TODO.
2b. **[done] KV-cache injection:** real incremental KV cache in attention (proven
    byte-identical to full recompute), exposed as `Region.KV_CACHE`. Faults mutate a
    cached k/v entry in place once; the corruption persists because the cache is reused
    by every later step's attention. Region is now an axis independent of fault kind
    (`--region weight|activation|kv_cache`).
3. **[done] Scheduler + scaled-physical flux + orbit presets + bursty λ(t):**
   `environment/flux.py` (rate = base·bit⁻¹·day⁻¹ × orbit_scale × mult × total_bits),
   `presets.py` (LEO/SAA/POLAR/GEO/INTERPLANETARY/SOLAR_STORM), `scheduler.py` (Poisson
   timeline → faults drawn from a weighted kind/region mix, pinned to token steps; burst
   window superimposes an extra Poisson process for solar-flare λ(t)). Driven by a
   `mission:` block or `--orbit`. *Finding: a single short inference in LEO is essentially
   fault-free at realistic rates — corruption needs SAA/storms or long exposure.*
4. **[done] Metrics + failure classifier + `RunTrace` recorder:** per-step KL divergence
   of the output distribution (`metrics.kl_divergence`, emitted via a generate
   `emit_hook`), a failure-mode classifier (`eval/classify.py`: silent/subtle/repetition/
   garbage/nan/crash), and `eval/trace.py` (`RunTrace`/`StepRecord`, JSON save/load). The
   runner now traces both runs and reports `failure_mode`, `time_to_failure`, mean KL;
   `--save` writes the trace. *Finding: KL shifts before the sampled token diverges —
   distribution damage precedes visible damage.*
5. **[done] Visualization:** trace-driven, pure-Python **inline SVG** (no matplotlib, so
   reports are self-contained). View A token-diff HTML (`viz/diffview.render_html_diff`),
   View B intra-generation timeline + divergence raster (`viz/timeline.py`), View C
   cross-condition comparison + bar chart + table (`viz/report.build_comparison`), and a
   standalone HTML assembler (`viz/report.build_report`). CLI: `run --report`, `report`,
   `compare`. *Remaining: mission-time multi-snapshot filmstrip (needs a re-run loop over
   accumulating permanent damage) and the optional Streamlit dashboard.*
6. Mitigation wrappers + cost/benefit experiments (and their comparison visuals).
7. Pluggable larger-GPT backend to test generalization.

> Note: a minimal token-diff view is worth pulling forward into the walking skeleton —
> seeing the corrupted text next to the clean text is the fastest sanity check that the
> whole loop works.

## 12. Key risks / things to nail early

- **bitops correctness** — flipping the right bit of an FP16/BF16/INT8 value is fiddly
  and error-prone; unit-test the encode→flip→decode round-trip exhaustively first. This
  is the foundation everything sits on.
- **Hook coverage** — confirm forward hooks actually intercept every tensor we claim as
  a fault site (some ops fuse).
- **Performance** — thousands of trials × per-token injection can be slow; keep the
  clean baseline cached and the model on GPU where available.
