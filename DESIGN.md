# CosmicGPT — Design

## High-level goal

Build a simulator that tests how the **output of GPT-style inference degrades under
space conditions**, such as those an orbital or deep-space AI inference payload
(e.g. a SpaceX AI satellite) would face. The canonical example is a **cosmic ray
flipping a random bit** in memory mid-inference, but the goal is broader: model the
full range of radiation- and environment-induced faults that can corrupt a model's
weights, activations, KV cache, or control flow, and measure the resulting effect on
generated output.

The simulator is a **fault-injection harness around a real (or mock) inference
engine**. We perturb the model's state according to a configurable fault model, run
inference, and compare the corrupted output against a clean baseline.

### Why this matters

Spaceborne compute lacks the thick atmospheric and magnetospheric shielding that
protects terrestrial datacenters. Radiation-induced **Single Event Effects (SEEs)**
are routine in orbit, and large neural networks have a huge memory footprint — billions
of parameters held in DRAM/HBM/SRAM — giving cosmic rays an enormous cross-section to
hit. We want to answer questions like:

- How many bit flips does it take to noticeably corrupt GPT output?
- Which parts of the model are most sensitive (weights vs. activations vs. KV cache vs.
  logits vs. the sampler's RNG state)?
- Do faults manifest as subtle quality regressions, hallucinations, repetition loops,
  garbage tokens, or hard crashes?
- How effective are mitigations (ECC, redundancy, checksums, voting, re-inference)?

## Conditions to simulate

### 1. Single Event Effects (SEEs) — the core

| Effect | Description | Simulation knob |
|---|---|---|
| **SEU (Single Event Upset)** | A single bit flip in memory or a register. | Flip 1 bit at a random location. |
| **MBU (Multi-Bit Upset)** | A single particle flips multiple adjacent bits. | Flip N spatially-correlated bits. |
| **SET (Single Event Transient)** | A transient glitch in combinational logic, corrupting a computed value. | Perturb an intermediate activation/result for one op. |
| **SEFI (Single Event Functional Interrupt)** | A particle puts a device into a bad state (e.g. control logic), causing a hang or reset. | Inject a stall, NaN cascade, or forced restart mid-inference. |
| **SEL (Single Event Latch-up)** | A particle triggers a parasitic short; potentially destructive without power cycling. | Model as a hard fault / device-offline event. |
| **Stuck-at faults** | A cell permanently stuck at 0 or 1 (cumulative damage). | Pin a bit to a fixed value for the rest of the run. |

### 2. Where the fault lands (fault site)

The same bit flip has very different consequences depending on *what* it hits:

- **Model weights** — persistent corruption; affects every token until corrected.
  Subdivide by tensor type (attention, MLP, embeddings, layernorm) and by bit position
  within the numeric format.
- **Activations / hidden states** — transient, affects the current forward pass.
- **KV cache** — corrupts attention context; effect compounds over a long generation.
- **Logits / output distribution** — directly biases token selection.
- **Sampler RNG state** — changes which token is sampled (subtle but reproducible drift).
- **Embedding / tokenizer tables** — corrupts input representation.
- **Control flow / instruction memory** — loop counters, layer indices, pointers →
  crashes, infinite loops, skipped layers.
- **Numeric format sensitivity** — a flip in the **exponent/sign** of a float (FP32,
  FP16, BF16) is catastrophic; a flip in a low mantissa bit may be negligible. For
  quantized models (INT8/INT4), model the dequantization scale and zero-point as
  high-value targets.

### 3. Radiation environment & flux

The *rate* and *type* of events depend on orbit and space weather. We want presets:

- **Galactic Cosmic Rays (GCR)** — steady, high-energy background; baseline upset rate.
- **Solar Particle Events (SPE) / solar flares** — bursty, orders-of-magnitude flux
  spikes. Model as time-varying event rate (e.g. a Poisson process whose λ jumps).
- **Trapped radiation belts** — Van Allen belts; **South Atlantic Anomaly (SAA)**
  passes give periodic LEO flux spikes.
- **Total Ionizing Dose (TID)** — cumulative degradation over mission lifetime;
  gradually raises the baseline error rate and shifts timing margins.
- **Orbit presets**: LEO (with SAA), GEO, polar/SSO, cislunar, interplanetary —
  each mapping to a default flux and event-mix profile.

Flux should be expressible in physical-ish units (upsets per bit per day, scaled by
memory size) and as an abstract "events per N tokens / per second" for convenience.

### 4. Temporal model

- **When** during inference the fault occurs: before load, during prompt prefill,
  mid-generation at token *k*, between layers.
- **Persistence**: transient (one op), session (until reload), or permanent (stuck-at).
- **Burst correlation**: SPEs cause clustered upsets in a short window.
- Event arrival modeled as a **Poisson process** (configurable rate), optionally
  modulated by an orbit timeline (SAA passes, flare schedule).

### 5. Secondary / environmental stressors (stretch)

Beyond direct radiation hits — relevant to a real satellite payload:

- **Thermal extremes & cycling** — affects clock margins, can amplify SET rates.
- **Power brownouts / bus voltage droop** — partial compute, truncated generation.
- **Memory ECC behavior** — single-bit correct, double-bit detect-but-fail; model the
  ECC layer explicitly so we can test it as a mitigation.
- **Radiation-induced timing errors** — clock skew, missed deadlines.

## What we measure (output metrics)

Compare corrupted runs against the clean baseline:

- **Token-level divergence** — first divergent token, edit distance, KL divergence of
  output distributions.
- **Semantic degradation** — embedding similarity, task accuracy (for benchmarked
  prompts), LLM-as-judge quality scoring.
- **Failure-mode taxonomy** — classify outcomes: silent-correct, subtle-wrong,
  hallucination, repetition/loop, garbage/non-text, refusal, crash/hang, NaN.
- **Sensitivity maps** — fault-rate vs. output-corruption curves, and per-fault-site
  vulnerability heatmaps ("Architectural Vulnerability Factor" per tensor/layer).
- **Time-to-failure** — at a given flux, how long until output is unusable.

## Mitigations to evaluate (so the sim is useful, not just scary)

The simulator should let us toggle defenses and quantify their benefit:

- **ECC / SECDED** memory protection.
- **Redundancy & voting** — TMR, dual/triple inference with majority vote.
- **Checksums / scrubbing** of weights, with periodic refresh from clean storage.
- **Re-inference / retry** on anomaly detection.
- **Numeric format hardening** — preferring formats whose bit-flip blast radius is
  smaller, or clamping/sanitizing activations (NaN/Inf guards).
- **Output sanity checks** — perplexity gating, repetition detection.

## Architecture sketch

```
                 ┌────────────────────┐
   fault model → │  Fault Scheduler   │ ← orbit/flux/time presets
   (SEU/MBU/...)  └─────────┬──────────┘
                            │ inject(event)
   prompt ───────► ┌────────▼──────────┐ ──► corrupted output
                   │ Inference Engine  │
   clean baseline  │  (hookable state) │ ──► clean output (no inject)
                   └────────┬──────────┘
                            │
                   ┌────────▼──────────┐
                   │  Metrics / Diff   │ ──► report, sensitivity maps
                   └───────────────────┘
```

Key components:

1. **Fault model / scheduler** — generates events (type, site, timing, persistence)
   from a config or orbit preset; Poisson-driven timeline.
2. **Inference engine adapter** — wraps the model so state (weights, activations, KV
   cache, RNG, logits) is *addressable and mutable*. Backend is **nanoGPT**
   (Karpathy's small GPT, e.g. a char-level or tiny-Shakespeare model) — small enough
   to run thousands of trials cheaply, real enough that bit-position and tensor-site
   sensitivity are meaningful. The adapter is kept pluggable so a larger GPT can be
   swapped in later to check whether findings generalize.
3. **Injector** — applies a bit flip / value perturbation at the targeted site at the
   targeted time.
4. **Mitigation layer** — optional ECC/voting/scrubbing wrappers around the engine.
5. **Evaluator** — runs N trials, compares to baseline, classifies failure modes,
   emits metrics and plots.
6. **Experiment runner / config** — declarative scenarios (orbit, flux, model,
   mitigation) for reproducible sweeps.

## Decisions

- **Inference backend: nanoGPT.** Use Karpathy's nanoGPT as the model under test —
  small enough for fast, high-trial-count sweeps; a real transformer so weight/activation
  bit-flip sensitivity is genuine. Kept behind a pluggable adapter so a bigger GPT can
  be substituted later to test generalization.

## Flux → bit-upset rate: choosing an abstraction level

We flip bits in a PyTorch tensor, not in real silicon, so we never get particle flux
"for free." We have to *choose* how physically faithful the rate model is. Options:

| Level | You specify | Fidelity | Effort |
|---|---|---|---|
| **Abstract rate** | events per N tokens, or λ upsets/sec | Low, but intuitive & tunable | Trivial |
| **Scaled physical** *(planned)* | published upsets·bit⁻¹·day⁻¹ × model memory footprint → event rate; orbit presets scale the one number | Medium — physically motivated | Moderate |
| **Full device model** | LET spectra, per-cell critical charge, measured cross-section curves | High, matches beam-test data | Very high; needs chip data we don't have |

**Decision: scaled-physical (middle tier).** Take a representative
upsets-per-bit-per-day figure from space-radiation literature for common DRAM/SRAM,
multiply by the model's bit count to get a Poisson event rate, and let orbit/space-weather
presets (LEO, GEO, SAA pass, solar storm) scale that single number. Physically grounded
and credible without pretending to simulate silicon we can't characterize. The abstract
rate remains available as a manual override for sweeps.

## Open questions

- Determinism & reproducibility: seed control so a given fault timeline replays exactly.
- Scale: do findings on nanoGPT generalize to billion-parameter GPTs? (Validate in
  roadmap stage 6.)
- Which published upsets·bit⁻¹·day⁻¹ baseline and orbit-scaling factors to adopt.

## Roadmap (suggested)

1. **MVP** — nanoGPT + single random weight/activation bit flip + token-diff
   metric. Prove the loop end-to-end.
2. **Fault model** — full SEE taxonomy, fault sites, numeric-format awareness, Poisson timing.
3. **Environment presets** — orbit/flux profiles, SPE bursts, SAA, TID drift.
4. **Metrics & failure taxonomy** — sensitivity maps, LLM-judge scoring, dashboards.
5. **Mitigations** — ECC, voting, scrubbing; quantify cost/benefit.
6. **Real backend** — plug in an actual GPT model and validate the abstraction.
