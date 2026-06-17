"""CosmicGPT command-line interface (walking-skeleton subset)."""

from __future__ import annotations

import typer

from .config import Mission, Scenario
from .eval.runner import run_scenario
from .eval.trace import RunTrace
from .viz.diffview import render_text_diff
from .viz.report import build_comparison, build_report, save_report

_DIM, _RESET = "\033[2m", "\033[0m"

app = typer.Typer(add_completion=False, help="Simulate radiation faults on GPT inference.")


@app.callback()
def _main():
    """CosmicGPT — radiation-fault simulator for GPT inference."""


@app.command()
def run(
    scenario: str = typer.Argument(None, help="Path to a scenario YAML. Omit for defaults."),
    prompt: str = typer.Option(None, help="Override the scenario prompt."),
    n_flips: int = typer.Option(None, help="Override number of faults to inject."),
    kind: str = typer.Option(None, help="Fault kind: SEU|MBU|STUCK_AT|SEL|SET|SEFI."),
    region: str = typer.Option(None, help="Region override: weight|activation|kv_cache."),
    orbit: str = typer.Option(None, help="Radiation env -> flux scheduler: LEO|SAA|POLAR|GEO|INTERPLANETARY|SOLAR_STORM."),
    flux_mult: float = typer.Option(None, help="Manual multiplier on the upset rate."),
    tokens: int = typer.Option(None, help="Override max new tokens."),
    fault_seed: int = typer.Option(None, help="Override the fault RNG seed."),
    save: str = typer.Option(None, help="Write the per-step RunTrace JSON to this path."),
    report: str = typer.Option(None, help="Write a self-contained HTML report to this path."),
):
    """Run a scenario: baseline vs. corrupted generation, then show the diff."""
    sc = Scenario.load(scenario) if scenario else Scenario()
    if prompt is not None:
        sc.prompt = prompt
    if n_flips is not None:
        sc.n_flips = n_flips
    if kind is not None:
        sc.fault_kind = kind.upper()
    if region is not None:
        sc.region = region.lower()
    if orbit is not None:
        sc.mission = sc.mission or Mission()
        sc.mission.orbit = orbit.upper()
    if flux_mult is not None:
        sc.mission = sc.mission or Mission()
        sc.mission.flux_multiplier = flux_mult
    if tokens is not None:
        sc.max_new_tokens = tokens
    if fault_seed is not None:
        sc.fault_seed = fault_seed

    result = run_scenario(sc)

    if result.schedule_summary:
        typer.echo(f"{_DIM}{result.schedule_summary}{_RESET}\n")
    fault_desc = "\n  ".join(i.describe() for i in result.injections) or "none"
    typer.echo(render_text_diff(
        result.clean_text, result.corrupt_text,
        result.metrics.first_divergence, fault_desc,
    ))
    m = result.metrics
    tr = result.trace
    mean_kl = sum(s.kl for s in tr.steps) / len(tr.steps) if tr.steps else 0.0
    ttf = f"{tr.time_to_failure_s:.3g}s" if tr.time_to_failure_s is not None else "—"
    typer.echo("")
    status = f"CRASHED ({result.error})" if result.crashed else f"identical={m.identical}"
    if sc.mission is not None:
        source = f"orbit={sc.mission.orbit}  faults={len(result.injections)}"
    else:
        source = f"kind={sc.fault_kind}  region={sc.region or '(default)'}  flips={sc.n_flips}"
    typer.echo(
        f"scenario={sc.name}  {source}  tokens={m.n_tokens}  "
        f"diverged={m.n_diverged} ({m.frac_diverged:.0%})  {status}"
    )
    typer.echo(
        f"failure_mode={result.failure_mode.value}  time_to_failure={ttf}  "
        f"mean_KL={mean_kl:.3g} nats"
    )

    if save:
        path = tr.save(save)
        typer.echo(f"{_DIM}trace written to {path}{_RESET}")
    if report:
        path = save_report(build_report(tr), report)
        typer.echo(f"{_DIM}report written to {path}{_RESET}")


@app.command()
def report(
    trace: str = typer.Argument(..., help="Path to a saved RunTrace JSON."),
    out: str = typer.Option("report.html", "--out", "-o", help="Output HTML path."),
):
    """Regenerate a self-contained HTML report from a saved trace (no re-inference)."""
    path = save_report(build_report(RunTrace.load(trace)), out)
    typer.echo(f"report written to {path}")


@app.command()
def compare(
    orbits: str = typer.Option("LEO,SAA,SOLAR_STORM", help="Comma-separated orbits to sweep."),
    flux_mult: float = typer.Option(1e4, help="Flux multiplier applied to every orbit."),
    tokens: int = typer.Option(160, help="Tokens to generate per run."),
    fault_seed: int = typer.Option(1, help="Fault RNG seed (shared across orbits)."),
    out: str = typer.Option("comparison.html", "--out", "-o", help="Output HTML path."),
):
    """Run the same prompt under several orbits and write a comparison report (View C)."""
    traces = []
    for orbit in [o.strip().upper() for o in orbits.split(",") if o.strip()]:
        sc = Scenario(name=orbit, max_new_tokens=tokens, fault_seed=fault_seed,
                      mission=Mission(orbit=orbit, flux_multiplier=flux_mult))
        res = run_scenario(sc)
        traces.append(res.trace)
        typer.echo(f"{orbit:14s} failure={res.failure_mode.value}  faults={len(res.injections)}")
    path = save_report(build_comparison(traces), out)
    typer.echo(f"comparison written to {path}")


if __name__ == "__main__":
    app()
