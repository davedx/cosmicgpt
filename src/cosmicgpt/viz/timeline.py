"""Degradation-over-time views (ARCHITECTURE.md §10.3, View B, intra-generation).

Reads a ``RunTrace`` and renders, over the generation timeline:
  * a line chart of per-step KL divergence and cumulative faults, with fault arrivals
    marked on the x-axis;
  * a "divergence raster" — one cell per token, green→red — that reads like a filmstrip
    of the output degrading.

(The mission-time filmstrip — re-running the prompt over accumulating permanent damage —
needs a multi-snapshot run loop and is left for a later iteration.)
"""

from __future__ import annotations

from ..eval.trace import RunTrace
from .svg import Series, heat_color, line_chart, raster_strip


def render_timeline_svg(trace: RunTrace) -> str:
    steps = trace.steps
    kl = [s.kl for s in steps]
    cum = [float(s.cumulative_events) for s in steps]
    markers = [s.token_step for s in steps if s.events_applied > 0]
    series = [
        Series("how scrambled (KL)", "#f85149", kl),
        Series("radiation hits so far", "#58a6ff", _normalize_to(cum, max(kl, default=1.0) or 1.0)),
    ]
    return line_chart(series, markers=markers, y_label="scramble", x_label="time during run  (character #)")


def render_divergence_raster(trace: RunTrace) -> str:
    # Color by KL intensity, but force diverged tokens to the hot end so flips stand out.
    kmax = max((s.kl for s in trace.steps), default=0.0) or 1.0
    colors = []
    for s in trace.steps:
        if s.diverged:
            colors.append("#f85149")
        else:
            colors.append(heat_color(0.5 * s.kl / kmax))
    return raster_strip(colors, title="clean → diverged (per token)")


def _normalize_to(values: list[float], target_max: float) -> list[float]:
    """Rescale a series so it shares the KL axis (cumulative faults is a co-plot)."""
    vmax = max(values, default=0.0) or 1.0
    return [v / vmax * target_max for v in values]
