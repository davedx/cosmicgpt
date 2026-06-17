"""Self-contained HTML report assembler (ARCHITECTURE.md §10.5).

``build_report`` stitches the token-diff (View A) and timeline/raster (View B) into one
standalone HTML file from a single ``RunTrace``. ``build_comparison`` (View C) overlays
several traces — e.g. one per orbit — for direct visual comparison. Everything is inline
(CSS + SVG), so the output is emailable/archivable with no external assets.
"""

from __future__ import annotations

import pathlib

from ..eval.trace import RunTrace
from .diffview import render_html_diff
from .svg import Series, bar_chart, line_chart
from .timeline import render_divergence_raster, render_timeline_svg

_CSS = """
body{background:#0d1117;color:#c9d1d9;font-family:ui-monospace,SFMono-Regular,monospace;margin:0;padding:24px}
h1{font-size:18px}h2{font-size:14px;color:#8b949e;border-bottom:1px solid #21262d;padding-bottom:4px;margin-top:28px}
h3{font-size:12px;color:#8b949e;margin:0 0 6px}
.summary{display:flex;flex-wrap:wrap;gap:8px;margin:8px 0}
.chip{background:#161b22;border:1px solid #30363d;border-radius:6px;padding:4px 10px;font-size:12px}
.chip b{color:#58a6ff}
.diff{display:flex;gap:16px}.col{flex:1;min-width:0}
.txt{background:#161b22;border:1px solid #30363d;border-radius:6px;padding:10px;white-space:pre-wrap;
     word-break:break-all;font-size:12px;line-height:1.5;max-height:300px;overflow:auto}
.txt.clean{color:#8b949e}
.bad{background:#f8514933;color:#ffa198;border-radius:2px}.ok{color:#7ee787}
table{border-collapse:collapse;font-size:12px;margin-top:8px}td,th{border:1px solid #30363d;padding:4px 10px;text-align:left}
.fm{font-weight:bold}
.fm-silent_correct{color:#7ee787}.fm-subtle_wrong{color:#d29922}.fm-repetition{color:#db6d28}
.fm-garbage{color:#f85149}.fm-nan_garbage{color:#ff7b72}.fm-crash{color:#a371f7}
svg{margin:6px 0;max-width:100%}
"""

_PALETTE = ["#58a6ff", "#f85149", "#7ee787", "#d29922", "#db6d28", "#a371f7"]


def _doc(title: str, body: str) -> str:
    return (f"<!doctype html><html><head><meta charset='utf-8'><title>{title}</title>"
            f"<style>{_CSS}</style></head><body>{body}</body></html>")


def _chip(label: str, value) -> str:
    return f'<span class="chip">{label} <b>{value}</b></span>'


def _summary(trace: RunTrace) -> str:
    steps = trace.steps
    mean_kl = sum(s.kl for s in steps) / len(steps) if steps else 0.0
    diverged = sum(1 for s in steps if s.diverged)
    cond = trace.condition
    src = f"orbit={cond['orbit']}" if cond.get("orbit") else f"{cond.get('kind')}/{cond.get('region')}"
    ttf = f"{trace.time_to_failure_s:.3g}s" if trace.time_to_failure_s is not None else "—"
    chips = [
        f'<span class="chip">failure <b class="fm fm-{trace.failure_mode}">{trace.failure_mode}</b></span>',
        _chip("source", src),
        _chip("faults", cond.get("n_faults", "—")),
        _chip("time-to-failure", ttf),
        _chip("mean KL", f"{mean_kl:.3g}"),
        _chip("diverged", f"{diverged}/{len(steps)}"),
    ]
    return '<div class="summary">' + "".join(chips) + "</div>"


def build_report(trace: RunTrace) -> str:
    body = [
        f"<h1>CosmicGPT — {trace.scenario_id} (seed {trace.seed})</h1>",
        _summary(trace),
        "<h2>Output diff</h2>",
        render_html_diff(trace.clean_text, trace.corrupt_text),
        "<h2>Degradation over time</h2>",
        render_timeline_svg(trace),
        render_divergence_raster(trace),
    ]
    return _doc(f"CosmicGPT {trace.scenario_id}", "".join(body))


def build_comparison(traces: list[RunTrace], *, title: str = "Condition comparison") -> str:
    # Overlay KL curves; bar-chart mean KL per condition; tabulate outcomes.
    def label(t: RunTrace) -> str:
        c = t.condition
        return c["orbit"] if c.get("orbit") else f"{c.get('kind')}/{c.get('region')}"

    kl_series = [
        Series(label(t), _PALETTE[i % len(_PALETTE)], [s.kl for s in t.steps])
        for i, t in enumerate(traces)
    ]
    labels = [label(t) for t in traces]
    mean_kls = [sum(s.kl for s in t.steps) / len(t.steps) if t.steps else 0.0 for t in traces]

    rows = "".join(
        f"<tr><td>{label(t)}</td>"
        f'<td class="fm fm-{t.failure_mode}">{t.failure_mode}</td>'
        f"<td>{t.condition.get('n_faults','—')}</td>"
        f"<td>{'—' if t.time_to_failure_s is None else f'{t.time_to_failure_s:.3g}s'}</td>"
        f"<td>{mk:.3g}</td></tr>"
        for t, mk in zip(traces, mean_kls)
    )
    body = [
        f"<h1>{title}</h1>",
        "<h2>KL divergence over time, by condition</h2>",
        line_chart(kl_series, y_label="KL (nats)", x_label="token step", height=260),
        "<h2>Mean KL by condition</h2>",
        bar_chart(labels, mean_kls, y_label="mean KL"),
        "<h2>Outcomes</h2>",
        "<table><tr><th>condition</th><th>failure mode</th><th>faults</th>"
        "<th>time-to-failure</th><th>mean KL</th></tr>" + rows + "</table>",
    ]
    return _doc(title, "".join(body))


def save_report(html: str, path: str | pathlib.Path) -> pathlib.Path:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html)
    return path
