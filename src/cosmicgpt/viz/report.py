"""Self-contained, human-readable HTML report assembler (ARCHITECTURE.md §10.5).

``build_report`` turns a single ``RunTrace`` into a standalone HTML page that a
non-expert can read: a plain-English verdict, labelled stat cards that explain what each
number means, the token-diff (View A), the degradation timeline + raster (View B), and a
glossary. ``build_comparison`` (View C) does the same across several runs. Everything is
inline (CSS + SVG) so the output needs no external assets.
"""

from __future__ import annotations

import pathlib

from ..eval.trace import RunTrace
from .diffview import render_html_diff
from .svg import Series, bar_chart, line_chart
from .timeline import render_divergence_raster, render_timeline_svg

_CSS = """
body{background:#0d1117;color:#c9d1d9;font-family:ui-monospace,SFMono-Regular,monospace;margin:0;
     padding:28px;max-width:900px;line-height:1.55}
h1{font-size:20px;margin:0 0 2px}.sub{color:#8b949e;font-size:13px;margin-bottom:18px}
h2{font-size:15px;color:#e6edf3;border-bottom:1px solid #21262d;padding-bottom:5px;margin-top:34px}
h3{font-size:12px;color:#8b949e;margin:0 0 6px}
p.note{color:#8b949e;font-size:13px;margin:6px 0 12px}
.verdict{font-size:16px;padding:14px 16px;border-radius:8px;border:1px solid #30363d;background:#161b22;margin:10px 0 4px}
.cards{display:flex;flex-wrap:wrap;gap:10px;margin:14px 0}
.card{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:10px 12px;min-width:150px;flex:1}
.card .big{font-size:20px;color:#58a6ff;font-weight:bold}
.card .lab{font-size:12px;color:#c9d1d9;margin-top:2px}
.card .exp{font-size:11px;color:#8b949e;margin-top:4px}
.diff{display:flex;gap:16px}.col{flex:1;min-width:0}
.txt{background:#161b22;border:1px solid #30363d;border-radius:6px;padding:10px;white-space:pre-wrap;
     word-break:break-all;font-size:12px;line-height:1.5;max-height:260px;overflow:auto}
.txt.clean{color:#8b949e}
.bad{background:#f8514955;color:#ffdcd7;border-radius:2px}.ok{color:#9aa5b1}
table{border-collapse:collapse;font-size:12px;margin-top:8px;width:100%}
td,th{border:1px solid #30363d;padding:5px 10px;text-align:left}th{color:#8b949e}
.legend{font-size:12px;color:#8b949e;margin:4px 0}
.glossary dt{color:#e6edf3;font-size:12px;margin-top:8px}.glossary dd{color:#8b949e;font-size:12px;margin:2px 0 0}
.fm-silent_correct{color:#7ee787}.fm-subtle_wrong{color:#d29922}.fm-repetition{color:#db6d28}
.fm-garbage{color:#f85149}.fm-nan_garbage{color:#ff7b72}.fm-crash{color:#a371f7}
svg{margin:6px 0;max-width:100%}
"""

_PALETTE = ["#58a6ff", "#f85149", "#7ee787", "#d29922", "#db6d28", "#a371f7"]

# Plain-English verdict per failure mode. The raw mode string is kept in the markup too.
_VERDICT = {
    "silent_correct": ("✅", "No visible damage.",
                       "The radiation flipped bits in the model's memory, but it produced "
                       "exactly the same text it would have with no radiation at all."),
    "subtle_wrong": ("⚠️", "Slightly off.",
                     "The output changed in a few places but still reads like normal model output."),
    "repetition": ("🔁", "Stuck in a loop.",
                   "The damage made the model collapse into repeating the same thing over and over."),
    "garbage": ("❌", "Garbled output.",
                "Most of the output is corrupted and no longer makes sense."),
    "nan_garbage": ("💥", "The model broke down.",
                    "A corrupted number (a 'NaN' — Not a Number) spread through the math and "
                    "wrecked the rest of the output."),
    "crash": ("🛑", "The model crashed.",
              "The corruption was severe enough that the model failed to finish running."),
}

_ORBIT_PLAIN = {
    "LEO": "Low Earth Orbit — well shielded by Earth's magnetic field; the calm baseline.",
    "SAA": "South Atlantic Anomaly — a region where the radiation belts dip low; a hotspot.",
    "POLAR": "Polar orbit — exposed at the magnetic poles.",
    "GEO": "Geostationary orbit — above the protective belts, more cosmic rays.",
    "INTERPLANETARY": "Deep space — full, unshielded galactic cosmic-ray flux.",
    "SOLAR_STORM": "Solar storm — a flare dumps a huge burst of particles; worst case.",
}


def _doc(title: str, body: str) -> str:
    return (f"<!doctype html><html><head><meta charset='utf-8'><title>{title}</title>"
            f"<style>{_CSS}</style></head><body>{body}</body></html>")


def _card(big: str, label: str, explain: str) -> str:
    return (f'<div class="card"><div class="big">{big}</div>'
            f'<div class="lab">{label}</div><div class="exp">{explain}</div></div>')


def _intro_paragraph() -> str:
    return (
        '<p class="note">This page shows what happened to a small AI language model when '
        'we <b>simulated cosmic radiation flipping bits in its memory</b> while it was '
        'generating text — the kind of thing an AI chip on a satellite has to survive. '
        'We run the model once normally, once under "radiation," and compare.</p>'
    )


def _gibberish_note() -> str:
    return (
        '<p class="note">Note: the demo model is tiny and <b>untrained</b>, so even the '
        'undamaged text looks like gibberish. That\'s fine here — what matters is '
        '<b>how much the radiation changed it</b>, shown in red.</p>'
    )


def _glossary() -> str:
    items = {
        "Bit-flip / fault": "Radiation can flip a single 1 to a 0 (or vice-versa) in the "
                            "model's memory. Each such flip is one 'fault'.",
        "Scramble score (KL)": "A measure of how differently the model 'chose' each "
                               "character compared to the undamaged run. 0 means identical; "
                               "higher means more distorted. (Technically: KL divergence, in nats.)",
        "NaN": "'Not a Number' — what you get from broken math (like 0÷0). Once one appears "
               "it tends to spread and ruin everything downstream.",
        "Time to first error": "How long into the run before the output first changed, "
                               "assuming the model emits ~100 characters per second.",
        "Orbit / environment": "Different places in space get very different amounts of "
                               "radiation — Low Earth Orbit is calm; a solar storm is extreme.",
    }
    rows = "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in items.items())
    return f'<h2>What the terms mean</h2><dl class="glossary">{rows}</dl>'


def _stat_cards(trace: RunTrace) -> str:
    steps = trace.steps
    mean_kl = sum(s.kl for s in steps) / len(steps) if steps else 0.0
    diverged = sum(1 for s in steps if s.diverged)
    n = len(steps)
    ttf = "never" if trace.time_to_failure_s is None else f"{trace.time_to_failure_s:.2g}s"
    cond = trace.condition
    pct = (100 * diverged / n) if n else 0
    return '<div class="cards">' + "".join([
        _card(str(cond.get("n_faults", "—")), "radiation hits",
              "Bit-flips that struck the model during this run."),
        _card(ttf, "time to first error",
              "How far into the run before the output first changed."),
        _card(f"{diverged}/{n}", f"characters changed ({pct:.0f}%)",
              "How many produced characters differ from the undamaged run."),
        _card(f"{mean_kl:.2g}", "average scramble score",
              "How distorted the model's choices were, on average (0 = identical)."),
    ]) + "</div>"


def _verdict_banner(trace: RunTrace) -> str:
    icon, head, detail = _VERDICT.get(trace.failure_mode, ("•", trace.failure_mode, ""))
    return (f'<div class="verdict"><span class="fm-{trace.failure_mode}">{icon} <b>{head}</b></span> '
            f'<span style="color:#8b949e">({trace.failure_mode})</span><br>'
            f'<span style="font-size:13px;color:#c9d1d9">{detail}</span></div>')


def build_report(trace: RunTrace) -> str:
    cond = trace.condition
    where = _ORBIT_PLAIN.get(cond.get("orbit"), None)
    subtitle = (f"Environment: <b>{cond['orbit']}</b> — {where}" if where
                else f"Fault type: <b>{cond.get('kind')}</b> in the <b>{cond.get('region')}</b>")
    body = [
        "<h1>What cosmic radiation did to an AI model</h1>",
        f'<div class="sub">{subtitle}</div>',
        _intro_paragraph(),
        _verdict_banner(trace),
        "<h2>The numbers at a glance</h2>",
        _stat_cards(trace),
        "<h2>Side-by-side: what the model wrote</h2>",
        '<p class="note">Left is the undamaged output; right is the output after the bit-flips. '
        '<span class="bad">Red letters</span> are the ones radiation changed.</p>',
        _gibberish_note(),
        render_html_diff(trace.clean_text, trace.corrupt_text),
        "<h2>Degradation over time</h2>",
        '<p class="note">Left-to-right is time during the run. The <b style="color:#f85149">red line</b> '
        'is the "scramble score" at each character — spikes mean that character was heavily distorted. '
        'The <b style="color:#58a6ff">blue line</b> counts radiation hits piling up, and each faint '
        'orange vertical line marks a moment a hit landed.</p>',
        render_timeline_svg(trace),
        '<p class="legend">Filmstrip below: one stripe per character, in order. '
        '<b style="color:#7ee787">Green</b> = same as undamaged; '
        '<b style="color:#f85149">red</b> = changed. Watch corruption spread to the right.</p>',
        render_divergence_raster(trace),
        _glossary(),
    ]
    return _doc("CosmicGPT report", "".join(body))


def build_comparison(traces: list[RunTrace], *, title: str = "Comparing space environments") -> str:
    def label(t: RunTrace) -> str:
        c = t.condition
        return c["orbit"] if c.get("orbit") else f"{c.get('kind')}/{c.get('region')}"

    kl_series = [Series(label(t), _PALETTE[i % len(_PALETTE)], [s.kl for s in t.steps])
                 for i, t in enumerate(traces)]
    labels = [label(t) for t in traces]
    mean_kls = [sum(s.kl for s in t.steps) / len(t.steps) if t.steps else 0.0 for t in traces]

    def verdict_word(t):
        return _VERDICT.get(t.failure_mode, ("", t.failure_mode))[1]

    env_rows = "".join(
        f"<dt>{label(t)}</dt><dd>{_ORBIT_PLAIN.get(label(t), '')}</dd>" for t in traces
        if t.condition.get("orbit")
    )
    rows = "".join(
        f"<tr><td>{label(t)}</td>"
        f'<td class="fm-{t.failure_mode}">{verdict_word(t)} <span style="color:#8b949e">({t.failure_mode})</span></td>'
        f"<td>{t.condition.get('n_faults','—')}</td>"
        f"<td>{'never' if t.time_to_failure_s is None else f'{t.time_to_failure_s:.2g}s'}</td>"
        f"<td>{mk:.2g}</td></tr>"
        for t, mk in zip(traces, mean_kls)
    )
    body = [
        f"<h1>{title}</h1>",
        '<p class="note">The <b>same model</b> generating the <b>same text</b>, run under '
        'different space environments. More radiation should mean more scrambled output. '
        'A higher "scramble score" means the output drifted further from the undamaged version.</p>',
        f'<dl class="glossary">{env_rows}</dl>' if env_rows else "",
        "<h2>How scrambled the output got, over the run</h2>",
        '<p class="note">Each line is one environment. Left-to-right is time; higher is more '
        'scrambled. Calm orbits hug the bottom; storms climb.</p>',
        line_chart(kl_series, y_label="scramble", x_label="time during run  (character #)", height=260),
        "<h2>Average damage, by environment</h2>",
        '<p class="note">One bar per environment — taller means more damage overall (average '
        'scramble score, labelled "mean KL").</p>',
        bar_chart(labels, mean_kls, y_label="mean KL"),
        "<h2>Outcome summary</h2>",
        "<table><tr><th>environment</th><th>what happened</th><th>radiation hits</th>"
        "<th>time to first error</th><th>avg scramble</th></tr>" + rows + "</table>",
    ]
    return _doc(title, "".join(body))


def save_report(html: str, path: str | pathlib.Path) -> pathlib.Path:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html)
    return path
