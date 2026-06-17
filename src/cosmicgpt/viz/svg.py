"""Minimal pure-Python SVG chart primitives.

Charts are emitted as inline SVG so reports are fully self-contained (no matplotlib,
no external image files, no headless backend). Deterministic string output makes them
easy to test. If richer plotting is ever needed, these can be swapped for matplotlib
behind the same call sites.
"""

from __future__ import annotations

import html
from dataclasses import dataclass


def _esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def heat_color(t: float) -> str:
    """Map t in [0,1] to a green→yellow→red hex color."""
    t = max(0.0, min(1.0, t))
    if t < 0.5:
        r, g = int(2 * t * 255), 200
    else:
        r, g = 220, int((1 - t) * 2 * 200)
    return f"#{r:02x}{g:02x}40"


@dataclass
class Series:
    label: str
    color: str
    values: list[float]


def line_chart(series: list[Series], *, width: int = 720, height: int = 220,
               markers: list[int] | None = None, y_label: str = "", x_label: str = "",
               pad: int = 36) -> str:
    """A multi-series line chart. ``markers`` draws faint vertical lines at x indices."""
    n = max((len(s.values) for s in series), default=0)
    w, h = width, height
    x0, y0, x1, y1 = pad, 8, w - 8, h - pad
    ymax = max((max(s.values, default=0.0) for s in series), default=0.0) or 1.0

    def px(i: int) -> float:
        return x0 if n <= 1 else x0 + (x1 - x0) * i / (n - 1)

    def py(v: float) -> float:
        return y1 - (y1 - y0) * (v / ymax)

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
             f'viewBox="0 0 {w} {h}" font-family="ui-monospace,monospace" font-size="11">']
    parts.append(f'<rect x="0" y="0" width="{w}" height="{h}" fill="#0d1117"/>')
    # axes
    parts.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" stroke="#30363d"/>')
    parts.append(f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="#30363d"/>')
    parts.append(f'<text x="{x0}" y="{y0+2}" fill="#8b949e">{_esc(f"{ymax:.3g}")}</text>')
    parts.append(f'<text x="{x0-4}" y="{(y0+y1)//2}" fill="#8b949e" '
                 f'transform="rotate(-90 {x0-4} {(y0+y1)//2})" text-anchor="middle">{_esc(y_label)}</text>')
    parts.append(f'<text x="{(x0+x1)//2}" y="{h-6}" fill="#8b949e" text-anchor="middle">{_esc(x_label)}</text>')
    for mx in markers or []:
        if 0 <= mx < n:
            parts.append(f'<line x1="{px(mx):.1f}" y1="{y0}" x2="{px(mx):.1f}" y2="{y1}" '
                         f'stroke="#f0883e" stroke-opacity="0.18"/>')
    for s in series:
        if not s.values:
            continue
        pts = " ".join(f"{px(i):.1f},{py(v):.1f}" for i, v in enumerate(s.values))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{s.color}" stroke-width="1.6"/>')
    # legend
    for j, s in enumerate(series):
        ly = y0 + 12 + j * 14
        parts.append(f'<rect x="{x1-110}" y="{ly-8}" width="10" height="10" fill="{s.color}"/>')
        parts.append(f'<text x="{x1-96}" y="{ly}" fill="#c9d1d9">{_esc(s.label)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def raster_strip(colors: list[str], *, width: int = 720, height: int = 26,
                 title: str = "") -> str:
    """A single-row heatmap/filmstrip: one cell per token, colored by ``colors``."""
    n = len(colors) or 1
    cw = width / n
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
             f'viewBox="0 0 {width} {height}">']
    for i, c in enumerate(colors):
        parts.append(f'<rect x="{i*cw:.2f}" y="0" width="{cw+0.6:.2f}" height="{height}" fill="{c}"/>')
    if title:
        parts.append(f'<text x="4" y="{height-8}" fill="#0d1117" font-family="ui-monospace,'
                     f'monospace" font-size="10">{_esc(title)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def bar_chart(labels: list[str], values: list[float], *, width: int = 720, height: int = 240,
              color: str = "#58a6ff", y_label: str = "", pad: int = 40) -> str:
    n = len(values) or 1
    w, h = width, height
    x0, y0, x1, y1 = pad, 8, w - 8, h - pad
    ymax = max(values, default=0.0) or 1.0
    bw = (x1 - x0) / n
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
             f'viewBox="0 0 {w} {h}" font-family="ui-monospace,monospace" font-size="11">']
    parts.append(f'<rect x="0" y="0" width="{w}" height="{h}" fill="#0d1117"/>')
    parts.append(f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="#30363d"/>')
    parts.append(f'<text x="{x0}" y="{y0+2}" fill="#8b949e">{_esc(f"{ymax:.3g}")}</text>')
    parts.append(f'<text x="6" y="{(y0+y1)//2}" fill="#8b949e" '
                 f'transform="rotate(-90 6 {(y0+y1)//2})" text-anchor="middle">{_esc(y_label)}</text>')
    for i, (lab, v) in enumerate(zip(labels, values)):
        bh = (y1 - y0) * (v / ymax)
        bx = x0 + i * bw + 2
        parts.append(f'<rect x="{bx:.1f}" y="{y1-bh:.1f}" width="{bw-4:.1f}" height="{bh:.1f}" fill="{color}"/>')
        parts.append(f'<text x="{bx+(bw-4)/2:.1f}" y="{y1+14}" fill="#c9d1d9" '
                     f'text-anchor="middle">{_esc(lab)}</text>')
        parts.append(f'<text x="{bx+(bw-4)/2:.1f}" y="{y1-bh-4:.1f}" fill="#8b949e" '
                     f'text-anchor="middle">{_esc(f"{v:.2g}")}</text>')
    parts.append("</svg>")
    return "".join(parts)
