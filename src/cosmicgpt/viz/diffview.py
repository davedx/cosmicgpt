"""Token-diff views — the 'clear example' (ARCHITECTURE.md §10.2, View A).

A terminal version (``render_text_diff``) and a richer per-token HTML version
(``render_html_diff``) that colors each generated character by whether it matches the
clean baseline at that position.
"""

from __future__ import annotations

import html as _html

_RESET = "\033[0m"
_DIM = "\033[2m"
_RED = "\033[31m"
_GREEN = "\033[32m"
_YELLOW = "\033[33m"


def _highlight(text: str, split: int | None, color: str) -> str:
    """Dim the matching prefix, color the rest from ``split`` onward."""
    if split is None:
        return _DIM + text + _RESET
    return _DIM + text[:split] + _RESET + color + text[split:] + _RESET


def render_text_diff(clean_text: str, corrupt_text: str, first_divergence: int | None,
                     fault_desc: str | None = None) -> str:
    lines = []
    lines.append(f"{_YELLOW}fault:{_RESET} {fault_desc or 'none'}")
    if first_divergence is None:
        lines.append(f"{_GREEN}output identical to baseline (fault was masked){_RESET}")
    else:
        lines.append(f"first divergence at token {first_divergence}")
    lines.append("")
    lines.append(f"{_GREEN}clean:{_RESET}")
    lines.append(_highlight(clean_text, first_divergence, _GREEN))
    lines.append("")
    lines.append(f"{_RED}corrupt:{_RESET}")
    lines.append(_highlight(corrupt_text, first_divergence, _RED))
    return "\n".join(lines)


def render_html_diff(clean_text: str, corrupt_text: str) -> str:
    """Per-character HTML diff: each corrupt char colored by match vs. the baseline."""
    spans = []
    for i, ch in enumerate(corrupt_text):
        same = i < len(clean_text) and clean_text[i] == ch
        cls = "ok" if same else "bad"
        spans.append(f'<span class="{cls}">{_html.escape(ch)}</span>')
    corrupt_html = "".join(spans).replace("\n", "<br/>")
    clean_html = _html.escape(clean_text).replace("\n", "<br/>")
    return (
        '<div class="diff">'
        f'<div class="col"><h3>clean baseline</h3><pre class="txt clean">{clean_html}</pre></div>'
        f'<div class="col"><h3>corrupted</h3><pre class="txt">{corrupt_html}</pre></div>'
        '</div>'
    )
