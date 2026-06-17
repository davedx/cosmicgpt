"""Tests for step 5: trace-driven SVG/HTML visualizations."""

from cosmicgpt.config import Mission, Scenario
from cosmicgpt.eval.runner import run_scenario
from cosmicgpt.viz.diffview import render_html_diff
from cosmicgpt.viz.report import build_comparison, build_report, save_report
from cosmicgpt.viz.svg import heat_color, line_chart, raster_strip
from cosmicgpt.viz.timeline import render_divergence_raster, render_timeline_svg


def _trace(orbit="SAA", flux=1e4, seed=2, tokens=80):
    sc = Scenario(name=orbit, max_new_tokens=tokens, fault_seed=seed,
                  mission=Mission(orbit=orbit, flux_multiplier=flux))
    return run_scenario(sc).trace


# --- primitives ----------------------------------------------------------
def test_heat_color_endpoints_and_bounds():
    assert heat_color(-1).startswith("#") and heat_color(2).startswith("#")
    assert heat_color(0.0) != heat_color(1.0)


def test_svg_primitives_well_formed():
    from cosmicgpt.viz.svg import Series
    svg = line_chart([Series("a", "#fff", [0.0, 1.0, 0.5])], markers=[1])
    assert svg.startswith("<svg") and svg.rstrip().endswith("</svg>")
    assert "<polyline" in svg
    assert raster_strip(["#fff", "#000"]).count("<rect") == 2


# --- View A: token diff --------------------------------------------------
def test_html_diff_marks_divergence():
    h = render_html_diff("the cat", "the bat")
    assert 'class="bad"' in h          # 'c' -> 'b' divergence highlighted
    assert h.count('class="ok"') >= 4  # matching chars marked ok


def test_html_diff_escapes_and_keeps_newlines():
    h = render_html_diff("a<b\nc", "a>b\nc")
    assert "&lt;" in h and "&gt;" in h and "<br/>" in h


# --- View B: timeline ----------------------------------------------------
def test_timeline_and_raster_render():
    tr = _trace()
    assert "<polyline" in render_timeline_svg(tr)
    raster = render_divergence_raster(tr)
    assert raster.count("<rect") == len(tr.steps)


# --- report assembler ----------------------------------------------------
def test_build_report_is_selfcontained():
    tr = _trace()
    html = build_report(tr)
    assert html.startswith("<!doctype html>")
    assert "<style>" in html and "http" not in html.split("<style>")[0]  # no external head assets
    assert tr.failure_mode in html
    assert "Degradation over time" in html


def test_build_report_is_deterministic():
    assert build_report(_trace()) == build_report(_trace())


def test_comparison_includes_all_conditions():
    traces = [_trace("LEO"), _trace("SAA"), _trace("SOLAR_STORM")]
    html = build_comparison(traces)
    for orbit in ("LEO", "SAA", "SOLAR_STORM"):
        assert orbit in html
    assert "<table" in html and "mean KL" in html


def test_save_report_writes_file(tmp_path):
    p = save_report(build_report(_trace()), tmp_path / "r.html")
    assert p.exists() and p.read_text().startswith("<!doctype html>")
