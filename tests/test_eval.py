"""Tests for step 4: KL metric, failure classifier, RunTrace recorder."""

import numpy as np

from cosmicgpt.config import Mission, Scenario
from cosmicgpt.eval.classify import FailureMode, classify
from cosmicgpt.eval.metrics import kl_divergence
from cosmicgpt.eval.runner import run_scenario
from cosmicgpt.eval.trace import RunTrace


# --- KL divergence -------------------------------------------------------
def test_kl_zero_for_identical_and_positive_otherwise():
    p = np.array([0.7, 0.2, 0.1])
    assert kl_divergence(p, p) == 0.0 or kl_divergence(p, p) < 1e-9
    assert kl_divergence(p, np.array([0.1, 0.2, 0.7])) > 0.0


def test_kl_handles_zeros():
    # no inf/nan even when a class has zero probability
    val = kl_divergence(np.array([1.0, 0.0]), np.array([0.0, 1.0]))
    assert np.isfinite(val) and val > 0


# --- failure classifier --------------------------------------------------
def test_classify_crash_and_silent():
    assert classify([1, 2], identical=False, frac_diverged=1.0,
                    crashed=True, nonfinite=False) is FailureMode.CRASH
    assert classify([1, 2], identical=True, frac_diverged=0.0,
                    crashed=False, nonfinite=False) is FailureMode.SILENT_CORRECT


def test_classify_repetition():
    assert classify([5] * 40, identical=False, frac_diverged=0.9,
                    crashed=False, nonfinite=False) is FailureMode.REPETITION


def test_classify_nan_vs_garbage_vs_subtle():
    varied = list(range(20))
    assert classify(varied, identical=False, frac_diverged=0.6,
                    crashed=False, nonfinite=True) is FailureMode.NAN_GARBAGE
    assert classify(varied, identical=False, frac_diverged=0.6,
                    crashed=False, nonfinite=False) is FailureMode.GARBAGE
    assert classify(varied, identical=False, frac_diverged=0.1,
                    crashed=False, nonfinite=False) is FailureMode.SUBTLE_WRONG


# --- RunTrace ------------------------------------------------------------
def test_trace_assembled_and_consistent():
    sc = Scenario(prompt="the ", max_new_tokens=80, fault_kind="SEU",
                  region="weight", n_flips=8, fault_seed=11)
    r = run_scenario(sc)
    tr = r.trace
    assert len(tr.steps) == 80
    assert all(s.kl >= 0 for s in tr.steps)
    # cumulative event count is monotonic and matches injections
    assert tr.steps[-1].cumulative_events == len(r.injections)
    assert [s.cumulative_events for s in tr.steps] == sorted(s.cumulative_events for s in tr.steps)
    # first-divergence step aligns with the diverged flags
    diverged_steps = [s.token_step for s in tr.steps if s.diverged]
    assert tr.first_divergence_step == (diverged_steps[0] if diverged_steps else None)


def test_trace_roundtrip(tmp_path):
    sc = Scenario(prompt="the ", max_new_tokens=60, mission=Mission(
        orbit="SAA", flux_multiplier=1e4), fault_seed=1)
    r = run_scenario(sc)
    path = r.trace.save(tmp_path / "trace.json")
    loaded = RunTrace.load(path)
    assert loaded.model_dump() == r.trace.model_dump()
    assert loaded.condition["orbit"] == "SAA"


def test_trace_is_deterministic():
    sc = Scenario(prompt="the ", max_new_tokens=60, fault_kind="MBU", n_flips=10, fault_seed=7)
    a = run_scenario(sc).trace
    b = run_scenario(sc).trace
    assert [s.kl for s in a.steps] == [s.kl for s in b.steps]
    assert a.failure_mode == b.failure_mode
