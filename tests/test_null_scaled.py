"""Synthetic tests of script 25's pieces (MATH §15.12): the size fit, the null's assembly and the event columns.
They never load the recordings."""

import importlib
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
s25 = importlib.import_module("25_null_scaled")


def _waves(rng, Q=3, n=4, T=50, N=5):
    m = rng.standard_normal((Q, n, T, N))
    return m, m - m.mean(2, keepdims=True)


def test_alpha_recovers_planted_sizes_without_noise():
    rng = np.random.default_rng(0)
    m, mbar = _waves(rng)
    a = rng.normal(1.0, 0.7, (4, 3))
    x = np.einsum("nq,qntc->ntc", a, mbar)
    S = np.ones(50, bool)
    S[10:14] = False
    got = s25.fit_alpha(x, mbar, np.ones((4, 3), bool), S)
    assert np.allclose(got, a, atol=1e-10)


def test_alpha_matches_lstsq_with_noise_and_ignores_masked_samples():
    rng = np.random.default_rng(1)
    m, mbar = _waves(rng)
    x = rng.standard_normal((4, 50, 5)) + np.einsum("nq,qntc->ntc", np.full((4, 3), 0.5), mbar)
    S = np.ones(50, bool)
    S[:7] = False
    got = s25.fit_alpha(x, mbar, np.ones((4, 3), bool), S)
    for i in range(4):
        M = mbar[:, i][:, S].reshape(3, -1).T
        ref = np.linalg.lstsq(M, x[i, S].ravel(), rcond=None)[0]
        assert np.allclose(got[i], ref, atol=1e-12)
    x2 = x.copy()
    x2[:, ~S] += 1e3                                   # samples outside S change nothing
    assert np.allclose(s25.fit_alpha(x2, mbar, np.ones((4, 3), bool), S), got, atol=1e-12)


def test_event_left_out_keeps_alpha_one():
    rng = np.random.default_rng(2)
    m, mbar = _waves(rng)
    use = np.ones((4, 3), bool)
    use[1, 0] = False
    use[3] = False
    x = rng.standard_normal((4, 50, 5))
    got = s25.fit_alpha(x, mbar, use, np.ones(50, bool))
    assert got[1, 0] == 1.0 and np.all(got[3] == 1.0)
    M = mbar[[1, 2], 1].reshape(2, -1).T                 # trial 1 fits go and touch only, from two columns
    ref = np.linalg.lstsq(M, x[1].ravel(), rcond=None)[0]
    assert np.allclose(got[1, 1:], ref, atol=1e-12)


def test_event_columns_split_script12_design_by_event():
    """Each block of columns has its nonzeros only inside its own event's window, on a small synthetic session."""
    s12 = s25.s12
    t = (np.arange(2000) - 500)[::3].astype(float)
    go = np.array([400.0, 650.0, 900.0, 1200.0])
    D = dict(t=t, go=go, touch=go + np.array([300.0, 500.0, 700.0, 450.0]), ang=np.array([0, 90, 0, 90]))
    Z = s12.evoked_design(D).tocsc()
    cols = s25.event_columns(2, Z.shape[1])
    T = len(t)
    for q, (c, (lo, hi)) in enumerate(zip(cols, s25.SPANS)):
        ev = (np.zeros(4), D["go"], D["touch"])[q]
        rows = Z[:, c].tocoo().row
        rel = t[rows % T] - ev[rows // T]
        assert rows.size and np.all((rel >= lo) & (rel < hi))


def test_build_limiting_cases():
    rng = np.random.default_rng(3)
    m, _ = _waves(rng)
    y = rng.standard_normal((4, 50, 5)) + 7.0
    x0 = s25.build(y, m, np.zeros((4, 3)))
    x1 = s25.build(y, m, np.ones((4, 3)))
    assert np.allclose(x0, y - y.mean(1, keepdims=True))
    w = y + m.sum(0)
    assert np.allclose(x1, w - w.mean(1, keepdims=True))
    assert np.allclose(x1.mean(1), 0.0, atol=1e-12)


def test_event_columns_match_design_width():
    """One kernel value per 3 ms sample since 2026-12-21 (MATH §3): 666, 366 and 333 per reach direction."""
    cols = s25.event_columns(8, 8 * (666 + 366 + 333))
    assert [c.stop - c.start for c in cols] == [8 * 666, 8 * 366, 8 * 333]
    with pytest.raises(AssertionError):
        s25.event_columns(8, 100)


def test_step_samples_are_outside_the_windows():
    t = np.arange(-30.0, 960.0, 3.0)
    S = s25.step_samples(t)
    assert not S[(t >= -3) & (t < 15)].any() and not S[(t >= 897) & (t < 915)].any()
    assert S[(t < -3) | ((t >= 15) & (t < 897)) | (t >= 915)].all()
