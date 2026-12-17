"""Tests for gdar_tp/cortex.py (MATH §17): the sheet, the four networks, the mix, the simulation and the warped bins.

All synthetic, a few seconds.  The card script is loaded only to check that the library draws what was approved.
"""

import importlib.util
import os

import numpy as np
import pytest

from gdar_tp import cortex as cx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), os.path.join(ROOT, "scripts", name))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def sheet():
    pos = cx.positions()
    label = cx.grow_areas()
    lk = cx.links(pos, label)
    A, lam = cx.networks(lk)
    return pos, label, lk, A, lam


def test_same_as_card(sheet):
    """The approved card (scripts/card_28_cortex_phases.py) and the library give the same sheet, networks and mix."""
    card = _load("card_28_cortex_phases.py")
    pos, label, lk, A, lam = sheet
    assert np.array_equal(pos, card.positions())
    assert np.array_equal(label, card.grow_areas())
    assert cx.bundle_pairs(label, pos) == card.bundle_pairs(label, pos)
    assert lk == card.links(pos, label)
    M, R = cx.relative_networks(lk), card.relative_networks(lk)
    for v in cx.NETWORKS:
        assert np.array_equal(M[v], R[v])
    t = cx.trial_time()
    assert len(t) == card.N_T == 667 and t[0] == -500.0 and t[-1] == 1498.0
    d = cx.drives(t, 560.0, 900.0)
    assert np.allclose(d, card.drives(t, 560.0, 900.0))
    assert np.allclose(cx.mix(d), card.mix(d))


def test_areas_and_links(sheet):
    pos, label, lk, A, lam = sheet
    assert np.bincount(label).tolist() == [25, 26, 25, 24]
    count = {}
    for _, _, c, _ in lk:
        count[c] = count.get(c, 0) + 1
    assert count == {"PM": 61, "M1": 61, "S1": 62, "PPC": 52, "PM-M1": 37, "M1-S1": 25, "S1-PPC": 37, "M1-PPC": 7,
                     "bundle": 8}
    for i, j, c, f in lk:
        if c == "bundle":
            assert (cx.AREAS[label[i]], cx.AREAS[label[j]]) == ("PM", "PPC") and f == 1.0
        else:
            assert np.isclose(f, 1.0 / np.hypot(*(pos[j] - pos[i])))


def test_networks(sheet):
    pos, label, lk, A, lam = sheet
    G = cx.support(lk)
    off = ~np.eye(cx.N, dtype=bool)
    for k, v in enumerate(cx.NETWORKS):
        assert np.array_equal(A[k], A[k].T)
        assert np.allclose(np.diag(A[k]), 0.5)
        ev = np.linalg.eigvalsh(A[k])
        assert np.isclose(ev[-1], 0.95) and ev[0] >= 0.05 - 1e-12
        assert not (A[k][off & ~G]).any()                # no weight outside G
        assert (A[k][off] >= 0).all() and lam[k] > 0
    rest, plan = A[0], A[1]
    for i, j, c, _ in lk:
        assert (rest[i, j] > 0) == (c != "bundle")
        assert (plan[i, j] > 0) == (c in ("PM", "PPC", "bundle"))


def test_mix():
    t = cx.trial_time()
    go, touch = 550.0, 880.0
    w = cx.mix(cx.drives(t, go, touch))
    assert w.shape == (4, len(t)) and (w > 0).all() and np.allclose(w.sum(0), 1.0)
    lead = np.e ** 4 / (np.e ** 4 + 3)                  # 0.948 in its phase, far from the edges
    for v, tm in enumerate((-300.0, go / 2, (go + touch) / 2, touch + 250.0)):
        k = np.argmin(np.abs(t - tm))
        assert abs(w[v, k] - lead) < 5e-3              # move (330 ms here) keeps its edges within 165 ms: 0.946
        assert w[v, k] == w[:, k].max()
    assert w[0, -1] == w[:, -1].max() and w[0, -1] > 0.94  # rest returns after post (118 ms after its end here)


def test_mix_cannot_grow(sheet):
    A = sheet[3]
    rng = np.random.default_rng(0)
    for _ in range(20):
        w = rng.dirichlet(np.ones(4))
        assert np.linalg.norm(np.tensordot(w, A, axes=1), 2) <= 0.95 + 1e-12


def test_simulate_timing(sheet):
    """x(t+1) - A(t) x(t) is exactly trial n's noise draw at t, with A(t) the mix at sample t (MATH §17.4)."""
    A = sheet[3]
    t, X, W, go, touch = cx.simulate(A, n_trials=2, burn_in=30)
    assert X.shape == (2, 667, 100) and W.shape == (2, 4, 667)
    for n in range(2):
        rng = np.random.default_rng([cx.SEED, n])
        assert (go[n], touch[n]) == cx.draw_events(rng)
        rng.standard_normal((30, 100))                  # the burn-in's noise
        e = rng.standard_normal((666, 100))
        x = X[n].astype(float)
        At = np.einsum("vt,vij->tij", W[n][:, :-1], A)
        resid = x[1:] - np.einsum("tij,tj->ti", At, x[:-1])
        assert np.abs(resid - e).max() < 1e-4          # X is float32
    t2, X2, *_ = cx.simulate(A, n_trials=2, burn_in=30)
    assert np.array_equal(X, X2)


def test_warped_labels():
    t = cx.trial_time()
    lab = cx.warped_labels(t, np.array([500.0, 700.0]), np.array([850.0, 1120.0]))
    for n, (go, touch) in enumerate(((500.0, 850.0), (700.0, 1120.0))):
        used = lab[n] >= 0
        assert (lab[n][t < -400] == -1).all() and (lab[n][t > 1400] == -1).all()
        assert (np.diff(lab[n][used]) >= 0).all()
        assert lab[n][np.argmax(t >= 0)] == 4 and lab[n][np.argmax(t >= go)] == 8 and lab[n][np.argmax(t >= touch)] == 12
        for g in range(4):                              # hold's bins are 100 ms each
            tg = t[lab[n] == g]
            assert tg.min() >= -400 + 100 * g and tg.max() < -300 + 100 * g and len(tg) in (33, 34)
    assert (lab[0][t >= 1350] == -1).all()              # post ends at touch + 500 = 1350 ms
    assert not (lab[1] == 15).any()                     # touch + 375 = 1495 ms is past 1400 ms


def test_bin_means():
    t = cx.trial_time()
    go, touch = np.array([500.0, 700.0]), np.array([850.0, 1120.0])
    lab = cx.warped_labels(t, go, touch)
    W = np.zeros((2, 4, len(t)))
    W[0] += np.array([1.0, 0.0, 0.0, 0.0])[:, None]
    W[1] += np.array([0.0, 1.0, 0.0, 0.0])[:, None]
    m, count = cx.bin_means(W, lab)
    assert count.tolist() == [2] * 15 + [1]
    assert np.allclose(m[:15], [0.5, 0.5, 0.0, 0.0]) and np.allclose(m[15], [1.0, 0.0, 0.0, 0.0])
