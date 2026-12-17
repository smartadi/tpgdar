"""Tests for gdar_tp/brain_net.py (MATH §16): the wiring, the five states, the mixing and the recording.

All synthetic, a few seconds.  The card script is loaded only to check that the library draws what was approved.
"""

import importlib.util
import os

import numpy as np
import pytest

from gdar_tp import brain_net as bn
from gdar_tp.tpgdar import fit_static, row_columns, trial_stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), os.path.join(ROOT, "scripts", name))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def net():
    return bn.network()


def test_wiring_counts(net):
    pos, cls, border, G, states = net
    off = G & ~np.eye(bn.N_SITES, dtype=bool)
    assert off.sum() == 100                       # 80 in the modules, 12 between hubs, 8 between facing ring sites
    assert np.array_equal(G, G.T)                 # every link in both directions
    assert np.all(np.diag(G))
    assert [(m + 1, s, d) for m, s, d in border] == [(1, 5, 8), (2, 10, 13), (3, 14, 23), (4, 19, 4)]
    for a in bn.HUBS:
        for b in bn.HUBS:
            assert G[a, b]


def test_states(net):
    pos, cls, border, G, states = net
    for name, A in zip(bn.STATE_NAMES, states):
        # Feedforward chains 4 identical module blocks one way, so its eigenvalues repeat and are defective: numpy's
        # radius of the whole matrix is 0.8999970, and the scaling divided by such a value.  The matrix is block
        # triangular, so its true radius is its module block's, 0.8999818.  Both are 0.9 to 1e-4; the other four
        # states are within 1e-12.
        tol = 1e-4 if name == "Feedforward" else 1e-12
        assert bn.spectral_radius(A) == pytest.approx(bn.TARGET_RADIUS[name], abs=tol)
        blocks = [A[bn.PER * m:bn.PER * (m + 1), bn.PER * m:bn.PER * (m + 1)] for m in range(bn.N_MOD)]
        if name == "Feedforward":
            assert max(bn.spectral_radius(b) for b in blocks) == pytest.approx(0.9, abs=tol)
        assert not np.any(A[~G]), f"{name} has a weight off the wiring"
        assert np.all(A >= 0)
    ff = states[bn.STATE_NAMES.index("Feedforward")]
    assert ff[8, 5] > 0 and ff[13, 10] > 0 and ff[23, 14] > 0        # 1 -> 2 -> 3 -> 4
    assert ff[4, 19] == 0 and ff[5, 8] == 0                           # no 4 -> 1, nothing backwards
    seg = states[bn.STATE_NAMES.index("Segregated")]
    assert seg[bn.HUBS[0], bn.HUBS[1]] == 0 and seg[8, 5] == 0        # no link between modules


def test_same_as_card(net):
    """The approved card (scripts/card_26_brain_network.py) and the library give the same network."""
    card = _load("card_26_brain_network.py")
    pos, cls, border, G, states = net
    cpos = card.positions()
    ccls, cborder, cG = card.wiring(cpos)
    cstates = card.build_states(ccls, cG)
    assert np.array_equal(pos, cpos)
    assert border == cborder
    assert np.array_equal(G, cG)
    for name, A in zip(bn.STATE_NAMES, states):
        assert np.array_equal(A, cstates[name])


def test_stimulated_sites(net):
    pos, cls, border, G, states = net
    sites = bn.stimulated_sites(border)
    assert sites == [0, 12, 7, 20]
    for i in sites[2:]:                           # the ring sites have no link outside their module
        outside = [j for j in np.where(G[i])[0] if j // bn.PER != i // bn.PER]
        assert outside == []
    B = bn.input_matrix(sites)
    assert B.shape == (24, 4) and np.array_equal(B.sum(0), np.ones(4)) and B[7, 2] == 1


def test_hat_weights_match_script_08():
    s08 = _load("08_five_graph_recovery.py")
    p = np.linspace(0, 1, 41)
    W = bn.hat_weights(p)
    assert np.allclose(W.sum(1), 1)
    assert np.array_equal(W, s08.hat_weights(p, np.linspace(0, 1, 5)))
    for v, k in enumerate(bn.KNOTS):              # each state is the only one active at its knot
        assert np.array_equal(bn.hat_weights(k)[0], np.eye(5)[v])


def test_mix(net):
    states = net[4]
    assert np.allclose(bn.mix(states, 0.375), 0.5 * states[1] + 0.5 * states[2])
    assert np.array_equal(bn.mix(states, 1.0), states[4])


def test_simulate_timing():
    """With no noise, a pulse at sample t at site 0 appears at sample t + 1 (the input at t drives the state at t + 1)."""
    A = 0.5 * np.eye(3)
    B = np.array([[1.0], [0.0], [0.0]])
    rng = np.random.default_rng(0)
    X, U = bn.simulate_trials(A, B, n_trials=2, n_samples=50, rng=rng, pulse_rate=0.2, noise_sd=0.0)
    for n in range(2):
        for t in range(49):
            assert np.allclose(X[n, t + 1], A @ X[n, t] + B @ U[n, t])
    assert np.all(X[:, 0] == 0) and U.sum() > 0


def test_fit_finds_state_and_inputs(net):
    """Edge-wise least squares on the wiring with the 4 inputs, summed over trials, finds A in the first 24 columns and
    B in the last 4 (column order of trial_stats and row_columns).  With noise, so only close, not exact."""
    pos, cls, border, G, states = net
    B = bn.input_matrix(bn.stimulated_sites(border))
    A = states[0]
    rng = np.random.default_rng(1)
    X, U = bn.simulate_trials(A, B, n_trials=30, n_samples=200, rng=rng)
    stats = [trial_stats(X[n], U[n], K=1, Q=1) for n in range(30)]
    Gzz, Gzy = sum(s["Gzz"] for s in stats), sum(s["Gzy"] for s in stats)
    Theta = fit_static(Gzz, Gzy, row_columns(G, 1, 4), ridge=1e-4)
    assert np.abs(Theta[:, :24] - A).max() < 0.05
    assert np.abs(Theta[:, 24:] - B).max() < 0.05
    assert not np.any(Theta[:, :24][~G])
