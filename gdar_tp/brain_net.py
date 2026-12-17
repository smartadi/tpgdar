"""The brain-like simulation of MATH §16: 24 sites in 4 modules, five network states, single pulses.

Shared by scripts/26_brain_network.py (recording, fit, pairing) and scripts/27_brain_control.py (controller and
tests).  The definitions are the ones the approved picture card draws (scripts/card_26_brain_network.py at 1f3a3b9,
docs/method-cards/L-2026-12-16-e.png); tests/test_brain_net.py checks that both give the same wiring and states.

Site index 6 m + k for module m = 0..3 (modules 1 to 4 in the text) and k = 0..5; the hub is k = 0.
A[i, j] is the weight from site j onto site i: x(t+1) = A x(t) + B u(t) + e(t), so the input at sample t drives the
state at t + 1 (CLAUDE.md's input timing).
"""

from __future__ import annotations

import numpy as np

N_MOD, PER = 4, 6
N_SITES = N_MOD * PER
HUBS = [PER * m for m in range(N_MOD)]
RING = {m: [PER * m + k for k in range(1, PER)] for m in range(N_MOD)}
CENTERS = np.array([[-1.0, 1.0], [1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]])   # modules 1-4 clockwise from top left
RADIUS = 0.45

# MATH §16.3: the five states, in the order of the knots
STATE_NAMES = ("Segregated", "Feedforward", "Focal", "Hubs", "Global")
TARGET_RADIUS = {"Segregated": 0.9, "Feedforward": 0.9, "Focal": 1.03, "Hubs": 0.9, "Global": 1.03}
KNOTS = np.linspace(0.0, 1.0, len(STATE_NAMES))
# weight per class of link before scaling; Focal's module-1 weights, 0.15 times that in the other modules
WEIGHTS = {
    "Segregated": dict(self_w=0.5, ring_to_hub=0.1, hub_to_ring=0.1, ring_ring=0.1),
    "Feedforward": dict(self_w=0.5, ring_to_hub=0.05, hub_to_ring=0.05, ring_ring=0.05, border_fwd=0.4),
    "Focal": dict(self_w=0.5, ring_to_hub=0.2, hub_to_ring=0.2, ring_ring=0.2, hub_hub=0.03,
                  module_gain=(1.0, 0.15, 0.15, 0.15)),
    "Hubs": dict(self_w=0.4, ring_to_hub=0.15, hub_to_ring=0.15, ring_ring=0.02, hub_hub=0.25),
}

# MATH §16.4: the recording
PULSE_RATE = 0.05
NOISE_SD = 0.1


def positions():
    """Drawing positions: each hub at its module's centre, its 5 ring sites on a circle of radius 0.45."""
    pos = np.zeros((N_SITES, 2))
    for m in range(N_MOD):
        pos[HUBS[m]] = CENTERS[m]
        for j, i in enumerate(RING[m]):
            a = np.deg2rad(90 + 72 * j)
            pos[i] = CENTERS[m] + RADIUS * np.array([np.cos(a), np.sin(a)])
    return pos


def wiring(pos):
    """MATH §16.2.  Link classes as (to, from) pairs; the facing ring-site pairs (module m, site in m, site in m + 1);
    and G, the (N, N) boolean support with the self-weights on its diagonal."""
    cls = {"ring_to_hub": [], "hub_to_ring": [], "ring_ring": [], "hub_hub": [], "border_fwd": [], "border_back": []}
    for m in range(N_MOD):
        for i in RING[m]:
            cls["ring_to_hub"].append((HUBS[m], i))
            cls["hub_to_ring"].append((i, HUBS[m]))
        r = RING[m]
        for j in range(len(r)):
            a, b = r[j], r[(j + 1) % len(r)]
            cls["ring_ring"] += [(a, b), (b, a)]
    for a in range(N_MOD):
        for b in range(N_MOD):
            if a != b:
                cls["hub_hub"].append((HUBS[a], HUBS[b]))
    border = []
    for m in range(N_MOD):
        n = (m + 1) % N_MOD
        src = min(RING[m], key=lambda i: np.linalg.norm(pos[i] - CENTERS[n]))
        dst = min(RING[n], key=lambda i: np.linalg.norm(pos[i] - CENTERS[m]))
        border.append((m, src, dst))
        cls["border_fwd"].append((dst, src, m))
        cls["border_back"].append((src, dst, m))
    G = np.eye(N_SITES, dtype=bool)
    for pairs in cls.values():
        for pair in pairs:
            G[pair[0], pair[1]] = True
    return cls, border, G


def spectral_radius(A):
    return float(np.max(np.abs(np.linalg.eigvals(A))))


def build_states(cls, G):
    """MATH §16.3: the five states, each scaled to its spectral radius, as a dict in STATE_NAMES order."""
    states = {}
    for name, w in WEIGHTS.items():
        A = w["self_w"] * np.eye(N_SITES)
        gain = w.get("module_gain", (1.0,) * N_MOD)
        for c in ("ring_to_hub", "hub_to_ring", "ring_ring"):
            for i, j in cls[c]:
                A[i, j] += w.get(c, 0.0) * gain[i // PER]
        for i, j in cls["hub_hub"]:
            A[i, j] += w.get("hub_hub", 0.0)
        for i, j, m in cls["border_fwd"]:
            if m < N_MOD - 1:                    # the chain 1 -> 2 -> 3 -> 4 is open: no 4 -> 1
                A[i, j] += w.get("border_fwd", 0.0)
        states[name] = A
    off = G & ~np.eye(N_SITES, dtype=bool)
    deg = off.sum(1, keepdims=True)
    states["Global"] = 0.45 * np.eye(N_SITES) + 0.45 * off / deg
    return {k: states[k] * (TARGET_RADIUS[k] / spectral_radius(states[k])) for k in STATE_NAMES}


def network():
    """Positions, link classes, facing pairs, G and the five states (a list in STATE_NAMES order)."""
    pos = positions()
    cls, border, G = wiring(pos)
    states = build_states(cls, G)
    return pos, cls, border, G, [states[k] for k in STATE_NAMES]


def stimulated_sites(border):
    """MATH §16.4: the hubs of modules 1 and 3, then the first ring site of modules 2 and 4 with no outside link."""
    ring_free = [next(i for i in RING[m] if not any(i in (s, d) for _, s, d in border)) for m in (1, 3)]
    return [HUBS[0], HUBS[2]] + ring_free


def input_matrix(sites, n_sites=N_SITES):
    """B with one unit column per stimulated site."""
    B = np.zeros((n_sites, len(sites)))
    B[sites, np.arange(len(sites))] = 1.0
    return B


def hat_weights(p, knots=KNOTS):
    """Hat weights on the knots (script 08's partition of unity): (len(p), len(knots)), rows sum to 1."""
    p = np.atleast_1d(np.asarray(p, dtype=float))
    W = np.zeros((len(p), len(knots)))
    for m, pv in enumerate(p):
        if pv <= knots[0]:
            W[m, 0] = 1.0
        elif pv >= knots[-1]:
            W[m, -1] = 1.0
        else:
            j = int(np.searchsorted(knots, pv)) - 1
            t = (pv - knots[j]) / (knots[j + 1] - knots[j])
            W[m, j], W[m, j + 1] = 1.0 - t, t
    return W


def mix(states, p, knots=KNOTS):
    """A(p) = sum_v w_v(p) A_v (MATH §16.3)."""
    w = hat_weights(p, knots)[0]
    return sum(w[v] * states[v] for v in range(len(states)))


def simulate_trials(A, B, n_trials, n_samples, rng, pulse_rate=PULSE_RATE, noise_sd=NOISE_SD):
    """MATH §16.4: trials of x(t+1) = A x(t) + B u(t) + e(t) from x(0) = 0.

    u_m(t) is 1 with probability ``pulse_rate``, independently across sites, samples and trials; e(t) ~ N(0, noise_sd^2 I).
    The pulses are drawn first, then the noise.  Returns X (n_trials, n_samples, N) and U (n_trials, n_samples, M).
    """
    N, M = B.shape
    U = (rng.random((n_trials, n_samples, M)) < pulse_rate).astype(float)
    E = noise_sd * rng.standard_normal((n_trials, n_samples, N))
    X = np.zeros((n_trials, n_samples, N))
    for t in range(n_samples - 1):
        X[:, t + 1] = X[:, t] @ A.T + U[:, t] @ B.T + E[:, t]
    return X, U
