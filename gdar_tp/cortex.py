"""A cortex-like sheet whose four networks follow a reach trial (MATH §17, approved by Aditya 2026-12-16, L-2026-12-16-o).

The sheet and its four areas (§17.1), the four networks (§17.2), the trial's drives and mix (§17.3), the simulation
(§17.4), and the true weights in MATH §2.3's warped bins (§17.5, item 2).  Used by scripts/28_cortex_sim.py.  The picture
card (scripts/card_28_cortex_phases.py) draws the same definitions; tests/test_cortex.py checks that the two agree.
"""

from __future__ import annotations

import numpy as np

NX = NY = 10
N = NX * NY
AREAS = ("PM", "M1", "S1", "PPC")
AREA_SEEDS = ((1, 8), (4, 6), (5, 3), (8, 1))      # (column, row) of the electrode each area grows from (§17.1)
AREA_RNG = 1
N_BUNDLE = 8
NETWORKS = ("Rest", "Plan", "Move", "Feedback")
REL = {                                             # §17.2's table; Rest: 1 on every local class, 0 on the bundle
    "Plan": {"PM": 1.0, "PPC": 1.0, "bundle": 2.0},
    "Move": {"PM": 0.5, "M1": 1.0, "PM-M1": 1.0},
    "Feedback": {"M1": 0.5, "S1": 1.0, "PPC": 0.5, "M1-S1": 1.0, "S1-PPC": 0.5},
}
SELF_W, RHO = 0.5, 0.95
DT, T0, T1 = 3.0, -500.0, 1500.0
GO_MS, MOVE_MS, POST_MS = (400.0, 700.0), (250.0, 450.0), 500.0
TAU, BETA = 30.0, 4.0
N_TRIALS, BURN_IN, SEED = 320, 2000, 28
NSUB = 4                                            # MATH §2.3: 4 warped bins per phase, 16 in all
PHASES = ("hold", "plan", "move", "post")


# --- §17.1: the sheet -------------------------------------------------------------------------------------------------
def positions():
    """(N, 2) array of (column, row); electrode i = 10 r + c."""
    i = np.arange(N)
    return np.stack([i % NX, i // NX], axis=1).astype(float)


def neighbours4(i):
    c, r = i % NX, i // NX
    return [NX * rr + cc for cc, rr in ((c - 1, r), (c + 1, r), (c, r - 1), (c, r + 1)) if 0 <= cc < NX and 0 <= rr < NY]


def grow_areas(seed=AREA_RNG):
    """Area index of each electrode: each round, in a random order, every area takes one random free 4-neighbour."""
    rng = np.random.default_rng(seed)
    label = np.full(N, -1)
    for a, (c, r) in enumerate(AREA_SEEDS):
        label[NX * r + c] = a
    while (label < 0).any():
        for a in rng.permutation(len(AREAS)):
            free = sorted({j for i in np.flatnonzero(label == a) for j in neighbours4(i) if label[j] < 0})
            if free:
                label[free[rng.integers(len(free))]] = a
    return label


def bundle_pairs(label, pos):
    """The PM-PPC bundle: the 8 PM and the 8 PPC electrodes nearest their area's centre, paired in (row, column) order."""
    ends = []
    for a in (AREAS.index("PM"), AREAS.index("PPC")):
        idx = np.flatnonzero(label == a)
        dist = np.linalg.norm(pos[idx] - pos[idx].mean(0), axis=1)
        near = idx[np.argsort(dist, kind="stable")[:N_BUNDLE]]
        ends.append(sorted(near, key=lambda i: (pos[i, 1], pos[i, 0])))
    return list(zip(ends[0], ends[1]))


def links(pos, label):
    """Undirected links (i, j, class, f): 8-neighbour links with f = 1/distance, and the bundle with f = 1."""
    out = []
    for i in range(N):
        for j in range(i + 1, N):
            d = pos[j] - pos[i]
            if max(abs(d[0]), abs(d[1])) == 1:
                a, b = sorted((label[i], label[j]))
                cls = AREAS[a] if a == b else f"{AREAS[a]}-{AREAS[b]}"
                out.append((i, j, cls, 1.0 / float(np.hypot(*d))))
    for i, j in bundle_pairs(label, pos):
        out.append((int(i), int(j), "bundle", 1.0))
    return out


def support(lk):
    """G as a boolean (N, N) matrix: the links in both directions plus the self-weights."""
    G = np.eye(N, dtype=bool)
    for i, j, _, _ in lk:
        G[i, j] = G[j, i] = True
    return G


# --- §17.2: the four networks ---------------------------------------------------------------------------------------
def relative_weight(v, c):
    if v == "Rest":
        return 0.0 if c == "bundle" else 1.0
    return REL[v].get(c, 0.0)


def relative_networks(lk):
    """M_v = sum_c r_{v,c} L_c for each network, as a dict of (N, N) arrays."""
    out = {}
    for v in NETWORKS:
        M = np.zeros((N, N))
        for i, j, c, f in lk:
            M[i, j] = M[j, i] = relative_weight(v, c) * f
        out[v] = M
    return out


def networks(lk):
    """A_v = 0.5 I + lambda_v M_v with lambda_v = (0.95 - 0.5) / lambda_max(M_v) (MATH §17.2).  Returns (A, lambda)."""
    M = relative_networks(lk)
    A = np.empty((len(NETWORKS), N, N))
    lam = np.empty(len(NETWORKS))
    for k, v in enumerate(NETWORKS):
        lam[k] = (RHO - SELF_W) / np.linalg.eigvalsh(M[v])[-1]
        A[k] = SELF_W * np.eye(N) + lam[k] * M[v]
    return A, lam


# --- §17.3: the trial and the mix -----------------------------------------------------------------------------------
def trial_time():
    """Sample times in ms re target onset: -500 to +1498 in steps of 3 ms (667 samples)."""
    return T0 + DT * np.arange(int(np.floor((T1 - T0) / DT)) + 1)


def draw_events(rng):
    go = rng.uniform(*GO_MS)
    return go, go + rng.uniform(*MOVE_MS)


def drives(t, go, touch):
    """d_v(t): 1 inside network v's phase and 0 outside, logistic edges of TAU ms; rows Rest, Plan, Move, Feedback."""
    def s(t0):
        return 1.0 / (1.0 + np.exp(-(t - t0) / TAU))
    plan = s(0.0) - s(go)
    move = s(go) - s(touch)
    post = s(touch) - s(touch + POST_MS)
    return np.stack([1.0 - plan - move - post, plan, move, post])


def mix(d, beta=BETA):
    """w_v(t) = exp(beta d_v(t)) / sum_u exp(beta d_u(t))."""
    z = beta * d
    e = np.exp(z - z.max(0, keepdims=True))
    return e / e.sum(0, keepdims=True)


# --- §17.4: the activity --------------------------------------------------------------------------------------------
def simulate_trial(A, w, rng, burn_in=BURN_IN):
    """x(t+1) = (sum_v w_v(t) A_v) x(t) + e(t), e ~ N(0, I).  From x = 0, burn_in samples at the weights of the first
    sample, then len(w[0]) samples; returns them as a (T, n) array (row 0 = the state when the trial starts)."""
    V, n, _ = A.shape
    T = w.shape[1]
    A0 = np.tensordot(w[:, 0], A, axes=1)
    x = np.zeros(n)
    for e in rng.standard_normal((burn_in, n)):
        x = A0 @ x + e
    stacked = A.reshape(V * n, n)
    out = np.empty((T, n))
    out[0] = x
    for k, e in enumerate(rng.standard_normal((T - 1, n))):
        x = w[:, k] @ (stacked @ x).reshape(V, n) + e
        out[k + 1] = x
    return out


def simulate(A, n_trials=N_TRIALS, seed=SEED, burn_in=BURN_IN):
    """All trials; trial n draws its events, then its noise, from default_rng([seed, n]).

    Returns t (T,), X (n_trials, T, N) float32, W (n_trials, 4, T), go (n_trials,), touch (n_trials,).
    """
    t = trial_time()
    X = np.empty((n_trials, len(t), A.shape[1]), dtype=np.float32)
    W = np.empty((n_trials, A.shape[0], len(t)))
    go, touch = np.empty(n_trials), np.empty(n_trials)
    for n in range(n_trials):
        rng = np.random.default_rng([seed, n])
        go[n], touch[n] = draw_events(rng)
        W[n] = mix(drives(t, go[n], touch[n]))
        X[n] = simulate_trial(A, W[n], rng, burn_in)
    return t, X, W, go, touch


# --- §17.5 item 2: the true weights in MATH §2.3's warped bins ------------------------------------------------------
def warped_labels(t, go, touch, nsub=NSUB):
    """MATH §2.3's bin of every sample, the rule of scripts/13_tp_vertices_ios.py's warped_labels: hold -400 to 0 ms,
    plan 0 to go, move go to touch, post touch to touch + 500 ms (and at most 1400 ms), each cut into nsub equal
    fractions of its own duration on each trial.  Shape (n_trials, T); -1 marks an unused sample."""
    lab = np.full((len(go), len(t)), -1)
    for i in range(len(go)):
        for ph, (a, b) in enumerate(((-400.0, 0.0), (0.0, go[i]), (go[i], touch[i]), (touch[i], touch[i] + POST_MS))):
            m = (t >= a) & (t < b) & (t <= 1400)
            lab[i, m] = ph * nsub + np.minimum(((t[m] - a) / (b - a) * nsub).astype(int), nsub - 1)
    return lab


def bin_means(W, lab, n_bins=4 * NSUB):
    """Each trial's mean weight over its samples in each bin, then the mean over the trials that have samples there.

    On a trial with a late touch the end of post falls after 1400 ms (§2.3's limit), so its last post bins are empty and
    that trial is left out of those bins' means.  Returns the means, (n_bins, 4), and the number of trials per bin.
    """
    per_trial = np.full((len(W), n_bins, W.shape[1]), np.nan)
    for n in range(len(W)):
        for g in range(n_bins):
            m = lab[n] == g
            if m.any():
                per_trial[n, g] = W[n][:, m].mean(1)
    count = (~np.isnan(per_trial[:, :, 0])).sum(0)
    return np.nanmean(per_trial, axis=0), count
