"""Model B (gdar_tp.binless, MATH §15.3) on small problems: MATH §15.7 check 4 and the bookkeeping it rests on.

  - the b-step's closed form against brute-force GLS on the stacked problem, with overlapping kicks
  - the lam-step against sym_tp.simplex_qp on window forms built target by target
  - the Psi-step is the minimiser over Psi (a quadratic has zero slope there), J_B computed from residuals
  - J_B never increases over the block steps, and the Psi-step's quadratic form equals J_B from the data
  - V = 1 with kicks equals the fixed network with kicks; the fixed network with kicks equals brute-force two-stage GLS
  - causal weights use only the targets before
"""

import numpy as np
import pytest

from gdar_tp.binless import (causal_weights, event_samples, fit_binless, fit_fixed, kick_indicators, lag_stack,
                             make_design, simplex_qp_batch, vertex_predictions, whitener)
from gdar_tp.sym_tp import simplex_qp, spectral_radius, symmetric_basis, theta_of


def small_problem(seed=0, n=24, T=70, N=4, K=2, V=3, L=2, kicks=True):
    """A path graph on N nodes, V stable vertices, trials that switch from vertex 0 to vertex 1 at a random sample, two
    events per trial (the second 1 to 4 samples after the first, so kicks of length 2 overlap on some trials)."""
    rng = np.random.default_rng(seed)
    A = np.zeros((N, N), bool)
    for i in range(N - 1):
        A[i, i + 1] = A[i + 1, i] = True
    R = symmetric_basis(A, K)
    phis = []
    for _ in range(V):
        p = rng.standard_normal(R.shape[1]) * 0.3
        while spectral_radius(theta_of(p, R, N), K) >= 0.85:
            p *= 0.8
        phis.append(p)
    phis = np.array(phis)
    M = rng.standard_normal((N, N))
    Sigma = M @ M.T / N + np.eye(N)
    K0 = K + 2
    ts = np.arange(K0 - 1, T - 1)
    ev = np.zeros((n, 2), int)
    ev[:, 0] = rng.integers(15, 40, n)
    ev[:, 1] = ev[:, 0] + rng.integers(1, 5, n)
    ind = kick_indicators(ev, L, ts)
    b_true = rng.standard_normal((2 * L, N)) * 3 if kicks else np.zeros((2 * L, N))
    switch = rng.integers(20, T - 20, n)
    Th = [theta_of(p, R, N) for p in phis]
    Lc = np.linalg.cholesky(Sigma)
    X = np.zeros((n, T, N))
    X[:, :K] = rng.standard_normal((n, K, N))
    for t in range(K - 1, T - 1):
        z = np.concatenate([X[:, t - k] for k in range(K)], 1)
        X[:, t + 1] = np.where((t < switch)[:, None], z @ Th[0].T, z @ Th[1].T) + rng.standard_normal((n, N)) @ Lc.T
        j = t - ts[0]
        if 0 <= j < len(ts):
            X[:, t + 1] += ind[:, j].astype(float) @ b_true
    keep = np.ones((n, len(ts)), bool)
    keep[::5, 10:14] = False                                   # gaps inside some trials
    keep[3] = False                                            # a trial with no targets
    return dict(X=X, R=R, A=A, K=K, N=N, V=V, L=L, phis=phis, Sigma=Sigma, ts=ts, ev=ev, ind=ind, keep=keep,
                b_true=b_true)


def direct_J(P, des, phi, lam, b, Sigma, mu):
    """J_B from residuals, target by target, and the penalty from its definition (no shared quadratic forms)."""
    X, R, K, N = P["X"], P["R"], P["K"], P["N"]
    Wh = whitener(Sigma)
    Th = [theta_of(p, R, N) for p in phi]
    Z = lag_stack(X, des.trial, des.s, K)
    Y = X[des.trial, des.s + 1]
    pred = sum(lam[des.win][:, v:v + 1] * (Z @ Th[v].T) for v in range(len(phi))) + des.Ind @ b
    data = (((Y - pred) @ Wh) ** 2).sum()
    Tbar = theta_of(phi.mean(0), R, N)
    pen = mu * sum((((Z @ (Th[v] - Tbar).T) @ Wh) ** 2).sum() for v in range(len(phi)))
    return data + pen


def test_quad_form_matches_sym_tp():
    from gdar_tp.binless import _QuadForm
    from gdar_tp.sym_tp import _quad
    P = small_problem(seed=8)
    rng = np.random.default_rng(1)
    D = P["K"] * P["N"]
    B = rng.standard_normal((D, 3 * D))
    G, C = B @ B.T, rng.standard_normal((D, P["N"]))
    Sinv = np.linalg.inv(P["Sigma"])
    H, h = _quad(G, C, P["R"], Sinv)
    q = _QuadForm(P["R"], Sinv)
    assert np.allclose(q.H(G), H, rtol=1e-12, atol=1e-12 * np.abs(H).max())
    assert np.allclose(q.h(C), h, rtol=1e-12, atol=1e-12 * np.abs(h).max())


def test_event_samples_and_kick_columns():
    t = np.array([-5.0, -2.0, 1.0, 4.0, 7.0])
    assert list(event_samples(t, [0.0, 1.0, 1.5, 8.0])) == [2, 2, 3, 5]
    ts = np.arange(3, 12)
    ind = kick_indicators(np.array([[5, 6]]), 3, ts)
    # event 0 at sample 5: kick l enters the target whose newest regressor is 5 + l, i.e. x(6 + l)
    for l in range(3):
        assert ind[0, 5 + l - 3, l] and ind[0].sum(0)[l] == 1
        assert ind[0, 6 + l - 3, 3 + l]
    assert ind[0, 6 - 3].sum() == 2                             # the two events' kicks overlap at sample 6


def test_design_windows():
    keep = np.zeros((3, 30), bool)
    keep[0, 2:27] = True                                       # 25 targets: windows of 10 and 15
    keep[1, :7] = True                                         # 7 targets: one window
    keep[2, [1, 2, 5, 6, 7, 20, 21, 22, 23, 24, 25]] = True    # 11 targets with gaps: one window of 11
    des = make_design(keep, np.arange(30) + 5, 10)
    sizes = np.diff(des.starts)
    assert list(sizes) == [10, 15, 7, 11]
    assert list(des.seg) == [0, 25, 32, 43]
    assert np.all(np.diff(des.win) >= 0) and des.win[-1] == 3
    assert np.array_equal(des.s[:3], np.array([2, 3, 4]) + 5)


@pytest.mark.parametrize("V", [1, 3, 4])
def test_batched_simplex_matches_the_library(V):
    rng = np.random.default_rng(V)
    B = rng.standard_normal((200, V, V + 2))
    Q = B @ B.transpose(0, 2, 1)
    Q[:30] = np.eye(V)[None] * 1e-3 + np.ones((V, V))[None]  # nearly singular along 1
    b = rng.standard_normal((200, V)) * 2
    lam = simplex_qp_batch(Q, b)
    assert lam.min() >= 0 and np.allclose(lam.sum(1), 1)
    for i in range(200):
        ref = simplex_qp(Q[i], b[i])
        o, o_ref = lam[i] @ Q[i] @ lam[i] - 2 * b[i] @ lam[i], ref @ Q[i] @ ref - 2 * b[i] @ ref
        assert o <= o_ref + 1e-9 * (1 + abs(o_ref))


def test_lambda_step_matches_simplex_qp_on_windows_built_target_by_target():
    P = small_problem(seed=1)
    des = make_design(P["keep"], P["ts"], 6, P["ind"], P["L"])
    start = P["phis"] + 0.01
    fit = fit_binless(P["X"], des, P["R"], P["K"], P["Sigma"], start, n_iter=1)
    Wh = whitener(P["Sigma"])
    Th = [theta_of(p, P["R"], P["N"]) for p in start]
    for wi in range(des.n_win):
        Qw, qw = np.zeros((3, 3)), np.zeros(3)
        for r in range(des.starts[wi], des.starts[wi + 1]):
            z = lag_stack(P["X"], des.trial[r:r + 1], des.s[r:r + 1], P["K"])[0]
            u = np.stack([(T @ z) @ Wh for T in Th])
            y = P["X"][des.trial[r], des.s[r] + 1] @ Wh       # b = 0 at the first lam-step
            Qw += u @ u.T
            qw += u @ y
        ref = simplex_qp(Qw, qw)
        o, o_ref = fit.lam[wi] @ Qw @ fit.lam[wi] - 2 * qw @ fit.lam[wi], ref @ Qw @ ref - 2 * qw @ ref
        assert o <= o_ref + 1e-9 * abs(o_ref)


def test_b_step_matches_brute_force_gls_with_overlapping_kicks():
    P = small_problem(seed=2)
    des = make_design(P["keep"], P["ts"], 6, P["ind"], P["L"])
    assert (des.Ind.sum(1) > 1).any(), "the problem must have overlapping kicks"
    start = P["phis"] * 0.9
    fit = fit_binless(P["X"], des, P["R"], P["K"], P["Sigma"], start, n_iter=1)
    U = vertex_predictions(lag_stack(P["X"], des.trial, des.s, P["K"]), start, P["R"], P["N"])
    r = P["X"][des.trial, des.s + 1] - np.einsum("nv,nvm->nm", fit.lam[des.win], U)
    N, nc = P["N"], des.Ind.shape[1]
    Li = np.linalg.inv(np.linalg.cholesky(P["Sigma"]))          # whitening of column vectors
    rows = [Li @ np.kron(des.Ind[t][None], np.eye(N)) for t in range(des.n)]   # pred_t = (e_t' kron I) vec_row(b)
    beta = np.linalg.lstsq(np.concatenate(rows), np.concatenate([Li @ r[t] for t in range(des.n)]), rcond=None)[0]
    assert np.allclose(fit.b, beta.reshape(nc, N), rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("mu", [0.0, 1e-2])
def test_psi_step_is_the_minimiser_over_psi(mu):
    P = small_problem(seed=3)
    des = make_design(P["keep"], P["ts"], 6, P["ind"], P["L"])
    fit = fit_binless(P["X"], des, P["R"], P["K"], P["Sigma"], P["phis"] * 0.7, mu=mu, n_iter=1)
    rng = np.random.default_rng(0)
    J0 = direct_J(P, des, fit.phi, fit.lam, fit.b, P["Sigma"], mu)
    assert np.isclose(J0, fit.objective[-1], rtol=1e-10)
    for _ in range(3):
        d = rng.standard_normal(fit.phi.shape) * 1e-2
        Jp = direct_J(P, des, fit.phi + d, fit.lam, fit.b, P["Sigma"], mu)
        Jm = direct_J(P, des, fit.phi - d, fit.lam, fit.b, P["Sigma"], mu)
        assert Jp > J0 and Jm > J0
        assert abs(Jp - Jm) <= 1e-6 * (Jp - J0)                 # zero slope at the minimiser


@pytest.mark.parametrize("mu", [0.0, 1e-2])
def test_objective_never_rises_and_quadratic_form_matches_data(mu):
    P = small_problem(seed=4)
    des = make_design(P["keep"], P["ts"], 6, P["ind"], P["L"])
    fit = fit_binless(P["X"], des, P["R"], P["K"], P["Sigma"], P["phis"] * 0.5, mu=mu, n_iter=40, tol=1e-12)
    J = fit.steps[:, 2]
    assert np.all(np.diff(J) <= 1e-10 * np.abs(J[1:]))
    assert fit.quad_gap < 1e-9
    assert np.isclose(fit.data_loss + fit.penalty, direct_J(P, des, fit.phi, fit.lam, fit.b, P["Sigma"], mu), rtol=1e-10)
    assert np.allclose(fit.lam.sum(1), 1) and fit.lam.min() >= 0


def test_v1_with_kicks_equals_the_fixed_network_with_kicks():
    P = small_problem(seed=5)
    des = make_design(P["keep"], P["ts"], 6, P["ind"], P["L"])
    des0 = make_design(P["keep"], P["ts"], 6)
    fx = fit_fixed(P["X"], des, P["R"], P["K"])
    g = fit_fixed(P["X"], des0, P["R"], P["K"])
    fit = fit_binless(P["X"], des, P["R"], P["K"], fx["Sigma"], g["phi"][None], n_iter=3000, tol=1e-15)
    assert np.allclose(fit.lam, 1)
    assert np.allclose(fit.phi[0], fx["phi"], rtol=1e-6, atol=1e-8 * np.abs(fx["phi"]).max())
    assert np.allclose(fit.b, fx["b"], rtol=1e-6, atol=1e-6 * np.abs(fx["b"]).max())


def test_fixed_network_with_kicks_matches_brute_force_two_stage_gls():
    P = small_problem(seed=6)
    des = make_design(P["keep"], P["ts"], 6, P["ind"], P["L"])
    fx = fit_fixed(P["X"], des, P["R"], P["K"])
    N, K = P["N"], P["K"]
    Z = lag_stack(P["X"], des.trial, des.s, K)
    Y = P["X"][des.trial, des.s + 1]
    Rd = P["R"].toarray()
    nc, n_phi = des.Ind.shape[1], Rd.shape[1]

    def joint(Sinv_half):
        # unknowns [phi; vec_row(b)]: prediction of target t is (z_t' kron I_N) R phi + (e_t' kron I_N) vec_row(b)
        rows = [Sinv_half @ np.concatenate([np.kron(Z[t][None], np.eye(N)) @ Rd, np.kron(des.Ind[t][None], np.eye(N))], 1)
                for t in range(des.n)]
        sol = np.linalg.lstsq(np.concatenate(rows), np.concatenate([Sinv_half @ Y[t] for t in range(des.n)]), rcond=None)[0]
        return sol[:n_phi], sol[n_phi:].reshape(nc, N)

    phi1, b1 = joint(np.eye(N))
    res = Y - Z @ theta_of(phi1, P["R"], N).T - des.Ind @ b1
    S1 = res.T @ res / des.n
    assert np.allclose(fx["Sigma"], S1, rtol=1e-7)
    phi2, b2 = joint(np.linalg.inv(np.linalg.cholesky(S1)))
    assert np.allclose(fx["phi"], phi2, rtol=1e-6, atol=1e-9)
    assert np.allclose(fx["b"], b2, rtol=1e-6, atol=1e-9)


def test_causal_weights_use_only_the_targets_before():
    P = small_problem(seed=7)
    X, K, N = P["X"], P["K"], P["N"]
    n, J = len(X), len(P["ts"])
    trial, j = np.nonzero(np.ones((n, J), bool))
    Z = lag_stack(X, trial, P["ts"][j], K)
    U = vertex_predictions(Z, P["phis"], P["R"], N).reshape(n, J, P["V"], N)
    Yk = X[trial, P["ts"][j] + 1].reshape(n, J, N)
    ok = np.ones((n, J), bool)
    lam = causal_weights(U, Yk, P["Sigma"], 8, ok)
    assert np.isnan(lam[:, :8]).all() and not np.isnan(lam[:, 8:]).any()
    j0 = 30
    Yk2, U2 = Yk.copy(), U.copy()
    Yk2[:, j0:] += 50.0
    U2[:, j0:] *= -3.0
    lam2 = causal_weights(U2, Yk2, P["Sigma"], 8, ok)
    assert np.allclose(lam[:, :j0 + 1], lam2[:, :j0 + 1], equal_nan=True)   # target j0's window ends at j0 - 1
    assert not np.allclose(lam[:, j0 + 2:], lam2[:, j0 + 2:])
    Wh = whitener(P["Sigma"])
    i, jt = 2, 20
    Uw, yw = U[i, jt - 8:jt] @ Wh, Yk[i, jt - 8:jt] @ Wh
    ref = simplex_qp(np.einsum("tvk,tuk->vu", Uw, Uw), np.einsum("tvk,tk->v", Uw, yw))
    assert np.allclose(lam[i, jt], ref, atol=1e-8)
