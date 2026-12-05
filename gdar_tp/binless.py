r"""Model B of MATH §15.3: TP-GDAR fitted on every target, without bins, with event kicks.

Approved by Aditya 2026-12-04 ("Approve", on the block "code model B of MATH §15.3 and run §15.7's synthetic checks 1, 2
and 4, on simulated data only").

    x_i(k+1)   = sum_v lam_{i,w(k),v} Theta_v z_i(k) + kappa_i(k) + e_i(k),      e_i(k) ~ N(0, Sigma)
    kappa_i(k) = sum_q sum_{l < L} b_{q,l} 1[k = k_iq + l]
    lam_{i,w} >= 0,  sum_v lam_{i,w,v} = 1

    J_B = sum_i sum_k || x_i(k+1) - kappa_i(k) - sum_v lam_{i,w(k),v} Theta_v z_i(k) ||^2_{Sigma^-1}
          + mu n_tr sum_v || psi_v - psibar ||^2_{Hbar}

Trial i, target x_i(k+1), regressor z_i(k) = [x_i(k), ..., x_i(k-K+1)] (as everywhere in the repo).  w(k) is the window of
the target: consecutive blocks of w kept targets within a trial; the remainder joins the trial's last block, so every
window has w to 2w - 1 targets (a trial with fewer than w kept targets is one window).  Theta_v = Theta(psi_v) is
symmetric and graph-supported (``sym_tp.symmetric_basis``).  k_iq is the first sample at or after event q on trial i, and
the kick at k drives x(k+1) (the input timing of MATH §0).  b_{q,l} is in uV, the same on every trial.  Hbar is the
pooled GLS form of the fit's targets divided by their number n_tr (MATH §9.5), so the penalty is
mu tr(C Psi H_tot Psi'), C = I - 11'/V.

Block steps, each the exact minimiser of J_B over its block, so J_B never increases (MATH §15.3):
  lam-step  every window, argmin over the simplex of the window's own loss: face enumeration, as ``sym_tp.simplex_qp``;
            a window keeps its old weights if the new ones are not better (rounding guard, as ``fit_sym_tp_vertex``)
  b-step    least squares of the residual on the kick indicators.  Every channel is free and one Sigma serves every
            target, so Sigma cancels: b is the residual averaged over trials where no two kicks overlap, and the
            joint least-squares solution where they do
  Psi-step  ( sum_w lam_w lam_w' kron H_w + mu n_tr (I - 11'/V) kron Hbar ) vec Psi = sum_w lam_w kron h_w,
            H_w, h_w the window's GLS forms with x - kappa as the target (§9.5's system, windows in place of bins).
            Solved with a proximal jitter, (A + eps d I) x = h + eps d x_old (d the mean diagonal, eps = 1e-10): it
            moves the solution by about eps when A is well conditioned and keeps directions the data leave
            undetermined where they were, so J_B can't rise through the jitter
Sigma is fixed during the fit: the stage-1 Sigma of the fixed network fitted with kicks (``fit_fixed``), as MATH §6.1
uses GDAR's.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg.lapack import dpotrf, dpotrs

from .sym_tp import fit_gls_pooled, theta_of
from .tpgdar import resid_cov_sum


# ------------------------------------------------------------------------------ targets, windows, kicks
def event_samples(t, times):
    """Sample index of each event: the first sample at or after its time (len(t) when there is none).  ``t`` in ms."""
    return np.searchsorted(np.asarray(t, float), np.asarray(times, float), side="left")


def kick_indicators(ev, L, ts):
    """Indicators of the kick columns at every target, (trials, J, Q L) bool.  Column q L + l is event q's kick l
    samples on.  ``ev`` (trials, Q) event samples; ``ts`` (J,) consecutive samples, target j being x(ts[j] + 1).
    b_{q,l} enters target j when ts[j] = k_iq + l (MATH §15.3)."""
    ev = np.atleast_2d(np.asarray(ev, int))
    ts = np.asarray(ts, int)
    assert np.all(np.diff(ts) == 1), "kick_indicators: ts must be consecutive samples"
    n, Q = ev.shape
    out = np.zeros((n, len(ts), Q * L), bool)
    for q in range(Q):
        for l in range(L):
            j = ev[:, q] + l - ts[0]
            ok = (j >= 0) & (j < len(ts))
            out[np.where(ok)[0], j[ok], q * L + l] = True
    return out


@dataclass
class Design:
    """The targets of a fit, flat, trial-major and then in time, with their windows and kick indicators."""

    trial: np.ndarray       # (n,) row of X
    s: np.ndarray           # (n,) sample of the newest regressor: the target is x(s + 1)
    j: np.ndarray           # (n,) target column
    win: np.ndarray         # (n,) window, non-decreasing
    starts: np.ndarray      # (n_win + 1,) first target of each window, then n
    seg: np.ndarray         # (trials in the fit + 1,) first target of each trial, then n
    Ind: np.ndarray         # (n, Q L) kick indicators, float
    w: int
    L: int

    @property
    def n(self):
        return len(self.trial)

    @property
    def n_win(self):
        return len(self.starts) - 1


def make_design(keep, ts, w, ind=None, L=0):
    """``keep`` (trials, J) bool, the targets in the fit; ``ind`` (trials, J, Q L) from ``kick_indicators`` (None: no
    kicks).  Windows as in the module docstring."""
    keep = np.asarray(keep, bool)
    ts = np.asarray(ts, int)
    trial, j = np.nonzero(keep)                         # row-major: trial, then time
    n = len(trial)
    win = np.empty(n, int)
    starts, seg = [], []
    pos = wid = 0
    for i in np.unique(trial):
        m = int(keep[i].sum())
        seg.append(pos)
        nb = max(1, m // w)
        for k in range(nb):
            a = pos + k * w
            e = pos + (k + 1) * w if k < nb - 1 else pos + m
            starts.append(a)
            win[a:e] = wid
            wid += 1
        pos += m
    starts.append(n)
    seg.append(n)
    if ind is None or ind.shape[2] == 0:
        Ind, L = np.zeros((n, 0)), 0
    else:
        Ind = ind[trial, j].astype(float)
    return Design(trial=trial, s=ts[j], j=j, win=win, starts=np.array(starts), seg=np.array(seg), Ind=Ind, w=int(w),
                  L=int(L))


def lag_stack(X, trial, s, K):
    """Regressors z(s) = [x(s), x(s - 1), ..., x(s - K + 1)] of (trial, sample) pairs, (n, K N); as ``12b.fold_stats``."""
    return np.concatenate([X[trial, s - k] for k in range(K)], axis=1)


def whitener(Sigma):
    """W with ||r||^2_{Sigma^-1} = ||r @ W||^2 for row vectors r."""
    return np.linalg.inv(np.linalg.cholesky(Sigma)).T


def vertex_predictions(Z, phis, R, N):
    """Theta_v z for every row of ``Z`` (n, K N) and every vertex in ``phis`` (V, n_phi): (n, V, N)."""
    phis = np.atleast_2d(phis)
    Th = np.concatenate([theta_of(p, R, N) for p in phis], 0)             # (V N, K N)
    return (Z @ Th.T).reshape(len(Z), len(phis), N)


# ------------------------------------------------------------------------------ the weight step
def simplex_qp_batch(Q, b):
    """``argmin lam' Q lam - 2 b' lam`` over the simplex for stacks ``Q (..., V, V)``, ``b (..., V)``.

    The face enumeration of ``sym_tp.simplex_qp`` done on the whole stack: every corner, and on every larger face the
    minimiser over its affine hull from the KKT system, kept where it is feasible; the best candidate wins.  Exact for
    any small V (the minimiser over the simplex is the affine minimiser of the face whose relative interior holds it)."""
    from itertools import combinations

    Q = np.asarray(Q, float)
    b = np.asarray(b, float)
    V = b.shape[-1]
    if V > 8:
        raise ValueError("simplex_qp_batch enumerates 2^V faces; V > 8 is not supported")

    def obj(lam):
        return np.einsum("...i,...ij,...j->...", lam, Q, lam) - 2 * np.einsum("...i,...i->...", b, lam)

    best, best_obj = None, None
    for size in range(1, V + 1):
        for S in combinations(range(V), size):
            S = list(S)
            lam = np.zeros(b.shape)
            if size == 1:
                lam[..., S[0]] = 1.0
                ok = np.ones(b.shape[:-1], bool)
            else:
                M = np.zeros(Q.shape[:-2] + (size + 1, size + 1))
                M[..., :size, :size] = Q[..., S, :][..., :, S]
                M[..., :size, size] = 1.0
                M[..., size, :size] = 1.0
                rhs = np.concatenate([b[..., S], np.ones(b.shape[:-1] + (1,))], -1)[..., None]
                try:
                    sol = np.linalg.solve(M, rhs)[..., 0]
                except np.linalg.LinAlgError:
                    sol = (np.linalg.pinv(M) @ rhs)[..., 0]
                lS = sol[..., :size]
                ok = np.all(np.isfinite(lS), -1) & np.all(lS >= -1e-12, -1)
                lS = np.clip(np.nan_to_num(lS), 0.0, None)
                lam[..., S] = lS / np.maximum(lS.sum(-1, keepdims=True), 1e-300)
            o = obj(lam)
            if best is None:
                best, best_obj = lam, o
            else:
                m = ok & (o < best_obj)
                best[m], best_obj[m] = lam[m], o[m]
    return best


def causal_weights(U, Yk, Sigma, w, ok):
    """Weights of every target from the w targets before it: the lam-step on that window (MATH §15.3, held-out scoring).

    ``U`` (trials, J, V, N) vertex predictions, ``Yk`` (trials, J, N) targets less kicks, ``ok`` (trials, J) the targets a
    window may use.  Target j's window is j - w .. j - 1; it needs j >= w and one usable target, else the weights are NaN.
    """
    Wh = whitener(Sigma)
    Uw = U @ Wh
    yw = Yk @ Wh
    okf = np.asarray(ok, float)
    Q = np.einsum("ijvk,ijuk->ijvu", Uw, Uw) * okf[..., None, None]
    q = np.einsum("ijvk,ijk->ijv", Uw, yw) * okf[..., None]
    n, J, V = q.shape
    Qc = np.concatenate([np.zeros((n, 1, V, V)), np.cumsum(Q, 1)], 1)
    qc = np.concatenate([np.zeros((n, 1, V)), np.cumsum(q, 1)], 1)
    cc = np.concatenate([np.zeros((n, 1)), np.cumsum(okf, 1)], 1)
    jj = np.arange(J)
    lo = np.clip(jj - w, 0, None)
    Qw, qw, cnt = Qc[:, jj] - Qc[:, lo], qc[:, jj] - qc[:, lo], cc[:, jj] - cc[:, lo]
    valid = (jj >= w)[None] & (cnt > 0.5)
    Qw[~valid] = np.eye(V)
    qw[~valid] = 0.0
    lam = simplex_qp_batch(Qw, qw)
    lam[~valid] = np.nan
    return lam


def loglik(resid, Sigma):
    """Gaussian log-likelihood of each residual row (nats)."""
    N = Sigma.shape[0]
    _, ld = np.linalg.slogdet(Sigma)
    return -0.5 * ((resid @ whitener(Sigma)) ** 2).sum(-1) - 0.5 * (N * np.log(2 * np.pi) + ld)


# ------------------------------------------------------------------------------ the fixed network with kicks
def fit_fixed(X, des, R, K, jitter=1e-10, chunk=20000):
    """One operator and the kicks: Felix's two-stage GLS (MATH §4.3) with the kick columns added.

    The kicks are profiled out exactly (Frisch-Waugh-Lovell): for a given Theta the best b is the least-squares one,
    so Theta is fitted by ``fit_gls_pooled`` on the statistics projected off the kick indicators E,
        Gzz - Z'E (E'E)^+ E'Z,   Gzy - Z'E (E'E)^+ E'Y,   Syy - Y'E (E'E)^+ E'Y,
    which gives the joint minimiser in both stages.  With no kick columns this is GDAR.  Returns dict(phi, b, Sigma (the
    stage-1 Sigma, the one ``fit_gls_pooled`` returns and the fits use), S (stage-2 residual covariance), n,
    Gzz (unprojected, for the pooled metric))."""
    N = X.shape[2]
    D = K * N
    E = des.Ind
    nc = E.shape[1]
    Gzz, Gzy, Syy = np.zeros((D, D)), np.zeros((D, N)), np.zeros((N, N))
    EZ, EY = np.zeros((nc, D)), np.zeros((nc, N))
    for a in range(0, des.n, chunk):
        e = min(a + chunk, des.n)
        Z = lag_stack(X, des.trial[a:e], des.s[a:e], K)
        Y = X[des.trial[a:e], des.s[a:e] + 1]
        Gzz += Z.T @ Z
        Gzy += Z.T @ Y
        Syy += Y.T @ Y
        if nc:
            EZ += E[a:e].T @ Z
            EY += E[a:e].T @ Y
    out = dict(n=des.n, Gzz=Gzz)
    if nc:
        EE = E.T @ E
        act = np.diag(EE) > 0
        P = np.linalg.pinv(EE[np.ix_(act, act)])
        EZa, EYa = EZ[act], EY[act]
        Gzz_p, Gzy_p, Syy_p = Gzz - EZa.T @ P @ EZa, Gzy - EZa.T @ P @ EYa, Syy - EYa.T @ P @ EYa
    else:
        Gzz_p, Gzy_p, Syy_p = Gzz, Gzy, Syy
    phi, Sigma = fit_gls_pooled(Gzz_p, Gzy_p, Syy_p, des.n, R, jitter)
    Th = theta_of(phi, R, N)
    b = np.zeros((nc, N))
    if nc:
        b[act] = P @ (EYa - EZa @ Th.T)
    out.update(phi=phi, b=b, Sigma=Sigma, S=resid_cov_sum(Th, Gzz_p, Gzy_p, Syy_p) / des.n)
    return out


# ------------------------------------------------------------------------------ model B
@dataclass
class BinlessFit:
    """A fitted model B.  ``steps`` rows are (sweep, step, J_B) after every block step (step 0 lam, 1 b, 2 Psi)."""

    phi: np.ndarray         # (V, n_phi) vertices
    lam: np.ndarray         # (n_win, V) window weights
    b: np.ndarray           # (Q L, N) kicks
    Sigma: np.ndarray
    mu: float
    objective: np.ndarray   # J_B at the end of every sweep
    steps: np.ndarray
    data_loss: float
    penalty: float
    n: int
    sweeps: int
    converged: bool
    quad_gap: float         # largest relative gap between J_B from the Psi-step's quadratic form and J_B from the data
    Hbar: np.ndarray        # pooled data metric per sample on phi


class _QuadForm:
    """``sym_tp._quad`` with its index work done once: H(G) = R'(G kron Sinv)R, h(C) = R' vec(Sinv C').

    Each used row of R (an entry (i, c) of Theta) has one nonzero, at coefficient col with value val, so
    H[a, b] = sum over rows r of a and r' of b of val_r val_r' Sinv[i_r, i_r'] G[c_r, c_r']: a segment sum after sorting
    the rows by coefficient."""

    def __init__(self, R, Sinv):
        N = Sinv.shape[0]
        Rc = R.tocsr()
        used = np.flatnonzero(np.diff(Rc.indptr))
        assert np.all(np.diff(Rc.indptr)[used] == 1), "_QuadForm: every row of R must have one nonzero"
        col, val = Rc.indices[Rc.indptr[used]], Rc.data[Rc.indptr[used]]
        order = np.argsort(col, kind="stable")
        used, col, val = used[order], col[order], val[order]
        self.starts = np.flatnonzero(np.r_[True, np.diff(col) > 0])
        assert np.array_equal(col[self.starts], np.arange(R.shape[1])), "_QuadForm: a coefficient of R is unused"
        self.c = used // N
        self.Sv = Sinv[np.ix_(used % N, used % N)] * np.outer(val, val)
        self.n_phi = R.shape[1]
        self.R, self.Sinv = R, Sinv

    def H(self, G):
        M = self.Sv * G[np.ix_(self.c, self.c)]                       # symmetric, so rows then rows of the transpose
        H1 = np.ascontiguousarray(np.add.reduceat(M, self.starts, 0).T)
        return np.add.reduceat(H1, self.starts, 0).T

    def h(self, C):
        return np.asarray(self.R.T @ (self.Sinv @ C.T).ravel(order="F")).ravel()


def _psi_system(Z, Yk, lam, des, quad, V, N, chunk=16384):
    """The data part of the Psi-step: A (V n_phi square) and h (V n_phi); the caller adds the penalty and
    c0 = sum ||x - kappa||^2_{Sigma^-1}.  Each Gram sum sum_t lam_tv lam_tu z_t z_t' (lam_t the weights of target t's
    window) is (sqrt(c) z)'(sqrt(c) z), c = lam_v lam_u >= 0, by BLAS syrk over the targets where c > 0."""
    from scipy.linalg.blas import dsyrk

    D = Z.shape[1]
    n_phi = quad.n_phi
    lam_t = lam[des.win]
    Cz = Z.T @ (lam_t[:, :, None] * Yk[:, None, :]).reshape(len(Z), V * N)
    A = np.zeros((V * n_phi, V * n_phi))
    h = np.zeros(V * n_phi)
    for v in range(V):
        for u in range(v, V):
            c = lam_t[:, v] * lam_t[:, u]
            idx = np.flatnonzero(c > 0)
            G = np.zeros((D, D), order="F")
            for a in range(0, len(idx), chunk):
                rows = idx[a:a + chunk]
                G = dsyrk(1.0, (Z[rows] * np.sqrt(c[rows])[:, None]).T, beta=1.0, c=G, trans=0, lower=0, overwrite_c=1)
            G = np.triu(G) + np.triu(G, 1).T
            Hm = quad.H(G)
            A[v * n_phi:(v + 1) * n_phi, u * n_phi:(u + 1) * n_phi] = Hm
            A[u * n_phi:(u + 1) * n_phi, v * n_phi:(v + 1) * n_phi] = Hm.T
            if v == u:
                h[v * n_phi:(v + 1) * n_phi] = quad.h(Cz[:, v * N:(v + 1) * N])
    return A, h


def fit_binless(X, des, R, K, Sigma, phi_start, mu=0.0, n_iter=200, tol=1e-7, jitter=1e-10, lam_start=None,
                b_start=None, log=None):
    """Model B of MATH §15.3 by exact block steps (module docstring).  ``phi_start`` (V, n_phi) the start vertices;
    ``lam_start`` None means the first lam-step sets the weights (script 18's window solver on these windows).  Stops when
    |Delta J_B| <= tol |J_B| between sweeps, or after ``n_iter`` sweeps."""
    N = X.shape[2]
    phi = np.array(phi_start, float)
    V, n_phi = phi.shape
    Z = lag_stack(X, des.trial, des.s, K)
    Y = X[des.trial, des.s + 1]
    E = des.Ind
    nc = E.shape[1]
    Wh = whitener(Sigma)
    quad = _QuadForm(R, np.linalg.inv(Sigma))
    C = np.eye(V) - 1.0 / V
    Htot = quad.H(Z.T @ Z)
    if nc:
        EE = E.T @ E
        act = np.diag(EE) > 0
    b = np.zeros((nc, N)) if b_start is None else np.array(b_start, float)
    kap = E @ b if nc else np.zeros_like(Y)
    lam = None if lam_start is None else np.array(lam_start, float)
    steps, objective, gaps = [], [], []
    converged = False

    def penalty(ph):
        return float(mu * np.trace(C @ ph @ Htot @ ph.T)) if V > 1 else 0.0

    def window_terms(ph, kp):
        U = vertex_predictions(Z, ph, R, N)
        Uw = U @ Wh
        yw = (Y - kp) @ Wh
        st = des.starts[:-1]
        Qw = np.add.reduceat(np.einsum("nvk,nuk->nvu", Uw, Uw), st, 0)
        qw = np.add.reduceat(np.einsum("nvk,nk->nv", Uw, yw), st, 0)
        cw = np.add.reduceat((yw ** 2).sum(1), st, 0)
        return U, Qw, qw, cw

    def wobj(l, Qw, qw, cw):
        return np.einsum("wv,wvu,wu->w", l, Qw, l) - 2 * np.einsum("wv,wv->w", qw, l) + cw

    sweep = -1
    for sweep in range(n_iter):
        U, Qw, qw, cw = window_terms(phi, kap)
        pen = penalty(phi)
        new = simplex_qp_batch(Qw, qw)                                       # lam-step
        o_new = wobj(new, Qw, qw, cw)
        if lam is None:
            lam, o = new, o_new
        else:
            o_old = wobj(lam, Qw, qw, cw)
            if objective:
                gaps.append(abs(o_old.sum() + pen - objective[-1]) / abs(objective[-1]))
            better = o_new <= o_old
            lam = np.where(better[:, None], new, lam)
            o = np.where(better, o_new, o_old)
        steps.append((sweep, 0, float(o.sum() + pen)))
        if nc:                                                               # b-step
            r = Y - np.einsum("nv,nvm->nm", lam[des.win], U)
            b = np.zeros((nc, N))
            b[act] = np.linalg.solve(EE[np.ix_(act, act)], (E.T @ r)[act])
            kap = E @ b
            steps.append((sweep, 1, float((((r - kap) @ Wh) ** 2).sum() + pen)))
        Yk = Y - kap                                                         # Psi-step
        A, h = _psi_system(Z, Yk, lam, des, quad, V, N)
        if V > 1 and mu:
            for v in range(V):
                for u in range(V):
                    A[v * n_phi:(v + 1) * n_phi, u * n_phi:(u + 1) * n_phi] += mu * C[v, u] * Htot
        c0 = float(((Yk @ Wh) ** 2).sum())
        x_old = phi.ravel()
        d = np.trace(A) / len(A)
        M = A.copy()
        M[np.diag_indices(len(M))] += jitter * d
        rhs = h + jitter * d * x_old
        cf, info = dpotrf(M.T, lower=1, clean=0, overwrite_a=1)          # M is symmetric, M.T is its Fortran view
        if info == 0:
            x, info = dpotrs(cf, rhs, lower=1)
        if info != 0:
            M = A.copy()
            M[np.diag_indices(len(M))] += jitter * d
            x = np.linalg.lstsq(M, rhs, rcond=None)[0]
        J = float(x @ A @ x - 2 * x @ h + c0)
        phi = x.reshape(V, n_phi)
        steps.append((sweep, 2, J))
        objective.append(J)
        if log is not None:
            log(f"    sweep {sweep}: J_B {J:.6f}")
        if len(objective) > 1 and abs(objective[-2] - objective[-1]) <= tol * abs(objective[-1]):
            converged = True
            break
    U, Qw, qw, cw = window_terms(phi, kap)
    data = float(wobj(lam, Qw, qw, cw).sum())
    pen = penalty(phi)
    if objective:
        gaps.append(abs(data + pen - objective[-1]) / abs(objective[-1]))
    return BinlessFit(phi=phi, lam=lam, b=b, Sigma=np.array(Sigma), mu=float(mu), objective=np.array(objective),
                      steps=np.array(steps), data_loss=data, penalty=pen, n=des.n, sweeps=sweep + 1, converged=converged,
                      quad_gap=float(max(gaps)) if gaps else 0.0, Hbar=Htot / des.n)
