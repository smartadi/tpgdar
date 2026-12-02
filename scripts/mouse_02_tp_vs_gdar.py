"""AL_0048 2026-07-10 grid: first GDAR vs TP-GDAR fit, p = face motion.

The math is docs/MATH.md section 1.4 (approved by Aditya 2026-12-02); the data are section 1.3 (`mouse_01_load_grid.py`).
`gdar_tp/` is used as it is; the laser basis, the segment statistics and the face-motion bins are built here.

    python scripts/mouse_02_tp_vs_gdar.py            # new correction
    python scripts/mouse_02_tp_vs_gdar.py --null     # p moved between segments (section 1.4, Null)
    python scripts/mouse_02_tp_vs_gdar.py --blue     # uncorrected blue V (run mouse_01_load_grid.py --blue first)
    python scripts/mouse_02_tp_vs_gdar.py --quick    # plumbing test only: K in (1, 2), rank 2, 3 sweeps; not a result
"""
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gdar_tp.bins import overlap_weights  # noqa: E402
from gdar_tp.sym_tp import (_quad, fit_gls_pooled, fit_sym_tp, gls_quads, spectral_radius,  # noqa: E402
                            stable_regular_hull, symmetric_basis, theta_of)
from gdar_tp.tpgdar import resid_cov_sum  # noqa: E402

BLUE, NULL, QUICK = "--blue" in sys.argv, "--null" in sys.argv, "--quick" in sys.argv
TAG = ("_blue" if BLUE else "") + ("_null" if NULL else "") + ("_quick" if QUICK else "")
DATA = ROOT / "cache" / ("mouse_grid_AL0048_0710_blue.npz" if BLUE else "mouse_grid_AL0048_0710.npz")
OUT = ROOT / "cache" / f"mouse_02_results{TAG}.pkl"

P = 8                       # quantile bins of p
DELTA = 1.0                 # overlap, in bins (MATH 2.4)
Q = 2                       # input lags: u(s), u(s - 1)
KS = (1, 2) if QUICK else (1, 2, 3, 4, 6, 8, 12)
K0 = 12                     # first target index in a segment, the same for every K
NFOLD = 5
RANKS = (2,) if QUICK else (2, 3)
N_ITER = 3 if QUICK else 25
GRAPH_MM = 1.0
P_WIN_S = 2.0
SIG_SHRINK = 0.01
SEED = 0


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------------------------------------------- data, p, bins
def load():
    z = np.load(DATA)
    T = z["x"].shape[0]
    u = z["u"].astype(float).transpose(0, 2, 1).reshape(T, -1)          # column a * 52 + j: power a, site j
    pos = np.c_[z["ml"], z["ap"]]
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    A = (d <= GRAPH_MM + 1e-9) & (d > 0)
    return dict(x=z["x"].astype(float), u=u, seg=z["seg"], t=z["t"], A=A, pos=pos,
                beh_t=z["beh_t"], face=z["face_motion"].astype(float), power=z["power"], n_pulse=int(z["u"].sum()))


def face_p(D):
    """p_s: mean face motion over the behaviour frames in (t_s - 2 s, t_s]."""
    c = np.r_[0.0, np.cumsum(D["face"])]
    hi = np.searchsorted(D["beh_t"], D["t"], side="right")
    lo = np.searchsorted(D["beh_t"], D["t"] - P_WIN_S, side="right")
    none = hi == lo                                        # no behaviour frame yet: no p (never a target, checked below)
    assert not np.any(none[K0:])
    short = np.sum(D["t"] - P_WIN_S < D["beh_t"][0])
    p = np.full(len(hi), np.nan)
    p[~none] = (c[hi] - c[lo])[~none] / (hi - lo)[~none]
    return p, int(short), int(none.sum())


def null_p(p, seg):
    """p moved between segments by a random permutation: full segments among themselves, the short last one takes the
    first values of a full segment's trace (MATH 1.4, Null)."""
    rng = np.random.default_rng(SEED)
    lens = np.bincount(seg)
    full = np.flatnonzero(lens == lens.max())
    out = np.empty_like(p)
    for a, b in zip(full, rng.permutation(full)):
        out[seg == a] = p[seg == b]
    for a in np.flatnonzero(lens < lens.max()):
        out[seg == a] = p[seg == rng.choice(full)][:lens[a]]
    return out


def quantile_tau(p):
    """tau = 8 F(p): 8 times the share of samples with a smaller p, in [0, 8); NaN where p is NaN."""
    ok = ~np.isnan(p)
    tau = np.full(len(p), np.nan)
    t_ok = np.empty(ok.sum())
    t_ok[np.argsort(p[ok], kind="stable")] = P * np.arange(ok.sum()) / ok.sum()
    tau[ok] = t_ok
    return tau


# ---------------------------------------------------------------------------------------------------- model basis
def basis(A, K, M, with_input=True):
    """R with vec(Theta) = R phi, Theta = [A_1 .. A_K | B_1 B_2] (N x (K N + Q M)), column-major vec (MATH 1.4).

    A part: ``symmetric_basis``.  B part: column (j, a) of each B_q is nonzero at row j and at j's graph neighbours, one
    number each.  Without input the input columns of Theta stay zero.
    """
    N = A.shape[0]
    RA = symmetric_basis(A, K).tocoo()
    D = K * N + Q * M
    rows, cols, n = [RA.row], [RA.col], RA.shape[1]
    if with_input:
        iu, ju = np.where(np.triu(A, 1))
        pr = np.r_[np.arange(N), iu, ju]                  # row i of each entry
        pc = np.r_[np.arange(N), ju, iu]                  # site j of each entry
        for q in range(Q):
            for a in range(M // N):
                col = K * N + q * M + a * N + pc
                rows.append(col * N + pr)
                cols.append(n + np.arange(len(pr)))
                n += len(pr)
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    return sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(N * D, n))


def check_basis(A, K, M):
    N = A.shape[0]
    R = basis(A, K, M)
    phi = np.random.default_rng(1).standard_normal(R.shape[1])
    Th = theta_of(phi, R, N)
    for k in range(K):
        Ak = Th[:, k * N:(k + 1) * N]
        assert np.allclose(Ak, Ak.T) and not np.any(Ak[~(A | np.eye(N, dtype=bool))])
    B = Th[:, K * N:]
    support = np.tile(A | np.eye(N, dtype=bool), (1, Q * M // N))
    assert not np.any(B[~support]) and np.all(B[support] != 0)
    return R.shape[1]


# ---------------------------------------------------------------------------------------------------- statistics
def seg_stats(x, u, seg, wts, fold, Kmax):
    """Per (fold, bin) statistics with every target weighted by ``wts`` (T, P), summed within segments only.

    Regressor z(s) = [x(s) .. x(s - Kmax + 1), u(s), u(s - 1)]; target x(s + 1); targets from index K0 in each segment.
    """
    N, M = x.shape[1], u.shape[1]
    Dm = Kmax * N + Q * M
    s = dict(Gzz=np.zeros((NFOLD, P, Dm, Dm)), Gzy=np.zeros((NFOLD, P, Dm, N)), Syy=np.zeros((NFOLD, P, N, N)),
             n=np.zeros((NFOLD, P)))
    for k in range(seg.max() + 1):
        idx = np.flatnonzero(seg == k)
        ts = idx[K0 - 1:-1]
        Z = np.concatenate([x[ts - j] for j in range(Kmax)] + [u[ts - q] for q in range(Q)], 1)
        Y, w, f = x[ts + 1], wts[ts + 1], fold[k]
        for g in range(P):
            m = w[:, g] > 0
            if not m.any():
                continue
            Zm, Ym, wm = Z[m], Y[m], w[m, g][:, None]
            s["Gzz"][f, g] += (Zm * wm).T @ Zm
            s["Gzy"][f, g] += (Zm * wm).T @ Ym
            s["Syy"][f, g] += (Ym * wm).T @ Ym
            s["n"][f, g] += wm.sum()
    return s


def cols_for(K, N, M, Kmax):
    return np.r_[np.arange(K * N), Kmax * N + np.arange(Q * M)]


def sub(s, c):
    return dict(Gzz=s["Gzz"][..., c, :][..., c], Gzy=s["Gzy"][..., c, :], Syy=s["Syy"], n=s["n"])


def sel(s, f, train=True):
    keep = (np.arange(NFOLD) != f) if train else (np.arange(NFOLD) == f)
    return {k: v[keep].sum(0) for k, v in s.items()}


def pooled(st):
    return {k: v.sum(0) for k, v in st.items()}


def sigma_of(Th, st):
    """A model's scoring Sigma: its training residuals under each bin's own operator, shrunk 1 % to the diagonal (MATH 8.2)."""
    S = sum(resid_cov_sum(Th[g], st["Gzz"][g], st["Gzy"][g], st["Syy"][g]) for g in range(len(Th))) / st["n"].sum()
    return (1 - SIG_SHRINK) * S + SIG_SHRINK * np.diag(np.diag(S))


def ll(Th, st, Sig):
    """Held-out log-likelihood per bin (MATH 8.1)."""
    N = Sig.shape[0]
    Sinv = np.linalg.inv(Sig)
    ld = np.linalg.slogdet(Sig)[1]
    return np.array([-0.5 * (np.sum(Sinv * resid_cov_sum(Th[g], st["Gzz"][g], st["Gzy"][g], st["Syy"][g]))
                             + st["n"][g] * (N * np.log(2 * np.pi) + ld)) for g in range(len(Th))])


# ---------------------------------------------------------------------------------------------------- fits
def select_K(hard, N, M, A):
    """Held-out ell of GDAR with input alone, one bin, on one sample set (MATH 1.4, Order K)."""
    out = {}
    for K in KS:
        st = sub(hard, cols_for(K, N, M, max(KS)))
        R = basis(A, K, M)
        vals = []
        for f in range(NFOLD):
            tr, te = pooled(sel(st, f)), pooled(sel(st, f, False))
            phi, _ = fit_gls_pooled(tr["Gzz"], tr["Gzy"], tr["Syy"], tr["n"], R)
            Th = theta_of(phi, R, N)[None]
            one = {k: v[None] for k, v in tr.items()}
            vals.append(ll(Th, {k: v[None] for k, v in te.items()}, sigma_of(Th, one)).sum() / te["n"])
        out[K] = (float(np.mean(vals)), float(np.std(vals, ddof=1) / np.sqrt(NFOLD)))
        log(f"  K={K:<2d} ({K * 1000 / 17.5:4.0f} ms) held-out ell {out[K][0]:.4f} nats/target (fold SE {out[K][1]:.4f})")
    return max(out, key=lambda k: out[k][0]), out


def per_bin(trw, R, Sf, Hs, hs, grid):
    return np.stack([fit_sym_tp({k: trw[k][[g]] for k in trw}, R, Sf, 1, grid[[g]], n_iter=1,
                                quads=(Hs[[g]], hs[[g]])).theta_grid()[0] for g in range(P)])


def cross_validate(hard, wtd, R, R0, N):
    grid = np.arange(float(P))
    names = ["GDAR no input", "per bin"] + [f"TP r={r}" for r in RANKS]
    gain = {k: np.zeros((NFOLD, P)) for k in names}
    cnt = np.zeros((NFOLD, P))
    sweeps = {r: [] for r in RANKS}
    for f in range(NFOLD):
        t0 = time.time()
        tr, te, trw = sel(hard, f), sel(hard, f, False), sel(wtd, f)
        a = pooled(tr)
        phi, Sf = fit_gls_pooled(a["Gzz"], a["Gzy"], a["Syy"], a["n"], R)
        Base = np.stack([theta_of(phi, R, N)] * P)
        base = ll(Base, te, sigma_of(Base, tr))
        phi0, _ = fit_gls_pooled(a["Gzz"], a["Gzy"], a["Syy"], a["n"], R0)
        Th0 = np.stack([theta_of(phi0, R0, N)] * P)
        gain["GDAR no input"][f] = ll(Th0, te, sigma_of(Th0, tr)) - base
        Hs, hs = gls_quads(trw, R, Sf)
        Per = per_bin(trw, R, Sf, Hs, hs, grid)
        gain["per bin"][f] = ll(Per, te, sigma_of(Per, tr)) - base
        for r in RANKS:
            m = fit_sym_tp(trw, R, Sf, r, grid, n_iter=N_ITER, quads=(Hs, hs))
            Th = m.theta_grid()
            gain[f"TP r={r}"][f] = ll(Th, te, sigma_of(Th, tr)) - base
            sweeps[r].append(len(m.objective) - 1)
        cnt[f] = te["n"]
        log(f"  fold {f + 1}: " + ", ".join(f"{k} {gain[k][f].sum() / cnt[f].sum():+.4f}" for k in names)
            + f"  ({time.time() - t0:.0f} s)")
    return gain, cnt, sweeps


def full_fit(hard, wtd, R, N, K):
    grid = np.arange(float(P))
    tot = pooled(pooled(hard))
    phi0, Sig = fit_gls_pooled(tot["Gzz"], tot["Gzy"], tot["Syy"], tot["n"], R)
    Hbar = _quad(tot["Gzz"], tot["Gzy"], R, np.linalg.pinv(Sig))[0] / tot["n"]
    stw = pooled(wtd)
    quads = gls_quads(stw, R, Sig)
    out = dict(phi_gdar=phi0, Sigma=Sig, rho_gdar=spectral_radius(theta_of(phi0, R, N), K), models={})
    log(f"  GDAR with input, all data: spectral radius {out['rho_gdar']:.3f}")
    for r in RANKS:
        t0 = time.time()
        m = fit_sym_tp(stw, R, Sig, r, grid, n_iter=N_ITER, quads=quads)
        hull = stable_regular_hull(m, Hbar, R, N, K, n_random=200 if QUICK else 2000)
        out["models"][r] = dict(W=m.W, phi=m.phi, objective=m.objective, hull=hull)
        J = m.objective
        log(f"  rank {r}: {len(J) - 1} sweeps, last relative change {abs(J[-2] - J[-1]) / abs(J[-1]):.1e}; "
            + (f"stable hull at candidate {hull['n_checked']}" if hull["stable"] else
               f"NO STABLE ROTATION among {hull['n_checked']} candidates, least unstable kept")
            + f"; vertex spectral radius {' '.join(f'{x:.3f}' for x in hull['rho'])}; size h {hull['h']:.3f}"
            f" (smallest {hull['h_smallest']:.3f}) ({time.time() - t0:.0f} s)")
        for g in range(P):
            log(f"     bin {g + 1}: lam " + " ".join(f"{v:.2f}" for v in hull["lam"][g]))
    return out


def main():
    t_start = time.time()
    D = load()
    x, u, seg = D["x"], D["u"], D["seg"]
    N, M = x.shape[1], u.shape[1]
    E = int(np.triu(D["A"], 1).sum())
    log(f"data {DATA.name}: x {x.shape}, u {u.shape} ({D['n_pulse']} pulses), {seg.max() + 1} segments; graph at "
        f"{GRAPH_MM} mm: {E} edges, {int(np.triu(D['A'], 1)[D['pos'][:, 0] < 0][:, D['pos'][:, 0] > 0].sum())} across the "
        f"midline")
    assert E == 88
    n_phi = check_basis(D["A"], 2, M)
    log(f"basis check passed (K = 2: {n_phi} numbers, of which {Q * (N + 2 * E) * (M // N)} for B)")

    p, short, none = face_p(D)
    if NULL:
        p = null_p(p, seg)
        log("NULL: p moved between segments (seed 0)")
    tau = quantile_tau(p)
    edges = np.nanquantile(p, np.arange(1, P) / P)
    log(f"p = face motion, mean over {P_WIN_S:g} s ({short} samples have less than {P_WIN_S:g} s of behaviour before "
        f"them, {none} none: those have no p and are not targets); bin edges {' '.join(f'{e:.3f}' for e in edges)}")
    hard_w = overlap_weights(tau, 0.0, P)
    wts = overlap_weights(tau, DELTA, P)
    fold = np.arange(seg.max() + 1) % NFOLD

    Kmax = max(KS)
    hard = seg_stats(x, u, seg, hard_w, fold, Kmax)
    wtd = seg_stats(x, u, seg, wts, fold, Kmax)
    log(f"targets per bin (own bin) {hard['n'].sum(0).astype(int).tolist()}; weighted "
        f"{np.round(wtd['n'].sum(0)).astype(int).tolist()}; per fold {hard['n'].sum(1).astype(int).tolist()} "
        f"({time.time() - t_start:.0f} s)")

    log("order K, GDAR with input alone:")
    K, k_scores = select_K(hard, N, M, D["A"])
    log(f"  chosen K = {K}" + ("  (top of the grid)" if K == max(KS) else ""))
    c = cols_for(K, N, M, Kmax)
    hard, wtd = sub(hard, c), sub(wtd, c)
    R, R0 = basis(D["A"], K, M), basis(D["A"], K, M, with_input=False)
    log(f"numbers per operator: {R.shape[1]} with input ({R0.shape[1]} for A)")

    log("held-out gain over GDAR with input, nats per target:")
    gain, cnt, sweeps = cross_validate(hard, wtd, R, R0, N)
    for k, g in gain.items():
        per_fold = g.sum(1) / cnt.sum(1)
        log(f"  {k:14s} {g.sum() / cnt.sum():+.4f}  (fold SE {per_fold.std(ddof=1) / np.sqrt(NFOLD):.4f}); by bin "
            + " ".join(f"{v:+.3f}" for v in g.sum(0) / cnt.sum(0)))
    log("  sweeps used per fold: " + "; ".join(f"rank {r}: {s}" for r, s in sweeps.items()))

    log("all data:")
    full = full_fit(hard, wtd, R, N, K)
    with open(OUT, "wb") as fh:
        pickle.dump(dict(K=K, k_scores=k_scores, gain=gain, cnt=cnt, full=full, edges=edges, tau=tau,
                         n_bin=hard["n"].sum(0), tag=TAG), fh)
    log(f"wrote {OUT.name} ({time.time() - t_start:.0f} s)")


if __name__ == "__main__":
    main()
