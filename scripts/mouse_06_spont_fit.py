"""AL_0046 2026-02-12/1 (spontaneous): GDAR vs TP-GDAR with p = pupil diameter or p = face motion.

The math is docs/MATH.md section 1.5 (approved by Aditya 2026-12-03); the data come from `mouse_05_load_spont.py`.
`gdar_tp/` is used as it is. Same steps as `mouse_02_tp_vs_gdar.py` (MATH 1.4) without the laser input.

    python scripts/mouse_06_spont_fit.py --p face            # p = 2 s face motion
    python scripts/mouse_06_spont_fit.py --p pupil           # p = 2 s pupil diameter
    python scripts/mouse_06_spont_fit.py --p face --null     # p moved between segments
    python scripts/mouse_06_spont_fit.py --p face --quick    # plumbing test only: K in (1, 2), rank 2, 3 sweeps
"""
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gdar_tp.bins import overlap_weights  # noqa: E402
from gdar_tp.sym_tp import (_quad, fit_gls_pooled, fit_sym_tp, gls_quads, spectral_radius,  # noqa: E402
                            stable_regular_hull, symmetric_basis, theta_of)
from gdar_tp.tpgdar import resid_cov_sum  # noqa: E402

PVAR = sys.argv[sys.argv.index("--p") + 1]
assert PVAR in ("pupil", "face"), PVAR
NULL, QUICK = "--null" in sys.argv, "--quick" in sys.argv
TAG = f"_{PVAR}" + ("_null" if NULL else "") + ("_quick" if QUICK else "")
DATA = ROOT / "cache" / "mouse_spont_AL0046_0212.npz"
OUT = ROOT / "cache" / f"mouse_06_results{TAG}.pkl"

P = 8                       # quantile bins of p
DELTA = 1.0                 # overlap, in bins (MATH 2.4)
KS = (1, 2) if QUICK else (1, 2, 3, 4, 6, 8, 12, 16, 24)
K0 = 24                     # first target index in a segment, the same for every K (MATH 1.5)
NFOLD = 5
RANKS = (2,) if QUICK else (2, 3)
N_ITER = 3 if QUICK else 25
GRAPH_MM = 1.0
SIG_SHRINK = 0.01
SEED = 0


def log(*a):
    print(*a, flush=True)


def load():
    z = np.load(DATA)
    pos = np.c_[z["ml"], z["ap"]]
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    A = (d <= GRAPH_MM + 1e-9) & (d > 0)
    return dict(x=z["x"].astype(float), seg=z["seg"], t=z["t"], fs=float(z["fs"]), A=A, pos=pos,
                p=z[f"p_{PVAR}"].astype(float), drop_reward=z["drop_reward"], bregma=z["bregma"])


def null_p(p, seg):
    """p moved between segments by a random permutation: full segments among themselves, the short last one takes the
    first values of a full segment's trace (MATH 1.4 and 1.5, Null)."""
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
    """tau = 8 F(p) over the samples with a p, in [0, 8); NaN where p is NaN."""
    ok = ~np.isnan(p)
    tau = np.full(len(p), np.nan)
    t_ok = np.empty(ok.sum())
    t_ok[np.argsort(p[ok], kind="stable")] = P * np.arange(ok.sum()) / ok.sum()
    tau[ok] = t_ok
    return tau


def seg_stats(x, seg, wts, fold, Kmax):
    """Per (fold, bin) statistics, each target weighted by ``wts`` (T, P), summed within segments only.

    Regressor z(s) = [x(s) .. x(s - Kmax + 1)]; target x(s + 1); targets from index K0 in each segment. A target whose
    weights are all zero (dropped) adds nothing.
    """
    N = x.shape[1]
    Dm = Kmax * N
    s = dict(Gzz=np.zeros((NFOLD, P, Dm, Dm)), Gzy=np.zeros((NFOLD, P, Dm, N)), Syy=np.zeros((NFOLD, P, N, N)),
             n=np.zeros((NFOLD, P)))
    for k in range(seg.max() + 1):
        idx = np.flatnonzero(seg == k)
        ts = idx[K0 - 1:-1]
        Z = np.concatenate([x[ts - j] for j in range(Kmax)], 1)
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


def sub(s, K, N):
    c = np.arange(K * N)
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


def select_K(hard, N, A, fs):
    """Held-out ell of GDAR alone, one bin (MATH 1.5, Order K)."""
    out = {}
    for K in KS:
        st = sub(hard, K, N)
        R = symmetric_basis(A, K)
        vals = []
        for f in range(NFOLD):
            tr, te = pooled(sel(st, f)), pooled(sel(st, f, False))
            phi, _ = fit_gls_pooled(tr["Gzz"], tr["Gzy"], tr["Syy"], tr["n"], R)
            Th = theta_of(phi, R, N)[None]
            one = {k: v[None] for k, v in tr.items()}
            vals.append(ll(Th, {k: v[None] for k, v in te.items()}, sigma_of(Th, one)).sum() / te["n"])
        out[K] = (float(np.mean(vals)), float(np.std(vals, ddof=1) / np.sqrt(NFOLD)))
        log(f"  K={K:<2d} ({K * 1000 / fs:5.0f} ms) held-out ell {out[K][0]:.4f} nats/target (fold SE {out[K][1]:.4f})")
    return max(out, key=lambda k: out[k][0]), out


def per_bin(trw, R, Sf, Hs, hs, grid):
    return np.stack([fit_sym_tp({k: trw[k][[g]] for k in trw}, R, Sf, 1, grid[[g]], n_iter=1,
                                quads=(Hs[[g]], hs[[g]])).theta_grid()[0] for g in range(P)])


def cross_validate(hard, wtd, R, N):
    grid = np.arange(float(P))
    names = ["per bin"] + [f"TP r={r}" for r in RANKS]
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
    log(f"  GDAR, all data: spectral radius {out['rho_gdar']:.3f}")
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
    x, seg = D["x"], D["seg"]
    N = x.shape[1]
    E = int(np.triu(D["A"], 1).sum())
    log(f"data {DATA.name}: x {x.shape} at {D['fs']:.3f} Hz, {seg.max() + 1} segments, bregma {D['bregma'].round(1)}; "
        f"graph at {GRAPH_MM} mm: {E} edges")
    assert E == 88

    p = D["p"].copy()
    if np.isnan(p).all():
        raise SystemExit(f"p_{PVAR} is empty in {DATA.name}: run mouse_04 and then mouse_05 first")
    if NULL:
        p = null_p(p, seg)
        log("NULL: p moved between segments (seed 0)")
    tau = quantile_tau(p)
    edges = np.nanquantile(p, np.arange(1, P) / P)
    no_p = np.isnan(tau)
    tau[D["drop_reward"]] = np.nan                       # targets within 5 s after a reward are dropped (MATH 1.5)
    first = np.zeros(len(seg), bool)
    for k in range(seg.max() + 1):
        first[np.flatnonzero(seg == k)[:K0]] = True
    cand = ~first
    log(f"p = {PVAR}, 2 s mean; bin edges {' '.join(f'{e:.4g}' for e in edges)}; of {cand.sum()} possible targets, "
        f"{(no_p & cand).sum()} have no p, {(D['drop_reward'] & cand).sum()} are within 5 s after a reward, "
        f"{(np.isnan(tau) & cand).sum()} dropped in all")
    hard_w = overlap_weights(tau, 0.0, P)
    wts = overlap_weights(tau, DELTA, P)
    fold = np.arange(seg.max() + 1) % NFOLD

    Kmax = max(KS)
    hard = seg_stats(x, seg, hard_w, fold, Kmax)
    wtd = seg_stats(x, seg, wts, fold, Kmax)
    log(f"targets per bin (own bin) {hard['n'].sum(0).astype(int).tolist()}; weighted "
        f"{np.round(wtd['n'].sum(0)).astype(int).tolist()}; per fold {hard['n'].sum(1).astype(int).tolist()} "
        f"({time.time() - t_start:.0f} s)")

    log("order K, GDAR alone:")
    K, k_scores = select_K(hard, N, D["A"], D["fs"])
    log(f"  chosen K = {K}" + ("  (top of the grid)" if K == max(KS) else ""))
    hard, wtd = sub(hard, K, N), sub(wtd, K, N)
    R = symmetric_basis(D["A"], K)
    log(f"numbers per operator: {R.shape[1]}")

    log("held-out gain over GDAR, nats per target:")
    gain, cnt, sweeps = cross_validate(hard, wtd, R, N)
    for k, g in gain.items():
        per_fold = g.sum(1) / cnt.sum(1)
        log(f"  {k:8s} {g.sum() / cnt.sum():+.4f}  (fold SE {per_fold.std(ddof=1) / np.sqrt(NFOLD):.4f}; folds "
            + " ".join(f"{v:+.3f}" for v in per_fold) + "); by bin " + " ".join(f"{v:+.3f}" for v in g.sum(0) / cnt.sum(0)))
    log("  sweeps used per fold: " + "; ".join(f"rank {r}: {s}" for r, s in sweeps.items()))

    log("all data:")
    full = full_fit(hard, wtd, R, N, K)
    with open(OUT, "wb") as fh:
        pickle.dump(dict(K=K, k_scores=k_scores, gain=gain, cnt=cnt, full=full, edges=edges, tau=tau,
                         n_bin=hard["n"].sum(0), tag=TAG, bregma=D["bregma"]), fh)
    log(f"wrote {OUT.name} ({time.time() - t_start:.0f} s)")


if __name__ == "__main__":
    main()
