r"""Model B (MATH §15.3) on synthetic data with a known truth: MATH §15.7 checks 1, 2 and 4.

Approved by Aditya 2026-12-04 ("Approve", block "code model B of MATH §15.3 and run §15.7's synthetic checks 1, 2 and 4,
on simulated data only").  The recordings give only their event times, reach directions and graph.

Two synthetic sets, each 320 trials of 667 samples (3 ms), 22 channels, K = 16, on the event times of H 2021-11-12
(target on, go, touch; an event's sample is the first sample at or after it).  Every trial starts after 2,000 burn-in
samples and is mean-centred per channel, as the recordings and script 20's null are.
  check 1  script 20's fixed network (GDAR on all 11-12 trials, evoked removed) with its Sigma, plus kicks of L = 3
           samples after target, go and touch, each b_{q,l} drawn once from N(0, 4 Sigma).  The network never changes.
  check 2  the default fit's bin operators (script 13 cache, evoked left in, rank 3) at hold 2/4 and at move 2/4, with
           that fit's Sigma.  Each trial switches once from the first to the second, at a sample drawn uniformly from
           -200 to 1000 ms after target on.  No kicks.
Split: script 18's folds of the 11-12 trials, fold 0 held out (65 trials), the other 255 fitted.  Targets: every target
with a §2.3 bin (the default sample set without the step mask, since the synthetic data have no steps).
  GDAR, fixed + kicks       fit_fixed with no kicks and with L = 3 (MATH §4.3 with the kick columns)
  start                     the §9.6 vertices of the binned rank-3 fit on the training trials (script 18's fold fit,
                            overlap 1), weights from causal windows, no kicks: script 18's two-stage row
  B, L = 0 and L = 3        fit_binless from the start vertices, every window w in {10, 20, 40} targets and spread
                            penalty mu in {0, 1e-3, 1e-2, 1e-1, 1}; Sigma of the fixed network fitted with the same L.
                            Check 2 runs L = 3 only (the check asks B with kicks to find kicks near 0 there)
Held-out score: each test target's weights from the w targets before it, the training kicks, and one Sigma for every row
(the fixed network with kicks on the training trials, shrunk 1% toward its diagonal as §8), on the same targets: those
with a bin and at least 40 targets before them.  Gains in nats per sample over GDAR, SE over the 65 test trials.
Diagnostics, from each fit's window weights (training trials) and causal weights (test trials), in the fit's pooled
metric Hbar (0.5 ||.||^2_Hbar is nats per sample):
  check 1  distance of each window's operator from the truth, windows holding a kick against the rest; kick error
  check 2  each trial's switch read off the weights (one-step least-squares fit to the operator's position alpha along
           the segment from the first true operator to the second); distance from each true operator to the fitted
           simplex; size of the fitted kicks against what noise alone gives
  check 4  per fit: the largest rise of J_B over the block steps, and the gap between the Psi-step's quadratic form and
           J_B recomputed from the data
Run:  .venv\Scripts\python scripts/21_binless_synthetic.py [--quick]
      --summary and --plot redo the tables and figures/21_binless_synthetic.png from the saved fits, without fitting.
"""

from __future__ import annotations

import importlib
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
s12 = importlib.import_module("12_tp_vs_gdar_ios")
s12b = importlib.import_module("12b_tp_vs_gdar_robust")
s13 = importlib.import_module("13_tp_vertices_ios")
from gdar_tp.binless import (causal_weights, event_samples, fit_binless, fit_fixed, kick_indicators,  # noqa: E402
                             lag_stack, loglik, make_design, vertex_predictions)
from gdar_tp.sym_tp import (_quad, fit_gls_pooled, fit_sym_tp, simplex_qp, spectral_radius,  # noqa: E402
                            stable_regular_hull, symmetric_basis, theta_of)

QUICK = "--quick" in sys.argv
K = s13.K
P = 4 * s13.NSUB
RANK = 3
WINDOWS = (10,) if QUICK else (10, 20, 40)
MUS = (0.0, 1e-2) if QUICK else (0.0, 1e-3, 1e-2, 1e-1, 1.0)
LS = (0, 3)
L_TRUE = 3
KICK_VAR = 4.0
SWITCH_MS = (-200.0, 1000.0)
BURN = 2000
SEED = 0
TEST_FOLD = 0
N_ITER = 3 if QUICK else 200
TOL = 1e-7
WORKERS, THREADS = (2, 4) if QUICK else (4, 4)
CHECK_LS = {1: (3, 0), 2: (3,)}         # kick lengths fitted per check
TAG = "_quick" if QUICK else ""
DATA = os.path.join(ROOT, "cache", "21_binless_check{check}" + TAG + ".npz")
OUT = os.path.join(ROOT, "cache", f"21_binless_synthetic{TAG}.pkl")
DT = 1000.0 / s12.FS
log = s12.log


# ------------------------------------------------------------------------------ data
def simulate(Thetas, which, u, Sigma, rng):
    """x(k+1) = Theta_{which[i, k]} z(k) + u[i, k] + e(k), e ~ N(0, Sigma); 2,000 burn-in samples first (operator
    which[i, 0], no input), then dropped; each trial mean-centred per channel."""
    n, T, N = u.shape
    lags = Thetas[0].shape[1] // N
    Lc = np.linalg.cholesky(Sigma)
    y = np.zeros((n, BURN + T, N))
    for t in range(lags - 1, BURN + T - 1):
        z = np.concatenate([y[:, t - k] for k in range(lags)], 1)
        k = t - BURN
        op = which[:, max(k, 0)]
        pred = np.zeros((n, N))
        for o, Th in enumerate(Thetas):
            m = op == o
            if m.any():
                pred[m] = z[m] @ Th.T
        y[:, t + 1] = pred + rng.standard_normal((n, N)) @ Lc.T + (u[:, k] if k >= 0 else 0.0)
    x = y[:, BURN:]
    return x - x.mean(1, keepdims=True)


def start_vertices(X, lab, wts, fo, R, N):
    """§9.6 vertices of the binned rank-3 fit on the training trials: script 18's fold fit, unchanged."""
    s = s12b.fold_stats(X, lab, K, fo, P)
    tr = s12b.sel(s, TEST_FOLD)
    trf = s12b.sel(s13.fit_stats(X, lab, wts, fo, P, hard=s), TEST_FOLD)
    a = {k: tr[k].sum(0) for k in tr}
    phi0, Sf = fit_gls_pooled(a["Gzz"], a["Gzy"], a["Syy"], a["n"], R)
    Hbar = _quad(a["Gzz"], a["Gzy"], R, np.linalg.pinv(Sf))[0] / a["n"]
    model = fit_sym_tp(trf, R, Sf, RANK, np.arange(float(P)), n_iter=25)
    return stable_regular_hull(model, Hbar, R, N, K)


def test_grid(d):
    """Test trials and the regressors of every target on them."""
    te = np.where(~d["train"])[0]
    ts = d["ts"]
    tr, j = np.nonzero(np.ones((len(te), len(ts)), bool))
    Z = lag_stack(d["X"], te[tr], ts[j], K)
    Y = d["X"][te[tr], ts[j] + 1].reshape(len(te), len(ts), -1)
    return te, Z, Y


def heldout_vertices(d, Z, Y, phis, b, ind, Sigma_w, w, R):
    """Per-target held-out log-likelihood with causal weights from the w targets before (NaN where there are none)."""
    n_te, J, N = Y.shape
    te = np.where(~d["train"])[0]
    U = vertex_predictions(Z, phis, R, N).reshape(n_te, J, -1, N)
    kap = ind[te].astype(float) @ b if b is not None and b.size else np.zeros_like(Y)
    lam = causal_weights(U, Y - kap, Sigma_w, w, np.ones((n_te, J), bool))
    pred = kap + np.einsum("ijv,ijvn->ijn", np.nan_to_num(lam), U)
    ll = loglik(Y - pred, d["Sig_score"])
    ll[np.isnan(lam[..., 0])] = np.nan
    return ll, lam


def heldout_fixed(d, Z, Y, phi_of_target, kap, R):
    """Per-target held-out log-likelihood of operators given per target (a list of (mask, phi)) plus kicks."""
    n_te, J, N = Y.shape
    pred = np.array(kap, float).reshape(n_te * J, N) if np.size(kap) > 1 else np.zeros((n_te * J, N))
    for m, phi in phi_of_target:
        pred[m.ravel()] += Z[m.ravel()] @ theta_of(phi, R, N).T
    return loglik(Y - pred.reshape(n_te, J, N), d["Sig_score"])


def prepare(check, D, c13, z20):
    """Simulate one set, fit its start, GDAR and the fixed network with kicks, score the base rows; save to DATA."""
    t0 = time.time()
    rng = np.random.default_rng(SEED + check)
    n, T, N = len(D["go"]), len(D["t"]), D["X"].shape[2]
    R = symmetric_basis(D["A"], K)
    ev = event_samples(D["t"], np.stack([np.zeros(n), D["go"], D["touch"]], 1))
    u = np.zeros((n, T, N))
    switch = np.full(n, -1)
    which = np.zeros((n, T), int)
    if check == 1:
        phis = np.array([z20["phi"]])
        Sigma = z20["Sigma"]
        b_true = rng.multivariate_normal(np.zeros(N), KICK_VAR * Sigma, size=3 * L_TRUE)
        u = kick_indicators(ev, L_TRUE, np.arange(T)).astype(float) @ b_true
    else:
        m = c13["felix"]["full"][RANK]["model"]
        phis = np.array([m.W[1] @ m.phi, m.W[9] @ m.phi])               # hold 2/4, move 2/4
        Sigma = c13["felix"]["Sigma"]
        b_true = np.zeros((3 * L_TRUE, N))
        lo, hi = event_samples(D["t"], SWITCH_MS)
        switch = rng.integers(lo, hi, n)
        which = (np.arange(T)[None] >= switch[:, None]).astype(int)
    rho = [spectral_radius(theta_of(p, R, N), K) for p in phis]
    assert max(rho) < 1, "a true operator is unstable"
    X = simulate([theta_of(p, R, N) for p in phis], which, u, Sigma, rng)

    lab = s13.warped_labels(D)
    ts = np.arange(s12b.K0 - 1, T - 1)
    keep = lab[:, ts + 1] >= 0
    fo = s12.folds(D["ang"])
    train = fo != TEST_FOLD
    poly = start_vertices(X, lab, s13.bin_weights(D, lab), fo, R, N)
    ind3 = kick_indicators(ev, L_TRUE, ts)
    g = fit_fixed(X, make_design(keep & train[:, None], ts, WINDOWS[0]), R, K)
    fk = fit_fixed(X, make_design(keep & train[:, None], ts, WINDOWS[0], ind3, L_TRUE), R, K)
    S = fk["S"]
    d = dict(X=X, ev=ev, keep=keep, train=train, ts=ts, A=D["A"], t=D["t"], phi_start=poly["phi"], lam_bins=poly["lam"],
             rho_start=poly["rho"], stable_start=poly["stable"], g_phi=g["phi"], g_Sigma=g["Sigma"], fk_phi=fk["phi"],
             fk_b=fk["b"], fk_Sigma=fk["Sigma"], Sig_score=(1 - s12.SIG_SHRINK) * S + s12.SIG_SHRINK * np.diag(np.diag(S)),
             phis_true=phis, which=which, switch=switch, b_true=b_true, Sigma_true=Sigma, rho_true=np.array(rho))
    np.savez(DATA.format(check=check), **d)

    te, Z, Y = test_grid(d)
    whole = np.ones(Y.shape[:2], bool)
    kap_true = ind3[te].astype(float) @ b_true
    if check == 1:
        truth = heldout_fixed(d, Z, Y, [(whole, phis[0])], kap_true, R)
    else:
        sw = which[te][:, ts] == 1                                       # operator that makes x(ts + 1)
        truth = heldout_fixed(d, Z, Y, [(~sw, phis[0]), (sw, phis[1])], 0, R)
    rows = {"truth": truth, "GDAR": heldout_fixed(d, Z, Y, [(whole, g["phi"])], 0, R),
            "fixed + kicks": heldout_fixed(d, Z, Y, [(whole, fk["phi"])], ind3[te].astype(float) @ fk["b"], R)}
    for w in WINDOWS:
        rows[("start", w)] = heldout_vertices(d, Z, Y, poly["phi"], None, None, g["Sigma"], w, R)[0]
    log(f"check {check}: simulated {n} trials x {T} samples, true operator spectral radius "
        f"{' '.join(f'{r:.4f}' for r in rho)}; start vertices {'all stable' if poly['stable'] else 'NOT all stable'} "
        f"(radius {' '.join(f'{r:.3f}' for r in poly['rho'])}); {int((keep & train[:, None]).sum())} training targets, "
        f"{int(train.sum())} training and {int((~train).sum())} test trials; {time.time() - t0:.0f}s")
    return dict(rows=rows, keep_te=keep[te], te=te)


# ------------------------------------------------------------------------------ one fit of model B
def step_time(a, s, wts):
    """Least-squares fit of one step to the sequence a at positions s (weights wts): the first position after the step."""
    cw, ca, ca2 = np.cumsum(wts), np.cumsum(wts * a), np.cumsum(wts * a * a)
    lw, la, la2 = cw[:-1], ca[:-1], ca2[:-1]
    rw, ra, ra2 = cw[-1] - lw, ca[-1] - la, ca2[-1] - la2
    sse = la2 - la ** 2 / lw + ra2 - ra ** 2 / rw
    return s[int(np.argmin(sse)) + 1]


def job(args):
    check, L, w, mu = args
    t0 = time.time()
    d = dict(np.load(DATA.format(check=check)))
    X, ts, keep, train = d["X"], d["ts"], d["keep"], d["train"]
    N = X.shape[2]
    R = symmetric_basis(d["A"], K)
    ind = kick_indicators(d["ev"], L, ts) if L else None
    des = make_design(keep & train[:, None], ts, w, ind, L)
    Sigma = d["fk_Sigma"] if L else d["g_Sigma"]
    fit = fit_binless(X, des, R, K, Sigma, d["phi_start"], mu=mu, n_iter=N_ITER, tol=TOL)
    te, Z, Y = test_grid(d)
    ll, lam_te = heldout_vertices(d, Z, Y, fit.phi, fit.b, ind, Sigma, w, R)

    J = fit.steps[:, 2]
    out = dict(check=check, L=L, w=w, mu=mu, ll=ll, sweeps=fit.sweeps, converged=fit.converged, quad_gap=fit.quad_gap,
               rise=float(np.max(np.diff(J) / np.abs(J[1:]))) if len(J) > 1 else 0.0, J=fit.objective,
               data_loss=fit.data_loss, penalty=fit.penalty, n=fit.n, b=fit.b, lam=fit.lam,
               rho=np.array([spectral_radius(theta_of(p, R, N), K) for p in fit.phi]))
    Hb = fit.Hbar
    Phi = fit.phi
    wsize = np.diff(des.starts)
    wtrial, ws = des.trial[des.starts[:-1]], des.s[des.starts[:-1]]
    if check == 1:
        Dl = Phi - d["phis_true"][0]
        Dm = 0.5 * Dl @ Hb @ Dl.T                                          # window distance = lam' Dm lam
        dist = np.einsum("wv,vu,wu->w", fit.lam, Dm, fit.lam)
        kick_t = kick_indicators(d["ev"], L_TRUE, ts)[des.trial, des.j].any(1)
        kick_w = np.maximum.reduceat(kick_t.astype(int), des.starts[:-1]) > 0
        out.update(dist_kick=float(np.average(dist[kick_w], weights=wsize[kick_w])),
                   dist_rest=float(np.average(dist[~kick_w], weights=wsize[~kick_w])), n_kick_windows=int(kick_w.sum()))
    else:
        pA, pB = d["phis_true"]
        sep = (pB - pA) @ Hb @ (pB - pA)
        av = (Phi - pA) @ Hb @ (pB - pA) / sep                             # alpha of each vertex
        Dl = Phi - pA - np.outer(av, pB - pA)
        Om = 0.5 * Dl @ Hb @ Dl.T                                          # off-segment distance = lam' Om lam
        a_w = fit.lam @ av
        err_fit = []
        for i in np.unique(wtrial):
            m = wtrial == i
            if m.sum() > 1:
                err_fit.append(step_time(a_w[m], ws[m], wsize[m]) - d["switch"][i])
        a_te = np.nan_to_num(lam_te) @ av
        ok = d["keep"][te] & ~np.isnan(lam_te[..., 0])
        err_te = np.array([step_time(a_te[k][ok[k]], ts[ok[k]], np.ones(ok[k].sum())) - d["switch"][i]
                           for k, i in enumerate(te)])
        G = Phi @ Hb @ Phi.T
        rec = []
        for p in (pA, pB):
            lam = simplex_qp(G, Phi @ Hb @ p)
            rec.append(0.5 * (lam @ G @ lam - 2 * lam @ Phi @ Hb @ p + p @ Hb @ p))
        out.update(sep=0.5 * sep, err_fit=np.array(err_fit), err_te=err_te, rec=np.array(rec),
                   off=float(np.average(np.einsum("wv,vu,wu->w", fit.lam, Om, fit.lam), weights=wsize)),
                   alpha_w=a_w.astype(np.float32), wtrial=wtrial, ws=ws, alpha_te=a_te.astype(np.float32))
    if L:
        cnt = des.Ind.sum(0)
        Si = np.linalg.inv(d["Sigma_true"])
        out.update(kick_err=float(np.einsum("cn,nm,cm->", fit.b - d["b_true"], Si, fit.b - d["b_true"])),
                   kick_size=float(np.einsum("cn,nm,cm->", fit.b, Si, fit.b)),
                   kick_true=float(np.einsum("cn,nm,cm->", d["b_true"], Si, d["b_true"])),
                   kick_noise=float(np.sum(N / cnt[cnt > 0])))
    out["time"] = time.time() - t0
    return out


def pool_map(fn, jobs):
    """Fits in worker processes, each with a small BLAS thread count; results as they finish."""
    for v in s12.THREAD_VARS:
        os.environ[v] = str(THREADS)
    with ProcessPoolExecutor(WORKERS) as ex:
        futs = {ex.submit(fn, j): j for j in jobs}
        for f in as_completed(futs):
            yield f.result()


# ------------------------------------------------------------------------------ summary
def gain(rows, mask, name, base="GDAR"):
    diff = rows[name] - rows[base]
    per = np.array([np.mean(diff[k][mask[k]]) for k in range(len(diff))])
    return float(diff[mask].mean()), float(per.std(ddof=1) / np.sqrt(len(per)))


def scored(res, check):
    """One check's held-out rows (base rows and every B fit), the targets every row scores, and the fits by (L, w, mu)."""
    rows = dict(res[check]["rows"])
    fits = {(r["L"], r["w"], r["mu"]): r for r in res["fits"] if r["check"] == check}
    for (L, w, mu), r in fits.items():
        rows[("B", L, w, mu)] = r["ll"]
    J = rows["GDAR"].shape[1]
    mask = res[check]["keep_te"] & (np.arange(J) >= max(WINDOWS))[None]
    for v in rows.values():
        mask &= ~np.isnan(v)
    return rows, mask, fits


def summarize(res):
    for check in (1, 2):
        B = res[check]
        rows, mask, fits = scored(res, check)
        name ={1: "fixed network plus kicks (L = 3)", 2: "switch from hold 2/4 to move 2/4, no kicks"}[check]
        log(f"\n=== check {check}, {name}: held-out gain over GDAR, nats/sample (SE over {len(B['te'])} test trials), "
            f"{int(mask.sum())} targets")
        for k in ("truth", "fixed + kicks") + tuple(("start", w) for w in WINDOWS):
            g, se = gain(rows, mask, k)
            lab = k if isinstance(k, str) else f"start (§9.6 vertices, causal {k[1]})"
            log(f"  {lab:44s} {g:+.4f} ({se:.4f})")
        LS = CHECK_LS[check]
        for L in LS:
            log(f"  B {'with kicks, L = 3' if L else 'without kicks'}:   " + "   ".join(f"mu {mu:g}" for mu in MUS))
            for w in WINDOWS:
                cells = []
                for mu in MUS:
                    g, se = gain(rows, mask, ("B", L, w, mu))
                    cells.append(f"{g:+.4f} ({se:.4f})")
                log(f"    w {w:2d}  " + "  ".join(cells))
        log("  B with kicks less fixed + kicks (same targets):")
        for w in WINDOWS:
            log(f"    w {w:2d}  " + "  ".join("{:+.4f} ({:.4f})".format(*gain(rows, mask, ("B", 3, w, mu), "fixed + kicks"))
                                          for mu in MUS))
        if check == 2:
            log("  B with kicks less start with the same w (same targets):")
            for w in WINDOWS:
                log(f"    w {w:2d}  " + "  ".join("{:+.4f} ({:.4f})".format(*gain(rows, mask, ("B", 3, w, mu), ("start", w)))
                                              for mu in MUS))
        if check == 1:
            log("  operator distance from the truth, training windows, 0.5 ||.||^2_Hbar nats/sample, windows holding a kick / rest:")
            for L in LS:
                for w in WINDOWS:
                    log(f"    L {L} w {w:2d}  " + "  ".join(f"mu {mu:g}: {fits[(L, w, mu)]['dist_kick']:.4f} / "
                                                         f"{fits[(L, w, mu)]['dist_rest']:.4f}" for mu in MUS))
        else:
            r0 = next(iter(fits.values()))
            log(f"  the two true operators are {r0['sep']:.4f} nats/sample apart (0.5 ||psi_B - psi_A||^2_Hbar)")
            log("  switch read off the weights, ms: training windows median |error| and share within w samples; "
                "test trials, causal weights, median error and median |error|:")
            for L in LS:
                for w in WINDOWS:
                    cells = []
                    for mu in MUS:
                        r = fits[(L, w, mu)]
                        cells.append(f"mu {mu:g}: {np.median(np.abs(r['err_fit'])) * DT:.0f}, "
                                     f"{np.mean(np.abs(r['err_fit']) <= w):.0%}; {np.median(r['err_te']) * DT:+.0f}, "
                                     f"{np.median(np.abs(r['err_te'])) * DT:.0f}")
                    log(f"    L {L} w {w:2d}  " + "  |  ".join(cells))
            log("  distance from each true operator to the fitted simplex (nats/sample), and mean distance of the window "
                "operators from the segment between them:")
            for L in LS:
                for w in WINDOWS:
                    log(f"    L {L} w {w:2d}  " + "  ".join(f"mu {mu:g}: {fits[(L, w, mu)]['rec'][0]:.4f} {fits[(L, w, mu)]['rec'][1]:.4f}, "
                                                         f"off {fits[(L, w, mu)]['off']:.4f}" for mu in MUS))
        log("  kicks (L = 3 fits), squared Sigma^-1 norm summed over the 9 kicks: fitted, error from the truth, true, noise alone:")
        for w in WINDOWS:
            log(f"    w {w:2d}  " + "  ".join(f"mu {mu:g}: {fits[(3, w, mu)]['kick_size']:.2f} {fits[(3, w, mu)]['kick_err']:.2f}"
                                             for mu in MUS)
                + f"   true {fits[(3, w, MUS[0])]['kick_true']:.2f}, noise {fits[(3, w, MUS[0])]['kick_noise']:.2f}")
        log("  numerics (check 4): sweeps (* = stopped at the cap), largest relative rise of J_B over the block steps, "
            "largest quadratic-form gap; vertex spectral radius, largest:")
        for L in LS:
            for w in WINDOWS:
                log(f"    L {L} w {w:2d}  " + "  ".join(
                    f"mu {mu:g}: {fits[(L, w, mu)]['sweeps']}{'' if fits[(L, w, mu)]['converged'] else '*'} "
                    f"{fits[(L, w, mu)]['rise']:.1e} {fits[(L, w, mu)]['quad_gap']:.1e} {fits[(L, w, mu)]['rho'].max():.3f}"
                    for mu in MUS))
    fits = res["fits"]
    capped = [r for r in fits if not r["converged"]]
    last = [abs(r["J"][-2] - r["J"][-1]) / abs(r["J"][-1]) for r in capped]
    per = ", ".join(f"check {c}: {sum(not r['converged'] for r in fits if r['check'] == c)} of "
                    f"{sum(r['check'] == c for r in fits)}" for c in (1, 2))
    log(f"\nall {len(fits)} fits: largest relative rise of J_B over a block step {max(r['rise'] for r in fits):.1e}, largest "
        f"quadratic-form gap {max(r['quad_gap'] for r in fits):.1e}; {len(capped)} stopped at the {N_ITER}-sweep cap ({per})"
        + (f", last relative change {min(last):.1e} to {max(last):.1e} (tolerance {TOL:g})" if last else ""))
    high = sorted({r["mu"] for r in fits if r["rho"].max() >= 1})
    log(f"  a vertex with spectral radius >= 1 in {sum(r['rho'].max() >= 1 for r in fits)} fits, all with mu in "
        f"{{{', '.join(f'{m:g}' for m in high)}}}; largest radius over the fits with mu >= 0.01: "
        f"{max(r['rho'].max() for r in fits if r['mu'] >= 1e-2):.3f}")


def plot(res, mu_fig=0.01):
    """Figure of checks 1 and 2 from the saved fits, no refitting: figures/21_binless_synthetic.png."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    ink, ink2, grid, axis = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    col = dict(zip(WINDOWS, ("#257de0", "#f47230", "#00b894")))          # categorical slots 1 to 3, fixed order
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": axis, "axes.labelcolor": ink2, "axes.titlesize": 10,
                         "axes.titlecolor": ink, "xtick.color": ink2, "ytick.color": ink2, "text.color": ink,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": grid,
                         "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 1.5})
    xm = np.arange(len(MUS))
    solid = dict(marker="o", ms=5)
    hollow = dict(ls="--", marker="s", ms=4.5, mfc="white")
    fig, ax = plt.subplots(2, 3, figsize=(13.5, 8))

    def mu_axis(a):
        a.set_xticks(xm, [f"{mu:g}" for mu in MUS])
        a.set_xlabel(r"spread penalty $\mu$")

    def legend(a, extra, **kw):
        a.legend(handles=[Line2D([], [], color=col[w], lw=2, label=f"w = {w}") for w in WINDOWS] + extra, **kw)

    rows, mask, fits = scored(res, 1)
    a = ax[0, 0]
    for w in WINDOWS:
        g = np.array([gain(rows, mask, ("B", 3, w, mu), "fixed + kicks") for mu in MUS])
        a.errorbar(xm, g[:, 0], g[:, 1], color=col[w], **solid)
    a.axhline(0, color=ink2, lw=1)
    a.set(title="Check 1: B with kicks less fixed + kicks", ylabel="held-out nats per sample")
    mu_axis(a)
    legend(a, [], loc="lower right")
    for a, L, name in ((ax[0, 1], 0, "B without kicks"), (ax[0, 2], 3, "B with kicks")):
        for w in WINDOWS:
            a.plot(xm, [fits[(L, w, mu)]["dist_kick"] for mu in MUS], color=col[w], **solid)
            a.plot(xm, [fits[(L, w, mu)]["dist_rest"] for mu in MUS], color=col[w], **hollow)
        a.set(yscale="log", title=f"Check 1, {name}: training windows", ylabel="operator distance from the truth (nats per sample)")
        mu_axis(a)
    lims = np.array([a.get_ylim() for a in ax[0, 1:]])
    for a in ax[0, 1:]:
        a.set_ylim(lims[:, 0].min(), lims[:, 1].max())
    legend(ax[0, 1], [Line2D([], [], color=ink2, **solid, label="windows holding a kick"),
                      Line2D([], [], color=ink2, **hollow, label="other windows")], loc="lower left")

    rows, mask, fits = scored(res, 2)
    a = ax[1, 0]
    for w in WINDOWS:
        g = np.array([gain(rows, mask, ("B", 3, w, mu)) for mu in MUS])
        a.errorbar(xm, g[:, 0], g[:, 1], color=col[w], **solid)
        a.axhline(gain(rows, mask, ("start", w))[0], color=col[w], lw=1, ls=":")
    a.axhline(gain(rows, mask, "truth")[0], color=ink, lw=1)
    a.set(title="Check 2: held-out gain over GDAR", ylabel="nats per sample", ylim=(0, None))
    mu_axis(a)
    legend(a, [Line2D([], [], color=ink2, lw=1, ls=":", label="start (§9.6 vertices), same w"),
               Line2D([], [], color=ink, lw=1, label="truth")], loc="lower center", ncol=2)

    a = ax[1, 1]
    d = np.load(DATA.format(check=2))
    sw, ts, keep, train = d["switch"], d["ts"], d["keep"], d["train"]
    te = res[2]["te"]
    rel = np.arange(-84, 68)                                              # samples from the switch
    for w in WINDOWS:
        r = fits[(3, w, mu_fig)]
        des = make_design(keep & train[:, None], ts, w)
        at, qt = r["alpha_w"][des.win], des.s - sw[des.trial]
        ok = res[2]["keep_te"] & (np.arange(len(ts)) >= w)[None]
        ae, qe = r["alpha_te"][ok], (ts[None] - sw[te][:, None])[ok]
        a.plot(rel * DT, [np.median(at[qt == q]) for q in rel], color=col[w])
        a.plot(rel * DT, [np.median(ae[qe == q]) for q in rel], color=col[w], ls="--")
    a.axvline(0, color=ink2, lw=1)
    a.set(title=f"Check 2: weights around the switch, $\\mu$ = {mu_fig:g}", xlabel="time from the true switch (ms)",
          ylabel="median position, hold 2/4 (0) to move 2/4 (1)")
    legend(a, [Line2D([], [], color=ink2, label="training windows"),
               Line2D([], [], color=ink2, ls="--", label="held-out, causal weights")], loc="upper left")

    a = ax[1, 2]
    for w in WINDOWS:
        a.plot(xm, [fits[(3, w, mu)]["rec"][0] for mu in MUS], color=col[w], **solid)
        a.plot(xm, [fits[(3, w, mu)]["rec"][1] for mu in MUS], color=col[w], **hollow)
    sep = next(iter(fits.values()))["sep"]
    a.axhline(sep, color=ink, lw=1)
    a.text(xm[0], sep * 1.08, "distance between the two true operators", va="bottom", color=ink2, fontsize=8)
    a.set(yscale="log", ylim=(5e-3, 3), title="Check 2: true operators against the fitted simplex",
          ylabel="distance to the simplex (nats per sample)")
    mu_axis(a)
    legend(a, [Line2D([], [], color=ink2, **solid, label="hold 2/4"),
               Line2D([], [], color=ink2, **hollow, label="move 2/4")], loc="center left")
    fig.tight_layout()
    path = os.path.join(ROOT, "figures", "21_binless_synthetic.png")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=130)
    log(f"figure -> {path}")


def main():
    if "--summary" in sys.argv or "--plot" in sys.argv:                  # from the saved fits, no refitting
        with open(OUT, "rb") as fh:
            res = pickle.load(fh)
        if "--summary" in sys.argv:
            summarize(res)
        if "--plot" in sys.argv:
            plot(res)
        return
    t0 = time.time()
    D = s12.load(drop_bad=False)         # the sets have the event times of all 320 trials (MATH §15.9)
    if QUICK:
        D = {k: (v[:60] if k in ("X", "go", "touch", "ang") else v) for k, v in D.items()}
    with open(s13.CACHE, "rb") as fh:
        c13 = pickle.load(fh)
    z20 = np.load(s13.NULL_DATA)
    res = dict(meta=dict(windows=WINDOWS, mus=MUS, Ls=LS, quick=QUICK), fits=[])
    for check in (1, 2):
        res[check] = prepare(check, D, c13, z20)
    jobs = [(c, L, w, mu) for c in (2, 1) for L in CHECK_LS[c] for w in WINDOWS for mu in MUS]
    log(f"{len(jobs)} fits of model B in {WORKERS} processes x {THREADS} threads, at most {N_ITER} sweeps each")
    for k, r in enumerate(pool_map(job, jobs)):
        res["fits"].append(r)
        last = abs(r["J"][-2] - r["J"][-1]) / abs(r["J"][-1]) if len(r["J"]) > 1 else np.nan
        log(f"  [{k + 1}/{len(jobs)}] check {r['check']} L {r['L']} w {r['w']} mu {r['mu']:g}: {r['sweeps']} sweeps"
            f"{'' if r['converged'] else ' (cap)'}, J_B {r['J'][0]:.1f} -> {r['J'][-1]:.1f}, last change {last:.1e}, "
            f"rise {r['rise']:.1e}, gap {r['quad_gap']:.1e}, {r['time']:.0f}s")
        with open(OUT, "wb") as fh:
            pickle.dump(res, fh)
    summarize(res)
    log(f"done, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
