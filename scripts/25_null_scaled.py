r"""The null at the recordings' scale for check 5 (MATH §15.12): script 20's fixed network plus each trial's evoked wave,
with one size per event (target onset, go, touch) and trial fitted to the recorded trial; and the checks of readout 5.

Math approved by Aditya 2026-12-14: "Approve" (gate block "fit model B to a null that has a network that never changes
plus each trial's evoked wave, with the wave's size set separately for each event on each trial, using script 24
unchanged (check 5 rewritten, MATH §15.12)").  Equations: MATH §15.12.

For each of the 320 recorded trials n of H 2021-11-12 (script 12's loader), with its own go and touch times and reach
direction, and k = 0, ..., T - 1:

    x~_n(k) = y_n(k) + sum_q alpha_{n,q} m_{n,q}(k),   q in {target onset, go, touch},   then centred per channel
    y_n      script 20's draw: GDAR (MATH §4.3, K = 16) on all trials with the evoked response removed, simulated
             with seed 0 and 2,000 burn-in samples dropped
    m_{n,q}  = Z_{n,q} beta^_q, event q's part of trial n's fitted wave (MATH §3 kernels, fitted on all trials)
    alpha_n  = argmin_alpha sum_{k in S} || x_n(k) - sum_q alpha_q mbar_{n,q}(k) ||^2 = (M_n' M_n)^-1 M_n' vec(x_n)
             x_n the recorded trial (centred), mbar the wave less its own trial mean per channel, S the samples outside
             the step windows -3..15 and 897..915 ms (MATH §1.1); an event with no sample in the segment is left out
             of M_n and keeps alpha = 1; alpha is not constrained

Script 24 then fits the null with --null (MATH §15.12, "The run").  Checks logged (readout 5): the variance per sample and
channel against the recordings; alpha per event (mean, SD, quartiles, number below 0, number left out); alpha refitted
on the null trials against the planted values (correlation, SD of the difference); y against script 20's draw and x~
with every alpha = 1 against script 20's X_wave (largest differences, both should be 0 up to rounding); the per-event
waves summed against script 20's m_n; the closed form of alpha against numpy.linalg.lstsq on 10 trials.

Run:  .venv\Scripts\python scripts/25_null_scaled.py
      (H 2021-11-12 from script 12's loader, read only; cache/20_null_H_2021-11-12.npz from script 20 for the checks)
Outputs:
  out/25_null.npz   X (320, 667, 22): the null data in uV, each trial centred per channel; alpha (320, 3): the size of
                    each event's wave per trial (target onset, go, touch), 1 where not fitted; fitted (320, 3): which
                    sizes were fitted; alpha_refit (320, 3): the sizes refitted on the null trials; seed, burn, rho
  out/25_null.log   the run log with the checks
"""

from __future__ import annotations

import importlib
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
s12 = importlib.import_module("12_tp_vs_gdar_ios")
s12b = importlib.import_module("12b_tp_vs_gdar_robust")
s13 = importlib.import_module("13_tp_vertices_ios")
s20 = importlib.import_module("20_null_evoked")
from gdar_tp.sym_tp import fit_gls_pooled, symmetric_basis, theta_of  # noqa: E402

EVENTS = ("target onset", "go", "touch")
SPANS = ((-500, 1500), (-300, 800), (-400, 600))   # ms around each event; must match s12.evoked_design (checked)
BIN_MS = s12.EVOKED_BIN_MS                         # script 12's kernel bin (MATH §3): 3 ms since 2026-12-21, 9 ms before
N_LSTSQ = 10                                       # trials for the closed form against lstsq
OUTDIR = os.path.join(ROOT, "out")
OUT = os.path.join(OUTDIR, "25_null.npz")
LOG = os.path.join(OUTDIR, "25_null.log")


def log(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(msg + "\n")


# ------------------------------------------------------------------------------ the pieces of MATH §15.12
def event_columns(n_dir, n_cols):
    """The columns of each event in script 12's evoked design: (event, direction, bin), events in EVENTS order."""
    edges = np.cumsum([0] + [int((hi - lo) // BIN_MS) * n_dir for lo, hi in SPANS])
    assert edges[-1] == n_cols, "SPANS do not match script 12's evoked_design"
    return [slice(int(edges[q]), int(edges[q + 1])) for q in range(len(SPANS))]


def evoked_beta(X, Z, train, lam=1e-2):
    """MATH §3: script 12's remove_evoked, line for line, returning the kernels beta^ (columns of Z by channel)."""
    n, T, N = X.shape
    Y = X.reshape(n * T, N)
    r = np.repeat(train, T)
    Zr = Z[r]
    G = (Zr.T @ Zr).toarray()
    d = np.median(np.diag(G)[np.diag(G) > 0])
    return np.linalg.solve(G + lam * d * np.eye(len(G)), Zr.T @ Y[r])


def event_waves(Z, beta, cols, n, T):
    """m_{n,q} = Z_{n,q} beta^_q for every event q and trial n, (Q, n, T, N) in uV; and (n, Q) whether event q has a
    sample in trial n's segment."""
    N = beta.shape[1]
    m = np.stack([np.asarray(Z[:, c] @ beta[c]).reshape(n, T, N) for c in cols])
    has = np.stack([np.diff(Z[:, c].tocsr().indptr).reshape(n, T).sum(1) > 0 for c in cols], 1)
    return m, has


def fit_alpha(x, mbar, use, S):
    """MATH §15.12: per trial n, alpha_n = (M_n' M_n)^-1 M_n' vec(x_n) over the samples S and all channels, with M_n the
    centred waves of the events in ``use[n]`` as columns; the other events keep alpha = 1.
    x (n, T, N) centred trials; mbar (Q, n, T, N) centred event waves; use (n, Q) bool; S (T,) bool."""
    Q, n = mbar.shape[:2]
    alpha = np.ones((n, Q))
    for i in range(n):
        q = np.where(use[i])[0]
        if not len(q):
            continue
        M = mbar[q, i][:, S].reshape(len(q), -1).T          # (|S| N, |q|), samples by channel
        v = x[i, S].ravel()                                  # the same order
        alpha[i, q] = np.linalg.solve(M.T @ M, M.T @ v)
    return alpha


def build(y, m, alpha):
    """x~_n = y_n + sum_q alpha_{n,q} m_{n,q}, then each trial centred per channel (MATH §15.12, D2)."""
    x = y + np.einsum("nq,qntc->ntc", alpha, m)
    return x - x.mean(1, keepdims=True)


def step_samples(t):
    """True at the samples outside the noart step windows (script 13's STEPS, MATH §1.1): the set S."""
    art = np.zeros(len(t), bool)
    for a, b in s13.STEPS:
        art |= (t >= a) & (t < b)
    return ~art


# ------------------------------------------------------------------------------ main
def main():
    os.makedirs(OUTDIR, exist_ok=True)
    if os.path.exists(LOG):
        os.remove(LOG)
    D = s12.load()
    X = D["X"]
    n, T, N = X.shape
    Z = s12.evoked_design(D)
    cols = event_columns(len(np.unique(D["ang"])), Z.shape[1])
    log(f"H 2021-11-12: {n} trials, {T} samples of {1000 / s12.FS:g} ms, {N} channels; evoked design {Z.shape[1]} "
        f"columns ({', '.join(f'{e} {c.stop - c.start}' for e, c in zip(EVENTS, cols))})")

    # the wave, split by event (MATH §3 kernels on all trials), and script 20's fixed network
    every = np.ones(n, bool)
    beta = evoked_beta(X, Z, every)
    m, has = event_waves(Z, beta, cols, n, T)
    Xr = s12.remove_evoked(X, Z, every)                  # script 20's evoked-removed data
    m20 = X - Xr                                          # script 20's m_n
    lags = s13.K
    lab = s13.warped_labels(D)
    fo = s12.folds(D["ang"])
    st = s12b.fold_stats(Xr, lab, lags, fo, lab.max() + 1)
    tot = {k: st[k].sum((0, 1)) for k in st}
    R = symmetric_basis(D["A"], lags)
    phi, Sig = fit_gls_pooled(tot["Gzz"], tot["Gzy"], tot["Syy"], tot["n"], R)
    Th = theta_of(phi, R, N)
    rho = float(np.abs(s12.rho(Th, lags)).max())
    log(f"fixed network: GDAR on all {n} trials, evoked removed, {lags} lags; spectral radius {rho:.4f}")
    assert rho < 1, "the fixed network is unstable; can't simulate it"
    y = s20.simulate(Th, Sig, n, T, s20.BURN, np.random.default_rng(s20.SEED))

    # the sizes, fitted to the recorded trials over S
    S = step_samples(D["t"])
    mbar = m - m.mean(2, keepdims=True)
    mS = np.abs(m[:, :, S]).sum((2, 3)).T > 0             # (n, Q): the wave itself (not centred) is nonzero on S
    assert np.all(mS[has]), "an event with samples in the segment has none outside the step windows"
    alpha = fit_alpha(X, mbar, has, S)
    xt = build(y, m, alpha)
    alpha_refit = fit_alpha(xt, mbar, has, S)

    log(f"\n=== checks (MATH §15.12, readout 5); S: {int(S.sum())} of {T} samples outside the step windows")
    z20 = np.load(s13.NULL_DATA)
    one = build(y, m, np.ones_like(alpha))
    yc = y - y.mean(1, keepdims=True)
    log(f"check, y centred against script 20's X_nowave: largest difference {np.abs(yc - z20['X_nowave']).max():.2e} uV")
    log(f"check, x~ with every alpha = 1 against script 20's X_wave: largest difference "
        f"{np.abs(one - z20['X_wave']).max():.2e} uV")
    log(f"check, fixed network against script 20's: largest difference in phi {np.abs(phi - z20['phi']).max():.2e}, "
        f"in Sigma {np.abs(Sig - z20['Sigma']).max():.2e}")
    log(f"check, the per-event waves summed against script 20's m_n: largest difference "
        f"{np.abs(m.sum(0) - m20).max():.2e} uV (largest |m_n| {np.abs(m20).max():.1f} uV)")
    errs = []
    for i in range(N_LSTSQ):
        q = np.where(has[i])[0]
        M = mbar[q, i][:, S].reshape(len(q), -1).T
        ref = np.linalg.lstsq(M, X[i, S].ravel(), rcond=None)[0]
        errs.append(np.abs(alpha[i, q] - ref).max() / np.abs(ref).max())
    log(f"check, closed form of alpha against numpy.linalg.lstsq on trials 0 to {N_LSTSQ - 1}: largest relative "
        f"difference {max(errs):.2e}")

    wave = np.einsum("nq,qntc->ntc", alpha, mbar)
    for name, A in (("recordings", X), ("null x~", xt), ("y alone, centred", yc),
                    ("the scaled wave alone, sum_q alpha mbar", wave), ("the wave with every alpha = 1", m20 - m20.mean(1, keepdims=True))):
        log(f"check, variance per sample and channel, {name}: {A.var(axis=(0, 1)).mean():.2f} uV^2")

    log("\nalpha per event, over the trials where it is fitted (no unit):")
    for q, e in enumerate(EVENTS):
        a = alpha[has[:, q], q]
        p25, p50, p75 = np.percentile(a, [25, 50, 75])
        log(f"  {e:12s}: fitted on {has[:, q].sum()} of {n} trials ({n - has[:, q].sum()} have no sample in the segment, "
            f"alpha = 1); mean {a.mean():.3f}, SD {a.std(ddof=1):.3f}, quartiles {p25:.3f} {p50:.3f} {p75:.3f}, "
            f"range {a.min():.3f} to {a.max():.3f}, {int((a < 0).sum())} below 0")
    log("alpha refitted on the null trials against the planted values:")
    for q, e in enumerate(EVENTS):
        a, b = alpha[has[:, q], q], alpha_refit[has[:, q], q]
        log(f"  {e:12s}: correlation {np.corrcoef(a, b)[0, 1]:.3f}, SD of the difference {np.std(b - a, ddof=1):.3f}, "
            f"mean difference {np.mean(b - a):+.3f}")

    np.savez(OUT, X=xt, alpha=alpha, fitted=has, alpha_refit=alpha_refit, seed=s20.SEED, burn=s20.BURN, rho=rho)
    log(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
