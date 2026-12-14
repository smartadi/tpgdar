r"""Model B on H 2021-11-12 (MATH §15.11): w and mu chosen inside the training folds of each of five test folds, then B
refitted and scored on the test fold next to GDAR, the fixed network with kicks, the clock and the two-stage weights.

Math approved by Aditya 2026-12-11: "Approve" (gate block "fit model B to H 2021-11-12, choosing (w, mu) inside the
training folds of each of 5 test folds (MATH §15.11)").  Equations: MATH §15.11, with §15.10's choice and §15.3's model.
B is fitted by gdar_tp/binless.py as coded for §15.9, unchanged.

Data: the 320 no-stim trials of H 2021-11-12 from script 12's loader (22 channels, noart, 3 ms, each trial mean-centred),
evoked response left in.  K = 16, V = 4.  Targets: a §2.3 bin, not under the step mask (§1.1), as scripts 13 and 18.
Kicks after target onset, go and touch, shared by the reach directions (the step mask leaves the target-onset kicks no
data, so they stay 0).
Split: script 18's five folds.  For test fold f the validation fold is v = f + 1 mod 5 and the other three fit (inner);
the refit uses the four folds other than f (outer).  Every input of a fit is fitted on its own training folds: the start
(§9.6 vertices of the binned rank 3 default fit, Delta = 1 with the mask), GDAR, the fixed network with kicks (L = 3 on
the inner split; L = 1, 3, 10 on the outer), the fit's Sigma (stage 1 of the fixed network with kicks at the fit's L,
GDAR's for B without kicks) and the scoring Sigma_s (stage 2 of the fixed network with kicks at L = 3, shrunk 1%).
The choice, per test fold: B with kicks (L = 3) for every (w, mu) in {10, 20, 40, 80} x {0, 1e-3, 1e-2, 1e-1, 1} on the
inner split, scored on fold v with causal weights (ell_val); chosen: the best ell_val among the pairs whose 4 vertices
all have spectral radius < 1, else the least unstable, flagged.  Then on the outer split at the chosen pair: B with
kicks at L = 3, B without kicks, B with kicks at L = 1 and L = 10.
Scored targets, validation and test alike: a bin, unmasked, at least max(w) = 80 targets before, and an unmasked target
among the 10 before (script 18's rule with 80 for 40; 140,412 test targets in all, scripts/23_b_recordings_size.py).
Causal windows use the unmasked targets among the w before (script 18).  Rows on fold f, all with the outer Sigma_s:
GDAR; fixed + kicks at L = 1, 3, 10; clock (start vertices, own bin's weights); two-stage (start vertices, causal
weights at each w, GDAR's Sigma for the weights as script 21); B without kicks; B with kicks at L = 1, 3, 10.
Gains: a row's log-likelihood less GDAR's, averaged over all scored test targets of the five folds; SE over the test
trials (each trial is tested once), paired for differences; per-fold and per-phase gains listed.

--null (MATH §15.12, math approved by Aditya 2026-12-14: "Approve"): the null data of scripts/25_null_scaled.py
(out/25_null.npz: script 20's fixed network plus each trial's evoked wave, one size per event and trial) in place of the
recordings; the same trials, times, folds, grid, choice, refits, rows and scoring, every input fitted to the null data
on its own training folds.  Its summary adds §15.12's readouts 1 and 2 against the recordings' run (out/24_ios.pkl, or
out/24_ios_quick.pkl under --quick): G_null and G_rec, the primary gain on each, and G_rec - G_null with SE
sqrt(SE_rec^2 + SE_null^2); every row next to the recordings'.  Readout 3 is the figure, laid out as the recordings'.

Run:  .venv\Scripts\python scripts/24_binless_ios.py [--quick] [--resume] [--null]
      (H 2021-11-12 from script 12's loader, read only; under --null also out/25_null.npz)
      --resume keeps the folds and fits already saved; --summary and --plot redo the tables and figure from the saved
      fits without fitting.  --quick: 60 trials, test folds 0 and 1, w in {10, 80}, mu in {0, 0.01}, 3 sweeps (a smoke
      test of the code path).
Outputs (in out/, with _null and then _quick before the extension under --null and --quick):
  24_ios_f{0..4}.npz  each test fold's data and the inputs of both splits
  24_ios.pkl          every fit (per-target scores, vertices, radii, numerics, kicks, weights), the base rows of both
                      splits and the choice per test fold
  24_ios.log          the run log and the summary tables
  24_ios.png          top: per test fold, ell_val less the inner GDAR's for the 20 pairs, pairs with an unstable vertex
                      crossed, the chosen pair boxed; middle: pooled gain over GDAR of every row; bottom: B's causal
                      weights (L = 3) on the test trials, averaged with the trials aligned at go and at touch, per fold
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
from gdar_tp.sym_tp import (_quad, fit_gls_pooled, fit_sym_tp, spectral_radius, stable_regular_hull,  # noqa: E402
                            symmetric_basis, theta_of)

QUICK = "--quick" in sys.argv
RESUME = "--resume" in sys.argv
NULL = "--null" in sys.argv          # MATH §15.12.  Script 13 also reads --null at import; script 24 uses none of what it sets
WHAT = "the §15.12 null of H 2021-11-12" if NULL else "H 2021-11-12"
K, P, RANK = s13.K, 4 * s13.NSUB, 3
WINDOWS = (10, 80) if QUICK else (10, 20, 40, 80)                  # MATH §15.11
MUS = (0.0, 1e-2) if QUICK else (0.0, 1e-3, 1e-2, 1e-1, 1.0)
L_CHOICE, L_EXTRA, LS_FIXED = 3, (1, 10), (1, 3, 10)
N_ITER, TOL = (3 if QUICK else 200), 1e-7                          # MATH §15.10, unchanged
NF = 5
TEST_FOLDS = (0, 1) if QUICK else tuple(range(NF))
SCORE_FROM = max(WINDOWS)                                          # scored targets have this many targets before them
W_MIN = 10                                                         # ... and an unmasked target among the 10 before
EVENTS = ("target", "go", "touch")
WORKERS, THREADS = (2, 4) if QUICK else (4, 4)
DT = 1000.0 / s12.FS
TAG = ("_null" if NULL else "") + ("_quick" if QUICK else "")
OUTDIR = os.path.join(ROOT, "out")
DATA = os.path.join(OUTDIR, "24_ios_f{f}" + TAG + ".npz")
RES = os.path.join(OUTDIR, f"24_ios{TAG}.pkl")
LOG = os.path.join(OUTDIR, f"24_ios{TAG}.log")
FIG = os.path.join(OUTDIR, f"24_ios{TAG}.png")
REC = os.path.join(OUTDIR, f"24_ios{'_quick' if QUICK else ''}.pkl")    # the recordings' run, for §15.12's readouts
NULL_DATA = os.path.join(OUTDIR, "25_null.npz")
ROWS = (["clock"] + [("two-stage", w) for w in WINDOWS] + ["two-stage, chosen w"]
        + [("fixed + kicks", L) for L in LS_FIXED] + [("B", 0)] + [("B", L) for L in (L_CHOICE,) + L_EXTRA])
COMPS = ([(("B", L_CHOICE), ("fixed + kicks", L_CHOICE), "primary"), (("B", L_CHOICE), "two-stage, chosen w", ""),
          (("B", L_CHOICE), "clock", ""), (("B", L_CHOICE), ("B", 0), "")]
         + [(("B", L), ("fixed + kicks", L), "") for L in L_EXTRA] + [(("B", L), ("B", L_CHOICE), "") for L in L_EXTRA])


def log(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(msg + "\n")


def save(res):
    with open(RES + ".tmp", "wb") as fh:
        pickle.dump(res, fh)
    os.replace(RES + ".tmp", RES)


def split_folds(f, split):
    """(the training folds, the scored fold) of a split for test fold f (MATH §15.11)."""
    v = (f + 1) % NF
    if split == "inner":
        return tuple(g for g in range(NF) if g not in (f, v)), v
    return tuple(g for g in range(NF) if g != f), f


def scored_rule(keep_sc, ok_sc):
    """Script 18's test 3 rule with SCORE_FROM for its 40: a bin and unmasked, SCORE_FROM targets before, an unmasked
    target among the W_MIN before."""
    J = keep_sc.shape[1]
    c = np.concatenate([np.zeros((len(ok_sc), 1)), np.cumsum(ok_sc, 1)], 1)
    jj = np.arange(J)
    n_min = c[:, jj] - c[:, np.clip(jj - W_MIN, 0, None)]
    return keep_sc & (jj >= SCORE_FROM)[None] & (n_min > 0)


# ------------------------------------------------------------------------------ data and the fixed fits of a split
def make_base(D):
    """The data every fold shares: trials, targets, mask, events, folds, the bin labels and weights of the start fit."""
    n, T = len(D["go"]), len(D["t"])
    lab = s13.warped_labels(D)
    wts = s13.bin_weights(D, lab)
    bad = s13.step_mask(D["t"])                                    # MATH §1.1, as script 18
    lab[:, bad] = -1
    if wts is not None:
        wts[:, bad] = 0.0
    ts = np.arange(s12b.K0 - 1, T - 1)
    keep = lab[:, ts + 1] >= 0
    ok = np.broadcast_to(~bad[ts + 1], keep.shape).copy()          # targets a causal window may use
    ev = event_samples(D["t"], np.stack([np.zeros(n), D["go"], D["touch"]], 1))
    return dict(X=D["X"], ev=ev, keep=keep, ok=ok, ts=ts, A=D["A"], t=D["t"], fo=s12.folds(D["ang"]),
                labt=lab[:, ts + 1]), lab, wts


def start_vertices(X, lab, wts, fo, R, N, folds):
    """§9.6 vertices of the binned rank-3 default fit on the trials of ``folds`` (script 22's start_vertices)."""
    idx = list(folds)
    s = s12b.fold_stats(X, lab, K, fo, P)
    tr = {k: v[idx].sum(0) for k, v in s.items()}
    sfit = s13.fit_stats(X, lab, wts, fo, P, hard=s)
    trf = {k: v[idx].sum(0) for k, v in sfit.items()}
    a = {k: tr[k].sum(0) for k in tr}
    _, Sf = fit_gls_pooled(a["Gzz"], a["Gzy"], a["Syy"], a["n"], R)
    Hbar = _quad(a["Gzz"], a["Gzy"], R, np.linalg.pinv(Sf))[0] / a["n"]
    model = fit_sym_tp(trf, R, Sf, RANK, np.arange(float(P)), n_iter=25)
    return stable_regular_hull(model, Hbar, R, N, K)


def fixed_inputs(b, lab, wts, R, N, folds, Ls):
    """The inputs of the B fits on the trials of ``folds``: start, GDAR, the fixed network with kicks at each L, and
    the scoring Sigma_s from the one at L = 3 (MATH §15.11)."""
    X, keep, ts, fo = b["X"], b["keep"], b["ts"], b["fo"]
    tr = np.isin(fo, folds)
    poly = start_vertices(X, lab, wts, fo, R, N, folds)
    g = fit_fixed(X, make_design(keep & tr[:, None], ts, WINDOWS[0]), R, K)
    out = dict(phi_start=poly["phi"], lam_bins=poly["lam"], rho_start=np.asarray(poly["rho"]),
               stable_start=bool(poly["stable"]), g_phi=g["phi"], g_Sigma=g["Sigma"],
               n_fit=int((keep & tr[:, None]).sum()))
    for L in Ls:
        ind = kick_indicators(b["ev"], L, ts)
        fk = fit_fixed(X, make_design(keep & tr[:, None], ts, WINDOWS[0], ind, L), R, K)
        out.update({f"fk{L}_phi": fk["phi"], f"fk{L}_b": fk["b"], f"fk{L}_Sigma": fk["Sigma"]})
        if L == L_CHOICE:
            S = fk["S"]
            out["Sig_score"] = (1 - s12.SIG_SHRINK) * S + s12.SIG_SHRINK * np.diag(np.diag(S))
    return out


def grid(d, trials):
    """The regressors and targets of every target on ``trials``, (trials, J, .)."""
    ts = d["ts"]
    tr, j = np.nonzero(np.ones((len(trials), len(ts)), bool))
    Z = lag_stack(d["X"], trials[tr], ts[j], K)
    Y = d["X"][trials[tr], ts[j] + 1].reshape(len(trials), len(ts), -1)
    return Z, Y


def heldout_vertices(trials, Z, Y, phis, b, ind, Sigma_w, w, R, Sig_score, ok):
    """Per-target log-likelihood with causal weights from the usable targets among the w before (NaN where none)."""
    n_te, J, N = Y.shape
    U = vertex_predictions(Z, phis, R, N).reshape(n_te, J, -1, N)
    kap = ind[trials].astype(float) @ b if b is not None and b.size else np.zeros_like(Y)
    lam = causal_weights(U, Y - kap, Sigma_w, w, ok)
    pred = kap + np.einsum("ijv,ijvn->ijn", np.nan_to_num(lam), U)
    ll = loglik(Y - pred, Sig_score)
    ll[np.isnan(lam[..., 0])] = np.nan
    return ll, lam


def heldout_fixed(Z, Y, phi, kap, R, Sig_score):
    """Per-target log-likelihood of one operator plus kicks ``kap``."""
    n_te, J, N = Y.shape
    pred = Z @ theta_of(phi, R, N).T
    if np.size(kap) > 1:
        pred = pred + np.asarray(kap, float).reshape(n_te * J, N)
    return loglik(Y - pred.reshape(n_te, J, N), Sig_score)


def heldout_clock(Z, Y, phis, lam_bins, labt, R, Sig_score):
    """Per-target log-likelihood of the start vertices mixed by the own bin's weights (script 18's clock row)."""
    n_te, J, N = Y.shape
    U = vertex_predictions(Z, phis, R, N).reshape(n_te, J, -1, N)
    lam = lam_bins[np.maximum(labt, 0)]
    ll = loglik(Y - np.einsum("ijv,ijvn->ijn", lam, U), Sig_score)
    ll[labt < 0] = np.nan
    return ll


def base_rows(d, f, split, R):
    """Rows that do not depend on (w, mu), on the split's scored fold: GDAR always; on the outer split also the fixed
    network with kicks at each L, the clock and the two-stage rows at every w."""
    pre = split[:2] + "_"
    _, sf = split_folds(f, split)
    sc = np.where(d["fo"] == sf)[0]
    Z, Y = grid(d, sc)
    S = d[pre + "Sig_score"]
    rows = {"GDAR": heldout_fixed(Z, Y, d[pre + "g_phi"], 0, R, S)}
    if split == "outer":
        for L in LS_FIXED:
            kap = kick_indicators(d["ev"], L, d["ts"])[sc].astype(float) @ d[pre + f"fk{L}_b"]
            rows[("fixed + kicks", L)] = heldout_fixed(Z, Y, d[pre + f"fk{L}_phi"], kap, R, S)
        rows["clock"] = heldout_clock(Z, Y, d[pre + "phi_start"], d[pre + "lam_bins"], d["labt"][sc], R, S)
        for w in WINDOWS:
            rows[("two-stage", w)] = heldout_vertices(sc, Z, Y, d[pre + "phi_start"], None, None, d[pre + "g_Sigma"], w,
                                                      R, S, d["ok"][sc])[0]
    return rows, sc


def prepare(f, base, lab, wts):
    """One test fold: the inputs of both splits, saved with the data, and the base rows."""
    t0 = time.time()
    N = base["X"].shape[2]
    R = symmetric_basis(base["A"], K)
    d = dict(base)
    info = {}
    for split, Ls in (("inner", (L_CHOICE,)), ("outer", LS_FIXED)):
        pre = split[:2] + "_"
        folds, _ = split_folds(f, split)
        inp = fixed_inputs(base, lab, wts, R, N, folds, Ls)
        for k, v in inp.items():
            d[pre + k] = v
        info[split] = dict(n_fit=inp["n_fit"], rho_start=inp["rho_start"], stable_start=inp["stable_start"],
                           trials=[int((base["fo"] == g).sum()) for g in folds])
    np.savez(DATA.format(f=f), **d)
    rows = {}
    for split in ("inner", "outer"):
        rows[split], sc = base_rows(d, f, split, R)
        info[split]["sc"] = sc
        info[split]["score_mask"] = scored_rule(base["keep"][sc], base["ok"][sc])
        info[split]["phase_sc"] = np.maximum(base["labt"][sc], 0) // s13.NSUB
    ri, ro = info["inner"], info["outer"]
    log(f"test fold {f}: inner fit {ri['trials']} trials, {ri['n_fit']} targets, start vertices "
        f"{'all stable' if ri['stable_start'] else 'NOT all stable'} (radius {' '.join(f'{r:.3f}' for r in ri['rho_start'])}); "
        f"validation fold {split_folds(f, 'inner')[1]} {len(ri['sc'])} trials, {int(ri['score_mask'].sum())} scored targets; "
        f"refit {ro['n_fit']} targets, start radius {' '.join(f'{r:.3f}' for r in ro['rho_start'])}; test fold "
        f"{len(ro['sc'])} trials, {int(ro['score_mask'].sum())} scored targets; {time.time() - t0:.0f}s")
    return dict(rows=rows, info=info)


# ------------------------------------------------------------------------------ one fit of model B
def job(args):
    f, split, L, w, mu, diag = args
    t0 = time.time()
    d = dict(np.load(DATA.format(f=f)))
    pre = split[:2] + "_"
    X, ts, keep, fo = d["X"], d["ts"], d["keep"], d["fo"]
    N = X.shape[2]
    R = symmetric_basis(d["A"], K)
    folds, sf = split_folds(f, split)
    tr = np.isin(fo, folds)
    sc = np.where(fo == sf)[0]
    ind = kick_indicators(d["ev"], L, ts) if L else None
    des = make_design(keep & tr[:, None], ts, w, ind, L)
    Sigma = d[pre + f"fk{L}_Sigma"] if L else d[pre + "g_Sigma"]
    fit = fit_binless(X, des, R, K, Sigma, d[pre + "phi_start"], mu=mu, n_iter=N_ITER, tol=TOL)
    Z, Y = grid(d, sc)
    ll, lam_sc = heldout_vertices(sc, Z, Y, fit.phi, fit.b, ind, Sigma, w, R, d[pre + "Sig_score"], d["ok"][sc])
    del Z
    J = fit.steps[:, 2]
    out = dict(fold=f, split=split, L=L, w=w, mu=mu, ll=ll, phi=fit.phi, b=fit.b, sweeps=fit.sweeps,
               converged=fit.converged, quad_gap=fit.quad_gap, J=fit.objective, n=fit.n,
               rise=float(np.max(np.diff(J) / np.abs(J[1:]))) if len(J) > 1 else 0.0,
               rho=np.array([spectral_radius(theta_of(p, R, N), K) for p in fit.phi]))
    if diag:
        out.update(lam=fit.lam.astype(np.float32), wsize=np.diff(des.starts), lam_sc=lam_sc.astype(np.float32))
        if L:
            cnt = des.Ind.sum(0)
            Si = np.linalg.inv(Sigma)
            out["kicks"] = [(ev, float(np.einsum("cn,nm,cm->", fit.b[q * L:(q + 1) * L], Si, fit.b[q * L:(q + 1) * L])),
                             float(np.sum(N / cnt[q * L:(q + 1) * L][cnt[q * L:(q + 1) * L] > 0])),
                             int((cnt[q * L:(q + 1) * L] > 0).sum()))
                            for q, ev in enumerate(EVENTS)]
        if L == L_CHOICE:                                            # window radii on the L = 3 refit only (time)
            out["rho_win"] = np.array([spectral_radius(theta_of(l @ fit.phi, R, N), K) for l in fit.lam])
    out["time"] = time.time() - t0
    return out


def pool_map(fn, jobs):
    """Fits in worker processes, each with a small BLAS thread count; results as they finish."""
    for v in s12.THREAD_VARS:
        os.environ[v] = str(THREADS)
    with ProcessPoolExecutor(WORKERS) as ex:
        futs = {ex.submit(fn, j): j for j in jobs}
        for fu in as_completed(futs):
            yield fu.result()


def run_fits(res, jobs):
    if not jobs:
        return
    log(f"{len(jobs)} fits of model B in {WORKERS} processes x {THREADS} threads, at most {N_ITER} sweeps each")
    for k, r in enumerate(pool_map(job, jobs)):
        res["fits"].append(r)
        last = abs(r["J"][-2] - r["J"][-1]) / abs(r["J"][-1]) if len(r["J"]) > 1 else np.nan
        log(f"  [{k + 1}/{len(jobs)}] test fold {r['fold']} {r['split']} L {r['L']} w {r['w']} mu {r['mu']:g}: "
            f"{r['sweeps']} sweeps{'' if r['converged'] else ' (cap)'}, J_B {r['J'][0]:.1f} -> {r['J'][-1]:.1f}, last change "
            f"{last:.1e}, rise {r['rise']:.1e}, gap {r['quad_gap']:.1e}, largest vertex radius {r['rho'].max():.3f}, "
            f"{r['time']:.0f}s")
        save(res)


# ------------------------------------------------------------------------------ the choice and the summary
def fits_of(res, f, split, L=L_CHOICE):
    return {(r["w"], r["mu"]): r for r in res["fits"] if r["fold"] == f and r["split"] == split and r["L"] == L}


def gain_rows(rows, mask, name, base):
    """Mean of rows[name] - rows[base] over mask, and its SE over trials (rows (trials, J))."""
    diff = rows[name] - rows[base]
    per = np.array([np.mean(diff[k][mask[k]]) for k in range(len(diff)) if mask[k].any()])
    return float(diff[mask].mean()), float(per.std(ddof=1) / np.sqrt(len(per)))


def inner_rows(res, f):
    rows = {"GDAR": res["folds"][f]["rows"]["inner"]["GDAR"]}
    rows.update({k: r["ll"] for k, r in fits_of(res, f, "inner").items()})
    mask = res["folds"][f]["info"]["inner"]["score_mask"].copy()
    for v in rows.values():
        mask &= ~np.isnan(v)
    return rows, mask


def inner_table(res, f):
    """ell_val of every pair less the inner GDAR's, its SE over the validation trials, the largest vertex radius."""
    rows, mask = inner_rows(res, f)
    fits = fits_of(res, f, "inner")
    return {k: gain_rows(rows, mask, k, "GDAR") + (float(fits[k]["rho"].max()),) for k in fits}, mask


def choose(res, f):
    """MATH §15.10 and §15.11: the best ell_val among the pairs whose vertices are all stable; else the least unstable,
    flagged."""
    tab, mask = inner_table(res, f)
    stable = [k for k in tab if tab[k][2] < 1]
    if stable:
        pick, flagged = max(stable, key=lambda k: tab[k][0]), False
    else:
        pick, flagged = min(tab, key=lambda k: tab[k][2]), True
    return dict(w=pick[0], mu=pick[1], flagged=flagged, n_val=int(mask.sum()), n_stable=len(stable))


def test_rows(res, f):
    """Fold f's test rows (base rows, the B refits, the two-stage row at the chosen w) and the targets they all score."""
    F = res["folds"][f]
    rows = dict(F["rows"]["outer"])
    ch = res["choice"][f]
    for L in (L_CHOICE, 0) + L_EXTRA:
        r = fits_of(res, f, "outer", L).get((ch["w"], ch["mu"]))
        if r is not None:
            rows[("B", L)] = r["ll"]
    rows["two-stage, chosen w"] = rows[("two-stage", ch["w"])]
    rule = F["info"]["outer"]["score_mask"]
    mask = rule.copy()
    for v in rows.values():
        mask &= ~np.isnan(v)
    return rows, mask, int(rule.sum() - mask.sum())


def pooled(res, folds, a, b, phase=None):
    """Gain of row a over row b, pooled over the test folds: mean over every scored target, SE over the test trials
    (paired), and the per-fold means.  ``phase`` restricts to one phase."""
    tot, cnt, per, per_fold = 0.0, 0, [], []
    for f in folds:
        rows, mask, _ = test_rows(res, f)
        if phase is not None:
            mask = mask & (res["folds"][f]["info"]["outer"]["phase_sc"] == phase)
        diff = rows[a] - rows[b]
        tot += float(diff[mask].sum())
        cnt += int(mask.sum())
        per += [float(diff[k][mask[k]].mean()) for k in range(len(diff)) if mask[k].any()]
        per_fold.append(float(diff[mask].mean()))
    per = np.array(per)
    return tot / cnt, float(per.std(ddof=1) / np.sqrt(len(per))), per_fold, cnt


def row_label(k):
    if isinstance(k, tuple):
        if k[0] == "B":
            return f"B with kicks, L = {k[1]}" if k[1] else "B without kicks"
        return f"{k[0]}, {'L' if k[0].startswith('fixed') else 'w'} = {k[1]}"
    return k


def fmt(g):
    return f"{g[0]:+.4f} ({g[1]:.4f})"


def summarize(res):
    folds = [f for f in TEST_FOLDS if f in res.get("choice", {})]
    log(f"\n=== B on {WHAT} (MATH §15.11): the choice inside the training folds of each test fold")
    for f in folds:
        tab, mask = inner_table(res, f)
        ch = res["choice"][f]
        log(f"\n--- test fold {f}: ell_val on validation fold {split_folds(f, 'inner')[1]} less the inner GDAR's, nats/sample "
            f"(SE over its trials), {int(mask.sum())} targets; largest vertex radius (* = 1 or more)")
        log("        " + "".join(f"{'mu ' + format(mu, 'g'):>26s}" for mu in MUS))
        for w in WINDOWS:
            log(f"  w {w:2d}  " + "".join(f"{tab[(w, mu)][0]:+.4f} ({tab[(w, mu)][1]:.4f}) {tab[(w, mu)][2]:.3f}"
                                         f"{'*' if tab[(w, mu)][2] >= 1 else ' '}".rjust(26) for mu in MUS))
        log(f"  chosen: w = {ch['w']}, mu = {ch['mu']:g}{' (FLAGGED: no pair has all vertices stable)' if ch['flagged'] else ''}; "
            f"{ch['n_stable']} of {len(tab)} pairs have all vertices stable")
        pick, top = (ch["w"], ch["mu"]), max(tab, key=lambda k: tab[k][0])
        log(f"  best pair without the stability rule: w = {top[0]}, mu = {top[1]:g} "
            f"({'the chosen pair' if top == pick else 'NOT the chosen pair'})")
        rest = [k for k in tab if tab[k][2] < 1 and k != pick]
        if rest:
            nxt = max(rest, key=lambda k: tab[k][0])
            irows, imask = inner_rows(res, f)
            log(f"  chosen less the next best stable pair (w = {nxt[0]}, mu = {nxt[1]:g}), paired over the validation "
                f"trials: {fmt(gain_rows(irows, imask, pick, nxt))}")
        edge = [s for s, v, g in (("w", ch["w"], WINDOWS), ("mu", ch["mu"], MUS)) if v == max(g)]
        if edge:
            log(f"  chosen pair at the grid's largest {' and '.join(edge)}")
    if not all(("B", L_CHOICE) in test_rows(res, f)[0] for f in folds):
        return
    n_sc = sum(test_rows(res, f)[1].sum() for f in folds)
    lost = sum(test_rows(res, f)[2] for f in folds)
    n_tr = sum(len(res["folds"][f]["info"]["outer"]["sc"]) for f in folds)
    log(f"\n=== test folds {', '.join(str(f) for f in folds)} pooled: gain over GDAR, nats/sample, on {n_sc} scored targets "
        f"of {n_tr} test trials (SE over trials; per-fold means after); {lost} targets of the scoring rule left out for a "
        f"NaN row")
    for k in ROWS:
        g = pooled(res, folds, k, "GDAR")
        log(f"  {row_label(k):34s} {fmt(g)}   " + " ".join(f"{x:+.4f}" for x in g[2]))
    log("  differences (paired over trials):")
    for a, b, tag in COMPS:
        g = pooled(res, folds, a, b)
        log(f"    {row_label(a) + ' less ' + row_label(b):60s} {fmt(g)}   " + " ".join(f"{x:+.4f}" for x in g[2])
            + (f"   ({tag})" if tag else ""))
    log("  by phase (gain over GDAR): " + "  ".join(s12.PHASES))
    for k in ("clock", "two-stage, chosen w", ("fixed + kicks", L_CHOICE), ("B", L_CHOICE)):
        log(f"    {row_label(k):32s} " + "  ".join(f"{pooled(res, folds, k, 'GDAR', q)[0]:+.3f}" for q in range(4)))
    log(f"    {'B with kicks less fixed + kicks':32s} "
        + "  ".join(f"{pooled(res, folds, ('B', L_CHOICE), ('fixed + kicks', L_CHOICE), q)[0]:+.4f}" for q in range(4)))

    log("\n  refits per test fold:")
    for f in folds:
        ch = res["choice"][f]
        for L in (L_CHOICE, 0) + L_EXTRA:
            r = fits_of(res, f, "outer", L).get((ch["w"], ch["mu"]))
            if r is None:
                continue
            s = (f"    f {f} L {L:2d} (w {ch['w']}, mu {ch['mu']:g}): {r['sweeps']} sweeps{'' if r['converged'] else ' (cap)'}, "
                 f"vertex radii {' '.join(f'{x:.3f}' for x in r['rho'])}")
            if "rho_win" in r:
                rw, ws = r["rho_win"], r["wsize"]
                s += (f"; training windows with radius >= 1: {int((rw >= 1).sum())} of {len(rw)} "
                      f"({np.average(rw >= 1, weights=ws):.2%} of the targets), largest {rw.max():.3f}")
            log(s)
            for ev, size, floor, ncol in r.get("kicks", []):
                if ncol:
                    log(f"        kick {ev:6s}: size {size:.2f} in the Sigma^-1 norm summed over its {ncol} kicks with data, "
                        f"noise alone {floor:.2f}")
                else:
                    log(f"        kick {ev:6s}: no training target carries it (stays 0)")
    fits = res["fits"]
    capped = [r for r in fits if not r["converged"]]
    last = [abs(r["J"][-2] - r["J"][-1]) / abs(r["J"][-1]) for r in capped]
    log(f"\nall {len(fits)} fits: largest relative rise of J_B over a block step {max(r['rise'] for r in fits):.1e}, largest "
        f"quadratic-form gap {max(r['quad_gap'] for r in fits):.1e}; {len(capped)} stopped at the {N_ITER}-sweep cap"
        + (f", last relative change {min(last):.1e} to {max(last):.1e} (tolerance {TOL:g})" if last else "")
        + f"; fit time {sum(r['time'] for r in fits):.0f} s in all")
    inner = [r for r in fits if r["split"] == "inner"]
    high = sorted({r["mu"] for r in inner if r["rho"].max() >= 1})
    log(f"  inner fits with a vertex of spectral radius >= 1: {sum(r['rho'].max() >= 1 for r in inner)} of {len(inner)}"
        + (f", at mu in {{{', '.join(f'{m:g}' for m in high)}}}" if high else ""))
    if NULL:
        null_vs_recordings(res, folds)


def null_vs_recordings(res, folds):
    """MATH §15.12 readouts 1 and 2: the null's primary gain G_null next to the recordings' G_rec (REC), G_rec - G_null
    with SE sqrt(SE_rec^2 + SE_null^2) (the two runs treated as independent), and every row next to the recordings'."""
    if not os.path.exists(REC):
        log(f"\n{REC} not found: readouts 1 and 2 of MATH §15.12 skipped")
        return
    with open(REC, "rb") as fh:
        rec = pickle.load(fh)
    if not all(f in rec.get("choice", {}) and ("B", L_CHOICE) in test_rows(rec, f)[0] for f in folds):
        log(f"\n{REC} lacks a test fold of this run: readouts 1 and 2 of MATH §15.12 skipped")
        return
    a, b = COMPS[0][:2]
    gn, gr = pooled(res, folds, a, b), pooled(rec, folds, a, b)
    dlt, se = gr[0] - gn[0], float(np.hypot(gr[1], gn[1]))
    log(f"\n=== MATH §15.12 readout 1 (primary): {row_label(a)} less {row_label(b)}, nats/sample, pooled over test folds "
        f"{', '.join(str(f) for f in folds)} (SE over trials, paired; per-fold means after)")
    log(f"  null        G_null {fmt(gn)}   " + " ".join(f"{x:+.4f}" for x in gn[2]) + f"   ({gn[3]} targets)")
    log(f"  recordings  G_rec  {fmt(gr)}   " + " ".join(f"{x:+.4f}" for x in gr[2]) + f"   ({gr[3]} targets)")
    log(f"  G_rec - G_null {dlt:+.4f} ({se:.4f}), {dlt / se:+.2f} SE")
    def pair(a, b):
        gn_, gr_ = pooled(res, folds, a, b), pooled(rec, folds, a, b)
        return (f"null {fmt(gn_)} [{' '.join(f'{x:+.4f}' for x in gn_[2])}]   "
                f"recordings {fmt(gr_)} [{' '.join(f'{x:+.4f}' for x in gr_[2])}]")
    log("\n=== readout 2: pooled gain over GDAR, nats/sample (SE over trials) [per test fold], null then recordings")
    for k in ROWS:
        log(f"  {row_label(k):34s} {pair(k, 'GDAR')}")
    log("  differences (paired over trials):")
    for a, b, tag in COMPS:
        log(f"    {row_label(a) + ' less ' + row_label(b):60s} {pair(a, b)}" + (f"   ({tag})" if tag else ""))
    log("  by phase, gain over GDAR, null then recordings: " + "  ".join(s12.PHASES))
    for a, b in [(k, "GDAR") for k in ROWS] + [c[:2] for c in COMPS]:
        name = row_label(a) if b == "GDAR" else f"{row_label(a)} less {row_label(b)}"
        log(f"    {name:60s} " + "  ".join(f"{pooled(res, folds, a, b, q)[0]:+.4f}" for q in range(4)) + "   "
            + "  ".join(f"{pooled(rec, folds, a, b, q)[0]:+.4f}" for q in range(4)))
    log("  chosen (w, mu) per test fold, null then recordings: "
        + "  ".join(f"f{f} ({res['choice'][f]['w']}, {res['choice'][f]['mu']:g}) ({rec['choice'][f]['w']}, "
                    f"{rec['choice'][f]['mu']:g})" for f in folds))


def aligned(lam, sample, evq, lo, hi):
    """Mean weights across trials, aligned at each trial's event sample; offsets lo..hi samples."""
    acc = np.zeros((hi - lo + 1, lam.shape[2]))
    cnt = np.zeros(hi - lo + 1)
    for k in range(len(lam)):
        rel = sample - evq[k]
        m = (rel >= lo) & (rel <= hi) & ~np.isnan(lam[k, :, 0])
        np.add.at(acc, rel[m] - lo, lam[k, m])
        np.add.at(cnt, rel[m] - lo, 1)
    with np.errstate(invalid="ignore"):
        return np.arange(lo, hi + 1) * DT, acc / cnt[:, None]


def plot(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folds = [f for f in TEST_FOLDS if f in res.get("choice", {})]
    nc = max(len(folds), 2)
    fig = plt.figure(figsize=(4.0 * nc, 15))
    gs = fig.add_gridspec(4, nc, height_ratios=[1.1, 1.0, 0.8, 0.8])
    for c, f in enumerate(folds):
        tab, _ = inner_table(res, f)
        ch = res["choice"][f]
        M = np.array([[tab[(w, mu)][0] for mu in MUS] for w in WINDOWS])
        a = fig.add_subplot(gs[0, c])
        im = a.imshow(M, cmap="viridis", aspect="auto")
        for i, w in enumerate(WINDOWS):
            for j, mu in enumerate(MUS):
                a.text(j, i, f"{M[i, j]:+.3f}", ha="center", va="center", fontsize=6.5,
                       color="w" if M[i, j] < M.mean() else "k")
                if tab[(w, mu)][2] >= 1:
                    a.plot([j - .45, j + .45], [i - .45, i + .45], "r-", lw=1.2)
                    a.plot([j - .45, j + .45], [i + .45, i - .45], "r-", lw=1.2)
        i, j = WINDOWS.index(ch["w"]), MUS.index(ch["mu"])
        a.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec="orange", lw=2.5))
        a.set_xticks(range(len(MUS)), [f"{m:g}" for m in MUS])
        a.set_yticks(range(len(WINDOWS)), [str(w) for w in WINDOWS])
        a.set_xlabel("mu")
        a.set_ylabel("w (targets of 3 ms)")
        a.set_title(f"test fold {f}: validation fold {split_folds(f, 'inner')[1]}, ell_val less GDAR's\n"
                    f"(x = a vertex radius >= 1; box = chosen)", fontsize=8)
        fig.colorbar(im, ax=a, fraction=0.046)
    if all(("B", L_CHOICE) in test_rows(res, f)[0] for f in folds):
        a = fig.add_subplot(gs[1, :])
        names = (["clock", "two-stage, chosen w"] + [("fixed + kicks", L) for L in LS_FIXED] + [("B", 0)]
                 + [("B", L) for L in (1, 3, 10)])
        g = [pooled(res, folds, k, "GDAR") for k in names]
        a.bar(range(len(names)), [x[0] for x in g], yerr=[x[1] for x in g], color="0.6", ecolor="k", capsize=3)
        for x, gi in enumerate(g):
            a.plot([x] * len(gi[2]), gi[2], "k.", ms=3)
        a.axhline(0, color="k", lw=0.6)
        a.set_xticks(range(len(names)), [row_label(k).replace(", ", "\n") for k in names], fontsize=8)
        a.set_ylabel("gain over GDAR, nats/sample")
        a.set_title(f"test folds {', '.join(str(f) for f in folds)} pooled (bars, SE over trials) and per fold (dots)",
                    fontsize=9)
        for c, f in enumerate(folds):
            ch = res["choice"][f]
            r = fits_of(res, f, "outer", L_CHOICE)[(ch["w"], ch["mu"])]
            d = np.load(DATA.format(f=f))
            sample = d["ts"] + 1
            sc = res["folds"][f]["info"]["outer"]["sc"]
            for row, (q, lo, hi) in enumerate(((1, -100, 200), (2, -200, 150))):
                t_, m = aligned(r["lam_sc"].astype(float), sample, d["ev"][sc, q], lo, hi)
                a = fig.add_subplot(gs[2 + row, c])
                for v in range(m.shape[1]):
                    a.plot(t_, m[:, v], lw=1.2, label=f"vertex {v + 1}")
                a.axvline(0, color="k", lw=0.6)
                a.set_xlabel(f"ms from {EVENTS[q]}")
                a.set_ylabel("mean causal weight")
                a.set_title(f"test fold {f}, B L = 3 (w {ch['w']}, mu {ch['mu']:g}), at {EVENTS[q]}", fontsize=8)
                if c == 0 and row == 0:
                    a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG, dpi=130)
    log(f"figure -> {FIG}")


# ------------------------------------------------------------------------------ main
def main():
    if "--summary" in sys.argv or "--plot" in sys.argv:
        with open(RES, "rb") as fh:
            res = pickle.load(fh)
        if "--summary" in sys.argv:
            summarize(res)
        if "--plot" in sys.argv:
            plot(res)
        return
    os.makedirs(OUTDIR, exist_ok=True)
    t0 = time.time()
    res = None
    if RESUME and os.path.exists(RES):
        with open(RES, "rb") as fh:
            res = pickle.load(fh)
        log(f"\nresumed: {len(res['fits'])} fits saved")
    if res is None:
        if os.path.exists(LOG):
            os.remove(LOG)
        res = dict(meta=dict(windows=WINDOWS, mus=MUS, quick=QUICK, n_iter=N_ITER, tol=TOL, test_folds=TEST_FOLDS),
                   folds={}, fits=[], choice={})
    D = s12.load()
    if NULL:
        X_null = np.load(NULL_DATA)["X"]
        assert X_null.shape == D["X"].shape, "the null data do not match the recordings' trials"
        D["X"] = X_null
        log(f"NULL (MATH §15.12): the data are {NULL_DATA} (script 25), in place of the recordings")
    if QUICK:
        D = {k: (v[:60] if k in ("X", "go", "touch", "ang") else v) for k, v in D.items()}
    base, lab, wts = make_base(D)
    log(f"H 2021-11-12: {len(base['X'])} trials, {int(base['keep'].sum())} targets with a bin, unmasked; trials per fold "
        f"{' '.join(str(int((base['fo'] == g).sum())) for g in range(NF))}")
    for f in TEST_FOLDS:
        if f not in res["folds"] or not os.path.exists(DATA.format(f=f)):
            res["folds"][f] = prepare(f, base, lab, wts)
            save(res)
    done = {(r["fold"], r["split"], r["L"], r["w"], r["mu"]) for r in res["fits"]}
    jobs = [(f, "inner", L_CHOICE, w, mu, False) for w in WINDOWS for f in TEST_FOLDS for mu in MUS
            if (f, "inner", L_CHOICE, w, mu) not in done]
    run_fits(res, jobs)
    for f in TEST_FOLDS:
        res["choice"][f] = choose(res, f)
        ch = res["choice"][f]
        log(f"test fold {f}: chosen w = {ch['w']}, mu = {ch['mu']:g}{' (flagged)' if ch['flagged'] else ''}")
    save(res)
    jobs = [(f, "outer", L, res["choice"][f]["w"], res["choice"][f]["mu"], True)
            for f in TEST_FOLDS for L in (L_CHOICE, 0) + L_EXTRA
            if (f, "outer", L, res["choice"][f]["w"], res["choice"][f]["mu"]) not in done]
    run_fits(res, jobs)
    summarize(res)
    plot(res)
    log(f"done, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
