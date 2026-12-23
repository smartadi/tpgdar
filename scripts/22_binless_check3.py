r"""Check 3 of MATH §15.10: choose model B's window w and spread penalty mu inside the training trials, only among
settings whose vertices are all stable, on four synthetic sets whose truth is known.

Math approved by Aditya 2026-12-10: "Approve" (gate block "choose model B's window w and spread penalty mu inside the
training trials, only among settings whose 4 vertices are all stable, and test that choice on four synthetic sets").
Equations: MATH §15.10.  B is fitted by gdar_tp/binless.py as coded for §15.9, unchanged.

Sets, each 320 trials of 667 samples (3 ms) on the event times of H 2021-11-12, 22 channels, K = 16, 2,000 burn-in
samples, every trial mean-centred per channel:
  1   script 21's check 1 data, read from cache: one operator that never changes, kicks of L = 3 after target, go, touch
  2   script 21's check 2 data, read from cache: hold 2/4, then move 2/4 from a sample drawn uniformly in -200..1000 ms
  3a  set 2's two operators, Sigma and switch rule, plus kicks of L = 3 with b_{q,l} ~ N(0, 4 Sigma); seed 3
  3b  as set 3a, but every trial switches at its go sample, so the switch and the go kick first reach x(k_go + 1); seed 4
  (draws in sets 3a and 3b: the kicks, then the switch samples (3a only), then the noise of the simulation)
Split: script 18's folds of the 11-12 trials.  Inner: fit on folds 2 to 4, score on fold 1.  Outer: fit on folds 1 to
4, score on fold 0 (65 trials).  Every input of an inner fit (start vertices, GDAR, the fixed network with kicks, the
fit's Sigma and the scoring Sigma) is fitted on folds 2 to 4 alone, as script 21 fits them on folds 1 to 4.
The choice: for every (w, mu) in {10, 20, 40} x {0, 1e-3, 1e-2, 1e-1, 1}, B with kicks (L = 3) is fitted on the inner
split and scored on fold 1 with causal weights, on the fold 1 targets that have a bin and at least 40 targets before
them (ell_val).  The pair chosen has the best ell_val among the pairs whose 4 vertices all have spectral radius < 1; if
no pair qualifies, the pair with the smallest largest radius, flagged.  B is refitted at that pair on the outer split
and scored on fold 0; sets 3a and 3b also get B without kicks (L = 0) at the same pair.  Sets 1 and 2 rerun their outer
refit, since script 21 did not save the vertices that the window radii need, and the rerun's fold 0 score is compared
with script 21's saved one.
Reported per set: ell_val less the inner GDAR's (the same shift for every pair, so the choice is unchanged) and the
largest vertex radius for the 15 pairs; the chosen pair; on fold 0 the gain over GDAR of the chosen B, the fixed network
with kicks, the start at the chosen w and the truth (SE over the 65 test trials); for sets 1 and 2 the best of script
21's 15 fits in hindsight; the switch read off the weights (sets 2, 3a, 3b) and the kick error against the noise floor
(sets 1, 3a, 3b), as script 21 computes them; and the share of the chosen fit's training windows whose operator
sum_v lam_v Theta(psi_v) has spectral radius >= 1.
Added after the full run (report only, from the saved fits): the best pair without the stability rule, the chosen pair
less the next best stable pair (paired over the fold 1 trials), whether the chosen pair is at the grid's largest w or mu,
the truth less the chosen B on fold 0, and the kick error, true size and noise floor split by event.

Run:  .venv\Scripts\python scripts/22_binless_check3.py [--quick] [--resume]
      (H 2021-11-12 from script 12's loader, for event times, folds and labels; script 21's saved check data and fits)
      --resume keeps the sets and fits already saved; --summary and --plot redo the tables and figure from the saved
      fits without fitting.  --quick: 60 trials, w = 10, mu in {0, 0.01}, 3 sweeps (a smoke test of the code path).
Outputs (in out/, with _quick before the extension under --quick):
  22_check3_set{1,2,3a,3b}.npz  each set's data, folds, truth and the fixed fits of both splits (the inputs of every B fit)
  22_check3.pkl                 every fit (per-target scores, vertices, radii, numerics, diagnostics), the base rows of
                                both splits and the choice per set
  22_check3.log                 the run log and the summary tables
  22_check3.png                 top: per set, ell_val less the inner GDAR's for the 15 pairs, pairs with an unstable
                                vertex crossed, the chosen pair boxed; bottom: the fold 0 gains over GDAR of the truth,
                                the fixed network with kicks, the start at the chosen w, the chosen B, and (sets 1, 2)
                                script 21's best in hindsight or (sets 3a, 3b) B without kicks
"""

from __future__ import annotations

import importlib
import os
import pickle
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
s12 = importlib.import_module("12_tp_vs_gdar_ios")
s12b = importlib.import_module("12b_tp_vs_gdar_robust")
s13 = importlib.import_module("13_tp_vertices_ios")
s21 = importlib.import_module("21_binless_synthetic")
from gdar_tp.binless import (causal_weights, event_samples, fit_binless, fit_fixed, kick_indicators,  # noqa: E402
                             lag_stack, loglik, make_design, vertex_predictions)
from gdar_tp.sym_tp import (_quad, fit_gls_pooled, fit_sym_tp, simplex_qp, spectral_radius,  # noqa: E402
                            stable_regular_hull, symmetric_basis, theta_of)

QUICK = s21.QUICK
RESUME = "--resume" in sys.argv
K, P, RANK, L_TRUE, KICK_VAR = s21.K, s21.P, s21.RANK, s21.L_TRUE, s21.KICK_VAR
WINDOWS, MUS = s21.WINDOWS, s21.MUS           # (10, 20, 40) x (0, 1e-3, 1e-2, 1e-1, 1); quick (10,) x (0, 1e-2)
N_ITER, TOL = s21.N_ITER, s21.TOL             # 200 sweeps, 1e-7 (MATH §15.10: unchanged from §15.9)
TEST_FOLD = s21.TEST_FOLD                     # 0
FIT_FOLDS = {"inner": (2, 3, 4), "outer": (1, 2, 3, 4)}
SCORE_FOLD = {"inner": 1, "outer": TEST_FOLD}
SCORE_FROM = max(WINDOWS)                     # scored targets have at least this many targets before them
SETS = ("1", "2", "3a", "3b")
SEEDS = {"3a": 3, "3b": 4}
DT = s21.DT
TAG = "_quick" if QUICK else ""
OUTDIR = os.path.join(ROOT, "out")
DATA = os.path.join(OUTDIR, "22_check3_set{s}" + TAG + ".npz")
RES = os.path.join(OUTDIR, f"22_check3{TAG}.pkl")
LOG = os.path.join(OUTDIR, f"22_check3{TAG}.log")
FIG = os.path.join(OUTDIR, f"22_check3{TAG}.png")


def log(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(msg + "\n")


def save(res):
    with open(RES + ".tmp", "wb") as fh:
        pickle.dump(res, fh)
    os.replace(RES + ".tmp", RES)


# ------------------------------------------------------------------------------ data and the fixed fits of a split
def start_vertices(X, lab, wts, fo, R, N, folds):
    """§9.6 vertices of the binned rank-3 fit on the trials of ``folds``: script 21's start_vertices on any split."""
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


def fixed_inputs(X, keep, ts, ev, fo, lab, wts, R, N, folds):
    """The inputs of a B fit on the trials of ``folds``, as script 21's ``prepare`` makes them on folds 1 to 4."""
    tr = np.isin(fo, folds)
    poly = start_vertices(X, lab, wts, fo, R, N, folds)
    ind3 = kick_indicators(ev, L_TRUE, ts)
    g = fit_fixed(X, make_design(keep & tr[:, None], ts, WINDOWS[0]), R, K)
    fk = fit_fixed(X, make_design(keep & tr[:, None], ts, WINDOWS[0], ind3, L_TRUE), R, K)
    S = fk["S"]
    return dict(phi_start=poly["phi"], rho_start=np.asarray(poly["rho"]), stable_start=bool(poly["stable"]),
                g_phi=g["phi"], g_Sigma=g["Sigma"], fk_phi=fk["phi"], fk_b=fk["b"], fk_Sigma=fk["Sigma"],
                Sig_score=(1 - s12.SIG_SHRINK) * S + s12.SIG_SHRINK * np.diag(np.diag(S)),
                n_fit=int((keep & tr[:, None]).sum()))


def grid(d, trials):
    """The regressors and targets of every target on ``trials``, (trials, J, .)."""
    ts = d["ts"]
    tr, j = np.nonzero(np.ones((len(trials), len(ts)), bool))
    Z = lag_stack(d["X"], trials[tr], ts[j], K)
    Y = d["X"][trials[tr], ts[j] + 1].reshape(len(trials), len(ts), -1)
    return Z, Y


def heldout_vertices(trials, Z, Y, phis, b, ind, Sigma_w, w, R, Sig_score):
    """Per-target log-likelihood with causal weights from the w targets before (NaN where there are none)."""
    n_te, J, N = Y.shape
    U = vertex_predictions(Z, phis, R, N).reshape(n_te, J, -1, N)
    kap = ind[trials].astype(float) @ b if b is not None and b.size else np.zeros_like(Y)
    lam = causal_weights(U, Y - kap, Sigma_w, w, np.ones((n_te, J), bool))
    pred = kap + np.einsum("ijv,ijvn->ijn", np.nan_to_num(lam), U)
    ll = loglik(Y - pred, Sig_score)
    ll[np.isnan(lam[..., 0])] = np.nan
    return ll, lam


def heldout_fixed(Z, Y, phi_of_target, kap, R, Sig_score):
    """Per-target log-likelihood of operators given per target (a list of (mask, phi)) plus kicks ``kap``."""
    n_te, J, N = Y.shape
    pred = np.array(kap, float).reshape(n_te * J, N) if np.size(kap) > 1 else np.zeros((n_te * J, N))
    for m, phi in phi_of_target:
        pred[m.ravel()] += Z[m.ravel()] @ theta_of(phi, R, N).T
    return loglik(Y - pred.reshape(n_te, J, N), Sig_score)


def base_rows(d, split, R):
    """Rows that do not depend on (w, mu), scored on the split's score fold: GDAR always; on the outer split also the
    truth, the fixed network with kicks and the start at every w."""
    pre = split[:2] + "_"
    sc = np.where(d["fo"] == SCORE_FOLD[split])[0]
    Z, Y = grid(d, sc)
    whole = np.ones(Y.shape[:2], bool)
    rows = {"GDAR": heldout_fixed(Z, Y, [(whole, d[pre + "g_phi"])], 0, R, d[pre + "Sig_score"])}
    if split == "outer":
        ind3 = kick_indicators(d["ev"], L_TRUE, d["ts"])
        kap_true = ind3[sc].astype(float) @ d["b_true"]
        sw = d["which"][sc][:, d["ts"]] == 1                             # operator that makes x(ts + 1)
        ops = [(~sw, d["phis_true"][0])] + ([(sw, d["phis_true"][1])] if len(d["phis_true"]) > 1 else [])
        rows["truth"] = heldout_fixed(Z, Y, ops, kap_true, R, d[pre + "Sig_score"])
        rows["fixed + kicks"] = heldout_fixed(Z, Y, [(whole, d[pre + "fk_phi"])], ind3[sc].astype(float) @ d[pre + "fk_b"],
                                              R, d[pre + "Sig_score"])
        for w in WINDOWS:
            rows[("start", w)] = heldout_vertices(sc, Z, Y, d[pre + "phi_start"], None, None, d[pre + "g_Sigma"], w, R,
                                                  d[pre + "Sig_score"])[0]
    return rows, d["keep"][sc]


def prepare(name, D):
    """One set: its data (read for sets 1 and 2, simulated for 3a and 3b), the fixed fits of both splits, base rows."""
    t0 = time.time()
    n, T = len(D["go"]), len(D["t"])
    R = symmetric_basis(D["A"], K)
    fo = s12.folds(D["ang"])
    lab = s13.warped_labels(D)
    wts = s13.bin_weights(D, lab)
    ts = np.arange(s12b.K0 - 1, T - 1)
    ev = event_samples(D["t"], np.stack([np.zeros(n), D["go"], D["touch"]], 1))
    d2 = dict(np.load(s21.DATA.format(check=2)))
    if name in ("1", "2"):
        d21 = d2 if name == "2" else dict(np.load(s21.DATA.format(check=1)))
        assert np.array_equal(d21["train"], fo != TEST_FOLD), "folds differ from script 21's split"
        assert np.array_equal(d21["ev"], ev) and np.array_equal(d21["ts"], ts), "events or targets differ from script 21"
        d = {k: d21[k] for k in ("X", "ev", "keep", "ts", "A", "t", "phis_true", "which", "switch", "b_true",
                                 "Sigma_true", "rho_true")}
    else:
        rng = np.random.default_rng(SEEDS[name])
        N = d2["X"].shape[2]
        phis, Sigma = d2["phis_true"], d2["Sigma_true"]                   # set 2's hold 2/4 and move 2/4, its Sigma
        b_true = rng.multivariate_normal(np.zeros(N), KICK_VAR * Sigma, size=3 * L_TRUE)
        if name == "3a":
            lo, hi = event_samples(D["t"], s21.SWITCH_MS)
            switch = rng.integers(lo, hi, n)
        else:
            switch = ev[:, 1].copy()                                     # the go sample
        which = (np.arange(T)[None] >= switch[:, None]).astype(int)
        u = kick_indicators(ev, L_TRUE, np.arange(T)).astype(float) @ b_true
        X = s21.simulate([theta_of(p, R, N) for p in phis], which, u, Sigma, rng)
        keep = lab[:, ts + 1] >= 0
        assert np.array_equal(keep, d2["keep"]), "targets differ from set 2"
        d = dict(X=X, ev=ev, keep=keep, ts=ts, A=D["A"], t=D["t"], phis_true=phis, which=which, switch=switch,
                 b_true=b_true, Sigma_true=Sigma, rho_true=d2["rho_true"])
    d["fo"] = fo
    X, keep, N = d["X"], d["keep"], d["X"].shape[2]
    info = {}
    for split in ("inner", "outer"):
        pre = split[:2] + "_"
        if split == "outer" and name in ("1", "2"):                       # script 21's inputs, and a recomputation
            inp = {k: d21[k] for k in ("phi_start", "g_phi", "g_Sigma", "fk_phi", "fk_b", "fk_Sigma", "Sig_score")}
            inp["rho_start"], inp["stable_start"] = d21["rho_start"], bool(d21["stable_start"])
            inp["n_fit"] = int((keep & np.isin(fo, FIT_FOLDS[split])[:, None]).sum())
            re = fixed_inputs(X, keep, ts, d["ev"], fo, lab, wts, R, N, FIT_FOLDS[split])
            info["outer_recomputed_max_abs_diff"] = {k: float(np.max(np.abs(np.asarray(re[k]) - np.asarray(inp[k]))))
                                                     for k in ("phi_start", "g_phi", "fk_phi", "fk_b", "Sig_score")}
        else:
            inp = fixed_inputs(X, keep, ts, d["ev"], fo, lab, wts, R, N, FIT_FOLDS[split])
        for k, v in inp.items():
            d[pre + k] = v
        info[split] = dict(n_fit=inp["n_fit"], rho_start=np.asarray(inp["rho_start"]), stable_start=inp["stable_start"])
    np.savez(DATA.format(s=name), **d)
    rows = {}
    for split in ("inner", "outer"):
        rows[split], keep_sc = base_rows(d, split, R)
        info[split]["keep_sc"] = keep_sc
        info[split]["n_scored"] = int((keep_sc & (np.arange(len(ts)) >= SCORE_FROM)[None]).sum())
        info[split]["trials"] = [int((fo == f).sum()) for f in FIT_FOLDS[split]]
        info[split]["score_trials"] = int((fo == SCORE_FOLD[split]).sum())
    if name in ("1", "2"):
        with open(s21.OUT, "rb") as fh:
            r21 = pickle.load(fh)
        rows21 = r21[int(name)]["rows"]
        info["outer_rows_max_abs_diff"] = {str(k): float(np.nanmax(np.abs(rows["outer"][k] - rows21[k])))
                                           for k in rows["outer"] if k in rows21}
        info["s21_fits"] = {(r["w"], r["mu"]): r["ll"] for r in r21["fits"] if r["check"] == int(name) and r["L"] == 3}
    rs = info["inner"]["rho_start"]
    log(f"set {name}: true operator radius {' '.join(f'{r:.4f}' for r in d['rho_true'])}; switch samples "
        f"{d['switch'].min()} to {d['switch'].max()}; inner fit {info['inner']['trials']} trials, {info['inner']['n_fit']} "
        f"targets, start vertices {'all stable' if info['inner']['stable_start'] else 'NOT all stable'} (radius "
        f"{' '.join(f'{r:.3f}' for r in rs)}); fold 1 {info['inner']['score_trials']} trials, {info['inner']['n_scored']} "
        f"scored targets; outer fit {info['outer']['n_fit']} targets; fold 0 {info['outer']['score_trials']} trials, "
        f"{info['outer']['n_scored']} scored targets; {time.time() - t0:.0f}s")
    if "outer_recomputed_max_abs_diff" in info:
        log(f"  set {name} outer inputs recomputed here against script 21's saved ones, largest |difference|: "
            + ", ".join(f"{k} {v:.1e}" for k, v in info["outer_recomputed_max_abs_diff"].items()))
        log(f"  set {name} fold 0 base rows here against script 21's saved ones, largest |difference| per target: "
            + ", ".join(f"{k} {v:.1e}" for k, v in info["outer_rows_max_abs_diff"].items()))
    return dict(rows=rows, info=info)


# ------------------------------------------------------------------------------ one fit of model B
def job(args):
    name, split, L, w, mu, diag = args
    t0 = time.time()
    d = dict(np.load(DATA.format(s=name)))
    pre = split[:2] + "_"
    X, ts, keep, fo = d["X"], d["ts"], d["keep"], d["fo"]
    N = X.shape[2]
    R = symmetric_basis(d["A"], K)
    tr = np.isin(fo, FIT_FOLDS[split])
    sc = np.where(fo == SCORE_FOLD[split])[0]
    ind = kick_indicators(d["ev"], L, ts) if L else None
    des = make_design(keep & tr[:, None], ts, w, ind, L)
    Sigma = d[pre + "fk_Sigma"] if L else d[pre + "g_Sigma"]
    fit = fit_binless(X, des, R, K, Sigma, d[pre + "phi_start"], mu=mu, n_iter=N_ITER, tol=TOL)
    Z, Y = grid(d, sc)
    ll, lam_sc = heldout_vertices(sc, Z, Y, fit.phi, fit.b, ind, Sigma, w, R, d[pre + "Sig_score"])
    del Z
    J = fit.steps[:, 2]
    out = dict(set=name, split=split, L=L, w=w, mu=mu, ll=ll, phi=fit.phi, b=fit.b, sweeps=fit.sweeps,
               converged=fit.converged, quad_gap=fit.quad_gap, J=fit.objective, n=fit.n,
               rise=float(np.max(np.diff(J) / np.abs(J[1:]))) if len(J) > 1 else 0.0,
               rho=np.array([spectral_radius(theta_of(p, R, N), K) for p in fit.phi]))
    if diag:                                                             # script 21's diagnostics, and window radii
        Hb, Phi = fit.Hbar, fit.phi
        wsize = np.diff(des.starts)
        wtrial, ws = des.trial[des.starts[:-1]], des.s[des.starts[:-1]]
        out.update(lam=fit.lam.astype(np.float32), wsize=wsize, wtrial=wtrial, ws=ws)
        if len(d["phis_true"]) == 1:
            Dl = Phi - d["phis_true"][0]
            Dm = 0.5 * Dl @ Hb @ Dl.T
            dist = np.einsum("wv,vu,wu->w", fit.lam, Dm, fit.lam)
            kick_t = kick_indicators(d["ev"], L_TRUE, ts)[des.trial, des.j].any(1)
            kick_w = np.maximum.reduceat(kick_t.astype(int), des.starts[:-1]) > 0
            out.update(dist_kick=float(np.average(dist[kick_w], weights=wsize[kick_w])),
                       dist_rest=float(np.average(dist[~kick_w], weights=wsize[~kick_w])))
        else:
            pA, pB = d["phis_true"]
            sep = (pB - pA) @ Hb @ (pB - pA)
            av = (Phi - pA) @ Hb @ (pB - pA) / sep
            Dl = Phi - pA - np.outer(av, pB - pA)
            Om = 0.5 * Dl @ Hb @ Dl.T
            a_w = fit.lam @ av
            err_fit = []
            for i in np.unique(wtrial):
                m = wtrial == i
                if m.sum() > 1:
                    err_fit.append(s21.step_time(a_w[m], ws[m], wsize[m]) - d["switch"][i])
            a_te = np.nan_to_num(lam_sc) @ av
            ok = keep[sc] & ~np.isnan(lam_sc[..., 0])
            err_te = np.array([s21.step_time(a_te[k][ok[k]], ts[ok[k]], np.ones(ok[k].sum())) - d["switch"][i]
                               for k, i in enumerate(sc)])
            G = Phi @ Hb @ Phi.T
            rec = []
            for p in (pA, pB):
                lam = simplex_qp(G, Phi @ Hb @ p)
                rec.append(0.5 * (lam @ G @ lam - 2 * lam @ Phi @ Hb @ p + p @ Hb @ p))
            out.update(sep=0.5 * sep, err_fit=np.array(err_fit), err_te=err_te, rec=np.array(rec),
                       off=float(np.average(np.einsum("wv,vu,wu->w", fit.lam, Om, fit.lam), weights=wsize)))
        if L:
            cnt = des.Ind.sum(0)
            Si = np.linalg.inv(d["Sigma_true"])
            out.update(kick_err=float(np.einsum("cn,nm,cm->", fit.b - d["b_true"], Si, fit.b - d["b_true"])),
                       kick_size=float(np.einsum("cn,nm,cm->", fit.b, Si, fit.b)),
                       kick_true=float(np.einsum("cn,nm,cm->", d["b_true"], Si, d["b_true"])),
                       kick_noise=float(np.sum(N / cnt[cnt > 0])))
            out["rho_win"] = np.array([spectral_radius(theta_of(l @ Phi, R, N), K) for l in fit.lam])
    out["time"] = time.time() - t0
    return out


def run_fits(res, jobs):
    if not jobs:
        return
    log(f"{len(jobs)} fits of model B in {s21.WORKERS} processes x {s21.THREADS} threads, at most {N_ITER} sweeps each")
    for k, r in enumerate(s21.pool_map(job, jobs)):
        res["fits"].append(r)
        last = abs(r["J"][-2] - r["J"][-1]) / abs(r["J"][-1]) if len(r["J"]) > 1 else np.nan
        log(f"  [{k + 1}/{len(jobs)}] set {r['set']} {r['split']} L {r['L']} w {r['w']} mu {r['mu']:g}: {r['sweeps']} "
            f"sweeps{'' if r['converged'] else ' (cap)'}, J_B {r['J'][0]:.1f} -> {r['J'][-1]:.1f}, last change "
            f"{last:.1e}, rise {r['rise']:.1e}, gap {r['quad_gap']:.1e}, largest vertex radius {r['rho'].max():.3f}, "
            f"{r['time']:.0f}s")
        save(res)


# ------------------------------------------------------------------------------ the choice and the summary
def gain_rows(rows, mask, name, base):
    """Mean of rows[name] - rows[base] over mask, and its SE over trials (rows (trials, J))."""
    diff = rows[name] - rows[base]
    per = np.array([np.mean(diff[k][mask[k]]) for k in range(len(diff))])
    return float(diff[mask].mean()), float(per.std(ddof=1) / np.sqrt(len(per)))


def fits_of(res, name, split, L=3):
    return {(r["w"], r["mu"]): r for r in res["fits"] if r["set"] == name and r["split"] == split and r["L"] == L}


def scored_mask(keep_sc, rows):
    J = keep_sc.shape[1]
    mask = keep_sc & (np.arange(J) >= SCORE_FROM)[None]
    for v in rows.values():
        mask &= ~np.isnan(v)
    return mask


def inner_table(res, name):
    """ell_val of every pair less the inner GDAR's, its SE over the fold 1 trials, the largest vertex radius."""
    B = res["sets"][name]
    fits = fits_of(res, name, "inner")
    rows = {"GDAR": B["rows"]["inner"]["GDAR"]}
    rows.update({k: r["ll"] for k, r in fits.items()})
    mask = scored_mask(B["info"]["inner"]["keep_sc"], rows)
    tab = {k: gain_rows(rows, mask, k, "GDAR") + (float(fits[k]["rho"].max()),) for k in fits}
    return tab, mask


def choose(res, name):
    """MATH §15.10: the best ell_val among the pairs whose vertices are all stable; else the least unstable, flagged."""
    tab, mask = inner_table(res, name)
    stable = [k for k in tab if tab[k][2] < 1]
    if stable:
        pick, flagged = max(stable, key=lambda k: tab[k][0]), False
    else:
        pick, flagged = min(tab, key=lambda k: tab[k][2]), True
    return dict(w=pick[0], mu=pick[1], flagged=flagged, n_val=int(mask.sum()), n_stable=len(stable))


def inner_rows(res, name):
    """The fold 1 rows that inner_table scores, for paired differences between two pairs (report only)."""
    rows = {"GDAR": res["sets"][name]["rows"]["inner"]["GDAR"]}
    rows.update({k: r["ll"] for k, r in fits_of(res, name, "inner").items()})
    return rows


def kick_by_event(name, r):
    """job()'s kick totals split by event (target, go, touch): error from the truth, true size and noise alone, each a
    squared Sigma^-1 norm summed over that event's L kicks (report only)."""
    d = dict(np.load(DATA.format(s=name)))
    L, N = r["L"], d["X"].shape[2]
    tr = np.isin(d["fo"], FIT_FOLDS[r["split"]])
    des = make_design(d["keep"] & tr[:, None], d["ts"], r["w"], kick_indicators(d["ev"], L, d["ts"]), L)
    cnt = des.Ind.sum(0)
    Si = np.linalg.inv(d["Sigma_true"])
    out = []
    for q, ev in enumerate(("target", "go", "touch")):
        c = slice(q * L, (q + 1) * L)
        e, t = r["b"][c] - d["b_true"][c], d["b_true"][c]
        out.append((ev, float(np.einsum("cn,nm,cm->", e, Si, e)), float(np.einsum("cn,nm,cm->", t, Si, t)),
                    float(np.sum(N / cnt[c][cnt[c] > 0]))))
    return out


def outer_rows(res, name):
    B = res["sets"][name]
    rows = dict(B["rows"]["outer"])
    ch = res["choice"][name]
    for L in (3, 0):
        r = fits_of(res, name, "outer", L).get((ch["w"], ch["mu"]))
        if r is not None:
            rows[("B", L)] = r["ll"]
    if "s21_fits" in B["info"]:
        rows.update({("s21", k): v for k, v in B["info"]["s21_fits"].items()})
    return rows, scored_mask(B["info"]["outer"]["keep_sc"], rows)


def summarize(res):
    log("\n=== check 3 (MATH §15.10): the choice inside the training trials")
    for name in SETS:
        if name not in res.get("choice", {}):
            continue
        tab, mask = inner_table(res, name)
        ch = res["choice"][name]
        log(f"\n--- set {name}: ell_val less the inner GDAR's, nats/sample (SE over the fold 1 trials), on {int(mask.sum())} "
            f"fold 1 targets; largest vertex radius (* = 1 or more)")
        log("        " + "".join(f"{'mu ' + format(mu, 'g'):>26s}" for mu in MUS))
        for w in WINDOWS:
            log(f"  w {w:2d}  " + "".join(f"{tab[(w, mu)][0]:+.4f} ({tab[(w, mu)][1]:.4f}) {tab[(w, mu)][2]:.3f}"
                                         f"{'*' if tab[(w, mu)][2] >= 1 else ' '}".rjust(26) for mu in MUS))
        log(f"  chosen: w = {ch['w']}, mu = {ch['mu']:g}{' (FLAGGED: no pair has all vertices stable)' if ch['flagged'] else ''}; "
            f"{ch['n_stable']} of {len(tab)} pairs have all vertices stable")
        pick = (ch["w"], ch["mu"])
        top = max(tab, key=lambda k: tab[k][0])
        log(f"  best pair without the stability rule: w = {top[0]}, mu = {top[1]:g} "
            f"({'the chosen pair' if top == pick else 'NOT the chosen pair'})")
        rest = [k for k in tab if tab[k][2] < 1 and k != pick]
        if rest:
            nxt = max(rest, key=lambda k: tab[k][0])
            log(f"  chosen less the next best stable pair (w = {nxt[0]}, mu = {nxt[1]:g}), paired over the fold 1 trials: "
                f"{'{:+.4f} ({:.4f})'.format(*gain_rows(inner_rows(res, name), mask, pick, nxt))}")
        edge = [s for s, v, g in (("w", ch["w"], WINDOWS), ("mu", ch["mu"], MUS)) if v == max(g)]
        if edge:
            log(f"  chosen pair at the grid's largest {' and '.join(edge)}")
        rows, m0 = outer_rows(res, name)
        if ("B", 3) not in rows:
            continue
        log(f"  fold 0, gain over GDAR, nats/sample (SE over {len(rows['GDAR'])} test trials), {int(m0.sum())} targets:")
        names = ["truth", "fixed + kicks", ("start", ch["w"]), ("B", 3)] + ([("B", 0)] if ("B", 0) in rows else [])
        for k in names:
            lab = {("B", 3): f"B with kicks at the chosen pair", ("B", 0): "B without kicks at the chosen pair",
                   ("start", ch["w"]): f"start (§9.6 vertices, causal {ch['w']})"}.get(k, k)
            log(f"    {lab:42s} {'{:+.4f} ({:.4f})'.format(*gain_rows(rows, m0, k, 'GDAR'))}")
        log(f"    {'truth less B with kicks':42s} {'{:+.4f} ({:.4f})'.format(*gain_rows(rows, m0, 'truth', ('B', 3)))}")
        log(f"    {'B with kicks less fixed + kicks':42s} {'{:+.4f} ({:.4f})'.format(*gain_rows(rows, m0, ('B', 3), 'fixed + kicks'))}")
        log(f"    {'B with kicks less the start, same w':42s} {'{:+.4f} ({:.4f})'.format(*gain_rows(rows, m0, ('B', 3), ('start', ch['w'])))}")
        if ("B", 0) in rows:
            log(f"    {'B with kicks less B without kicks':42s} {'{:+.4f} ({:.4f})'.format(*gain_rows(rows, m0, ('B', 3), ('B', 0)))}")
        s21k = [k for k in rows if isinstance(k, tuple) and k[0] == "s21"]
        if s21k:
            best = max(s21k, key=lambda k: gain_rows(rows, m0, k, "GDAR")[0])
            same = ("s21", (ch["w"], ch["mu"]))
            log(f"    script 21's fit at the chosen pair       {'{:+.4f} ({:.4f})'.format(*gain_rows(rows, m0, same, 'GDAR'))}; "
                f"this rerun less script 21's: {'{:+.1e} ({:.1e})'.format(*gain_rows(rows, m0, ('B', 3), same))}")
            log(f"    script 21's best in hindsight: w = {best[1][0]}, mu = {best[1][1]:g}, "
                f"{'{:+.4f} ({:.4f})'.format(*gain_rows(rows, m0, best, 'GDAR'))}; the chosen less it: "
                f"{'{:+.4f} ({:.4f})'.format(*gain_rows(rows, m0, ('B', 3), best))}")
        r = fits_of(res, name, "outer", 3)[(ch["w"], ch["mu"])]
        log(f"    refit: {r['sweeps']} sweeps{'' if r['converged'] else ' (cap)'}, vertex radii "
            f"{' '.join(f'{x:.3f}' for x in r['rho'])}")
        if "rho_win" in r:
            rw, ws = r["rho_win"], r["wsize"]
            log(f"    training windows whose operator has spectral radius >= 1: {int((rw >= 1).sum())} of {len(rw)} "
                f"({np.average(rw >= 1, weights=ws):.2%} of the training targets); largest {rw.max():.3f}, median {np.median(rw):.3f}")
        if "err_fit" in r:
            log(f"    switch: training windows median |error| {np.median(np.abs(r['err_fit'])) * DT:.0f} ms, within w samples "
                f"in {np.mean(np.abs(r['err_fit']) <= ch['w']):.0%} of trials; test trials, causal weights, median error "
                f"{np.median(r['err_te']) * DT:+.0f} ms, median |error| {np.median(np.abs(r['err_te'])) * DT:.0f} ms")
            log(f"    true operators {r['sep']:.4f} nats/sample apart; distance of each to the fitted simplex "
                f"{r['rec'][0]:.4f}, {r['rec'][1]:.4f}; window operators' mean distance from the segment {r['off']:.4f}")
        if "dist_kick" in r:
            log(f"    operator distance from the truth, training windows holding a kick / rest: {r['dist_kick']:.4f} / "
                f"{r['dist_rest']:.4f} nats/sample")
        if "kick_err" in r:
            log(f"    kicks, squared Sigma^-1 norm summed over the 9 kicks: fitted {r['kick_size']:.2f}, error from the truth "
                f"{r['kick_err']:.2f}, true {r['kick_true']:.2f}, noise alone {r['kick_noise']:.2f}")
            per = kick_by_event(name, r)
            for ev, e, t, nz in per:
                log(f"      {ev:6s} ({r['L']} kicks): error {e:.2f}, true {t:.2f}, noise alone {nz:.2f}")
            log(f"      the three errors sum to {sum(p[1] for p in per):.2f}, the noise floors to {sum(p[3] for p in per):.2f}")
    fits = res["fits"]
    capped = [r for r in fits if not r["converged"]]
    last = [abs(r["J"][-2] - r["J"][-1]) / abs(r["J"][-1]) for r in capped]
    log(f"\nall {len(fits)} fits: largest relative rise of J_B over a block step {max(r['rise'] for r in fits):.1e}, largest "
        f"quadratic-form gap {max(r['quad_gap'] for r in fits):.1e}; {len(capped)} stopped at the {N_ITER}-sweep cap"
        + (f", last relative change {min(last):.1e} to {max(last):.1e} (tolerance {TOL:g})" if last else "")
        + f"; fit time {sum(r['time'] for r in fits):.0f} s in all")
    def fall50(r):
        """Fall of J_B over the last 50 sweeps, per training target (J_B / 2 is nats; MATH §15.10, sweep cap)."""
        Jv = np.asarray(r["J"])
        return (Jv[-51] - Jv[-1]) / (2 * r["n"]) if len(Jv) > 50 else np.nan

    f = [x for x in (fall50(r) for r in capped) if np.isfinite(x)]
    if f:
        log(f"  capped fits here: J_B fell by {min(f):.1e} to {max(f):.1e} nats per training target over "
            f"their last 50 sweeps")
    with open(s21.OUT, "rb") as fh:
        f21 = [x for x in (fall50(r) for r in pickle.load(fh)["fits"] if not r["converged"]) if np.isfinite(x)]
    if f21:
        log(f"  script 21's {len(f21)} capped fits (§15.9): {min(f21):.1e} to {max(f21):.1e} nats per "
            f"training target over their last 50 sweeps")
    inner = [r for r in fits if r["split"] == "inner"]
    high = sorted({r["mu"] for r in inner if r["rho"].max() >= 1})
    log(f"  inner fits with a vertex of spectral radius >= 1: {sum(r['rho'].max() >= 1 for r in inner)} of {len(inner)}"
        + (f", at mu in {{{', '.join(f'{m:g}' for m in high)}}}" if high else ""))


def plot(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [s for s in SETS if s in res.get("choice", {})]
    fig, ax = plt.subplots(2, len(names), figsize=(4.2 * len(names), 7.4), squeeze=False)
    for c, name in enumerate(names):
        tab, _ = inner_table(res, name)
        ch = res["choice"][name]
        M = np.array([[tab[(w, mu)][0] for mu in MUS] for w in WINDOWS])
        a = ax[0, c]
        im = a.imshow(M, cmap="viridis", aspect="auto")
        for i, w in enumerate(WINDOWS):
            for j, mu in enumerate(MUS):
                a.text(j, i, f"{M[i, j]:+.3f}", ha="center", va="center", fontsize=7,
                       color="w" if M[i, j] < M.mean() else "k")
                if tab[(w, mu)][2] >= 1:
                    a.plot([j - .45, j + .45], [i - .45, i + .45], "r-", lw=1.2)
                    a.plot([j - .45, j + .45], [i + .45, i - .45], "r-", lw=1.2)
        i, j = WINDOWS.index(ch["w"]), MUS.index(ch["mu"])
        a.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec="orange", lw=2.5))
        a.set_xticks(range(len(MUS)), [f"{m:g}" for m in MUS])
        a.set_yticks(range(len(WINDOWS)), [str(w) for w in WINDOWS])
        a.set_xlabel("mu")
        a.set_ylabel("w")
        a.set_title(f"set {name}: fold 1, ell_val less GDAR's\n(x = a vertex radius >= 1; box = chosen)", fontsize=9)
        fig.colorbar(im, ax=a, fraction=0.046)
        rows, m0 = outer_rows(res, name)
        a = ax[1, c]
        if ("B", 3) not in rows:
            a.axis("off")
            continue
        ks = ["truth", "fixed + kicks", ("start", ch["w"]), ("B", 3)]
        labs = ["truth", "fixed\n+ kicks", f"start\nw {ch['w']}", "B chosen"]
        s21k = [k for k in rows if isinstance(k, tuple) and k[0] == "s21"]
        if s21k:
            best = max(s21k, key=lambda k: gain_rows(rows, m0, k, "GDAR")[0])
            ks.append(best)
            labs.append(f"21 best\nw {best[1][0]} mu {best[1][1]:g}")
        if ("B", 0) in rows:
            ks.append(("B", 0))
            labs.append("B no\nkicks")
        g = [gain_rows(rows, m0, k, "GDAR") for k in ks]
        a.bar(range(len(ks)), [x[0] for x in g], yerr=[x[1] for x in g], color="0.6", ecolor="k", capsize=3)
        a.axhline(0, color="k", lw=0.6)
        a.set_xticks(range(len(ks)), labs, fontsize=7)
        a.set_ylabel("fold 0 gain over GDAR, nats/sample")
        a.set_title(f"set {name}: chosen w {ch['w']}, mu {ch['mu']:g}{' (flagged)' if ch['flagged'] else ''}", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG, dpi=150)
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
        res = dict(meta=dict(windows=WINDOWS, mus=MUS, quick=QUICK, n_iter=N_ITER, tol=TOL), sets={}, fits=[], choice={})
    D = s12.load(drop_bad=False)         # script 21's sets, on the event times of all 320 trials (MATH §15.10)
    if QUICK:
        D = {k: (v[:60] if k in ("X", "go", "touch", "ang") else v) for k, v in D.items()}
    for name in SETS:
        if name not in res["sets"] or not os.path.exists(DATA.format(s=name)):
            res["sets"][name] = prepare(name, D)
            save(res)
    done = {(r["set"], r["split"], r["L"], r["w"], r["mu"]) for r in res["fits"]}
    jobs = [(s, "inner", 3, w, mu, False) for w in WINDOWS for s in SETS for mu in MUS
            if (s, "inner", 3, w, mu) not in done]
    run_fits(res, jobs)
    for name in SETS:
        res["choice"][name] = choose(res, name)
        ch = res["choice"][name]
        log(f"set {name}: chosen w = {ch['w']}, mu = {ch['mu']:g}{' (flagged)' if ch['flagged'] else ''}")
    save(res)
    jobs = []
    for name in SETS:
        ch = res["choice"][name]
        for L in ((3, 0) if name in ("3a", "3b") else (3,)):
            if (name, "outer", L, ch["w"], ch["mu"]) not in done:
                jobs.append((name, "outer", L, ch["w"], ch["mu"], True))
    run_fits(res, jobs)
    summarize(res)
    plot(res)
    log(f"done, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
