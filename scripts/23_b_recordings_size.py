r"""Size the run of model B on H 2021-11-12 (MATH §15.11): targets per split, scored targets, kick columns, and fit time
estimated from check 3's fits.  Counts only; nothing is fitted.

Math approved by Aditya 2026-12-11: "Approve" (gate block "fit model B to H 2021-11-12, choosing (w, mu) inside the
training folds of each of 5 test folds (MATH §15.11)").  Equations: MATH §15.11.

The design: five outer folds (script 18's folds).  For test fold f, (w, mu) is chosen on the folds other than f and
f + 1 mod 5 (fit) against fold f + 1 mod 5 (validation), as check 3 did for f = 0; then B is refitted on the four folds
other than f and scored on f.  Targets: the default sample set (a §2.3 bin) less the step mask (§1.1), as scripts 13
and 18.  A target is scored when it has a bin, is not masked, has at least max(w) targets before it on the grid, and the
smallest causal window holds an unmasked target (script 18's rule, test 3).  With max(w) = 40 this must give script
18's 153,212 scored targets (cache/18_run_overlap1_mask.log); the script asserts it.

Fit-time estimate: each planned fit gets the fit time per training target of check 3's fit at the same (w, mu) on the
inner split (w = 80 takes w = 40's), times its own training targets; refits take the slowest rate of the grid.  Given as
the median and the largest over check 3's four sets.  Wall-clock is fit time over check 3's ratio of fit time to wall
time (4 processes of 4 threads).  Real data may need more or fewer sweeps than the synthetic sets.

Run:  .venv\Scripts\python scripts/23_b_recordings_size.py
      (H 2021-11-12 from script 12's loader, read only; out/22_check3.pkl and out/22_check3.log from script 22)
Outputs:
  out/23_size.log   the counts per fold and in all, the kick columns' training targets, and the fit-time estimate
"""

from __future__ import annotations

import importlib
import os
import pickle
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
s12 = importlib.import_module("12_tp_vs_gdar_ios")
s12b = importlib.import_module("12b_tp_vs_gdar_robust")
s13 = importlib.import_module("13_tp_vertices_ios")
from gdar_tp.binless import event_samples, kick_indicators  # noqa: E402

WINDOWS = (10, 20, 40, 80)
MUS = (0.0, 1e-3, 1e-2, 1e-1, 1.0)
LS = (1, 3, 10)
NF = 5
OUTDIR = os.path.join(ROOT, "out")
LOG = os.path.join(OUTDIR, "23_size.log")


def log(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(msg + "\n")


def scored(keep_t, ok_t, wmax, wmin):
    """Script 18's test 3 rule: a bin and unmasked (keep), at least wmax targets before, an unmasked target in the
    smallest causal window (the wmin targets before)."""
    J = keep_t.shape[1]
    c = np.concatenate([np.zeros((len(ok_t), 1)), np.cumsum(ok_t, 1)], 1)
    jj = np.arange(J)
    n_min = c[:, jj] - c[:, np.clip(jj - wmin, 0, None)]
    return keep_t & (jj >= wmax)[None] & (n_min > 0)


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    if os.path.exists(LOG):
        os.remove(LOG)
    D = s12.load(drop_bad=False)         # sized before the bad-trial rule, on all 320 trials, as the assert below expects
    t = D["t"]
    n, T = len(D["go"]), len(t)
    lab = s13.warped_labels(D)
    bad = s13.step_mask(t)
    lab[:, bad] = -1
    ts = np.arange(s12b.K0 - 1, T - 1)
    keep = lab[:, ts + 1] >= 0
    ok = np.broadcast_to(~bad[ts + 1], keep.shape).astype(float)
    fo = s12.folds(D["ang"])
    phase = np.maximum(lab[:, ts + 1], 0) // s13.NSUB
    log(f"H 2021-11-12: {n} trials, {T} samples of 3 ms, {D['X'].shape[2]} channels; step mask drops {int(bad.sum())} of "
        f"{T} target times; {int(keep.sum())} targets with a bin, unmasked (the default sample set)")
    log(f"trials per fold: {' '.join(str(int((fo == f).sum())) for f in range(NF))}")

    tot = {40: 0, 80: 0}
    by_phase = {40: np.zeros(4, int), 80: np.zeros(4, int)}
    plan = []
    log("\nper test fold f (validation fold f + 1 mod 5): training targets of the inner fits and the refit, scored targets")
    for f in range(NF):
        v = (f + 1) % NF
        fit_in = ~np.isin(fo, (f, v))
        fit_out = fo != f
        n_in, n_out = int((keep & fit_in[:, None]).sum()), int((keep & fit_out[:, None]).sum())
        te, va = fo == f, fo == v
        sc = {W: scored(keep[te], ok[te], W, min(WINDOWS)) for W in (40, 80)}
        sv = {W: scored(keep[va], ok[va], W, min(WINDOWS)) for W in (40, 80)}
        for W in (40, 80):
            tot[W] += int(sc[W].sum())
            by_phase[W] += np.array([(sc[W] & (phase[te] == q)).sum() for q in range(4)])
        log(f"  f {f}: inner fit {n_in} targets on {int(fit_in.sum())} trials, validation fold {v} scores "
            f"{int(sv[80].sum())} (max w 80) / {int(sv[40].sum())} (max w 40); refit {n_out} targets on {int(fit_out.sum())} "
            f"trials; test fold scores {int(sc[80].sum())} (max w 80) / {int(sc[40].sum())} (max w 40)")
        plan += [("inner", n_in, w, mu) for w in WINDOWS for mu in MUS]
        plan += [("outer", n_out, None, None)] * (2 + len(LS) - 1)    # L = 3, L = 0, and L = 1, 10 at the chosen pair
    assert tot[40] == 153212, f"max w 40 should give script 18's 153212 scored targets, got {tot[40]}"
    log(f"scored test targets over the five folds: {tot[80]} with max w 80, {tot[40]} with max w 40 (script 18's 153212, "
        f"matched); lost to w = 80: {tot[40] - tot[80]}")
    log("  by phase, max w 80 / 40: " + "  ".join(f"{q} {a} / {b}" for q, a, b in zip(s12.PHASES, by_phase[80], by_phase[40])))
    first = {W: int(ts[W] + 1) for W in (40, 80)}
    log(f"  first scorable target: sample {first[80]} ({t[first[80]]:.0f} ms) with max w 80, sample {first[40]} "
        f"({t[first[40]]:.0f} ms) with max w 40; bins start at {t[np.argmax((lab >= 0).any(0))]:.0f} ms")

    ev = event_samples(t, np.stack([np.zeros(n), D["go"], D["touch"]], 1))
    log("\nkick columns: training targets (all 320 trials) that carry each kick, per event, for l = 0 .. L - 1")
    for L in LS:
        ind = kick_indicators(ev, L, ts)
        cnt = (ind & keep[..., None]).sum((0, 1))
        for q, name in enumerate(("target", "go", "touch")):
            log(f"  L {L:2d} {name:6s}: {' '.join(str(int(c)) for c in cnt[q * L:(q + 1) * L])}")

    with open(os.path.join(OUTDIR, "22_check3.pkl"), "rb") as fh:
        res = pickle.load(fh)
    rate = {}
    for r in res["fits"]:
        if r["split"] == "inner":
            rate.setdefault((r["w"], r["mu"]), []).append(r["time"] / r["n"])
    slow = max(np.max(v) for v in rate.values())
    est = {}
    for how, pick in (("median", np.median), ("largest", np.max)):
        s = 0.0
        for kind, n_t, w, mu in plan:
            s += n_t * (pick(rate[(min(w, 40), mu)]) if kind == "inner" else slow)
        est[how] = s
    fit_time = sum(r["time"] for r in res["fits"])
    with open(os.path.join(OUTDIR, "22_check3.log"), encoding="utf-8") as fh:
        wall = float(re.findall(r"^done, (\d+)s", fh.read(), re.M)[-1])
    ratio = fit_time / wall
    n_inner = sum(1 for p in plan if p[0] == "inner")
    log(f"\nfits planned: {n_inner} inner (5 folds x {len(WINDOWS)} w x {len(MUS)} mu) and {len(plan) - n_inner} refits "
        f"(5 folds x B with kicks L = 3, without kicks, L = 1, L = 10)")
    log(f"check 3: {fit_time:.0f} s of fit time in {wall:.0f} s, ratio {ratio:.2f}")
    log(f"estimated fit time: {est['median']:.0f} s (median rate over check 3's sets) to {est['largest']:.0f} s (largest); "
        f"wall-clock {est['median'] / ratio / 3600:.1f} to {est['largest'] / ratio / 3600:.1f} h at check 3's ratio")


if __name__ == "__main__":
    main()
