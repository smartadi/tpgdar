r"""Old and new numbers of the reruns: 9 ms evoked kernels on all trials (old), 3 ms kernels and the bad-trial rule (new).

Reads the fits that scripts 13 and 14 saved before the change (their `_9ms` copies) and after it, and subtracts.  It fits nothing and
defines no new score: a gain is the one those scripts print, pooled over the folds' scored samples, with their fold SE.  11-12 is left
out while script 13's file still equals its old copy, that is until it has been rerun.

With the evoked response left in, old and new differ only by the dropped trials (and the folds, drawn after the drop).  With it removed
they also differ by the kernels.  11-11 lit drops no trial, so there the kernels are the only difference, and the numbers with the
response left in should be the same: the log checks that.

Run:  .venv\Scripts\python scripts/36_rerun_compare.py      (about 2 s)
Outputs:
  out/36_rerun_compare.log   per run: trials, scored samples in all and per bin, old and new; for the evoked response left in and
                             removed, the held-out gain over GDAR in nats per sample (fold SE) at rank 2, at rank 3 and for separate
                             fits per bin: old, new, new less old; the gain with the response removed less the gain with it left in,
                             old and new; the rank 3 gain less the separate fits' gain, old and new; at ranks 2 and 3 the bin nearest
                             to each vertex with the vertex's spectral radius, and whether a rotation with every vertex stable was
                             found.  Then the ranges over runs, and how the alternation ran: sweeps, the last change of the objective
                             J, and the sweeps at which J rose.
"""

from __future__ import annotations

import filecmp
import importlib
import os
import pickle
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
s13 = importlib.import_module("13_tp_vertices_ios")

LOG = os.path.join(ROOT, "out", "36_rerun_compare.log")
DAYS = os.path.join(ROOT, "cache", "14_days_overlap1_mask")
MAIN = os.path.join(ROOT, "cache", "13_vertices_H_2021-11-12_overlap1_mask")
VARIANTS = (("felix", "left in"), ("induced", "removed"))
MODELS = ((2, "rank 2"), (3, "rank 3"), (0, "separate"))      # 0: one fit per bin


def log(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(msg + "\n")


def read(path):
    with open(path + "_9ms.pkl", "rb") as a, open(path + ".pkl", "rb") as b:
        return pickle.load(a), pickle.load(b)


def by_fold(v, q):
    """Gain summed over the samples of each fold and bin, (folds, bins), as scripts 13 and 14 save it."""
    return v["per"] if q == 0 else v["full"][q]["gain"]


def gain(v, q):
    """The pooled gain and its fold SE, as script 13 prints them."""
    per_fold = by_fold(v, q).sum(1) / v["cnt"].sum(1)
    return by_fold(v, q).sum() / v["cnt"].sum(), per_fold.std(ddof=1) / np.sqrt(len(per_fold))


def samples(v):
    n = v["cnt"].sum(0)
    return (f"{int(n.sum()):,} scored samples, {int(n.min()):,} ({s13.bin_name(int(n.argmin()))}) to {int(n.max()):,} per bin, the "
            f"next smallest {int(np.sort(n)[1]):,}")


def vertices(v, q):
    p = v["full"][q]["poly"]
    each = ", ".join(f"{s13.bin_name(g)} {rho:.3f}" for g, rho in zip(p["index"], p["rho"]))
    return each + ("" if p["stable"] else "  (NO rotation with every vertex stable)")


def sweeps(v, q):
    """How the alternation of MATH §6 ran on all trials: J is saved at the start and after every sweep."""
    J = np.asarray(v["full"][q]["J"], float)
    d = np.diff(J) / abs(J[-1])
    return dict(n=len(d), last=abs(d[-1]), up=[int(i) + 1 for i in np.flatnonzero(d > 0)], rise=max(d.max(), 0.0), net=J[-1] < J[0])


def main():
    if os.path.exists(LOG):
        os.remove(LOG)
    old, new = read(DAYS)
    runs = {name: (old[name], new[name]) for name in old}
    if filecmp.cmp(MAIN + "_9ms.pkl", MAIN + ".pkl", shallow=False):
        log("11-12: script 13 has not been rerun (its file equals the old copy), left out")
    else:
        runs = {"11-12": read(MAIN), **runs}
    log("held-out gain over GDAR, nats per sample (fold SE); old: 9 ms kernels, all trials; new: 3 ms kernels, bad-trial rule")
    excess = {q: [] for q, _ in MODELS}
    for name, (a, b) in runs.items():
        log(f"\n{name}: trials {a.get('n_trials', 'not saved')} -> {b.get('n_trials', 'not saved')}")
        log("  " + " -> ".join(samples(s["felix"]) for s in (a, b)))
        for v, what in VARIANTS:
            for q, model in MODELS:
                (x, sx), (y, sy) = gain(a[v], q), gain(b[v], q)
                log(f"  {what:8s} {model:9s} {x:+.4f} ({sx:.4f}) -> {y:+.4f} ({sy:.4f}), change {y - x:+.4f}")
        for q, model in MODELS:
            pair = [gain(s["induced"], q)[0] - gain(s["felix"], q)[0] for s in (a, b)]
            excess[q].append(pair)
            log(f"  removed less left in, {model:9s} {pair[0]:+.4f} -> {pair[1]:+.4f}")
        for v, what in VARIANTS:
            pair = [gain(s[v], 3)[0] - gain(s[v], 0)[0] for s in (a, b)]
            log(f"  rank 3 less separate, {what:8s} {pair[0]:+.5f} -> {pair[1]:+.5f}")
        for v, what in VARIANTS:
            for q in (2, 3):
                log(f"  vertices {what:8s} rank {q}: {vertices(a[v], q)}\n{'':27s}-> {vertices(b[v], q)}")
        if a.get("n_trials") == b.get("n_trials"):
            diff = max(np.abs(by_fold(a["felix"], q) - by_fold(b["felix"], q)).max() for q, _ in MODELS)
            log(f"  no trial dropped: largest difference of any fold and bin with the response left in {diff:.1e} nats (summed over "
                "its samples)")
    log("\nover these runs, the gain with the response removed less the gain with it left in, smallest to largest:")
    for q, model in MODELS:
        e = np.array(excess[q])
        log(f"  {model:9s} old {e[:, 0].min():+.4f} to {e[:, 0].max():+.4f}, new {e[:, 1].min():+.4f} to {e[:, 1].max():+.4f}")
    fits = [(s[i][v]["full"][q]["poly"]["stable"], i) for s in runs.values() for i in (0, 1) for v, _ in VARIANTS for q in (2, 3)]
    log("  fits with a rotation whose vertices are all stable: " + ", ".join(
        f"{('old', 'new')[i]} {sum(ok for ok, j in fits if j == i)} of {sum(j == i for _, j in fits)}" for i in (0, 1)))
    log("\nthe alternation on all trials (MATH §6; it stops when J changes by 1e-7 of |J| or less, or after 40 sweeps):")
    for i, when in enumerate(("old", "new")):
        s = [sweeps(pair[i][v], q) for pair in runs.values() for v, _ in VARIANTS for q in (2, 3)]
        rose = [x for x in s if x["up"]]
        log(f"  {when}: {min(x['n'] for x in s)} to {max(x['n'] for x in s)} sweeps, last change at most {max(x['last'] for x in s):.1e} of "
            f"|J|; J rises in {len(rose)} of {len(s)} fits, at sweeps {sorted({k for x in rose for k in x['up']})} only, by "
            f"{min(x['rise'] for x in rose):.1e} to {max(x['rise'] for x in rose):.1e} of |J|; it ends below its starting value in "
            f"{sum(x['net'] for x in s)} of {len(s)}")


if __name__ == "__main__":
    main()
