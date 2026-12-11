r"""What script 24's run (MATH §15.11) has so far, read from its saved fits while it runs.

The report covers two things: the choice fits finished so far, and the test-fold rows that do not depend on the choice.
Nothing here fits or scores anything new. It reads the per-target log-likelihoods that script 24 saved, and averages
them with script 24's own helpers, as script 24's summary does: gain over GDAR on the scored targets, SE over trials,
paired.
The rows that do not depend on the choice (GDAR, the fixed network with kicks, the clock, the two-stage weights at every
w) were scored on all five test folds before the first fit started, so their numbers are final. The choice grid is
partial until all 100 choice fits are done; a cell's number does not change when the other cells are filled.

Run:  cp out/24_ios.pkl out/24_ios_snapshot.pkl      (in Git Bash: the run replaces 24_ios.pkl after every fit, and
      Windows refuses that while another program has the file open, so read a copy)
      .venv\Scripts\python scripts/24b_ios_progress.py [out/24_ios_snapshot.pkl]
Outputs:
  out/24b_progress.log  per test fold: ell_val less the inner GDAR's for each finished choice fit (SE over the validation
                        trials), its largest vertex radius and its sweeps. Then the test-fold rows that do not depend on
                        the choice, as gain over GDAR pooled over the five test folds, per fold and per phase.
  out/24b_progress.png  top: the choice grid of each test fold so far (blank = not fitted yet, x = a vertex radius >= 1);
                        bottom: pooled gains of those test-fold rows (bars, SE over trials), per fold as dots
"""

from __future__ import annotations

import importlib
import os
import pickle
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
s24 = importlib.import_module("24_binless_ios")
s12 = s24.s12

SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "out", "24_ios_snapshot.pkl")
LOG = os.path.join(ROOT, "out", "24b_progress.log")
FIG = os.path.join(ROOT, "out", "24b_progress.png")
NAMES = (["clock"] + [("two-stage", w) for w in s24.WINDOWS] + [("fixed + kicks", L) for L in s24.LS_FIXED])


def log(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(msg + "\n")


def base_test(res, f):
    """Fold f's test rows that do not depend on the choice, and the scored targets they all have (script 24's rule)."""
    F = res["folds"][f]
    rows = F["rows"]["outer"]
    mask = F["info"]["outer"]["score_mask"].copy()
    for v in rows.values():
        mask &= ~np.isnan(v)
    return rows, mask


def pooled_base(res, a, b, phase=None):
    """script 24's pooled(), on the rows that do not depend on the choice: mean of a - b over every scored target of
    the five test folds, SE over the test trials, per-fold means."""
    tot, cnt, per, per_fold = 0.0, 0, [], []
    for f in s24.TEST_FOLDS:
        rows, mask = base_test(res, f)
        if phase is not None:
            mask = mask & (res["folds"][f]["info"]["outer"]["phase_sc"] == phase)
        diff = rows[a] - rows[b]
        tot += float(diff[mask].sum())
        cnt += int(mask.sum())
        per += [float(diff[k][mask[k]].mean()) for k in range(len(diff)) if mask[k].any()]
        per_fold.append(float(diff[mask].mean()))
    per = np.array(per)
    return tot / cnt, float(per.std(ddof=1) / np.sqrt(len(per))), per_fold, cnt


def main():
    if os.path.exists(LOG):
        os.remove(LOG)
    with open(SRC, "rb") as fh:
        res = pickle.load(fh)
    inner = [r for r in res["fits"] if r["split"] == "inner"]
    log(f"script 24's run, from {os.path.relpath(SRC, ROOT)}: {len(inner)} of "
        f"{len(s24.TEST_FOLDS) * len(s24.WINDOWS) * len(s24.MUS)} choice fits done, "
        f"{len(res['fits']) - len(inner)} of {len(s24.TEST_FOLDS) * 4} refits")

    log("\n=== choice fits so far: ell_val on the validation fold less the inner GDAR's, nats/sample (SE over its trials); "
        "largest vertex radius (* = 1 or more); sweeps (c = stopped at the cap)")
    tabs = {}
    for f in s24.TEST_FOLDS:
        fits = s24.fits_of(res, f, "inner")
        if not fits:
            log(f"\n--- test fold {f}: no choice fit done yet")
            continue
        tab, mask = s24.inner_table(res, f)
        tabs[f] = tab
        log(f"\n--- test fold {f}: validation fold {s24.split_folds(f, 'inner')[1]}, {int(mask.sum())} targets")
        log("        " + "".join(f"{'mu ' + format(mu, 'g'):>30s}" for mu in s24.MUS))
        for w in s24.WINDOWS:
            cells = []
            for mu in s24.MUS:
                if (w, mu) in tab:
                    g, se, rho = tab[(w, mu)]
                    r = fits[(w, mu)]
                    cells.append(f"{g:+.4f} ({se:.4f}) {rho:.3f}{'*' if rho >= 1 else ' '} "
                                 f"{r['sweeps']:3d}{' ' if r['converged'] else 'c'}")
                else:
                    cells.append("not yet")
            log(f"  w {w:2d}  " + "".join(c.rjust(30) for c in cells))
        stable = [k for k in tab if tab[k][2] < 1]
        if stable:
            k = max(stable, key=lambda k: tab[k][0])
            log(f"  best so far among the pairs with all vertices stable: w = {k[0]}, mu = {k[1]:g} (partial grid, not the "
                f"choice)")

    n = sum(int(base_test(res, f)[1].sum()) for f in s24.TEST_FOLDS)
    n_tr = sum(len(res["folds"][f]["info"]["outer"]["sc"]) for f in s24.TEST_FOLDS)
    log(f"\n=== test folds 0 to 4 pooled, rows that do not depend on the choice (final): gain over GDAR, nats/sample, on "
        f"{n} scored targets of {n_tr} test trials (SE over trials; per-fold means after)")
    g = {k: pooled_base(res, k, "GDAR") for k in NAMES}
    for k in NAMES:
        log(f"  {s24.row_label(k):28s} {s24.fmt(g[k])}   " + " ".join(f"{x:+.4f}" for x in g[k][2]))
    log("  differences (paired over trials):")
    for a, b in ((("two-stage", 80), ("two-stage", 10)), (("two-stage", 40), "clock"), (("fixed + kicks", 3), ("fixed + kicks", 1)),
                 (("fixed + kicks", 10), ("fixed + kicks", 3))):
        d = pooled_base(res, a, b)
        log(f"    {s24.row_label(a) + ' less ' + s24.row_label(b):40s} {s24.fmt(d)}   " + " ".join(f"{x:+.4f}" for x in d[2]))
    log("  by phase (gain over GDAR): " + "  ".join(s12.PHASES))
    for k in NAMES:
        log(f"    {s24.row_label(k):26s} " + "  ".join(f"{pooled_base(res, k, 'GDAR', q)[0]:+.4f}" for q in range(4)))
    plot(res, tabs, g)


def plot(res, tabs, g):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nf = len(s24.TEST_FOLDS)
    fig = plt.figure(figsize=(3.3 * nf, 8.5))
    gs = fig.add_gridspec(2, nf, height_ratios=[1.0, 1.1])
    vals = [v[0] for t in tabs.values() for v in t.values()]
    lo, hi = (min(vals), max(vals)) if vals else (0, 1)
    for c, f in enumerate(s24.TEST_FOLDS):
        a = fig.add_subplot(gs[0, c])
        tab = tabs.get(f, {})
        M = np.array([[tab[(w, mu)][0] if (w, mu) in tab else np.nan for mu in s24.MUS] for w in s24.WINDOWS])
        im = a.imshow(np.ma.masked_invalid(M), cmap="viridis", aspect="auto", vmin=lo, vmax=hi)
        for i, w in enumerate(s24.WINDOWS):
            for j, mu in enumerate(s24.MUS):
                if (w, mu) in tab:
                    a.text(j, i, f"{M[i, j]:+.3f}", ha="center", va="center", fontsize=6,
                           color="w" if M[i, j] < (lo + hi) / 2 else "k")
                    if tab[(w, mu)][2] >= 1:
                        a.plot([j - .45, j + .45], [i - .45, i + .45], "r-", lw=1)
                        a.plot([j - .45, j + .45], [i + .45, i - .45], "r-", lw=1)
        a.set_xticks(range(len(s24.MUS)), [f"{m:g}" for m in s24.MUS], fontsize=7)
        a.set_yticks(range(len(s24.WINDOWS)), [str(w) for w in s24.WINDOWS])
        a.set_xlabel("mu")
        if c == 0:
            a.set_ylabel("w (targets of 3 ms)")
        a.set_title(f"test fold {f}: ell_val less GDAR's\non validation fold {s24.split_folds(f, 'inner')[1]}", fontsize=8)
    fig.colorbar(im, ax=fig.axes[:nf], fraction=0.02, pad=0.01)
    a = fig.add_subplot(gs[1, :])
    a.bar(range(len(NAMES)), [g[k][0] for k in NAMES], yerr=[g[k][1] for k in NAMES], color="0.6", ecolor="k", capsize=3)
    for x, k in enumerate(NAMES):
        a.plot([x] * len(g[k][2]), g[k][2], "k.", ms=4)
    a.axhline(0, color="k", lw=0.6)
    a.set_xticks(range(len(NAMES)), [s24.row_label(k).replace(", ", "\n") for k in NAMES], fontsize=8)
    a.set_ylabel("gain over GDAR, nats/sample")
    a.set_title("test folds 0 to 4 pooled, rows that do not depend on the choice (bars, SE over trials; dots per fold)",
                fontsize=9)
    fig.savefig(FIG, dpi=130, bbox_inches="tight")
    log(f"figure -> {FIG}")


if __name__ == "__main__":
    main()
