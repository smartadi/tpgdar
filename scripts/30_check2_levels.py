r"""Why model B's recovered weights level off short of 0 and 1 in the paper's Fig. 2a, and what its flat stretch near 0.45 is.

Fig. 2a (scripts/paper_figures.py) draws the weights of MATH §15.9's check 2: synthetic trials that switch once from the
true hold 2/4 operator (position 0) to the true move 2/4 operator (position 1), fitted by model B with w = 40 and mu = 0.1.
This script reads script 21's saved fits and compares them over the window w and the spread penalty mu.  It fits and scores
nothing.

Readouts, all from what script 21 saved:
  position   script 21's alpha of a window: where its operator lies along the line between the two true operators
  level      median position of the training windows that lie wholly before, or wholly after, their trial's switch
  vertex     position of a vertex, read from the windows that have all their weight on it (at least WHOLE)
  curve      Fig. 2a's solid line: at each lag from the switch, the median position over the training trials

Run:  .venv\Scripts\python scripts/30_check2_levels.py
Outputs:
  out/30_check2_levels.log        levels for every w and mu; for the fit of Fig. 2a its four vertices, where the windows
                                  that hold the switch sit, and the lags over which the curve is flat
  out/30_check2_levels.csv        one row per w and mu: number of windows and level, before and after the switch
  out/30_check2_levels.png, .pdf  a: the curve at w = 40 for each mu; b: positions of the windows that hold the switch, in
                                  the fit of Fig. 2a, with its vertices marked
"""

from __future__ import annotations

import csv
import importlib
import os
import pickle
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.argv = sys.argv[:1]                     # script 21 reads --quick from sys.argv at import
s21 = importlib.import_module("21_binless_synthetic")

FITS = os.path.join(ROOT, "cache", "21_binless_synthetic.pkl")
DATA = os.path.join(ROOT, "cache", "21_binless_check2.npz")
OUT = os.path.join(ROOT, "out", "30_check2_levels")
W_FIG, MU_FIG = 40, 0.1                     # the fit drawn in Fig. 2a
WHOLE = 0.999                               # a window whose weight on one vertex reaches this sits on that vertex
LAGS = np.arange(-66, 67)                   # samples from the switch, as in Fig. 2a (-198 to +198 ms)


def windows(d, w):
    """The training windows of size w: the design, and for each window whether it ends before its trial's switch, starts
    at or after it, or holds it."""
    des = s21.make_design(d["keep"] & d["train"][:, None], d["ts"], w)
    trial = des.trial[des.starts[:-1]]
    first, last = des.s[des.starts[:-1]], des.s[des.starts[1:] - 1]
    before, after = last < d["switch"][trial], first >= d["switch"][trial]
    return des, before, after, ~before & ~after


def curve(d, des, position):
    """Fig. 2a's solid line: the median position over the training trials at each lag from the switch."""
    at, lag = position[des.win], des.s - d["switch"][des.trial]
    return np.array([np.median(at[lag == q]) for q in LAGS])


def vertex_positions(fit):
    """Position of each vertex, and the number of windows it is read from; vertices in order of position."""
    pos, n = [], []
    for v in range(fit["lam"].shape[1]):
        on = fit["lam"][:, v] >= WHOLE
        n.append(int(on.sum()))
        pos.append(float(np.median(fit["alpha_w"][on])) if on.any() else np.nan)
    order = np.argsort(pos)
    return np.array(pos)[order], np.array(n)[order], order


def flat_run(med, lo, hi):
    """First and last lag (samples) of the unbroken run through the switch where the curve lies between lo and hi."""
    inside = (med >= lo) & (med <= hi)
    i = j = int(np.where(LAGS == 0)[0][0])
    if not inside[i]:
        return None
    while i > 0 and inside[i - 1]:
        i -= 1
    while j < len(LAGS) - 1 and inside[j + 1]:
        j += 1
    return LAGS[i], LAGS[j]


def figure(curves, held, pos):
    """a: the curves at w = 40; b: where the windows that hold the switch sit in the fit of Fig. 2a."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import steinmetzlab_style as sls

    sls.use("paper")
    W, H = 120.0, 58.0
    fig = sls.figure(W, H)
    a = fig.add_axes([17 / W, 12 / H, 58 / W, 40 / H])
    b = fig.add_axes([84 / W, 12 / H, 25 / W, 40 / H])
    indigo = sls.PAIR[0]
    t = LAGS * s21.DT
    for mu, med in curves.items():
        a.plot(t, med, color=indigo if mu == MU_FIG else "0.6", lw=1.5 if mu == MU_FIG else 1.0,
               zorder=3 if mu == MU_FIG else 2)
    level = {mu: med[-1] for mu, med in curves.items()}
    a.text(196, 1.03, "μ = 0, 0.001, 0.01", ha="right", va="bottom", color="0.45")
    a.text(196, level[MU_FIG] - 0.03, f"μ = {MU_FIG:g} (Fig. 2a)", ha="right", va="top", color=indigo)
    a.text(196, level[1.0] - 0.03, "μ = 1", ha="right", va="top", color="0.45")
    a.set_xlim(-200, 200)
    a.set_xticks([-200, 0, 200])
    a.set_xlabel("Time from the switch (ms)")
    a.set_ylabel("Position, hold (0) to move (1)")
    edges = np.linspace(0, 1, 41)
    b.hist(held, bins=edges, orientation="horizontal", color=indigo, lw=0)
    end = 20 * np.ceil(np.histogram(held, edges)[0].max() / 20) + 20     # room for the vertex marks right of the bars
    b.set_xlim(0, end)
    b.set_xticks([0, end / 2, end])
    b.set_xlabel("Windows holding\nthe switch (count)")
    for ax in (a, b):
        ax.set_ylim(0, 1.1)
        ax.set_yticks([0, 0.5, 1])
        sls.spines_to_ticks(ax, sides=("bottom",))      # the curves pass 1, so the y lines run on to 1.1
    b.set_yticklabels([])
    b.tick_params(axis="y", length=0)
    sls.reference_line(a, x=0)
    for p in pos:
        b.plot([end - 10], [p], marker="<", ms=4, mew=0, color="0.1")
    b.text(end, 0.95, "Vertices", ha="right", va="bottom")
    for x, s in ((1, "a"), (79, "b")):
        fig.text(x / W, 1 - 1 / H, s, fontweight="bold", fontsize=8, ha="left", va="top")
    issues = sls.check_figure(fig)
    paths = sls.save(fig, OUT)
    plt.close(fig)
    return issues, [os.path.relpath(str(p), ROOT) for p in paths]


def main():
    lines = []

    def log(*a):
        s = " ".join(str(x) for x in a)
        print(s)
        lines.append(s)

    with open(FITS, "rb") as fh:
        res = pickle.load(fh)
    fits = {(r["w"], r["mu"]): r for r in res["fits"] if r["check"] == 2 and r["L"] == 3}
    d = dict(np.load(DATA))
    log(f"check 2 (MATH 15.9), training trials {int(d['train'].sum())}; position 0 = true hold 2/4, 1 = true move 2/4")

    rows, curves = [], {}
    log("level before the switch / after it (median position of the windows wholly on that side):")
    for w in s21.WINDOWS:
        des, before, after, _ = windows(d, w)
        cells = []
        for mu in s21.MUS:
            p = fits[(w, mu)]["alpha_w"]
            lo, hi = float(np.median(p[before])), float(np.median(p[after]))
            rows.append(dict(w=w, mu=mu, n_before=int(before.sum()), level_before=round(lo, 4), n_after=int(after.sum()),
                             level_after=round(hi, 4)))
            cells.append(f"mu {mu:g}: {lo:.3f} / {hi:.3f}")
            if w == W_FIG:
                curves[mu] = curve(d, des, p)
        log(f"  w {w:2d} ({int(before.sum())} and {int(after.sum())} windows)  " + "   ".join(cells))

    fit = fits[(W_FIG, MU_FIG)]
    _, before, after, holds = windows(d, W_FIG)
    pos, n, order = vertex_positions(fit)
    log(f"\nthe fit of Fig. 2a (w = {W_FIG}, mu = {MU_FIG:g}); vertices by position, each read from the windows with at least "
        f"{WHOLE:g} of their weight on it:")
    log("  " + "   ".join(f"{p:.3f} ({k} windows)" for p, k in zip(pos, n)))
    log(f"  mean of the four positions {pos.mean():.3f}; the outer two stop short of their operators by {pos[0]:.3f} (hold) and "
        f"{1 - pos[-1]:.3f} (move)")
    lam, p = fit["lam"][:, order], fit["alpha_w"]
    for name, m in (("wholly before the switch", before), ("wholly after it", after), ("holding it", holds)):
        mid = lam[m][:, 1] + lam[m][:, 2] >= WHOLE
        log(f"  windows {name}: {int(m.sum())}; all weight on the hold-side vertex {np.mean(lam[m][:, 0] >= WHOLE):.1%}, on the "
            f"move-side vertex {np.mean(lam[m][:, 3] >= WHOLE):.1%}, on the middle two together {mid.mean():.1%} "
            f"({int(mid.sum())}; positions {p[m][mid].min() if mid.any() else np.nan:.3f} to "
            f"{p[m][mid].max() if mid.any() else np.nan:.3f})")
    log(f"  lowest and highest position of any training window: {p.min():.3f}, {p.max():.3f}")
    med = curves[MU_FIG]
    run = flat_run(med, pos[1] - 0.002, pos[2] + 0.002)
    if run:
        inside = (LAGS >= run[0]) & (LAGS <= run[1])
        log(f"  the curve is flat at the middle two vertices from {run[0] * s21.DT:+.0f} to {run[1] * s21.DT:+.0f} ms: "
            f"{med[inside].min():.3f} to {med[inside].max():.3f}")
    for mu, m in curves.items():
        log(f"  curve at mu {mu:g}, at -60, -30, 0, +30, +60 ms: "
            + " ".join(f"{m[LAGS == q][0]:.3f}" for q in (-20, -10, 0, 10, 20)))

    with open(OUT + ".csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    issues, paths = figure(curves, p[holds], pos)
    log(f"\nsls.check_figure: {len(issues)} issues")
    for i in issues:
        log("   ", i)
    log("saved", paths)
    with open(OUT + ".log", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
