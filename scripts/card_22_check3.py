r"""Picture card for the check 3 method decision (MATH §15.10): one page, one numbered section per quantity.

Made for the approval record (hub-math.md, picture card).  The real examples come from script 21's saved fits and data
(MATH §15.9) and from script 18's folds of H 2021-11-12; the timelines of section 2 are a sketch.

Run:  .venv\Scripts\python scripts/card_22_check3.py
Outputs:
  out/card_22_check3.png   the card: 1 the two settings w and mu, with §15.9's held-out gain against mu at w = 40;
                           2 the four synthetic sets (sketch); 3 the split, with the trials and targets of each fold;
                           4 the validation score with causal weights, on a set 2 trace; 5 the stability rule, with
                           §15.9's largest vertex radius for every (w, mu)
  (the numbers drawn on the card are also printed)
"""

from __future__ import annotations

import importlib
import os
import pickle
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
s12 = importlib.import_module("12_tp_vs_gdar_ios")
s21 = importlib.import_module("21_binless_synthetic")
OUT = os.path.join(ROOT, "out", "card_22_check3.png")
FS_T, FS_EQ, FS_TX = 15, 13, 12
W_IN, H_IN = 8.0, 20.6                       # figure size, inches


class Cursor:
    """Lays out the card top to bottom in figure fractions, with fixed heights per element (inches)."""

    def __init__(self, fig):
        self.fig, self.y = fig, 1.0 - 0.25 / H_IN

    def step(self, inches):
        self.y -= inches / H_IN
        return self.y

    def text(self, s, inches, x=0.04, **kw):
        self.fig.text(x, self.y, s, va="top", **kw)
        self.step(inches)

    def plot_rect(self, inches, below=0.55):
        """A plot area ``inches`` tall, then room for its x label; returns (bottom, height) in figure fractions."""
        top = self.y
        self.step(inches)
        bottom = self.y
        self.step(below)
        return bottom, top - bottom


def section(cur, n, title, plot_in, eqs, words, below=0.55, pad=0.0):
    """Title, a plot area (``pad`` inches below the title, for plot titles), then the equations and the plain lines;
    returns the plot area's (bottom, height).  ``eqs`` items are a string, or (string, fontsize, inches)."""
    cur.step(0.15)
    cur.text(f"{n}  {title}", 0.42 + pad, fontsize=FS_T, weight="bold")
    rect = cur.plot_rect(plot_in, below)
    for e in eqs:
        s, fs, gap = (e, FS_EQ, 0.45) if isinstance(e, str) else e
        cur.text(s, gap, x=0.5, ha="center", fontsize=fs)
    for line in words:
        cur.text(line, 0.27, fontsize=FS_TX)
    return rect


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(s21.OUT, "rb") as fh:
        res = pickle.load(fh)
    d2 = dict(np.load(s21.DATA.format(check=2)))
    D = s12.load(drop_bad=False)         # script 21's sets have the event times of all 320 trials
    fo = s12.folds(D["ang"])
    keep = d2["keep"]
    J = keep.shape[1]
    mus = s21.MUS

    fig = plt.figure(figsize=(W_IN, H_IN))
    cur = Cursor(fig)
    cur.text("Check 3: choose B's w and mu inside the training trials", 0.36, fontsize=17, weight="bold")
    cur.text("MATH §15.10 · proposed 2026-12-07 · real examples from script 21 (MATH §15.9)", 0.2, fontsize=11,
             color="0.35")

    # 1. the two settings, and why they must be chosen: §15.9's held-out gain against mu at w = 40
    b, h = section(cur, 1, "Two settings: the window w and the spread penalty mu", 1.9,
                   [r"$x_i(k+1)=\sum_v \lambda_{ikv}\,\Theta(\psi_v)\,z_i(k)+\kappa_i(k)+e$",
                    r"$J_B + \mu\, n \sum_v \|\psi_v-\bar\psi\|^2_{\bar H}$,   $\lambda_{ik}$ fixed in a window of $w$ targets"],
                   ["w: how fast the network may change. mu: how far apart the 4 vertices may sit.",
                    "In §15.9 the best mu differed between the two truths (gold stars)."], pad=0.25)
    for c, check in enumerate((1, 2)):
        rows, mask, _ = s21.scored(res, check)
        g = np.array([s21.gain(rows, mask, ("B", 3, 40, mu)) for mu in mus])
        ax = fig.add_axes((0.13 + c * 0.47, b, 0.35, h))
        ax.errorbar(range(len(mus)), g[:, 0], yerr=g[:, 1], marker="o", color=("C0", "C1")[c], capsize=3)
        best = int(np.argmax(g[:, 0]))
        ax.plot(best, g[best, 0], "*", ms=16, color="gold", mec="k")
        ax.set_xticks(range(len(mus)), [f"{m:g}" for m in mus])
        ax.set_xlabel("mu (w = 40)")
        if c == 0:
            ax.set_ylabel("fold 0 gain\nover GDAR")
        ax.set_title(("check 1: never changes", "check 2: one switch")[c], fontsize=11)
        print(f"card 1: check {check} gain at w = 40 by mu:", " ".join(f"{x:+.4f}" for x in g[:, 0]),
              f"best mu {mus[best]:g}")

    # 2. the four sets (sketch)
    b, h = section(cur, 2, "Four synthetic sets with a known truth", 1.7,
                   [r"$x_i(k+1)=\Theta_{s_i(k)}\,z_i(k)+\kappa_i(k)+e,\quad b_{q,\ell}\sim\mathcal{N}(0,\,4\Sigma)$"],
                   ["Blue: network A (hold 2/4). Red: B (move 2/4). Grey: one network. Black: kicks.",
                    "Set 3b switches at go, so a network change and an input start together."])
    ax = fig.add_axes((0.13, b, 0.60, h))
    sets = [("1", None, True, "one network\n+ kicks"), ("2", 650, False, "random switch"),
            ("3a", 150, True, "random switch\n+ kicks"), ("3b", 400, True, "switch at go\n+ kicks")]
    for i, (nm, sw, kicks, lab) in enumerate(sets):
        y = len(sets) - 1 - i
        if sw is None:
            ax.barh(y, 2000, left=-500, height=0.5, color="0.75")
        else:
            ax.barh(y, sw + 500, left=-500, height=0.5, color="C0")
            ax.barh(y, 1500 - sw, left=sw, height=0.5, color="C3")
        if kicks:
            for t in (0, 400, 800):
                ax.plot([t, t + 9], [y + 0.33, y + 0.33], "k", lw=5)
        ax.text(-540, y, f"set {nm}", ha="right", va="center", fontsize=11)
        ax.text(1540, y, lab, ha="left", va="center", fontsize=10)
    for t, nm in ((0, "target"), (400, "go"), (800, "touch")):
        ax.axvline(t, color="k", lw=0.5, ls=":")
        ax.text(t, len(sets) - 0.3, nm, ha="center", fontsize=10)
    ax.set_xlim(-500, 1500)
    ax.set_ylim(-0.5, len(sets) - 0.05)
    ax.set_yticks([])
    ax.set_xlabel("ms from target on (sketch)")
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)

    # 3. the split
    trials = [int((fo == f).sum()) for f in range(s12.NFOLD)]
    targets = [int(keep[fo == f].sum()) for f in range(s12.NFOLD)]
    scored = [int(keep[fo == f][:, max(s21.WINDOWS):].sum()) for f in range(s12.NFOLD)]
    print("card 3: trials per fold", trials, "targets per fold", targets, "scored targets (>= 40 before)", scored)
    b, h = section(cur, 3, "The split: choose without the test fold", 0.8,
                   [r"fit on folds 2-4 $\rightarrow$ score on fold 1 $\rightarrow$ refit on 1-4 $\rightarrow$ test on fold 0"],
                   [f"Fit: {sum(targets[2:])} targets. Choose: {scored[1]} scored targets. Test: {scored[0]}.",
                    "Every input of the choice (start, Sigma, kicks) comes from folds 2-4 alone."], below=0.15)
    ax = fig.add_axes((0.08, b, 0.84, h))
    left = 0
    cols = {0: ("0.35", "fold 0\ntest"), 1: ("C2", "fold 1\nchoose"), 2: ("C0", "fold 2\nfit"), 3: ("C0", "fold 3\nfit"),
            4: ("C0", "fold 4\nfit")}
    for f in range(s12.NFOLD):
        ax.barh(0, trials[f], left=left, color=cols[f][0], ec="w", height=0.8)
        ax.text(left + trials[f] / 2, 0, f"{cols[f][1]}\n{trials[f]} trials", ha="center", va="center", color="w",
                fontsize=10)
        left += trials[f]
    ax.set_xlim(0, left)
    ax.axis("off")

    # 4. the validation score, on a set 2 trace
    b, h = section(cur, 4, "Validation score with causal weights", 1.5,
                   [(r"$\ell_{val}(w,\mu)=\frac{1}{|\mathcal{V}|}\sum_{\mathcal{V}}\log\mathcal{N}\left(x_i(k+1)-\hat\kappa_i(k)"
                     r"-\sum_v\hat\lambda^c_{ikv}\Theta(\hat\psi_v)z_i(k);\ 0,\Sigma_s\right)$", 12, 0.5),
                    (r"$\hat\lambda^c_{ik}=\arg\min_{\lambda\in\Delta_V}\sum_{k'=k-w}^{k-1}\|x_i(k'+1)-\hat\kappa_i(k')"
                     r"-\sum_v\lambda_v\Theta(\hat\psi_v)z_i(k')\|^2_{\hat\Sigma^{-1}}$", 12, 0.62)],
                   ["The weights for target k come only from the w targets before it.",
                    "Every (w, mu) is scored this way on fold 1; higher is better."])
    ax = fig.add_axes((0.08, b, 0.84, h))
    i = int(np.where(fo == 1)[0][0])
    t = d2["t"]
    x = d2["X"][i, :, 0]
    w, k = 40, int(np.searchsorted(t, 600.0))
    ax.plot(t, x, color="0.4", lw=0.8)
    ax.axvspan(t[k - w + 1], t[k], color="C2", alpha=0.3)
    ax.plot(t[k + 1], x[k + 1], "o", color="C3", ms=8)
    ax.annotate("x(k+1)", (t[k + 1], x[k + 1]), xytext=(18, -4), textcoords="offset points", fontsize=11, color="C3")
    ax.text(t[k - w + 1] - 15, x.max(), f"w = {w} targets", ha="right", va="top", fontsize=11, color="C2")
    ax.set_xlim(t[0], t[-1])
    ax.set_xlabel(f"ms from target on (set 2, a fold 1 trial, one channel)")
    ax.set_yticks([])
    print(f"card 4: trace of set 2 trial {i} channel 1; window ends at {t[k]:.0f} ms; {J} targets per trial")

    # 5. the stability rule, with §15.9's largest vertex radius
    b, h = section(cur, 5, "Only settings whose 4 vertices are all stable", 1.7,
                   [r"$(\hat w,\hat\mu)=\arg\max_{(w,\mu)\in\mathcal{G}_s}\ \ell_{val}(w,\mu),\quad"
                    r"\mathcal{G}_s=\{(w,\mu):\ \max_v\ \rho(\Theta(\hat\psi_v))<1\}$"],
                   ["rho: spectral radius. Red cells (radius >= 1) could not be chosen.",
                    "If none qualifies, the least unstable is kept and flagged (as §9.6 does).",
                    "B is then refitted at the chosen pair on folds 1-4 and tested once on fold 0."], pad=0.25)
    for c, check in enumerate((1, 2)):
        fits = {(f["w"], f["mu"]): f for f in res["fits"] if f["check"] == check and f["L"] == 3}
        M = np.array([[fits[(w_, mu)]["rho"].max() for mu in mus] for w_ in s21.WINDOWS])
        ax = fig.add_axes((0.10 + c * 0.47, b, 0.38, h))
        ax.imshow(M >= 1, cmap="Reds", vmin=0, vmax=2, aspect="auto")
        for a_ in range(M.shape[0]):
            for b_ in range(M.shape[1]):
                ax.text(b_, a_, f"{M[a_, b_]:.3f}", ha="center", va="center", fontsize=9,
                        weight="bold" if M[a_, b_] >= 1 else "normal")
        ax.set_xticks(range(len(mus)), [f"{m:g}" for m in mus])
        ax.set_yticks(range(len(s21.WINDOWS)), [str(w_) for w_ in s21.WINDOWS])
        ax.set_xlabel("mu")
        if c == 0:
            ax.set_ylabel("w")
        ax.set_title(f"§15.9 check {check}: largest vertex radius", fontsize=11)
        print(f"card 5: check {check} largest vertex radius (rows w, cols mu):\n{np.round(M, 3)}")
    print(f"card layout ends at {cur.y:.3f} of the figure height")
    fig.savefig(OUT, dpi=150)
    print(f"card -> {OUT}")


if __name__ == "__main__":
    main()
