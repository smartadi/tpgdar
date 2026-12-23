r"""Picture card for the null proposal (check 5, MATH §15.12): one page, one numbered section per quantity.

Made for the approval record (hub-math.md, picture card), in the Steinmetz lab style by hand (hub-figures.md): the
steinmetzlab_style package is not installed in this repo's environment, so the palette, font and spine rules are set
here.  Real examples: H 2021-11-12 from script 12's loader, and script 20's null data (cache/20_null_H_2021-11-12.npz,
built 2026-11-23 under MATH §8.7, where every size is 1).  Section 3's sizes are a sketch, since the per-event sizes
are not computed before approval.  Section 5's recordings value is read from out/24_ios.log (MATH §15.11).
The example channel is the one with the largest wave variance; the example trial is the median trial of the wave's
energy on that channel.

Run:  .venv\Scripts\python scripts/card_25_null.py
Outputs:
  out/card_25_null.png   the card: 1 y, the fixed network, on the example trial; 2 m, that trial's evoked wave, with
                         the three event windows; 3 alpha, one size per event and trial (sketch: the wave at 0.5, 1
                         and 1.5 times); 4 a null trial next
                         to the recorded trial; 5 G, the recordings' gain of B over the fixed network and the null's
                         slot
  out/card_25_null.pdf   the same, vector
  (the example's choice and the numbers on the card are also printed)
"""

from __future__ import annotations

import importlib
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
s12 = importlib.import_module("12_tp_vs_gdar_ios")
NULL20 = os.path.join(ROOT, "cache", "20_null_H_2021-11-12.npz")
LOG24 = os.path.join(ROOT, "out", "24_ios.log")
OUT = os.path.join(ROOT, "out", "card_25_null")

# lab palette (steinmetzlab_style.colors, 0.2.0): indigo and ochre for the two data sets, teal for the wave, gray context
INDIGO, OCHRE, TEAL, GRAY = "#2E3A87", "#D08C2E", "#2C8C7C", "#BDBDBD"
FS_T, FS_EQ, FS_TX, FS_AX = 14, 13, 11.5, 11
W_IN, H_IN = 8.0, 17.5

plt.rcParams.update({
    "font.family": "Arial", "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold", "axes.linewidth": 1.0, "xtick.major.width": 1.0, "ytick.major.width": 1.0,
    "xtick.direction": "in", "ytick.direction": "in", "axes.spines.top": False, "axes.spines.right": False,
    "font.size": FS_AX, "xtick.labelsize": FS_AX, "ytick.labelsize": FS_AX, "axes.labelsize": FS_AX,
    "pdf.fonttype": 42,
})


class Cursor:
    """Lays out the card top to bottom in figure fractions, with fixed heights per element (inches)."""

    def __init__(self, fig):
        self.fig, self.y = fig, 1.0 - 0.3 / H_IN

    def step(self, inches):
        self.y -= inches / H_IN
        return self.y

    def text(self, s, inches, x=0.05, **kw):
        self.fig.text(x, self.y, s, va="top", **kw)
        self.step(inches)

    def plot_rect(self, inches, below):
        top = self.y
        self.step(inches)
        bottom = self.y
        self.step(below)
        return bottom, top - bottom


def section(cur, n, title, plot_in, eqs, words, below=0.25):
    """Title, a plot area, then the equations and the plain lines; returns the plot area's (bottom, height)."""
    cur.step(0.12)
    cur.text(f"{n}  {title}", 0.4, fontsize=FS_T, weight="bold")
    rect = cur.plot_rect(plot_in, below)
    for s in eqs:
        cur.text(s, 0.53, x=0.5, ha="center", fontsize=FS_EQ)
    for line in words:
        cur.text(line, 0.26, fontsize=FS_TX)
    return rect


def trace_axes(fig, b, h):
    ax = fig.add_axes((0.08, b, 0.86, h))
    ax.axis("off")
    return ax


def scalebar(ax, x0, y0, dx, dy, xlab, ylab):
    """L-shaped bar: dx ms along time, dy uV up, labels a fixed distance from the strokes."""
    ax.plot([x0, x0 + dx], [y0, y0], color="k", lw=1.2, clip_on=False, solid_capstyle="butt")
    ax.plot([x0, x0], [y0, y0 + dy], color="k", lw=1.2, clip_on=False, solid_capstyle="butt")
    ax.annotate(xlab, (x0 + dx / 2, y0), xytext=(0, -3), textcoords="offset points", ha="center", va="top",
                fontsize=FS_AX)
    ax.annotate(ylab, (x0, y0 + dy / 2), xytext=(-3, 0), textcoords="offset points", ha="right", va="center",
                fontsize=FS_AX)


def events(ax, ev, top):
    """Thin gray lines at target onset, go and touch, named at the top."""
    for name, x in ev:
        ax.plot([x, x], [ax.get_ylim()[0], top], color=GRAY, lw=0.8, zorder=0)
        ax.text(x, top, name, ha="center", va="bottom", fontsize=FS_AX, color="0.35")


def recordings_gain():
    """The primary row of script 24's last summary: B with kicks (L = 3) less the fixed network with kicks (L = 3)."""
    pat = re.compile(r"B with kicks, L = 3 less fixed \+ kicks, L = 3\s+([+-]\d+\.\d+) \((\d+\.\d+)\).*\(primary\)")
    with open(LOG24, encoding="utf-8") as fh:
        hits = [pat.search(line) for line in fh]
    hits = [h for h in hits if h]
    return float(hits[-1].group(1)), float(hits[-1].group(2))


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    D = s12.load(drop_bad=False)                # the card was approved on all 320 trials, before the bad-trial rule
    X, t, go, touch = D["X"], D["t"], D["go"], D["touch"]
    nd = np.load(NULL20)
    xw, y = nd["X_wave"], nd["X_nowave"]
    assert xw.shape == X.shape, "script 20's null data are from other trials than the card's"
    m = xw - y                                  # the centred wave of every trial (script 20: both sets centred)
    c = int(np.argmax((m ** 2).mean((0, 1))))
    e = (m[:, :, c] ** 2).sum(1)
    n = int(np.argsort(e)[len(e) // 2])
    print(f"example: channel index {c} (channel {D['ch'][c]}), largest wave variance "
          f"{(m[:, :, c] ** 2).mean():.2f} uV^2; trial {n}, median of {len(e)} trials in wave energy; "
          f"go {go[n]:.0f} ms, touch {touch[n]:.0f} ms")
    g_rec, se_rec = recordings_gain()
    print(f"recordings, B with kicks (L = 3) less fixed + kicks (L = 3): {g_rec:+.4f} ({se_rec:.4f})")

    ev = [("target", 0.0), ("go", float(go[n])), ("touch", float(touch[n]))]
    tlo, thi = float(t[0]), float(t[-1])
    lim = np.abs(np.r_[X[n, :, c], xw[n, :, c]]).max() * 1.05

    fig = plt.figure(figsize=(W_IN, H_IN))
    cur = Cursor(fig)
    cur.text("Check 5: B on a null with a fixed network and a wave of changing size", 0.36, fontsize=16,
             weight="bold")
    cur.text(f"MATH §15.12 · proposed 2026-12-13 · H 2021-11-12, trial {n}, channel {D['ch'][c]}", 0.2,
             fontsize=10.5, color="0.35")

    # 1. y: the fixed network
    b, h = section(cur, 1, "y: the fixed network, driven by noise", 1.25,
                   [r"$y_n(k+1)=\sum_{j=0}^{15}\hat A_j\,y_n(k-j)+e_n(k),\quad e_n(k)\sim\mathcal{N}(0,\hat\Sigma)$"],
                   ["Script 20's network: GDAR fitted once to all 320 trials with the evoked response removed,",
                    "then run with Gaussian noise. It is the same system on every trial."])
    ax = trace_axes(fig, b, h)
    ax.plot(t, y[n, :, c], color=OCHRE, lw=1.0)
    ax.set_xlim(tlo, thi)
    ax.set_ylim(-lim, lim)
    events(ax, ev, lim * 0.9)
    scalebar(ax, tlo, -lim, 200, 50, "200 ms", "50 µV")

    # 2. m: the trial's evoked wave and the three event windows
    b, h = section(cur, 2, "m: this trial's evoked wave, in three parts", 1.55,
                   [r"$m_{n,q}=Z_{n,q}\,\hat\beta_q,\qquad \sum_q m_{n,q}=m_n,\qquad q\in$ {target, go, touch}"],
                   ["§3's kernels placed at this trial's go, touch and reach direction. Shown: the sum. Bars: where",
                    "each event's part can be nonzero. The proposal keeps the three parts apart."])
    ax = trace_axes(fig, b, h)
    wl = np.abs(m[n, :, c]).max() * 1.1
    ax.plot(t, m[n, :, c], color=TEAL, lw=1.4)
    win = [("target", -500, 1500), ("go", go[n] - 300, go[n] + 800), ("touch", touch[n] - 400, touch[n] + 600)]
    for i, (name, lo, hi) in enumerate(win):
        yb = -1.45 * wl - (i + 1) * 0.28 * wl
        ax.plot([max(lo, tlo), min(hi, thi)], [yb, yb], color=GRAY, lw=4, solid_capstyle="butt")
        ax.text(max(lo, tlo) - 15, yb, name, ha="right", va="center", fontsize=FS_AX, color="0.35")
    ax.set_xlim(tlo, thi)
    ax.set_ylim(-1.45 * wl - 0.95 * wl, wl)
    events(ax, ev, wl * 0.85)
    scalebar(ax, thi - 200, -1.0 * wl, 200, 20, "200 ms", "20 µV")

    # 3. alpha: one size per event and trial (sketch)
    b, h = section(cur, 3, "α: one size for each event on each trial", 1.25,
                   [r"$\alpha_n=\mathrm{arg\,min}_{\alpha}\ \sum_{k\in S}\ \|\,x_n(k)-\sum_q\alpha_q\,\bar m_{n,q}(k)\,\|^2$"],
                   ["Least squares on the recorded trial, outside the step windows (S). Sketch: the wave as fitted",
                    "(teal) and at 0.5 and 1.5 times (gray). The proposal sizes each of the three parts on every trial."])
    ax = trace_axes(fig, b, h)
    for a, lw, col in ((0.5, 1.0, GRAY), (1.5, 1.0, GRAY), (1.0, 1.4, TEAL)):
        ax.plot(t, a * m[n, :, c], color=col, lw=lw)
    ax.set_xlim(tlo, thi)
    ax.set_ylim(-1.6 * wl, 1.6 * wl)
    events(ax, ev, 1.45 * wl)
    scalebar(ax, tlo, -1.6 * wl, 200, 20, "200 ms", "20 µV")

    # 4. a null trial next to the recorded trial
    b, h = section(cur, 4, "x̃: a null trial next to the recorded trial", 1.9,
                   [r"$\tilde x_n(k)=y_n(k)+\sum_q\alpha_{n,q}\,m_{n,q}(k)$,  then centred per channel"],
                   ["Shown with every α = 1 (script 20's data). The run uses the fitted sizes, then script 24",
                    "exactly as on the recordings: same folds, choice of w and μ, refits and scoring."])
    ax = trace_axes(fig, b, h)
    off = 2.5 * lim
    ax.plot(t, X[n, :, c] + off, color=INDIGO, lw=1.0)
    ax.plot(t, xw[n, :, c], color=OCHRE, lw=1.0)
    ax.text(tlo, off + lim * 0.95, "Recorded", ha="left", va="bottom", fontsize=FS_AX, color=INDIGO)
    ax.text(tlo, lim * 1.05, "Null, every α = 1", ha="left", va="bottom", fontsize=FS_AX, color=OCHRE)
    ax.set_xlim(tlo, thi)
    ax.set_ylim(-lim, off + lim * 1.3)
    events(ax, ev, off + lim * 1.1)
    scalebar(ax, thi - 200, -lim, 200, 50, "200 ms", "50 µV")

    # 5. G: what the run compares
    b, h = section(cur, 5, "G: the gain of B over the fixed network, recordings and null", 1.0,
                   [r"$\Delta=G_{\mathrm{rec}}-G_{\mathrm{null}},\qquad \mathrm{SE}_\Delta="
                    r"\sqrt{\mathrm{SE}_{\mathrm{rec}}^2+\mathrm{SE}_{\mathrm{null}}^2}$"],
                   ["Δ within about 2 SE: the wave and its sizes give B's gain. Δ well above: the recordings hold",
                    "something the null lacks, a network that changes or one of §15.12's other candidates."],
                   below=0.62)
    ax = fig.add_axes((0.24, b, 0.66, h))
    ax.errorbar([g_rec], [1], xerr=[se_rec], fmt="o", color=INDIGO, ms=7, capsize=0, lw=1.4)
    ax.text(g_rec, 1.32, f"{g_rec:+.4f} (SE {se_rec:.4f}, 320 trials)", ha="center", va="bottom",
            fontsize=FS_AX, color=INDIGO)
    ax.text(0.01, 0, "to be measured", ha="left", va="center", fontsize=FS_AX, color=OCHRE)
    ax.set_xlim(0, 0.4)
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4])
    ax.set_ylim(-0.4, 1.6)
    ax.set_yticks([0, 1], ["Null", "Recordings"])
    ax.spines["left"].set_bounds(0, 1)
    ax.spines["bottom"].set_bounds(0, 0.4)
    ax.set_xlabel("B less fixed network with kicks, L = 3 (nats/sample)")
    for lab, col in zip(ax.get_yticklabels(), (OCHRE, INDIGO)):
        lab.set_color(col)

    fig.savefig(OUT + ".png", dpi=200, facecolor="white")
    fig.savefig(OUT + ".pdf", facecolor="white")
    print(f"wrote {OUT}.png and .pdf; cursor ended at {cur.y * H_IN:.2f} in from the bottom")


if __name__ == "__main__":
    main()
