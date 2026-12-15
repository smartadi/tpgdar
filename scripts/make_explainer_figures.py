r"""Real-data figure for the model B explainer page (docs/explainers/model-b-1112.html): a recorded trial of H 2021-11-12
next to the same trial of the MATH §15.12 null, and the mean over all 320 trials of each.

Nothing is fitted or scored here.  The recordings come from script 12's `load` (the lab cache, read only: decimated to
3 ms, 22 channels, each trial mean-centred per channel, MATH D2).  The null trials are `X` of out/25_null.npz (script 25),
built for the same 320 trials in the same order, so trial n of one is trial n of the other.

Which trial and channel (fixed rules, chosen before looking at the traces):
  channel: the one whose trial-mean recording has the largest range over the segment, so the evoked wave is easy to see;
  trial:   the trial whose go time is the median of the 320 (the first such trial if several tie).
Both are printed.

Run:  .venv\Scripts\python scripts/make_explainer_figures.py
      (needs out/25_null.npz from scripts/25_null_scaled.py and read access to the lab cache that script 12 reads)
Outputs (in figures/explainer/, git-ignored):
  ex_null_trace.pdf, .png   top: the chosen trial and channel, recording (black) and null (gray), with that trial's target,
                            go and touch times; bottom: the same channel's mean over the 320 trials, recording and null,
                            with the median go and touch times. Scale bars in place of axes.
The figure check (sls.check_figure) is printed.
"""

import importlib
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import steinmetzlab_style as sls

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
s12 = importlib.import_module("12_tp_vs_gdar_ios")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NULL = os.path.join(ROOT, "out", "25_null.npz")
OUT = os.path.join(ROOT, "figures", "explainer")
SIZE_MM = (240, 130)
REC, NUL = "black", "0.55"


def pick(D):
    """The channel with the largest range of its trial-mean recording, and the trial with the median go time."""
    mean = D["X"].mean(0)                                   # (T, N)
    ch = int(np.argmax(mean.max(0) - mean.min(0)))
    go = D["go"]
    order = np.argsort(go, kind="stable")
    trial = int(order[(len(go) - 1) // 2])
    return ch, trial


def scalebar(ax, lo, hi, dx, dy, xlabel, ylabel):
    """An L-shaped scale bar left of the first sample and below the lowest point, so it never crosses a trace."""
    x0, y0 = -540, lo - 0.1 * (hi - lo)
    ax.plot([x0, x0 + dx], [y0, y0], color="black", lw=1.5, solid_capstyle="butt", clip_on=False)
    ax.plot([x0, x0], [y0, y0 + dy], color="black", lw=1.5, solid_capstyle="butt", clip_on=False)
    ax.text(x0, y0 - 0.03 * (hi - lo), xlabel, ha="left", va="top")
    ax.text(x0, y0 + dy, ylabel + " ", ha="right", va="top")


def events(ax, times, names, top):
    for x, name in zip(times, names):
        ax.axvline(x, color="0.75", lw=1, ls=(0, (2, 2)), zorder=0)
        ax.text(x, top, name, ha="center", va="bottom", color="0.35")


def main():
    D = s12.load()
    z = np.load(NULL)
    Xn = z["X"]
    assert Xn.shape == D["X"].shape, (Xn.shape, D["X"].shape)
    ch, n = pick(D)
    t = D["t"]
    print(f"channel index {ch} (channel {D['ch'][ch]}), trial {n}: go {D['go'][n]:.0f} ms, touch {D['touch'][n]:.0f} ms")

    sls.use("talk", fontsize=18)
    fig = sls.figure(*SIZE_MM)
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1], hspace=0.35, left=0.13, right=0.9, top=0.9, bottom=0.1)

    ax = fig.add_subplot(gs[0])
    ax.plot(t, D["X"][n, :, ch], color=REC, lw=1.0)
    ax.plot(t, Xn[n, :, ch], color=NUL, lw=1.0)
    lo = min(D["X"][n, :, ch].min(), Xn[n, :, ch].min())
    hi = max(D["X"][n, :, ch].max(), Xn[n, :, ch].max())
    events(ax, [0, D["go"][n], D["touch"][n]], ["Target", "Go", "Touch"], hi + 0.06 * (hi - lo))
    ax.text(1510, D["X"][n, -1, ch], " Recording", color=REC, va="center", ha="left")
    ax.text(1510, Xn[n, -1, ch], " Null", color=NUL, va="center", ha="left")
    ax.set_xlim(t[0], t[-1])
    ax.axis("off")
    scalebar(ax, lo, hi, 200, 50, "200 ms", "50 µV")
    ax.text(-500, hi + 0.25 * (hi - lo), "One trial", ha="left", va="bottom")

    ax = fig.add_subplot(gs[1])
    mr, mn = D["X"][:, :, ch].mean(0), Xn[:, :, ch].mean(0)
    ax.plot(t, mr, color=REC, lw=1.2)
    ax.plot(t, mn, color=NUL, lw=1.2)
    lo, hi = min(mr.min(), mn.min()), max(mr.max(), mn.max())
    events(ax, [0, np.median(D["go"]), np.median(D["touch"])], ["", "", ""], hi)      # named in the top panel
    ax.set_xlim(t[0], t[-1])
    ax.axis("off")
    scalebar(ax, lo, hi, 200, 10, "200 ms", "10 µV")
    ax.text(-500, hi + 0.1 * (hi - lo), f"Mean of {len(D['go'])} trials", ha="left", va="bottom")

    print(sls.check_figure(fig, min_font_pt=12))
    os.makedirs(OUT, exist_ok=True)
    sls.save(fig, os.path.join(OUT, "ex_null_trace"))
    plt.close(fig)


if __name__ == "__main__":
    main()
