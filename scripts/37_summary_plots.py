r"""Three plots that explain TP-GDAR and its newest results, sized to read on a phone (Aditya asked for them 2026-12-22).

Reads saved fits; nothing is fitted or scored here.  The helpers that turn a saved fit into numbers are those of
paper_figures.py, so a gain, a weight and an edge map mean the same as in the paper's Figs. 1, 3 and 4.

  new fits  cache/14_days_overlap1_mask.pkl      3 ms evoked kernels and the bad-trial rule (log L-2026-12-22-e)
  old fits  cache/14_days_overlap1_mask_9ms.pkl  9 ms bins and all trials (used in c_gain only)
11-12 is left out until it has been refitted.

Run:  .venv\Scripts\python scripts/37_summary_plots.py
Outputs (out/37_summary/, each plot as PDF and PNG):
  a_model      11-11 no light, evoked response left in, rank 2: GDAR's one network and TP-GDAR's three vertex networks (each edge's
               coefficient summed over the 16 lags, one colour scale), and each network's weight over the 16 bins of the reach
               (band: jackknife SE over folds)
  b_every_run  the same weights on the three refitted runs, evoked response left in and removed
  c_gain       held-out gain over GDAR (bar: fold SE).  a: response left in, 3 networks (rank 2), 4 networks (rank 3) and 16 separate
               networks; b: response removed, 4 networks, old fits against new fits
  numbers.log  every number drawn and what check_figure reported
"""

from __future__ import annotations

import importlib
import os
import pickle
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
pf = importlib.import_module("paper_figures")

import matplotlib.pyplot as plt  # noqa: E402
import steinmetzlab_style as sls  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402

OUT = os.path.join(ROOT, "out", "37_summary")
LOG = os.path.join(OUT, "numbers.log")
NEW = os.path.join(ROOT, "cache", "14_days_overlap1_mask.pkl")
OLD = os.path.join(ROOT, "cache", "14_days_overlap1_mask_9ms.pkl")
RUNS = (("08-23 no stim", "08-23"), ("11-11 no light", "11-11, no light"), ("11-11 light", "11-11, light"))
EXAMPLE = "11-11 no light"                     # the refitted run without laser that has the most electrodes
ORDER = ("hold", "move", "post")
LABEL_PT, TICK_PT = 16, 14
NBINS = 4 * pf.NSUB


def log(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(msg + "\n")


def finish(fig, stem):
    for issue in sls.check_figure(fig, min_font_pt=TICK_PT):
        log(f"check {stem}:", issue)
    sls.save(fig, os.path.join(OUT, stem))
    plt.close(fig)


def vertices(res):
    """Rank 2 vertices of a saved fit by role (the paper figures' rule): vertex index for hold, move and post."""
    roles = pf.binned_roles(res["full"][2]["poly"]["lam"])
    return {name: v for v, name in roles.items()}


def draw_weights(ax, res):
    """Weight of each vertex network over the 16 bins, with its jackknife SE band, in the role's colour."""
    f = res["full"][2]
    x = np.arange(NBINS) + 0.5
    for name, v in vertices(res).items():
        w, se = f["poly"]["lam"][:, v], f["lam_se"][:, v]
        ax.fill_between(x, np.clip(w - se, 0, 1), np.clip(w + se, 0, 1), color=pf.ROLE_COL[name], alpha=0.25, lw=0)
        ax.plot(x, w, color=pf.ROLE_COL[name], lw=2.5)


def phase_axis(ax, names=True):
    ax.vlines([b * pf.NSUB for b in range(1, 4)], 0, 1, color="0.85", lw=1, zorder=0)
    ax.set_xticks([b * pf.NSUB for b in range(5)], [])
    ax.set_xlim(0, NBINS)
    if names:
        for q, name in enumerate(pf.PHASES):
            ax.text((q + 0.5) * pf.NSUB, -0.06, name.capitalize(), transform=ax.get_xaxis_transform(), ha="center", va="top",
                    fontsize=TICK_PT)
    pf.ticks(ax, [0, 0.5, 1], axis="y", labels=["0", "0.5", "1"])
    ax.set_ylim(-0.04, 1)                      # a weight of 0 sits just above the axis line
    sls.spines_to_ticks(ax)


def model(run):
    """a_model: one network for the whole reach against a mix of three."""
    res, A = run["felix"], run["A"]
    with open(pf.s12.POS, "rb") as fh:
        p = pickle.load(fh)
    pos = np.array([p[int(c)] for c in run["ch"]], float)
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    assert np.array_equal((d <= pf.s12.GRAPH_TH + 1e-9) & (d > 0), A), "positions do not give the saved graph"
    N = len(pos)
    iu, ju = np.where(np.triu(A, 1))
    segs = [[pos[a], pos[b]] for a, b in zip(iu, ju)]
    poly, role = res["full"][2]["poly"], vertices(res)
    nets = [("One network", "0.1", res["phi0"])]
    nets += [(f"{name.capitalize()} network", pf.ROLE_COL[name], poly["phi"][role[name]]) for name in ORDER]
    vals = [pf.edge_sums(phi, res["R"], N)[iu, ju] for _, _, phi in nets]
    vmin, vmax = sls.diverging_limits(np.concatenate(vals), nice=True)

    pad = 0.08 * np.ptp(pos, axis=0)
    xlim = (pos[:, 0].min() - pad[0], pos[:, 0].max() + pad[0])
    ylim = (pos[:, 1].min() - pad[1], pos[:, 1].max() + pad[1])
    mw = 31.0
    mh = mw * np.ptp(ylim) / np.ptp(xlim)
    W, left = 171.0, (8.0, 61.0, 99.0, 137.0)
    wy, wh = 11.0, 46.0                        # weight panel, under the three vertex maps
    my = wy + wh + 9.0
    H = my + mh + 18.0
    fig = sls.figure(W, H)
    for (title, col, _), x, v in zip(nets, left, vals):
        ax = pf.axes_mm(fig, x, my, mw, mh)
        top = np.argsort(np.abs(v))             # the strongest edges are drawn last
        lc = LineCollection([segs[e] for e in top], array=v[top], cmap="steinmetzlab_diverging", norm=Normalize(vmin, vmax),
                            linewidths=3.5, capstyle="round")
        ax.add_collection(lc)
        ax.plot(pos[:, 0], pos[:, 1], "o", ms=4, color="0.3")
        ax.set(xlim=xlim, ylim=ylim)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, color=col, fontsize=TICK_PT, pad=3)
        log(f"a_model  {title}: {N} electrodes, {len(iu)} edges, edge sums {v.min():+.4f} to {v.max():+.4f}, "
            f"mean {v.mean():+.4f}")
    for x in (left[1], left[2]):               # the mix: hold + move + post
        fig.text((x + mw + 3.5) / W, (my + mh / 2) / H, "+", ha="center", va="center", fontsize=LABEL_PT)
    for x, s in ((left[0] + mw / 2, "GDAR"), (left[2] + mw / 2, "TP-GDAR")):
        fig.text(x / W, (H - 2) / H, s, ha="center", va="top", fontsize=LABEL_PT, fontweight="bold")

    cax = pf.axes_mm(fig, left[0], wy + wh - 6, mw, 3)
    cb = fig.colorbar(lc, cax=cax, orientation="horizontal")
    cb.set_ticks([vmin, 0, vmax], labels=[f"{vmin:g}".replace("-", "−"), "0", f"{vmax:g}"])
    cb.ax.tick_params(length=0)
    cb.outline.set_visible(False)
    cb.set_label("Edge coefficient,\nsum over lags", fontsize=TICK_PT)

    ax = pf.axes_mm(fig, left[1], wy, left[3] + mw - left[1], wh)
    draw_weights(ax, res)
    phase_axis(ax)
    ax.set_ylabel("Weight")
    for g in range(NBINS):
        log(f"a_model  weight {pf.s13.bin_name(g)}:",
            ", ".join(f"{name} {poly['lam'][g, role[name]]:.3f}" for name in ORDER))
    finish(fig, "a_model")


def every_run(new):
    """b_every_run: the weights on each refitted run, evoked response left in and removed."""
    W, H = 160.0, 168.0
    fig = sls.figure(W, H)
    x0, w, h, gx, gy = 18.0, 65.0, 34.0, 9.0, 13.0
    for r, (key, label) in enumerate(RUNS):
        for c, (variant, title) in enumerate((("felix", "Response left in"), ("induced", "Response removed"))):
            y = 11.0 + (2 - r) * (h + gy)
            ax = pf.axes_mm(fig, x0 + c * (w + gx), y, w, h)
            draw_weights(ax, new[key][variant])
            phase_axis(ax, names=r == 2)
            if c == 0:
                ax.set_ylabel("Weight")
                ax.text(0, 1.05, label, transform=ax.transAxes, ha="left", va="bottom", fontsize=TICK_PT, fontweight="bold")
            else:
                ax.set_yticklabels([])
            if r == 0:
                fig.text((x0 + c * (w + gx) + w / 2) / W, (H - 11) / H, title, ha="center", va="top", fontsize=LABEL_PT)
            role, lam_ = vertices(new[key][variant]), new[key][variant]["full"][2]["poly"]["lam"]
            for name in ORDER:
                g = int(np.argmax(lam_[:, role[name]]))
                log(f"b_every_run  {label}, {title.lower()}: {name} network largest in {pf.s13.bin_name(g)}, "
                    f"weight {lam_[g, role[name]]:.3f}")
    for name, x in zip(ORDER, (x0, x0 + 45, x0 + 90)):
        fig.text(x / W, (H - 2) / H, f"{name.capitalize()} network", color=pf.ROLE_COL[name], ha="left", va="top",
                 fontsize=TICK_PT)
    finish(fig, "b_every_run")


def gains(new, old):
    """c_gain: how much better than GDAR on held-out trials, and what the change of the evoked kernels did."""
    W, H = 150.0, 153.0
    fig = sls.figure(W, H)
    x0, w = 42.0, 102.0
    rows = [label.replace(", ", "\n") for _, label in RUNS]
    models = ((2, "3 networks", dict(marker="o", ms=9, mfc="white", mec="0.1"), "0.1"),
              (3, "4 networks", dict(marker="o", ms=9, mfc="0.1", mec="0.1"), "0.1"),
              ("per", "16 separate", dict(marker="D", ms=7, mfc="0.6", mec="0.6"), "0.6"))

    def axis(y, h, title):
        ax = pf.axes_mm(fig, x0, y, w, h)
        pf.category_axis(ax, rows)
        pf.ticks(ax, [0, 0.2, 0.4, 0.6], axis="x", labels=["0", "0.2", "0.4", "0.6"])
        sls.reference_line(ax, x=0)
        ax.set_title(title, fontsize=LABEL_PT, loc="left", pad=5)
        return ax

    ax = axis(82.0, 60.0, "Response left in")
    for y, (key, label) in enumerate(RUNS):
        for dy, (q, name, st, col) in zip((-0.29, 0, 0.29), models):
            g, se = pf.pooled_gain(new[key]["felix"], q)
            ax.errorbar(g, y + dy, xerr=se, fmt=st["marker"], ms=st["ms"], mfc=st["mfc"], mec=st["mec"], mew=1.5, ecolor=col,
                        elinewidth=1.5, capsize=0, clip_on=False)
            log(f"c_gain  a {label}, {name}: {g:+.4f} ({se:.4f})")
            if y == 0:
                ax.text(0.36, y + dy, name, va="center", ha="left", fontsize=TICK_PT, color=col)

    ax = axis(17.0, 42.0, "Response removed, 4 networks")
    for y, (key, label) in enumerate(RUNS):
        (g0_, s0), (g1, s1) = pf.pooled_gain(old[key]["induced"], 3), pf.pooled_gain(new[key]["induced"], 3)
        ax.plot([g0_, g1], [y, y], color="0.75", lw=1.5, zorder=1)
        ax.errorbar(g0_, y, xerr=s0, fmt="o", ms=9, mfc="0.75", mec="0.75", ecolor="0.75", elinewidth=1.5, capsize=0,
                    clip_on=False)
        ax.errorbar(g1, y, xerr=s1, fmt="o", ms=9, mfc="0.1", mec="0.1", ecolor="0.1", elinewidth=1.5, capsize=0, clip_on=False)
        log(f"c_gain  b {label}: old {g0_:+.4f} ({s0:.4f}), new {g1:+.4f} ({s1:.4f})")
        if y == 0:
            ax.text(g1 - 0.02, y, "Now", va="center", ha="right", fontsize=TICK_PT, color="0.1")
            ax.text(g0_ + 0.02, y, "Before", va="center", ha="left", fontsize=TICK_PT, color="0.5")
    ax.set_xlabel("Gain over GDAR (nats/sample)")
    pf.letter(fig, 2, 150.5, "a")
    pf.letter(fig, 2, 67.5, "b")
    finish(fig, "c_gain")


def main():
    os.makedirs(OUT, exist_ok=True)
    open(LOG, "w").close()
    sls.use("talk", fontsize=LABEL_PT)
    pf.LABEL_PT, pf.TICK_PT = LABEL_PT, TICK_PT    # the borrowed helpers draw at this script's sizes
    new, old = pf.load(NEW), pf.load(OLD)
    log("trials:", ", ".join(f"{label} {new[key]['n_trials']} (old {old[key]['n_trials']})" for key, label in RUNS))
    model(new[EXAMPLE])
    every_run(new)
    gains(new, old)


if __name__ == "__main__":
    main()
