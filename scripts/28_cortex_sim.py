r"""Simulate MATH §17's cortex-like sheet, whose four networks mix through 320 reach trials, and draw what the fit will see.

MATH §17 was approved by Aditya on 2026-12-16 (L-2026-12-16-o).  The definitions are in gdar_tp/cortex.py (tested against
the approved card in tests/test_cortex.py); this script runs them, saves the data and draws MATH §17.5's three figures in
the lab style, at the talk's figure size (163 x 112 mm, the bottom 25 mm left free for a caption).  Nothing is fitted.

Run:  .venv\Scripts\python scripts/28_cortex_sim.py          (simulate, save and draw; about a minute)
      .venv\Scripts\python scripts/28_cortex_sim.py --plot   (draw again from out/28_cortex_sim.npz)
Outputs:
  out/28_cortex_sim.npz       t (ms), X (trial x sample x electrode, float32, a.u.), W (true weights), go and touch (ms),
                              A (the four networks), lam, label (area of each electrode), pos, the links (li, lj, lc, lf),
                              G, lab (MATH §2.3's warped bin of each sample, -1 unused), wbar and nbin (bin means, trials)
  out/28_cortex_sim.log       the sheet; each network's scale, link weights and eigenvalues; the events; the activity's
                              size overall and by area and phase; the true weights in the 16 warped bins; figure checks
  figures/talk/cortex_networks.png/.pdf   the areas, and the four networks with line width = weight after scaling
  figures/talk/cortex_weights.png/.pdf    true weights on trials 1 to 3 (ms) and their mean in the 16 warped bins
  figures/talk/cortex_activity.png/.pdf   trial 1's activity, electrodes grouped by area, with target, go and touch
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from gdar_tp import cortex as cx  # noqa: E402

OUT = os.path.join(ROOT, "out")
NPZ = os.path.join(OUT, "28_cortex_sim.npz")
LOG = os.path.join(OUT, "28_cortex_sim.log")
FIG = os.path.join(ROOT, "figures", "talk")
SIZE_MM = (163, 112)        # the talk's figure box (Hub control for the Arbor session, 2026-12-16)
FREE_MM = 25                # the bottom strip left for the slide's caption
MIN_FONT = 14
EXAMPLES = (0, 1, 2)        # the example trials: the first three simulated, not chosen
CLIP_PCT = 99.0             # activity colour limits: +- the 99th percentile of |x| on the example trial
AREA_GRAYS = ("0.80", "0.93", "0.87", "0.74")   # the card's order, a little darker for a projector (critique, L-2026-12-16-r)
BORDER_GRAY = "0.5"         # lighter than the width key's lines, so the sulcus does not read as a strong link
LW_MAX = 3.5                # line width (pt) of the largest link weight
PHASE_NAMES = ("Hold", "Plan", "Move", "Post")
EVENT_NAMES = ("target", "go", "touch")


class Log:
    def __init__(self, path):
        self.fh = open(path, "w", encoding="utf-8")

    def __call__(self, *parts):
        line = " ".join(str(p) for p in parts)
        print(line)
        self.fh.write(line + "\n")
        self.fh.flush()


# ---------------------------------------------------------------------------------------------------------------------
# simulate and save
# ---------------------------------------------------------------------------------------------------------------------
def run(log):
    pos = cx.positions()
    label = cx.grow_areas()
    lk = cx.links(pos, label)
    G = cx.support(lk)
    A, lam = cx.networks(lk)
    log("MATH §17, approved 2026-12-16 (L-2026-12-16-o); definitions in gdar_tp/cortex.py")
    log("electrodes per area:", ", ".join(f"{a} {int((label == k).sum())}" for k, a in enumerate(cx.AREAS)))
    count = {}
    for _, _, c, _ in lk:
        count[c] = count.get(c, 0) + 1
    log(f"links: {len(lk)} ({', '.join(f'{c} {n}' for c, n in count.items())})")
    off = np.triu(~np.eye(cx.N, dtype=bool))
    for k, v in enumerate(cx.NETWORKS):
        ev = np.linalg.eigvalsh(A[k])
        wts = A[k][off & (A[k] > 0)]
        log(f"{v}: lambda {lam[k]:.4f}; {wts.size} links, weight {wts.min():.4f} to {wts.max():.4f}; "
            f"self-weight {A[k][0, 0]:.2f}; eigenvalues {ev[0]:.4f} to {ev[-1]:.4f}")

    t, X, W, go, touch = cx.simulate(A)
    mv = touch - go
    log(f"simulated {X.shape[0]} trials x {X.shape[1]} samples ({t[0]:.0f} to {t[-1]:.0f} ms, every {cx.DT:.0f} ms) "
        f"x {X.shape[2]} electrodes, each trial after {cx.BURN_IN} samples of burn-in; trial n uses "
        f"default_rng([{cx.SEED}, n])")
    log(f"go {go.min():.0f} to {go.max():.0f} ms after target (median {np.median(go):.0f}); movement {mv.min():.0f} to "
        f"{mv.max():.0f} ms (median {np.median(mv):.0f}); touch {touch.min():.0f} to {touch.max():.0f} ms")
    norms = [np.linalg.norm(np.tensordot(W[0][:, k], A, axes=1), 2) for k in range(len(t))]
    log(f"trial 1: largest ||A(t)||_2 over its {len(t)} samples {max(norms):.4f} (MATH §17.4's bound 0.95)")
    log(f"activity (a.u.): s.d. {X.std():.3f} over all trials, samples and electrodes; largest |x| {np.abs(X).max():.2f}")

    lab = cx.warped_labels(t, go, touch)
    phase = np.where(lab >= 0, lab // cx.NSUB, -1)
    log("activity s.d. by area (rows) and phase (columns), pooled over trials, samples and the area's electrodes:")
    log("       " + "".join(f"{p:>7}" for p in PHASE_NAMES))
    for k, a in enumerate(cx.AREAS):
        cols = label == k
        log(f"  {a:<5}" + "".join(f"{X[phase == p][:, cols].std():7.2f}" for p in range(4)))

    wbar, nbin = cx.bin_means(W, lab)
    log("true weights in MATH §2.3's 16 warped bins: each trial's mean over its samples in the bin, then the mean over "
        "the trials with samples there")
    log("  bin  phase  trials" + "".join(f"{v:>10}" for v in cx.NETWORKS))
    for g in range(len(wbar)):
        log(f"  {g:3d}  {PHASE_NAMES[g // cx.NSUB]:<5} {nbin[g]:7d}" + "".join(f"{x:10.3f}" for x in wbar[g]))

    li = np.array([e[0] for e in lk])
    lj = np.array([e[1] for e in lk])
    lc = np.array([e[2] for e in lk])
    lf = np.array([e[3] for e in lk])
    np.savez(NPZ, t=t, X=X, W=W, go=go, touch=touch, A=A, lam=lam, label=label, pos=pos, li=li, lj=lj, lc=lc, lf=lf,
             G=G, lab=lab, wbar=wbar, nbin=nbin)
    log("saved", NPZ)


# ---------------------------------------------------------------------------------------------------------------------
# figures (display choices only)
# ---------------------------------------------------------------------------------------------------------------------
def mm_axes(fig, x, y, w, h):
    W, H = SIZE_MM
    return fig.add_axes([x / W, y / H, w / W, h / H])


def network_colors():
    import steinmetzlab_style as sls

    return dict(zip(cx.NETWORKS, sls.CATEGORICAL[:4]))     # indigo, ochre, teal, rose, as on the card


def area_anchor(a):
    """Where area a's name goes: the electrode the area grew from (MATH §17.1), inside the area and away from the other
    areas' names (centroids put PM and M1 within a name's width of each other)."""
    return np.array(cx.AREA_SEEDS[a], dtype=float)


def joined_areas(v):
    """The areas whose links network v uses (MATH §17.2's table), named on its panel."""
    return tuple(a for a in cx.AREAS if any(r > 0 and a in c.split("-") for c, r in cx.REL[v].items()))


def draw_areas(ax, label, pos, names=(), fontsize=16, border_lw=0.8, sulcus_lw=2.0):
    """Area cells in grays, a line along every border between areas (the M1-S1 border, the sulcus, thicker), and the
    names of the areas listed in ``names``."""
    from matplotlib.colors import ListedColormap

    ax.imshow(label.reshape(cx.NY, cx.NX), cmap=ListedColormap(AREA_GRAYS), vmin=-0.5, vmax=len(cx.AREAS) - 0.5,
              origin="lower", extent=(-0.5, cx.NX - 0.5, -0.5, cx.NY - 0.5), interpolation="nearest", zorder=0)
    sulcus = {cx.AREAS.index("M1"), cx.AREAS.index("S1")}
    for i in range(cx.N):
        for j in cx.neighbours4(i):
            if j > i and label[i] != label[j]:
                (x0, y0), (x1, y1) = pos[i], pos[j]
                if y0 == y1:
                    seg = ([(x0 + x1) / 2] * 2, [y0 - 0.5, y0 + 0.5])
                else:
                    seg = ([x0 - 0.5, x0 + 0.5], [(y0 + y1) / 2] * 2)
                lw = sulcus_lw if {label[i], label[j]} == sulcus else border_lw
                ax.plot(*seg, color=BORDER_GRAY, lw=lw, solid_capstyle="butt", zorder=0.6)
    for a, name in enumerate(cx.AREAS):
        if name in names:
            ax.text(*area_anchor(a), name, ha="center", va="center", fontsize=fontsize, zorder=5,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.2))


def draw_links(ax, pos, res, M=None, color="0.6", wmax=1.0, lw_max=LW_MAX):
    """All of G's links (M is None, thin gray), or one network's links with width = weight on one scale."""
    from matplotlib.patches import FancyArrowPatch

    for i, j, c, f in zip(res["li"], res["lj"], res["lc"], res["lf"]):
        w = f if M is None else M[i, j]
        if w <= 0:
            continue
        lw = (0.6 * f if c != "bundle" else 1.0) if M is None else lw_max * w / wmax
        if c == "bundle":
            ax.add_patch(FancyArrowPatch(pos[i], pos[j], arrowstyle="-", connectionstyle="arc3,rad=-0.25", lw=lw,
                                         color=color, zorder=1.5, shrinkA=0, shrinkB=0))
        else:
            ax.plot(*pos[[i, j]].T, color=color, lw=lw, solid_capstyle="round", zorder=1)


def finish_sheet(ax, pos, node_size=4):
    ax.scatter(*pos.T, s=node_size, c="0.2", zorder=3, linewidths=0)
    ax.set_xlim(-0.6, cx.NX - 0.4)
    ax.set_ylim(-0.6, cx.NY - 0.4)
    ax.set_aspect("equal")
    ax.axis("off")


def event_strip(fig, x, y, w, xlim, events, names=False, h=2.2):
    """Short black ticks at target, go and touch above a panel, and their names when ``names``."""
    ax = mm_axes(fig, x, y, w, h)
    for e in events:
        ax.plot([e, e], [0, 1], color="black", lw=1.5, solid_capstyle="butt")
    if names:
        for e, s in zip(events, EVENT_NAMES):
            ax.text(e, 1.4, s, ha="center", va="bottom", fontsize=14)
    ax.set_xlim(*xlim)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return ax


def fig_networks(res):
    """The areas with all of G's links; each network's links in its colour, on one line-width scale, with the names of
    the areas it joins (Rest joins all four, so its panel names none); the width key under the four networks."""
    import steinmetzlab_style as sls

    col = network_colors()
    pos, label, A = res["pos"], res["label"], res["A"]
    off = ~np.eye(cx.N, dtype=bool)
    wmax = float(max(A[k][off].max() for k in range(4)))
    fig = sls.figure(*SIZE_MM)
    ax = mm_axes(fig, 2, 35, 69, 69)
    draw_areas(ax, label, pos, names=cx.AREAS)
    draw_links(ax, pos, res)
    finish_sheet(ax, pos)
    side, xs, ys = 30.0, (88.0, 128.0), (74.0, 35.0)
    for k, v in enumerate(cx.NETWORKS):
        ax = mm_axes(fig, xs[k % 2], ys[k // 2], side, side)
        draw_areas(ax, label, pos, names=() if v == "Rest" else joined_areas(v), fontsize=14, border_lw=0.5,
                   sulcus_lw=1.2)
        draw_links(ax, pos, res, M=A[k], color=col[v], wmax=wmax)
        finish_sheet(ax, pos, node_size=2)
        ax.set_title(v, pad=2, fontsize=16)
    keys = [x for x in (0.02, 0.05, 0.1, 0.2, 0.5) if x <= wmax][-3:]
    key = mm_axes(fig, 86, 27, 74, 6)                 # laid out in mm (0 to 74), under the four networks
    key.text(17, 0.5, "Weight", ha="right", va="center", fontsize=14)
    for n, x in enumerate(keys):
        x0 = 19 + n * 20.5
        key.plot([x0, x0 + 5], [0.5, 0.5], color="0.1", lw=LW_MAX * x / wmax, solid_capstyle="butt")
        key.text(x0 + 6.5, 0.5, f"{x:g}", ha="left", va="center", fontsize=14)
    key.set_xlim(0, 74)
    key.set_ylim(0, 1)
    key.axis("off")
    return fig, wmax, keys


def fig_weights(res):
    """True weights over three single trials (ms), and their mean over trials in the 16 warped bins; target, go and
    touch marked above every panel."""
    import steinmetzlab_style as sls

    col = network_colors()
    t, W, wbar, go, touch = res["t"], res["W"], res["wbar"], res["go"], res["touch"]
    fig = sls.figure(*SIZE_MM)
    x0, w0, h0, ys = 20.0, 72.0, 14.0, (81.0, 61.0, 41.0)
    for row, n in enumerate(EXAMPLES):
        ax = mm_axes(fig, x0, ys[row], w0, h0)
        for k, v in enumerate(cx.NETWORKS):
            ax.plot(t, W[n][k], color=col[v], lw=2.0, solid_capstyle="butt")
        ax.set_xlim(-500, 1500)
        ax.set_ylim(0, 1)
        ax.set_yticks([0, 1])
        ax.set_xticks([-500, 0, 500, 1000, 1500])
        sls.spines_to_ticks(ax)
        ax.text(-480, 0.5, f"Trial {n + 1}", ha="left", va="center", fontsize=14)
        if row < len(EXAMPLES) - 1:
            ax.spines["bottom"].set_visible(False)
            ax.tick_params(axis="x", bottom=False, labelbottom=False)
        else:
            ax.set_xticks([-500, 0, 500, 1000, 1500], labels=["", "0", "500", "1000", "1500"])  # -500 met the 0 of y
            ax.set_xlabel("Time from target (ms)")
        if row == 1:
            ax.set_ylabel("True weight")
        event_strip(fig, x0, ys[row] + h0 + 0.5, w0, (-500, 1500), (0.0, go[n], touch[n]), names=row == 0)
    # one key for the figure: the network names in their colours, in one row above the trials
    x = x0
    for v in cx.NETWORKS:
        txt = fig.text(x / SIZE_MM[0], 107 / SIZE_MM[1], v, color=col[v], fontsize=16, ha="left", va="center")
        fig.canvas.draw()
        bb = txt.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
        x += bb.width * 25.4 + 5.0

    ax = mm_axes(fig, 110, 41, 50, 50)
    g = np.arange(len(wbar)) + 0.5
    for b in (4, 8, 12):
        sls.reference_line(ax, x=b)
    for k, v in enumerate(cx.NETWORKS):
        ax.plot(g, wbar[:, k], color=col[v], lw=2.0, marker="o", ms=4, mew=0)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 1])
    ax.set_xticks([0, 4, 8, 12, 16], labels=[])
    sls.spines_to_ticks(ax)
    ax.set_xlabel("Warped time")
    event_strip(fig, 110, 91.5, 50, (0, 16), (4.0, 8.0, 12.0), names=True)
    fig.text(135 / SIZE_MM[0], 107 / SIZE_MM[1], f"Mean of {len(W)} trials", fontsize=16, ha="center", va="center")
    return fig


def fig_activity(res):
    """Trial 1's activity, electrodes grouped by area (PM at the top), with target, go and touch marked above it."""
    import steinmetzlab_style as sls

    t, X, label, go, touch = res["t"], res["X"], res["label"], res["go"], res["touch"]
    n = EXAMPLES[0]
    order = np.argsort(label, kind="stable")
    x = X[n][:, order].T.astype(float)
    vmin, vmax = sls.diverging_limits(x, percentile=CLIP_PCT)
    fig = sls.figure(*SIZE_MM)
    ax = mm_axes(fig, 22, 40, 119, 52)
    im = ax.imshow(x, cmap=sls.cmap_diverging(), vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest",
                   extent=(t[0] - cx.DT / 2, t[-1] + cx.DT / 2, cx.N, 0))
    edges = np.cumsum(np.bincount(label))
    for e in edges[:-1]:
        ax.axhline(e, color="0.15", lw=1.0)
    centres = (np.r_[0, edges[:-1]] + edges) / 2
    ax.set_yticks(centres, labels=list(cx.AREAS))
    ax.tick_params(axis="y", length=0)
    ax.set_ylabel("Electrodes by area")
    xlim = (t[0] - cx.DT / 2, t[-1] + cx.DT / 2)
    ax.set_xlim(*xlim)
    ax.set_xticks([-500, 0, 500, 1000, 1500])
    ax.tick_params(axis="x", direction="out")
    ax.set_xlabel("Time from target (ms)")
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    event_strip(fig, 22, 92.5, 119, xlim, (0.0, go[n], touch[n]), names=True)

    cax = mm_axes(fig, 144, 40, 3, 52)
    sls.colorbar(im, ax, cax=cax, label="Activity (a.u.)", ticks=[vmin, 0, vmax],
                 ticklabels=[f"{vmin:.0f}", "0", f"{vmax:.0f}"])
    return fig, (vmin, vmax)


def plot(log, npz=NPZ):
    import matplotlib

    matplotlib.use("Agg")
    import steinmetzlab_style as sls

    sls.use("talk")
    res = np.load(npz)
    os.makedirs(FIG, exist_ok=True)
    fig, wmax, keys = fig_networks(res)
    log(f"cortex_networks: line width {LW_MAX:g} pt = weight {wmax:.4f} (the largest link weight of the four "
        f"networks); key {keys}; areas named on each network: "
        + "; ".join(f"{v} {', '.join(joined_areas(v)) if v != 'Rest' else 'none'}" for v in cx.NETWORKS))
    figs = [("cortex_networks", fig)]
    figs.append(("cortex_weights", fig_weights(res)))
    n = EXAMPLES[0]
    fig, lims = fig_activity(res)
    log(f"cortex_weights and cortex_activity: trial {n + 1}'s go at {res['go'][n]:.0f} ms and touch at "
        f"{res['touch'][n]:.0f} ms; activity colour limits {lims[0]:.2f} to {lims[1]:.2f} "
        f"(+- the {CLIP_PCT:g}th percentile of |x|)")
    figs.append(("cortex_activity", fig))
    for name, fig in figs:
        issues = sls.check_figure(fig, min_font_pt=MIN_FONT)
        log(f"{name}: sls.check_figure", "no issues" if not issues else f"{len(issues)} issues")
        for issue in issues:
            log("   ", issue)
        log("   saved", [os.path.relpath(str(p), ROOT) for p in sls.save(fig, os.path.join(FIG, name))])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plot", action="store_true", help="only redraw the figures from out/28_cortex_sim.npz")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    os.makedirs(OUT, exist_ok=True)
    log = Log(LOG.replace(".log", "_plot.log") if args.plot else LOG)
    if not args.plot:
        run(log)
    plot(log)


if __name__ == "__main__":
    main()
