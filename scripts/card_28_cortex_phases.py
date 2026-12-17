r"""Picture card for the cortex-like simulation proposal (MATH §17): one page, one numbered section per quantity.

Made for the approval record (hub-math.md, picture card), in the Steinmetz lab style (the lab palette of
steinmetzlab_style 0.2.0, Arial, no box), with the layout of scripts/card_26_brain_network.py.  Everything on the card is
the proposal itself, drawn from MATH §17's definitions: the sheet, its four areas grown at random from four seed
electrodes, its links, the four networks' relative weights, the trial's events and the mixing rule.  Nothing is
simulated or fitted.  The networks are drawn with their relative weights (MATH §17.2's table times each link's distance
factor), on one scale for all four; each network's scale lambda_v is applied only in the simulation.  The trial in
section 3 is one draw of the proposed event times (seed 0).

Run:  .venv\Scripts\python scripts/card_28_cortex_phases.py
Outputs:
  out/card_28_cortex_phases.png   the card: 1 G, the sheet, its areas and links; 2 the four networks' relative weights;
                                  3 w(t), the mix over one trial; 4 x, the activity; 5 what is shown before any fit
  out/card_28_cortex_phases.pdf   the same, vector
  (printed: the electrodes per area; the link counts per class; the bundle's pairs; each network's number of links;
  the phase's network's share at the middle of each phase over 320 drawn trials, smallest and mean; the card trial's
  events; sls.check_figure's issues)
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out", "card_28_cortex_phases")

# lab palette (steinmetzlab_style.colors.PALETTE, 0.2.0): one colour per network, grays for the areas
INDIGO, OCHRE, TEAL, ROSE = "#2E3A87", "#D08C2E", "#2C8C7C", "#B5495B"
AREA_GRAYS = ("0.84", "0.95", "0.89", "0.80")
FS_T, FS_EQ, FS_TX, FS_AX = 14, 13, 11.5, 11
W_IN, H_IN = 8.0, 17.0

plt.rcParams.update({
    "font.family": "Arial", "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold", "axes.linewidth": 1.0, "xtick.major.width": 1.0, "ytick.major.width": 1.0,
    "xtick.direction": "in", "ytick.direction": "in", "axes.spines.top": False, "axes.spines.right": False,
    "font.size": FS_AX, "xtick.labelsize": FS_AX, "ytick.labelsize": FS_AX, "axes.labelsize": FS_AX,
    "pdf.fonttype": 42,
})

# ---------------------------------------------------------------------------------------------------------------
# MATH §17.1: the sheet.  Electrode i = 10 r + c at column c and row r.  Four areas, each grown from a seed electrode:
# each round, in a random order, every area takes one random free electrode next to it (4 neighbours).
# ---------------------------------------------------------------------------------------------------------------
NX = NY = 10
N = NX * NY
AREAS = ("PM", "M1", "S1", "PPC")
AREA_SEEDS = ((1, 8), (4, 6), (5, 3), (8, 1))      # (column, row) of the electrode each area grows from
AREA_RNG = 1                                        # picked by eye: keeps the areas in front-to-back order
USED_BORDERS = ("PM-M1", "M1-S1", "S1-PPC")
N_BUNDLE = 8

# ---------------------------------------------------------------------------------------------------------------
# MATH §17.2: relative weight per class of link (Rest: 1 on every local class, including borders not listed here)
# ---------------------------------------------------------------------------------------------------------------
NETWORKS = ("Rest", "Plan", "Move", "Feedback")
COLORS = dict(zip(NETWORKS, (INDIGO, OCHRE, TEAL, ROSE)))
REL = {
    "Plan": {"PM": 1.0, "PPC": 1.0, "bundle": 2.0},
    "Move": {"PM": 0.5, "M1": 1.0, "PM-M1": 1.0},
    "Feedback": {"M1": 0.5, "S1": 1.0, "PPC": 0.5, "M1-S1": 1.0, "S1-PPC": 0.5},
}

# ---------------------------------------------------------------------------------------------------------------
# MATH §17.3: the trial (times in ms re target onset, one sample every 3 ms, as IOS Reach after decimation) and the mix
# ---------------------------------------------------------------------------------------------------------------
DT, T0, T1 = 3.0, -500.0, 1500.0
N_T = int(np.floor((T1 - T0) / DT)) + 1           # 667 samples, -500 to +1498 ms
GO_MS, MOVE_MS, POST_MS = (400.0, 700.0), (250.0, 450.0), 500.0
TAU, BETA = 30.0, 4.0
N_TRIALS = 320


def positions():
    i = np.arange(N)
    return np.stack([i % NX, i // NX], axis=1).astype(float)


def neighbours4(i):
    c, r = i % NX, i // NX
    return [NX * rr + cc for cc, rr in ((c - 1, r), (c + 1, r), (c, r - 1), (c, r + 1)) if 0 <= cc < NX and 0 <= rr < NY]


def grow_areas(seed=AREA_RNG):
    """Area index of each electrode: every area grows from its seed electrode, one random free neighbour per round."""
    rng = np.random.default_rng(seed)
    label = np.full(N, -1)
    for a, (c, r) in enumerate(AREA_SEEDS):
        label[NX * r + c] = a
    while (label < 0).any():
        for a in rng.permutation(len(AREAS)):
            free = sorted({j for i in np.flatnonzero(label == a) for j in neighbours4(i) if label[j] < 0})
            if free:
                label[free[rng.integers(len(free))]] = a
    return label


def bundle_pairs(label, pos):
    """The PM-PPC bundle: the 8 PM and the 8 PPC electrodes nearest their area's centre, paired in (row, column) order."""
    ends = []
    for a in (AREAS.index("PM"), AREAS.index("PPC")):
        idx = np.flatnonzero(label == a)
        dist = np.linalg.norm(pos[idx] - pos[idx].mean(0), axis=1)
        near = idx[np.argsort(dist, kind="stable")[:N_BUNDLE]]
        ends.append(sorted(near, key=lambda i: (pos[i, 1], pos[i, 0])))
    return list(zip(ends[0], ends[1]))


def links(pos, label):
    """Undirected links (i, j, class, f): 8-neighbour links with f = 1/distance, and the bundle with f = 1."""
    out = []
    for i in range(N):
        for j in range(i + 1, N):
            d = pos[j] - pos[i]
            if max(abs(d[0]), abs(d[1])) == 1:
                a, b = sorted((label[i], label[j]))
                cls = AREAS[a] if a == b else f"{AREAS[a]}-{AREAS[b]}"
                out.append((i, j, cls, 1.0 / float(np.hypot(*d))))
    for i, j in bundle_pairs(label, pos):
        out.append((int(i), int(j), "bundle", 1.0))
    return out


def relative_weight(v, c):
    if v == "Rest":
        return 0.0 if c == "bundle" else 1.0
    return REL[v].get(c, 0.0)


def relative_networks(lk):
    """R_v = sum_c r_{v,c} L_c: each network's relative weights, before its scale (MATH §17.2)."""
    out = {}
    for v in NETWORKS:
        R = np.zeros((N, N))
        for i, j, c, f in lk:
            R[i, j] = R[j, i] = relative_weight(v, c) * f
        out[v] = R
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def drives(t, go, touch):
    """d_v(t) (MATH §17.3): 1 inside network v's phase and 0 outside, logistic edges of TAU ms; the four sum to 1."""
    def s(t0):
        return sigmoid((t - t0) / TAU)
    plan = s(0.0) - s(go)
    move = s(go) - s(touch)
    post = s(touch) - s(touch + POST_MS)
    return np.stack([1.0 - plan - move - post, plan, move, post])


def mix(d, beta=BETA):
    """w_v(t) = exp(beta d_v) / sum_u exp(beta d_u)."""
    e = np.exp(beta * d - (beta * d).max(0, keepdims=True))
    return e / e.sum(0, keepdims=True)


def mid_phase_shares(t, seed=1):
    """The phase's network's share at the middle of hold, plan, move and post, for each of N_TRIALS drawn trials."""
    rng = np.random.default_rng(seed)
    out = np.empty((N_TRIALS, 4))
    for n in range(N_TRIALS):
        go = rng.uniform(*GO_MS)
        touch = go + rng.uniform(*MOVE_MS)
        w = mix(drives(t, go, touch))
        mids = [np.argmin(np.abs(t - tm)) for tm in (-200.0, go / 2, (go + touch) / 2, touch + POST_MS / 2)]
        out[n] = [w[v, k] for v, k in enumerate(mids)]
    return out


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
    rect = cur.plot_rect(plot_in, below) if plot_in > 0 else (cur.y, 0.0)
    for s in eqs:
        cur.text(s, 0.55, x=0.5, ha="center", fontsize=FS_EQ)
    for line in words:
        cur.text(line, 0.26, fontsize=FS_TX)
    return rect


def draw_areas(ax, label, pos, names=False, border_lw=0.8, sulcus_lw=2.2):
    """Area cells in grays, a line along every border between areas, the M1-S1 border (the sulcus) thicker."""
    ax.imshow(label.reshape(NY, NX), cmap=ListedColormap(AREA_GRAYS), vmin=-0.5, vmax=len(AREAS) - 0.5,
              origin="lower", extent=(-0.5, NX - 0.5, -0.5, NY - 0.5), interpolation="nearest", zorder=0)
    sulcus = {AREAS.index("M1"), AREAS.index("S1")}
    for i in range(N):
        for j in neighbours4(i):
            if j > i and label[i] != label[j]:
                (x0, y0), (x1, y1) = pos[i], pos[j]
                if y0 == y1:            # left-right neighbours: the border is the vertical cell edge between them
                    seg = ([(x0 + x1) / 2] * 2, [y0 - 0.5, y0 + 0.5])
                else:
                    seg = ([x0 - 0.5, x0 + 0.5], [(y0 + y1) / 2] * 2)
                lw = sulcus_lw if {label[i], label[j]} == sulcus else border_lw
                ax.plot(*seg, color="0.25", lw=lw, solid_capstyle="butt", zorder=0.6)
    if names:
        for a, name in enumerate(AREAS):
            cen = pos[label == a].mean(0)
            ax.text(*cen, name, ha="center", va="center", fontsize=FS_AX + 1, weight="bold", zorder=5,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.2))


def draw_links(ax, pos, lk, R=None, color="0.45", wmax=1.0, lw_max=2.6):
    """All of G's links (R is None), or the links of one network, width by relative weight on one scale."""
    for i, j, c, f in lk:
        w = f if R is None else R[i, j]
        if w <= 0:
            continue
        lw = (0.7 * f if c != "bundle" else 1.3) if R is None else lw_max * w / wmax
        if c == "bundle":
            ax.add_patch(FancyArrowPatch(pos[i], pos[j], arrowstyle="-", connectionstyle="arc3,rad=-0.25", lw=lw,
                                         color=color, zorder=1.5, shrinkA=0, shrinkB=0))
        else:
            ax.plot(*pos[[i, j]].T, color=color, lw=lw, solid_capstyle="round", zorder=1)


def finish_sheet(ax, pos, node_size=7):
    ax.scatter(*pos.T, s=node_size, c="0.2", zorder=3, linewidths=0)
    ax.set_xlim(-0.6, NX - 0.4)
    ax.set_ylim(-0.6, NY - 0.4)
    ax.set_aspect("equal")
    ax.axis("off")


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    pos = positions()
    label = grow_areas()
    lk = links(pos, label)
    R = relative_networks(lk)
    wmax = max(r.max() for r in R.values())

    print("electrodes per area: " + ", ".join(f"{a} {int((label == k).sum())}" for k, a in enumerate(AREAS)))
    classes = sorted({c for _, _, c, _ in lk}, key=lambda c: (c == "bundle", "-" in c, c))
    print(f"{len(lk)} undirected links; per class: " + ", ".join(f"{c} {sum(1 for x in lk if x[2] == c)}"
                                                               for c in classes))
    missing = [b for b in USED_BORDERS if b not in classes]
    print("borders the networks use, missing from this map: " + (", ".join(missing) if missing else "none"))
    print("bundle pairs (PM electrode, PPC electrode): " + ", ".join(f"({i}, {j})" for i, j, c, _ in lk
                                                                        if c == "bundle"))
    for v in NETWORKS:
        print(f"  {v:>8}: {int((np.triu(R[v], 1) > 0).sum())} links; largest relative weight {R[v].max():.3f}")
    print(f"no event-time spread, beta = {BETA:g}: the phase's network {np.exp(BETA) / (np.exp(BETA) + 3):.3f}, "
          f"each other {1 / (np.exp(BETA) + 3):.3f}")
    t = T0 + DT * np.arange(N_T)
    shares = mid_phase_shares(t)
    print(f"the phase's network's share at mid-phase over {N_TRIALS} drawn trials (seed 1), smallest and mean: "
          + "; ".join(f"{ph} {shares[:, k].min():.3f}, {shares[:, k].mean():.3f}"
                      for k, ph in enumerate(("hold", "plan", "move", "post"))))
    rng = np.random.default_rng(0)
    go = rng.uniform(*GO_MS)
    touch = go + rng.uniform(*MOVE_MS)
    w = mix(drives(t, go, touch))
    print(f"card trial (seed 0): go {go:.0f} ms, touch {touch:.0f} ms; weights {w.min():.3f} to {w.max():.3f}")

    fig = plt.figure(figsize=(W_IN, H_IN))
    cur = Cursor(fig)
    cur.text("A cortex-like sheet whose networks follow a reach trial", 0.36, fontsize=16, weight="bold")
    cur.text("MATH §17 · proposed 2026-12-16 · simulation only: the fit is proposed after you have seen the data",
             0.2, fontsize=10.5, color="0.35")

    # 1. G: the sheet, its areas and links
    b, h = section(cur, 1, "G: 100 electrodes over four areas", 2.9,
                   [r"$a_{ij}\neq 0$ only between neighbours (weight $\propto$ 1/distance) or along the PM–PPC bundle"],
                   ["Each area grows from one seed electrode, taking a random free neighbour each round, so the",
                    "borders are irregular. Thick border: the central sulcus (M1 to S1). Each electrode links to its 8",
                    "neighbours; 8 long links (arcs) join the middle of PM to the middle of PPC. The fit is told G."])
    ax = fig.add_axes((0.25, b, 0.5, h))
    draw_areas(ax, label, pos, names=True)
    draw_links(ax, pos, lk)
    finish_sheet(ax, pos, node_size=9)

    # 2. the four networks
    b, h = section(cur, 2, "A_v: four networks, each with its own links", 1.8,
                   [r"$A_v=0.5\thinspace I+\lambda_v\sum_c r_{v,c}\thinspace L_c,\qquad \lambda_v$ such that "
                    r"$\rho(A_v)=0.95$"],
                   ["Line width: relative weight r (before λ_v), one scale for all four. Rest links the whole sheet;",
                    "Plan joins PM and PPC through the bundle; Move links PM to M1; Feedback links M1, S1 and PPC",
                    "across the sulcus. One self-weight (0.5), all undirected, as IOS's symmetric class."])
    w_ax = 0.9 / 4
    for k, v in enumerate(NETWORKS):
        ax = fig.add_axes((0.05 + k * w_ax, b + 0.13 * h, w_ax * 0.94, 0.87 * h))
        draw_areas(ax, label, pos, border_lw=0.5, sulcus_lw=1.3)
        draw_links(ax, pos, lk, R=R[v], color=COLORS[v], wmax=wmax)
        finish_sheet(ax, pos, node_size=4)
        fig.text(0.05 + (k + 0.47) * w_ax, b + 0.1 * h, v, ha="center", va="top", fontsize=FS_AX + 1,
                 color=COLORS[v], weight="bold")

    # 3. w(t): one trial's mix
    b, h = section(cur, 3, "w(t): the trial sets the mix", 1.7,
                   [r"$w_v(t)=\frac{\exp(\beta\,d_v(t))}{\sum_u\,\exp(\beta\,d_u(t))},\qquad \beta=4$"],
                   ["d_v is 1 in network v's phase and 0 outside, with 30 ms edges; the phases are IOS's hold, plan,",
                    f"move and post (MATH §2.1). In its phase a network gets {np.exp(BETA) / (np.exp(BETA) + 3):.3f} "
                    "of the weight and the others",
                    f"{1 / (np.exp(BETA) + 3):.3f} each. Go comes 400 to 700 ms after target and touch 250 to 450 ms "
                    "after go",
                    "(chosen values), so each trial's mix has its own timing. One trial shown."],
                   below=0.5)
    ax = fig.add_axes((0.12, b, 0.82, h * 0.78))
    edges = [t[0], 0.0, go, touch, min(touch + POST_MS, t[-1]), t[-1]]
    for k, ph in enumerate(["hold", "plan", "move", "post", ""]):
        if edges[k + 1] > edges[k]:
            ax.axvspan(edges[k], edges[k + 1], ymax=1 / 1.4, color="0.92" if k % 2 == 0 else "0.97", lw=0, zorder=0)
            if ph:
                ax.text((edges[k] + edges[k + 1]) / 2, 1.24, ph, ha="center", va="bottom", fontsize=FS_AX)
    for v_idx, v in enumerate(NETWORKS):
        ax.plot(t, w[v_idx], color=COLORS[v], lw=1.8, zorder=3)
    for tm, v_idx in [(-250.0, 0), (go / 2, 1), ((go + touch) / 2, 2), (touch + POST_MS / 2, 3)]:
        ax.text(tm, 1.02, NETWORKS[v_idx], ha="center", va="bottom", fontsize=FS_AX,
                color=COLORS[NETWORKS[v_idx]], weight="bold")
    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(0, 1.4)
    ax.set_yticks([0, 1])
    ax.spines["left"].set_bounds(0, 1)
    ax.set_xticks([0.0, go, touch])
    ax.set_xticklabels(["target", "go", "touch"])
    ax.spines["bottom"].set_bounds(t[0], t[-1])
    ax.set_ylabel("Weight")
    ax.set_xlabel("Time in one trial, −500 to +1500 ms around target")

    # 4. x: the activity
    section(cur, 4, "x: activity on the sheet", 0,
            [r"$x(t+1)=\left(\sum_{v=1}^{4} w_v(t)\,A_v\right)x(t)+e(t),\qquad e\sim\mathcal{N}(0,\,I)$"],
            ["One sample every 3 ms (IOS Reach after decimation), 667 per trial, 320 trials (as script 21).",
             "Every A_v is symmetric with ρ = 0.95, so ||A(t)|| ≤ 0.95 at every sample whatever the weights",
             "do: the activity cannot grow. Each trial starts after 2,000 samples at its first sample's weights."])

    # 5. shown before any fit
    section(cur, 5, "Shown before any fit", 0, [],
            ["1  the four networks;  2  the true weights, mean over trials on IOS's 16 warped bins (MATH §2.3),",
             "and three single trials;  3  one trial's activity, by area. Then the fit is proposed."])

    fig.savefig(OUT + ".png", dpi=200, facecolor="white")
    fig.savefig(OUT + ".pdf", facecolor="white")
    print(f"wrote {OUT}.png and .pdf; cursor ended at {cur.y * H_IN:.2f} in from the bottom")
    try:
        import steinmetzlab_style as sls
        issues = sls.check_figure(fig, min_font_pt=10)
        print("sls.check_figure:", "no issues" if not issues else "")
        for issue in issues:
            print("  ", issue)
    except ImportError:
        print("steinmetzlab_style not installed: check_figure not run")


if __name__ == "__main__":
    main()
