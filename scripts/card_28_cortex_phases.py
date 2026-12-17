r"""Picture card for the cortex-like simulation proposal (MATH §17): one page, one numbered section per quantity.

Made for the approval record (hub-math.md, picture card), in the Steinmetz lab style (the lab palette of
steinmetzlab_style 0.2.0, Arial, no box), with the layout of scripts/card_26_brain_network.py.  Everything on the card is
the proposal itself, drawn from MATH §17's definitions: the sheet and its links, the four networks' weight table, the
trial's events and the mixing rule.  Nothing is simulated or fitted: activity, fits and their numbers come after
approval.  The trial in section 3 is one draw of the proposed event times and drift (seed 0).

Run:  .venv\Scripts\python scripts/card_28_cortex_phases.py
Outputs:
  out/card_28_cortex_phases.png   the card: 1 G, the sheet and its links; 2 A_v, the four networks; 3 w(t), the mix
                                  over one trial; 4 x, the activity; 5 what is shown before any fit
  out/card_28_cortex_phases.pdf   the same, vector
  (printed: the link counts per class, each network's spectral radius before and after scaling, its self-weight and
  largest link after scaling, and the phase network's weight with no drift at beta = 2 and 4)
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out", "card_28_cortex_phases")

# lab palette (steinmetzlab_style.colors.PALETTE, 0.2.0): one colour per network, grays for context
INDIGO, OCHRE, TEAL, ROSE = "#2E3A87", "#D08C2E", "#2C8C7C", "#B5495B"
FS_T, FS_EQ, FS_TX, FS_AX = 14, 13, 11.5, 11
W_IN, H_IN = 8.0, 16.8

plt.rcParams.update({
    "font.family": "Arial", "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold", "axes.linewidth": 1.0, "xtick.major.width": 1.0, "ytick.major.width": 1.0,
    "xtick.direction": "in", "ytick.direction": "in", "axes.spines.top": False, "axes.spines.right": False,
    "font.size": FS_AX, "xtick.labelsize": FS_AX, "ytick.labelsize": FS_AX, "axes.labelsize": FS_AX,
    "pdf.fonttype": 42,
})

# ---------------------------------------------------------------------------------------------------------------
# MATH §17.2: the sheet.  Electrode i = 10 r + c at column c (0 at the front) and row r.  Areas are column bands.
# ---------------------------------------------------------------------------------------------------------------
NX = NY = 10
N = NX * NY
AREAS = (("PM", (0, 1, 2)), ("M1", (3, 4)), ("S1", (5, 6)), ("PPC", (7, 8, 9)))
AREA_ORDER = [a for a, _ in AREAS]
AREA_OF_COL = {c: a for a, cols in AREAS for c in cols}
BORDER_NAME = {("PM", "M1"): "PM-M1", ("M1", "S1"): "M1-S1", ("S1", "PPC"): "S1-PPC"}
SULCUS_X = 4.5                                     # between M1 (columns 3, 4) and S1 (columns 5, 6)
BUNDLE_COLS, BUNDLE_ROWS, BUNDLE_SHIFT = (1, 2), (3, 4, 5, 6), 6    # (c, r) <-> (c + 6, r): PM patch to PPC patch

# ---------------------------------------------------------------------------------------------------------------
# MATH §17.3: the four networks, one weight per class of link before scaling; self-weight 0.5; radius 0.95 each
# ---------------------------------------------------------------------------------------------------------------
NETWORKS = ("Rest", "Plan", "Move", "Feedback")
COLORS = dict(zip(NETWORKS, (INDIGO, OCHRE, TEAL, ROSE)))
CLASSES = ("PM", "M1", "S1", "PPC", "PM-M1", "M1-S1", "S1-PPC", "bundle")
WEIGHTS = {
    "Rest": {"PM": 0.03, "M1": 0.03, "S1": 0.03, "PPC": 0.03, "PM-M1": 0.03, "M1-S1": 0.03, "S1-PPC": 0.03},
    "Plan": {"PM": 0.10, "PPC": 0.10, "bundle": 0.20},
    "Move": {"PM": 0.06, "M1": 0.12, "PM-M1": 0.12},
    "Feedback": {"M1": 0.06, "S1": 0.12, "PPC": 0.06, "M1-S1": 0.12, "S1-PPC": 0.06},
}
SELF_W, RHO = 0.5, 0.95

# ---------------------------------------------------------------------------------------------------------------
# MATH §17.4: the trial (times in ms re target onset, one sample every 3 ms, as IOS Reach after decimation) and the mix
# ---------------------------------------------------------------------------------------------------------------
DT, T0, T1 = 3.0, -500.0, 1500.0
N_T = int(np.floor((T1 - T0) / DT)) + 1           # 667 samples, -500 to +1498 ms
GO_MS, MOVE_MS, POST_MS = (400.0, 700.0), (250.0, 450.0), 500.0
TAU, BETA, ETA_SD, ETA_SMOOTH = 30.0, 2.0, 0.5, 100.0


def positions():
    i = np.arange(N)
    return np.stack([i % NX, i // NX], axis=1).astype(float)


def links(pos):
    """Undirected links (i, j, class, f): 8-neighbour links with f = 1/distance, and the bundle with f = 1."""
    out = []
    for i in range(N):
        for j in range(i + 1, N):
            d = pos[j] - pos[i]
            if max(abs(d[0]), abs(d[1])) == 1:
                ai, aj = AREA_OF_COL[int(pos[i, 0])], AREA_OF_COL[int(pos[j, 0])]
                cls = ai if ai == aj else BORDER_NAME[tuple(sorted((ai, aj), key=AREA_ORDER.index))]
                out.append((i, j, cls, 1.0 / float(np.hypot(*d))))
    for c in BUNDLE_COLS:
        for r in BUNDLE_ROWS:
            out.append((NX * r + c, NX * r + c + BUNDLE_SHIFT, "bundle", 1.0))
    return out


def spectral_radius(A):
    return float(np.max(np.abs(np.linalg.eigvals(A))))


def build_networks(lk):
    """A_v = (RHO / rho(At_v)) At_v with At_v = SELF_W I + sum_c a_{v,c} L_c (MATH §17.3)."""
    nets, raw = {}, {}
    for v in NETWORKS:
        A = SELF_W * np.eye(N)
        for i, j, c, f in lk:
            a = WEIGHTS[v].get(c, 0.0) * f
            A[i, j] += a
            A[j, i] += a
        raw[v] = spectral_radius(A)
        nets[v] = A * (RHO / raw[v])
    return nets, raw


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def drives(t, go, touch):
    """d_v(t) (MATH §17.4): 1 inside network v's phase and 0 outside, logistic edges of TAU ms; the four sum to 1."""
    def s(t0):
        return sigmoid((t - t0) / TAU)
    plan = s(0.0) - s(go)
    move = s(go) - s(touch)
    post = s(touch) - s(touch + POST_MS)
    return np.stack([1.0 - plan - move - post, plan, move, post])


def drift(rng, n):
    """eta_v(t): white Gaussian noise smoothed by a Gaussian of s.d. ETA_SMOOTH ms, scaled to s.d. ETA_SD."""
    sd = ETA_SMOOTH / DT
    k = np.arange(-int(4 * sd), int(4 * sd) + 1)
    g = np.exp(-0.5 * (k / sd) ** 2)
    g /= np.sqrt((g ** 2).sum())
    out = np.empty((len(NETWORKS), n))
    for v in range(len(NETWORKS)):
        out[v] = np.convolve(rng.standard_normal(n + len(k) - 1), g, mode="valid")
    return ETA_SD * out


def mix(d, eta, beta=BETA):
    """w_v(t) = exp(beta d_v + eta_v) / sum_u exp(beta d_u + eta_u)."""
    z = beta * d + eta
    e = np.exp(z - z.max(0, keepdims=True))
    return e / e.sum(0, keepdims=True)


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


def draw_sheet(ax, pos, lk, A=None, color="0.5", wmax=1.0, lw_max=2.6, node_size=8, labels=False):
    """The sheet: area bands, the sulcus, the electrodes, and the links: all of G (A is None) or A's, width by weight."""
    for k, (a, cols) in enumerate(AREAS):
        ax.axvspan(min(cols) - 0.5, max(cols) + 0.5, color="0.92" if k % 2 == 0 else "0.97", lw=0, zorder=0)
        if labels:
            ax.text(np.mean(cols), NY - 0.25, a, ha="center", va="bottom", fontsize=FS_AX)
    ax.plot([SULCUS_X, SULCUS_X], [-0.5, NY - 0.5], color="0.3", lw=1.4, zorder=0.5)
    for i, j, c, f in lk:
        w = f if A is None else A[i, j]
        if w <= 0:
            continue
        lw = (0.7 * f if c != "bundle" else 1.3) if A is None else lw_max * w / wmax
        col = "0.45" if A is None else color
        if c == "bundle":
            ax.add_patch(FancyArrowPatch(pos[i], pos[j], arrowstyle="-", connectionstyle="arc3,rad=-0.3", lw=lw,
                                         color=col, zorder=1.5, shrinkA=0, shrinkB=0))
        else:
            ax.plot(*pos[[i, j]].T, color=col, lw=lw, solid_capstyle="round", zorder=1)
    ax.scatter(*pos.T, s=node_size, c="0.3", zorder=3, linewidths=0)
    ax.set_xlim(-0.6, NX - 0.4)
    ax.set_ylim(-0.6, NY + (0.75 if labels else 0.0))
    ax.set_aspect("equal")
    ax.axis("off")


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    pos = positions()
    lk = links(pos)
    nets, raw = build_networks(lk)
    off = ~np.eye(N, dtype=bool)
    wmax = max(A[off].max() for A in nets.values())

    counts = {c: sum(1 for _, _, k, _ in lk if k == c) for c in CLASSES}
    print(f"sheet: {N} electrodes; {len(lk)} undirected links: {len(lk) - counts['bundle']} local and "
          f"{counts['bundle']} in the PM-PPC bundle")
    print("  links per class: " + ", ".join(f"{c} {counts[c]}" for c in CLASSES))
    for v in NETWORKS:
        A = nets[v]
        print(f"  {v:>8}: radius before scaling {raw[v]:.4f}, after {spectral_radius(A):.4f}; self-weight "
              f"{A[0, 0]:.4f}; largest link {A[off].max():.4f}; {int((np.triu(A, 1) > 0).sum())} links; "
              f"symmetric: {bool(np.allclose(A, A.T))}")
    w_dom = {b: np.exp(b) / (np.exp(b) + 3.0) for b in (2.0, 4.0)}
    for b in (2.0, 4.0):
        print(f"no drift, beta = {b:g}: the phase's network {w_dom[b]:.3f}, each other {1.0 / (np.exp(b) + 3.0):.3f}")

    rng = np.random.default_rng(0)
    go = rng.uniform(*GO_MS)
    touch = go + rng.uniform(*MOVE_MS)
    t = T0 + DT * np.arange(N_T)
    d = drives(t, go, touch)
    w = mix(d, drift(rng, N_T))
    w0 = mix(d, np.zeros_like(d))
    print(f"card trial (seed 0): {N_T} samples from {t[0]:g} to {t[-1]:g} ms; go {go:.0f} ms, touch {touch:.0f} ms; "
          f"weights sum to 1 within {np.abs(w.sum(0) - 1).max():.1e}; weight range {w.min():.3f} to {w.max():.3f}")

    fig = plt.figure(figsize=(W_IN, H_IN))
    cur = Cursor(fig)
    cur.text("A cortex-like sheet whose networks follow a reach trial", 0.36, fontsize=16, weight="bold")
    cur.text("MATH §17 · proposed 2026-12-16 · simulation only: the fit is proposed after you have seen the data",
             0.2, fontsize=10.5, color="0.35")

    # 1. G: the sheet and its links
    b, h = section(cur, 1, "G: 100 electrodes on a cortex-like sheet", 2.6,
                   [r"$a_{ij}\neq 0$ only for neighbours (weight $\propto$ 1/distance) or the PM–PPC bundle"],
                   ["Four areas front to back, as on a sensorimotor strip: premotor, motor, sensory, parietal. The",
                    "dark line is the central sulcus. Each electrode links to its 8 neighbours; 8 long links (arcs)",
                    "join a premotor patch to a parietal patch. The fit will be told G, as it is told the array graph."])
    ax = fig.add_axes((0.27, b, 0.46, h))
    draw_sheet(ax, pos, lk, labels=True)

    # 2. A_v: the four networks
    b, h = section(cur, 2, "A_v: four networks, each with its own links", 1.75,
                   [r"$\tilde A_v=0.5\,I+\sum_c a_{v,c}\,L_c,\qquad A_v=\frac{0.95}{\rho(\tilde A_v)}\,\tilde A_v$"],
                   ["Line width: weight, one scale for all four. Rest links the whole sheet weakly; Plan joins",
                    "premotor and parietal through the bundle; Move links premotor to motor; Feedback links motor,",
                    "sensory and parietal across the sulcus. All undirected (IOS's symmetric class), ρ = 0.95 each."])
    w_ax = 0.9 / 4
    for k, v in enumerate(NETWORKS):
        ax = fig.add_axes((0.05 + k * w_ax, b + 0.13 * h, w_ax * 0.94, 0.87 * h))
        draw_sheet(ax, pos, lk, A=nets[v], color=COLORS[v], wmax=wmax)
        fig.text(0.05 + (k + 0.47) * w_ax, b + 0.1 * h, v, ha="center", va="top", fontsize=FS_AX + 1,
                 color=COLORS[v], weight="bold")

    # 3. w(t): one trial's mix
    b, h = section(cur, 3, "w(t): the trial sets the mix, and each network drifts", 1.6,
                   [r"$w_v(t)=\frac{\exp(\beta\,d_v(t)+\eta_v(t))}{\sum_u\,\exp(\beta\,d_u(t)+\eta_u(t))},\qquad"
                    r"\beta=2$"],
                   ["d_v is 1 in network v's phase and 0 outside, with 30 ms edges: IOS's hold, plan, move and post.",
                    f"With no drift the phase's network gets {w_dom[2.0]:.3f} of the weight (dashed). η_v: each "
                    "network's own",
                    "slow drift on each trial (s.d. 0.5, smoothed over 100 ms). One trial shown; on every trial go",
                    "comes 400 to 700 ms after target, and touch 250 to 450 ms after go."],
                   below=0.55)
    ax = fig.add_axes((0.1, b, 0.84, h))
    edges = [t[0], 0.0, go, touch, min(touch + POST_MS, t[-1])]
    for k in range(4):
        ax.axvspan(edges[k], edges[k + 1], color="0.92" if k % 2 == 0 else "0.97", lw=0, zorder=0)
        ax.text((edges[k] + edges[k + 1]) / 2, 1.08, NETWORKS[k], ha="center", va="center", fontsize=FS_AX,
                color=COLORS[NETWORKS[k]], weight="bold")
    if edges[-1] < t[-1]:
        ax.axvspan(edges[-1], t[-1], color="0.92", lw=0, zorder=0)
    for k, v in enumerate(NETWORKS):
        ax.plot(t, w0[k], color=COLORS[v], lw=1.0, ls=(0, (3, 2)), zorder=2)
        ax.plot(t, w[k], color=COLORS[v], lw=2.0, zorder=3)
    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0, 1])
    ax.spines["left"].set_bounds(0, 1)
    ax.set_xticks([0.0, go, touch])
    ax.set_xticklabels(["target", "go", "touch"])
    ax.spines["bottom"].set_bounds(t[0], t[-1])
    ax.set_ylabel("Weight")
    ax.set_xlabel("One trial, −500 to +1500 ms around target")

    # 4. x: the activity
    section(cur, 4, "x: activity on the sheet", 0,
            [r"$x(t+1)=\left(\sum_{v=1}^{4} w_v(t)\,A_v\right)x(t)+e(t),\qquad e\sim\mathcal{N}(0,\,I)$"],
            ["One sample every 3 ms, 667 samples per trial, 320 trials, as IOS Reach after decimation. Every A_v",
             "is symmetric with ρ = 0.95, so ||A(t)|| ≤ 0.95 at every sample whatever the weights do: the",
             "activity cannot grow. 2,000 samples of burn-in before each trial; each trial's channel means removed."])

    # 5. shown before any fit
    section(cur, 5, "Shown before any fit", 0, [],
            ["1  the four networks;  2  the true weights on IOS's 16 warped bins, and three single trials;",
             "3  one trial's activity by area;  4  the correlation between electrodes in each phase, which shows",
             "the phases in the data alone. The fit (IOS's warped-bin TP-GDAR, or script 26's) comes after."])

    fig.savefig(OUT + ".png", dpi=200, facecolor="white")
    fig.savefig(OUT + ".pdf", facecolor="white")
    print(f"wrote {OUT}.png and .pdf; cursor ended at {cur.y * H_IN:.2f} in from the bottom")
    try:
        import steinmetzlab_style as sls
        sls.check_figure(fig, min_font_pt=10)
    except ImportError:
        print("steinmetzlab_style not installed: check_figure not run")


if __name__ == "__main__":
    main()
