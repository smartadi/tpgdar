r"""Picture card for the brain-like simulation proposal (MATH §16): one page, one numbered section per quantity.

Made for the approval record (hub-math.md, picture card), in the Steinmetz lab style: the lab palette from
steinmetzlab_style 0.2.0, Arial, no box, the layout of scripts/card_25_null.py.  Everything on the card is the
proposal itself, drawn from MATH §16's definitions (the wiring, the five states' weight table, the pulse rule, the
drift).  Nothing is simulated, fitted or controlled: those numbers come after approval, from scripts 26 and 27.
The pulse raster in section 3 is one draw of the proposed pulse rule (seed 0); the drift in section 6 is the
proposed schedule.  The five states are drawn with one line-width scale for all of them.

Run:  .venv\Scripts\python scripts/card_26_brain_network.py
Outputs:
  out/card_26_brain_network.png   the card: 1 G, the wiring; 2 A_v, the five states; 3 u, the pulses during the
                                  recording; 4 the fit; 5 F, the two-site controller; 6 the test on the true network
  out/card_26_brain_network.pdf   the same, vector
  (the states' spectral radii after scaling are printed, as a check of the drawing's input)
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out", "card_26_brain_network")

# lab palette (steinmetzlab_style.colors.PALETTE, 0.2.0): one colour per module, gray for context
INDIGO, OCHRE, TEAL, ROSE, SKY, GRAY = "#2E3A87", "#D08C2E", "#2C8C7C", "#B5495B", "#88CCEE", "#BDBDBD"
MODULE_COLORS = (INDIGO, OCHRE, TEAL, ROSE)
EDGE = "0.25"
FS_T, FS_EQ, FS_TX, FS_AX = 14, 13, 11.5, 11
W_IN, H_IN = 8.0, 20.9

plt.rcParams.update({
    "font.family": "Arial", "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold", "axes.linewidth": 1.0, "xtick.major.width": 1.0, "ytick.major.width": 1.0,
    "xtick.direction": "in", "ytick.direction": "in", "axes.spines.top": False, "axes.spines.right": False,
    "font.size": FS_AX, "xtick.labelsize": FS_AX, "ytick.labelsize": FS_AX, "axes.labelsize": FS_AX,
    "pdf.fonttype": 42,
})

# ---------------------------------------------------------------------------------------------------------------
# MATH §16.2: the wiring.  4 modules of 6 sites: a hub and five ring sites.  Site index = 6 m + k, hub k = 0.
# ---------------------------------------------------------------------------------------------------------------
N_MOD, PER = 4, 6
N_SITES = N_MOD * PER
HUBS = [PER * m for m in range(N_MOD)]
RING = {m: [PER * m + k for k in range(1, PER)] for m in range(N_MOD)}
CENTERS = np.array([[-1.0, 1.0], [1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]])   # modules 1-4 clockwise from top left
RADIUS = 0.45

STATE_NAMES = ("Segregated", "Feedforward", "Focal", "Hubs", "Global")
TARGET_RADIUS = {"Segregated": 0.9, "Feedforward": 0.9, "Focal": 1.03, "Hubs": 0.9, "Global": 1.03}
# weight per class of connection before scaling (MATH §16.3); Focal's module-1 weights, 0.15 times that elsewhere
WEIGHTS = {
    "Segregated": dict(self_w=0.5, ring_to_hub=0.1, hub_to_ring=0.1, ring_ring=0.1),
    "Feedforward": dict(self_w=0.5, ring_to_hub=0.05, hub_to_ring=0.05, ring_ring=0.05, border_fwd=0.4),
    "Focal": dict(self_w=0.5, ring_to_hub=0.2, hub_to_ring=0.2, ring_ring=0.2, hub_hub=0.03,
                  module_gain=(1.0, 0.15, 0.15, 0.15)),
    "Hubs": dict(self_w=0.4, ring_to_hub=0.15, hub_to_ring=0.15, ring_ring=0.02, hub_hub=0.25),
}
PULSE_RATE, N_SAMPLES_TRIAL = 0.05, 200
DRIFT_SAMPLES = 2000


def positions():
    pos = np.zeros((N_SITES, 2))
    for m in range(N_MOD):
        pos[HUBS[m]] = CENTERS[m]
        for j, i in enumerate(RING[m]):
            a = np.deg2rad(90 + 72 * j)
            pos[i] = CENTERS[m] + RADIUS * np.array([np.cos(a), np.sin(a)])
    return pos


def wiring(pos):
    """Connection classes as (to, from) pairs, and the border pairs (module m -> m+1) between facing ring sites."""
    cls = {"ring_to_hub": [], "hub_to_ring": [], "ring_ring": [], "hub_hub": [], "border_fwd": [], "border_back": []}
    for m in range(N_MOD):
        for i in RING[m]:
            cls["ring_to_hub"].append((HUBS[m], i))
            cls["hub_to_ring"].append((i, HUBS[m]))
        r = RING[m]
        for j in range(len(r)):
            a, b = r[j], r[(j + 1) % len(r)]
            cls["ring_ring"] += [(a, b), (b, a)]
    for a in range(N_MOD):
        for b in range(N_MOD):
            if a != b:
                cls["hub_hub"].append((HUBS[a], HUBS[b]))
    border = []
    for m in range(N_MOD):
        n = (m + 1) % N_MOD
        src = min(RING[m], key=lambda i: np.linalg.norm(pos[i] - CENTERS[n]))
        dst = min(RING[n], key=lambda i: np.linalg.norm(pos[i] - CENTERS[m]))
        border.append((m, src, dst))
        cls["border_fwd"].append((dst, src, m))
        cls["border_back"].append((src, dst, m))
    G = np.eye(N_SITES, dtype=bool)
    for name, pairs in cls.items():
        for pair in pairs:
            G[pair[0], pair[1]] = True
    return cls, border, G


def spectral_radius(A):
    return float(np.max(np.abs(np.linalg.eigvals(A))))


def build_states(cls, G):
    """The five states of MATH §16.3, each scaled to its spectral radius."""
    states = {}
    for name, w in WEIGHTS.items():
        A = w["self_w"] * np.eye(N_SITES)
        gain = w.get("module_gain", (1.0,) * N_MOD)
        for c in ("ring_to_hub", "hub_to_ring", "ring_ring"):
            for i, j in cls[c]:
                A[i, j] += w.get(c, 0.0) * gain[i // PER]
        for i, j in cls["hub_hub"]:
            A[i, j] += w.get("hub_hub", 0.0)
        for i, j, m in cls["border_fwd"]:
            if m < N_MOD - 1:                    # the chain 1 -> 2 -> 3 -> 4 is open: no 4 -> 1
                A[i, j] += w.get("border_fwd", 0.0)
        states[name] = A
    off = G & ~np.eye(N_SITES, dtype=bool)
    deg = off.sum(1, keepdims=True)
    states["Global"] = 0.45 * np.eye(N_SITES) + 0.45 * off / deg
    return {k: states[k] * (TARGET_RADIUS[k] / spectral_radius(states[k])) for k in STATE_NAMES}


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
        cur.text(s, 0.53, x=0.5, ha="center", fontsize=FS_EQ)
    for line in words:
        cur.text(line, 0.26, fontsize=FS_TX)
    return rect


def draw_network(ax, A, pos, wmax, node_size=34, mark=(), mark_color="k", faint=()):
    """Lines between connected sites, width proportional to the weight on one scale; one-way links as arrows."""
    n = A.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            a_ij, a_ji = A[i, j], A[j, i]
            if max(a_ij, a_ji) <= 0:
                continue
            one_way = min(a_ij, a_ji) <= 0
            lw = 3.2 * max(a_ij, a_ji) / wmax
            if one_way:
                src, dst = (j, i) if a_ij > 0 else (i, j)
                ax.add_patch(FancyArrowPatch(pos[src], pos[dst], arrowstyle="-|>", mutation_scale=7 + 3 * lw,
                                             lw=lw, color=EDGE, shrinkA=4, shrinkB=4, zorder=1))
            else:
                ax.plot(*pos[[i, j]].T, color=EDGE, lw=lw, solid_capstyle="round", zorder=1)
    for m in range(N_MOD):
        idx = [HUBS[m]] + RING[m]
        sizes = [node_size * 2.2] + [node_size] * len(RING[m])
        cols = [GRAY if i in faint else MODULE_COLORS[m] for i in idx]
        ax.scatter(*pos[idx].T, s=sizes, c=cols, zorder=3, linewidths=0)
    for i in mark:
        ax.scatter(*pos[i], s=node_size * 6.5, facecolors="none", edgecolors=mark_color, linewidths=1.6, zorder=4)
    ax.set_xlim(-1.62, 1.62)
    ax.set_ylim(-1.62, 1.62)
    ax.set_aspect("equal")
    ax.axis("off")


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    pos = positions()
    cls, border, G = wiring(pos)
    states = build_states(cls, G)
    off = G & ~np.eye(N_SITES, dtype=bool)
    wmax = max(A[off].max() for A in states.values())
    for k, A in states.items():
        print(f"{k:>11}: spectral radius {spectral_radius(A):.3f}, self-weight {A[0, 0]:.3f}, "
              f"largest link {A[off].max():.3f}")
    print(f"wiring: {int(off.sum())} directed links, {N_SITES} self-weights; border pairs (module, from, to): "
          f"{[(m + 1, s, d) for m, s, d in border]}")
    stim_rec = [HUBS[0], HUBS[2]]
    ring_alt = [next(i for i in RING[m] if not any(i in (s, d) for _, s, d in border)) for m in (1, 3)]
    stim_all = stim_rec + ring_alt
    print(f"stimulated during the recording: sites {stim_all} (hubs of modules 1 and 3, ring sites of 2 and 4)")

    fig = plt.figure(figsize=(W_IN, H_IN))
    cur = Cursor(fig)
    cur.text("A brain-like simulation for the Arbor talk", 0.36, fontsize=16, weight="bold")
    cur.text("MATH §16 · proposed 2026-12-16 · replaces script 08's grid operators and scripts 15-16's "
             "all-site input", 0.2, fontsize=10.5, color="0.35")

    # 1. G: the wiring
    b, h = section(cur, 1, "G: 24 sites in 4 modules", 2.0,
                   [r"$a_{ij}\neq 0$ only if $j\to i$ is in $G$:  100 links, plus 24 self-weights"],
                   ["Each module: a hub (large dot) and 5 sites in a ring. Hubs link to each other. Neighbouring",
                    "modules share one link. The wiring is fixed and known to the fit, as the array graph is now."])
    ax = fig.add_axes((0.3, b, 0.4, h))
    wiring_only = off.astype(float) * wmax * 0.35
    draw_network(ax, wiring_only, pos, wmax, node_size=40)
    for m in range(N_MOD):
        ax.text(*(CENTERS[m] * 1.55), f"{m + 1}", ha="center", va="center", fontsize=FS_AX,
                color=MODULE_COLORS[m], weight="bold")

    # 2. A_v: the five states
    b, h = section(cur, 2, "A_v: five states on the same wiring", 1.55,
                   [r"$A(p)=\sum_{v=1}^{5} w_v(p)\,A_v,\qquad \rho(A_v)=0.9$ or $1.03$"],
                   ["Line width: weight (one scale). Feedforward runs one way, 1 to 2 to 3 to 4. Focal and Global",
                    "run away on their own (spectral radius ρ > 1); the others are stable. p moves the network",
                    "from state to state with script 08's hat weights, in this order."])
    w_ax = 0.9 / 5
    for k, name in enumerate(STATE_NAMES):
        ax = fig.add_axes((0.05 + k * w_ax, b + 0.18 * h, w_ax * 0.96, 0.82 * h))
        draw_network(ax, states[name], pos, wmax, node_size=10)
        fig.text(0.05 + (k + 0.48) * w_ax, b + 0.1 * h, name, ha="center", va="top", fontsize=FS_AX)
        fig.text(0.05 + (k + 0.48) * w_ax, b - 0.05 * h, f"ρ = {TARGET_RADIUS[name]:g}", ha="center", va="top",
                 fontsize=FS_AX, color="0.35")

    # 3. u: single pulses during the recording
    b, h = section(cur, 3, "u: single pulses at 4 sites during the recording", 1.05,
                   [r"$x(t+1)=A(p)\,x(t)+B\,u(t)+e(t),\quad u_m(t)\in\{0,1\},\ \Pr[u_m(t)=1]=0.05,"
                    r"\quad e\sim\mathcal{N}(0,\,0.1^2 I)$"],
                   ["Pulses at random times at two hubs and two ring sites (one draw shown). 21 values of p, 30",
                    "trials of 200 samples each, from rest. The pulses let the fit learn how stimulation enters (B)."],
                   below=0.62)
    rng = np.random.default_rng(0)
    ax = fig.add_axes((0.22, b, 0.7, h))
    labels = ["Hub, module 1", "Hub, module 3", "Ring, module 2", "Ring, module 4"]
    cols = [INDIGO, TEAL, OCHRE, ROSE]
    for r, (lab, col) in enumerate(zip(labels, cols)):
        t = np.where(rng.random(N_SAMPLES_TRIAL) < PULSE_RATE)[0]
        ax.vlines(t, 3 - r - 0.35, 3 - r + 0.35, color=col, lw=1.4)
        ax.text(-6, 3 - r, lab, ha="right", va="center", fontsize=FS_AX, color=col)
    ax.set_xlim(0, N_SAMPLES_TRIAL)
    ax.set_ylim(-0.6, 3.6)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_bounds(0, N_SAMPLES_TRIAL)
    ax.set_xticks([0, 100, 200])
    ax.set_xlabel("Sample in the trial")

    # 4. the fit: script 08's pipeline, plus B
    section(cur, 4, "Â_v, B̂: script 08's fit, plus the input term", 0,
            [r"$\hat\theta_i(p)=\mathrm{arg\,min}_\theta \sum_{n,t}\left(x_i(t+1)-\sum_{j\in G(i)}a_{ij}x_j(t)"
             r"-\sum_m b_{im}u_m(t)\right)^2+\sum_c\lambda_c\theta_c^2$"],
            ["Least squares per p, on the wiring G, summed over trials (ridge 1e-4, scaled per regressor).",
             "Then as script 08: HOSVD, rank from the largest gap, a convex hull with that many vertices.",
             "B̂ is the mean of B̂(p) over p. Pairing: best one-to-one match on the links' |corr|."])

    # 5. F: the two-site controller
    b, h = section(cur, 5, "F: record all 24 sites, stimulate 2", 1.75,
                   [r"$u(t)=F\,x(t),\qquad (\hat A_v+\hat B_S F)^\top P\,(\hat A_v+\hat B_S F)\prec\alpha^2 P"
                    r"\ \ \mathrm{for\ every}\ v$"],
                   ["One fixed gain from the LMI of MATH §12.2 (minimum trace of Q) on the recovered states, at the",
                    "two hubs (black rings). Any mix of the states then decays at least as fast as α^t. α: the",
                    "smallest of 0.9, 0.95, 0.98, 0.995 at which the LMI holds on the fit. The controller never sees p."])
    ax = fig.add_axes((0.3, b, 0.4, h))
    draw_network(ax, wiring_only, pos, wmax, node_size=40, mark=stim_rec)
    ax.text(*(pos[stim_rec[0]] + np.array([-0.62, 0.0])), "stim", ha="right", va="center", fontsize=FS_AX)
    ax.text(*(pos[stim_rec[1]] + np.array([0.62, 0.0])), "stim", ha="left", va="center", fontsize=FS_AX)

    # 6. the test, on the true network
    b, h = section(cur, 6, "The test, on the true network only", 1.0,
                   [r"$\rho(A(p)+B_S F)$ at 41 values of p;   $p(t)$ from 0 to 1 over 2000 samples"],
                   ["Open loop against control while p drifts through all five states (rose: the two that run",
                    "away), noise at every site. Also: the same design from the two ring sites of modules 2 and 4,",
                    "and LQR on one model fitted blind to p (script 16's rival)."],
                   below=0.45)
    ax = fig.add_axes((0.12, b, 0.8, h * 0.8))
    t = np.arange(DRIFT_SAMPLES + 1)
    p = t / DRIFT_SAMPLES
    for k, name in enumerate(STATE_NAMES):
        lo, hi = max(0, (k - 0.5) / 4), min(1, (k + 0.5) / 4)
        run = TARGET_RADIUS[name] > 1
        ax.axvspan(lo * DRIFT_SAMPLES, hi * DRIFT_SAMPLES, color=ROSE if run else GRAY,
                   alpha=0.25 if run else 0.18, lw=0)
        ax.text((lo + hi) / 2 * DRIFT_SAMPLES, 1.08, name, ha="center", va="bottom", fontsize=FS_AX - 1)
    ax.plot(t, p, color="k", lw=1.4)
    ax.set_xlim(0, DRIFT_SAMPLES)
    ax.set_ylim(0, 1)
    ax.set_xticks([0, 1000, 2000])
    ax.set_yticks([0, 1])
    ax.spines["left"].set_bounds(0, 1)
    ax.spines["bottom"].set_bounds(0, DRIFT_SAMPLES)
    ax.set_xlabel("Sample")
    ax.set_ylabel("p")

    fig.savefig(OUT + ".png", dpi=200, facecolor="white")
    fig.savefig(OUT + ".pdf", facecolor="white")
    print(f"wrote {OUT}.png and .pdf; cursor ended at {cur.y * H_IN:.2f} in from the bottom")


if __name__ == "__main__":
    main()
