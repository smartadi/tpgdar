r"""Figures for the TP-GDAR methods paper (repo smartadi/tpgdar_paper), in the lab style, from cached results only.

Nothing is fitted or scored here.  Every quantity is read from the saved outputs of scripts 13, 14, 15, 16, 18, 21, 22 and
24, through those scripts' own helpers where they exist, so each number matches the run log it came from:
  cache/13_vertices_H_2021-11-12_overlap1_mask.pkl       (script 13, default fit, 2026-12-01; log cache/13_run_default.log)
  cache/13_vertices_H_2021-11-12_overlap1_mask_null.pkl  (script 13 --null, MATH 8.7; log cache/13_run_overlap1_mask_null.log)
  cache/14_days_overlap1_mask.pkl                        (script 14, default fit; log cache/14_run_overlap1_mask.log)
  cache/15_nine_node.pkl, cache/16_few_inputs.pkl         (scripts 15 and 16; logs cache/15_run.log, cache/16_run.log)
  cache/21_binless_synthetic.pkl, cache/21_binless_check2.npz (script 21, MATH 15.9)
  out/22_check3.pkl                                      (script 22, MATH 15.10)
  out/24_ios.pkl, out/24_ios_f{0..4}.npz                  (script 24 on the recordings, MATH 15.11)
  out/24_ios_null.pkl, out/24_ios_f{0..4}_null.npz        (script 24 --null on the MATH 15.12 null, run ended 2026-12-14;
                                                          readout 1 is checked against its log, out/24_ios_null.log)
plus the electrode positions of H 2021-11-12 (script 12's position file and the channel list of the segment file; read only).

Display rules made here (no number depends on them):
  - Vertex roles in the binned fit, for colour only: move = largest mean weight over the four move bins; hold = of the rest,
    largest mean weight over the four hold bins; post = of the rest, largest mean weight over the four post bins (rank 3);
    any vertex left is "other".  The same rule as script 14's rank2() for move and rest (MATH 11.4, not approved).
  - Model B's vertex roles: the rule of scripts/make_deck_figures_b.py, approved by Aditya 2026-12-14 for the deck: move =
    largest mean causal weight 0 to 300 ms after go; after touch = of the other three, largest 250 to 450 ms after touch.
    Applied the same way to the null run, as that script does.  The figure names the two colours by the rule ("Largest
    after go", "Largest after touch"), not by a role, since on the null the rule picks a vertex in every fold as well.
  - Colours: move indigo, post / after touch ochre, hold teal, other gray, in every figure.  Model rows and controllers in
    black and grays, so no colour has two meanings.  The MATH 15.12 null in Fig. 5a is rose, a colour used nowhere else.
  - Edge maps: each edge's coefficient summed over the K = 16 lags (as scripts 13 and 14 draw them).

Run:  .venv\Scripts\python scripts/paper_figures.py [--copy-to <tpgdar_paper>\figures]
Outputs (out/paper_figs/; each figure as a vector PDF and a PNG on white, drawn at IEEE column widths, 88.9 or 182 mm):
  fig1_model       a: electrode graph of H 2021-11-12; b: rank 3 vertex edge maps (evoked left in), shared colour scale;
                   c: the vertex weights over the 16 warped bins, jackknife SE band
  fig2_synthetic   a: model B weights around a planted switch (check 2, w = 40, mu = 0.1), training windows and held-out causal
                   weights; b, c: sets 1 and 2 of check 3, validation gain (fold 1) against test gain (fold 0) for all 15
                   (w, mu) pairs, chosen pair ringed
  fig3_gain        held-out gain over GDAR, rank 2, rank 3 and 16 separate fits, per session and the null, evoked left in (a)
                   and removed (b); fold SE
  fig4_weights     rank 2 vertex weights over the 16 bins on the four session-conditions, evoked left in (top) and removed
                   (bottom); right: correlation of the move-minus-rest edge map with 11-12's
  fig5_modelB      a: held-out gain over GDAR of five rows on H 2021-11-12, pooled (SE over trials) and per test fold, on
                   the recordings and on the MATH 15.12 null; b, c: B's mean causal weights on the recordings' test trials
                   aligned at go and at touch, every vertex of every fold; d, e: the same on the null's test trials; the
                   windows the two colour roles are chosen in are shaded, and a dashed line marks four equal weights
  fig6_control     a: true closed-loop spectral radius over p, two unstable ends, median and range over 20 plants;
                   b: plants of 20 stable at every p against the number of inputs, two unstable ends
  numbers.json     every number drawn, with its source, so the paper quotes none by hand
  checks.txt       sls.check_figure output for each figure
"""

import argparse
import importlib
import json
import os
import pickle
import re
import shutil
import sys

import numpy as np

ARGS = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ARGS.add_argument("--copy-to", default=None, help="folder to copy the figure PDFs into (the paper repo's figures/)")
OPTS = ARGS.parse_args()
sys.argv = sys.argv[:1]          # the imported scripts read flags such as --null and --quick from sys.argv at import

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402

import steinmetzlab_style as sls  # noqa: E402

from gdar_tp.sym_tp import theta_of  # noqa: E402

s12 = importlib.import_module("12_tp_vs_gdar_ios")
s13 = importlib.import_module("13_tp_vertices_ios")
s14 = importlib.import_module("14_tp_vertices_days")
s15 = importlib.import_module("15_nine_node_control")
s16 = importlib.import_module("16_nine_node_few_inputs")
s21 = importlib.import_module("21_binless_synthetic")
s22 = importlib.import_module("22_binless_check3")
s24 = importlib.import_module("24_binless_ios")

OUT = os.path.join(ROOT, "out", "paper_figs")
C13 = os.path.join(ROOT, "cache", "13_vertices_H_2021-11-12_overlap1_mask.pkl")
C13_NULL = os.path.join(ROOT, "cache", "13_vertices_H_2021-11-12_overlap1_mask_null.pkl")
C14 = os.path.join(ROOT, "cache", "14_days_overlap1_mask.pkl")
C21 = os.path.join(ROOT, "cache", "21_binless_synthetic.pkl")
C21_CHECK2 = os.path.join(ROOT, "cache", "21_binless_check2.npz")
C22 = os.path.join(ROOT, "out", "22_check3.pkl")

ONE, TWO = 88.9, 182.0           # IEEE column widths, mm (IEEE Author Center, "Resolution and Size")
LABEL_PT, TICK_PT = 9, 8         # IEEE asks for type of "approximately 9-10 point" at full size
MIN_FONT = 8
K = s13.K
NSUB = s13.NSUB
PHASES = s12.PHASES

INDIGO, OCHRE = sls.PAIR
TEAL = sls.CATEGORICAL[2]
ROLE_COL = {"move": INDIGO, "post": OCHRE, "after touch": OCHRE, "hold": TEAL, "other": "0.55"}
SESSIONS = (("11-12", "11-12 no stim"), ("08-23", "08-23 no stim"), ("11-11 unlit", "11-11 no light"),
            ("11-11 lit", "11-11 light"))
VARIANTS = (("felix", "Evoked left in"), ("induced", "Evoked removed"))

NUM = {}                         # everything drawn, for numbers.json
CHECKS = []


# ----------------------------------------------------------------------------------------------------------- helpers

def load(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def axes_mm(fig, x, y, w, h):
    """Axes at x, y (lower left) with width w and height h, all in mm from the figure's lower left corner."""
    W, H = (s * 25.4 for s in fig.get_size_inches())
    return fig.add_axes([x / W, y / H, w / W, h / H])


def letter(fig, x, y, s):
    """Bold panel letter with its top left corner at x, y (mm from the figure's lower left), so a row shares one baseline."""
    W, H = (q * 25.4 for q in fig.get_size_inches())
    return fig.text(x / W, y / H, s, ha="left", va="top", fontsize=LABEL_PT, fontweight="bold",
                    gid="steinmetzlab-panel-label")


def category_axis(ax, labels):
    """Rows of a dot plot: one label per row, no spine and no tick marks, first row on top."""
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def ticks(ax, values, axis="x", labels=None):
    """Set the ticks, put the limits on the end ticks and end the spine there."""
    if axis == "x":
        ax.set_xticks(values, labels) if labels is not None else ax.set_xticks(values)
        ax.set_xlim(values[0], values[-1])
    else:
        ax.set_yticks(values, labels) if labels is not None else ax.set_yticks(values)
        ax.set_ylim(values[0], values[-1])
    sls.spines_to_ticks(ax)


def pooled_gain(res_v, key):
    """Held-out gain over GDAR pooled over the 5 folds and its fold SE, as scripts 13 and 14 log it."""
    g = res_v["full"][key]["gain"] if key != "per" else res_v["per"]
    cnt = res_v["cnt"]
    se = (g.sum(1) / cnt.sum(1)).std(ddof=1) / np.sqrt(g.shape[0])
    return float(g.sum() / cnt.sum()), float(se)


def binned_roles(lam):
    """Role of each vertex from its weights over the 16 bins (rule in the docstring)."""
    left = list(range(lam.shape[1]))
    roles = {}
    for name, bins in (("move", slice(2 * NSUB, 3 * NSUB)), ("hold", slice(0, NSUB)), ("post", slice(3 * NSUB, 4 * NSUB))):
        if not left:
            break
        v = left[int(np.argmax(lam[bins, left].mean(0)))]
        roles[v] = name
        left.remove(v)
    for v in left:
        roles[v] = "other"
    return roles


def edge_sums(phi, R, N):
    th = theta_of(phi, R, N)
    return sum(th[:, k * N:(k + 1) * N] for k in range(K))


def graph_1112():
    """Electrode positions, channels and adjacency of H 2021-11-12, as script 12's load() builds them (positions only)."""
    with np.load(s12.SEGS, allow_pickle=True) as z:
        ch = z["channels"]
    ch = ch[~np.isin(ch, s12.BAD)]
    with open(s12.POS, "rb") as fh:
        p = pickle.load(fh)
    pos = np.array([p[int(c)] for c in ch], float)
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    A = (d <= s12.GRAPH_TH + 1e-9) & (d > 0)
    return pos, ch, A


def phase_axis(ax, y_text=None):
    """x axis over the 16 warped bins: phase names centred under each phase, light lines at the phase boundaries."""
    ax.vlines([b * NSUB for b in range(1, 4)], 0, 1, color="0.85", lw=0.5, zorder=0)   # weights run 0 to 1
    ax.set_xticks([0, 4, 8, 12, 16], [])
    ax.set_xlim(0, 16)
    for q, name in enumerate(PHASES):
        ax.text(q * NSUB + NSUB / 2, -0.04, name.capitalize(), transform=ax.get_xaxis_transform(), ha="center",
                va="top", fontsize=TICK_PT)
    sls.spines_to_ticks(ax)


def finish(fig, stem):
    issues = sls.check_figure(fig, min_font_pt=MIN_FONT)
    CHECKS.append(f"== {stem}")
    CHECKS.extend(str(i) for i in issues)
    for i in issues:
        print(f"check {stem}:", i)
    paths = sls.save(fig, os.path.join(OUT, stem))
    plt.close(fig)
    print("saved", [str(p) for p in paths])
    return paths


# ------------------------------------------------------------------------------------------------- figure 1: model

def fig1(c13):
    pos, ch, A = graph_1112()
    res = c13["felix"]
    N = len(ch)
    assert res["R"].shape[1] == K * (N + int(np.triu(A, 1).sum())), "graph does not match the cached fit"
    f = res["full"][3]
    lam, se, rho, phi = f["poly"]["lam"], f["lam_se"], f["poly"]["rho"], f["poly"]["phi"]
    roles = binned_roles(lam)
    order = sorted(range(len(roles)), key=lambda v: ("hold", "move", "post", "other").index(roles[v]))
    S = [edge_sums(phi[v], res["R"], N) for v in range(len(phi))]
    iu, ju = np.where(np.triu(A, 1))
    vals = np.array([[S[v][a, b] for a, b in zip(iu, ju)] for v in range(len(phi))])
    vmin, vmax = sls.diverging_limits(vals, nice=True)

    pad = 0.08 * np.ptp(pos, axis=0)
    xlim = (pos[:, 0].min() - pad[0], pos[:, 0].max() + pad[0])
    ylim = (pos[:, 1].min() - pad[1], pos[:, 1].max() + pad[1])
    aspect = np.ptp(ylim) / np.ptp(xlim)
    size, gap = 27.0, 2.0
    mh = size * aspect                                       # map height, mm
    c_y, c_h = 6.0, 28.0                                     # panel c: weights over the bins, under the maps
    top_y = c_y + c_h + 11.0                                 # bottom of the map row
    H = top_y + mh + 7.0
    fig = sls.figure(TWO, H)
    segs = [[pos[a], pos[b]] for a, b in zip(iu, ju)]

    ax = axes_mm(fig, 4, top_y, size, mh)
    ax.add_collection(LineCollection(segs, colors="0.6", linewidths=0.8))
    ax.plot(pos[:, 0], pos[:, 1], "o", ms=3.2, color="0.15", clip_on=False)
    ax.set(xlim=xlim, ylim=ylim)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(0.5, -0.04, f"{N} electrodes\n{len(iu)} edges", transform=ax.transAxes, ha="center", va="top")
    letter(fig, 1, H - 1, "a")

    x0 = 42
    maps = []
    for i, v in enumerate(order):
        a = axes_mm(fig, x0 + i * (size + gap), top_y, size, mh)
        lc = LineCollection(segs, array=vals[v], cmap="steinmetzlab_diverging", norm=Normalize(vmin, vmax),
                            linewidths=2.2)
        a.add_collection(lc)
        a.plot(pos[:, 0], pos[:, 1], "o", ms=1.6, color="0.3")
        a.set(xlim=xlim, ylim=ylim)
        a.set_aspect("equal")
        a.axis("off")
        a.set_title(f"{roles[v].capitalize()} vertex", color=ROLE_COL[roles[v]], fontsize=LABEL_PT, pad=2)
        a.text(0.5, -0.04, f"ρ = {rho[v]:.3f}", transform=a.transAxes, ha="center", va="top")
        maps.append((a, lc))
    letter(fig, x0 - 5, H - 1, "b")
    cax = axes_mm(fig, x0 + 4 * (size + gap), top_y + 0.15 * mh, 2, 0.7 * mh)
    cb = fig.colorbar(maps[0][1], cax=cax)
    cb.set_ticks([vmin, 0, vmax])
    cb.ax.tick_params(length=0)
    cb.outline.set_visible(False)
    cb.set_label("Edge coefficient,\nsum over lags", fontsize=TICK_PT)

    ax = axes_mm(fig, x0, c_y, 4 * size + 3 * gap, c_h)
    x = np.arange(16) + 0.5
    for v in order:
        c = ROLE_COL[roles[v]]
        ax.fill_between(x, np.clip(lam[:, v] - se[:, v], 0, 1), np.clip(lam[:, v] + se[:, v], 0, 1), color=c, alpha=0.25,
                        lw=0)
        ax.plot(x, lam[:, v], color=c, lw=1.2)
    phase_axis(ax)
    ticks(ax, [0, 0.5, 1], axis="y")
    ax.set_ylim(-0.04, 1)                                    # weights of 0 sit just above the x axis line
    ax.set_ylabel("Weight")
    letter(fig, x0 - 14, c_y + c_h + 4, "c")

    NUM["fig1"] = dict(source=os.path.relpath(C13, ROOT), variant="evoked left in", rank=3, n_channels=N,
                       n_edges=int(len(iu)), roles={int(v + 1): roles[v] for v in roles},
                       spectral_radius={int(v + 1): float(rho[v]) for v in range(len(rho))},
                       colour_limits=[float(vmin), float(vmax)],
                       weights={s13.bin_name(g): [round(float(a), 4) for a in lam[g]] for g in range(16)},
                       weights_jackknife_se={s13.bin_name(g): [round(float(a), 4) for a in se[g]] for g in range(16)})
    return finish(fig, "fig1_model")


# -------------------------------------------------------------------------------------------- figure 2: synthetic

def fig2():
    r21 = load(C21)
    r22 = load(C22)
    w, mu = 40, 0.1
    rows, mask, fits = s21.scored(r21, 2)
    r = fits[(3, w, mu)]
    d = np.load(C21_CHECK2)
    sw, ts, keep, train = d["switch"], d["ts"], d["keep"], d["train"]
    te = r21[2]["te"]
    rel = np.arange(-66, 67)                                  # samples from the switch, -198 to +198 ms
    des = s21.make_design(keep & train[:, None], ts, w)
    at, qt = r["alpha_w"][des.win], des.s - sw[des.trial]
    ok = r21[2]["keep_te"] & (np.arange(len(ts)) >= w)[None]
    ae, qe = r["alpha_te"][ok], (ts[None] - sw[te][:, None])[ok]
    med_tr = np.array([np.median(at[qt == q]) for q in rel])
    med_te = np.array([np.median(ae[qe == q]) for q in rel])

    H = 94
    fig = sls.figure(ONE, H)
    ax = axes_mm(fig, 18, 58, 66, 30)
    t = rel * s21.DT
    ax.plot(t, med_tr, color="0.1", lw=1.2)
    ax.plot(t, med_te, color="0.1", lw=1.2, ls="--")
    sls.reference_line(ax, x=0)
    ticks(ax, [-200, 0, 200], axis="x")
    ticks(ax, [0, 0.5, 1], axis="y")
    ax.set_xlabel("Time from the planted switch (ms)")
    ax.set_ylabel("Median position,\nhold (0) to move (1)")
    k = np.argmin(np.abs(med_tr - 0.7))
    ax.text(t[k] - 10, med_tr[k], "Training windows", va="center", ha="right", fontsize=TICK_PT)
    k = np.argmin(np.abs(t - 60))
    ax.text(t[k] + 8, med_te[k] - 0.04, "Held out, causal", va="top", ha="left", fontsize=TICK_PT)
    letter(fig, 1, H - 1, "a")
    NUM["fig2a"] = dict(source=os.path.relpath(C21, ROOT), check=2, w=w, mu=mu,
                        median_lag_ms_note="see MATH 15.9 for the logged switch errors")

    NUM["fig2bc"] = {}
    for i, name in enumerate(("1", "2")):
        tab, _ = s22.inner_table(r22, name)
        orows, m0 = s22.outer_rows(r22, name)
        pairs = sorted(k for k in tab)
        val = np.array([tab[k][0] for k in pairs])
        test = np.array([s22.gain_rows(orows, m0, ("s21", k), "GDAR")[0] for k in pairs])
        ch = r22["choice"][name]
        pick = pairs.index((ch["w"], ch["mu"]))
        best = int(np.argmax(test))
        a = axes_mm(fig, 18 + i * 38, 12, 28, 28)
        a.plot(val, test, "o", ms=3.5, mfc="white", mec="0.2", mew=0.8, clip_on=False)
        a.plot(val[pick], test[pick], "o", ms=3.5, color="0.1", clip_on=False)
        a.plot(val[pick], test[pick], "o", ms=8, mfc="none", mec="0.1", mew=0.8, clip_on=False)
        lo = np.floor(min(val.min(), test.min()) * 20) / 20
        hi = np.ceil(max(val.max(), test.max()) * 20) / 20
        lim = [lo, hi]
        sls.reference_line(a, unity=True)
        ticks(a, lim, axis="x")
        ticks(a, lim, axis="y")
        a.set_title(f"Set {name}", fontsize=LABEL_PT, pad=2)
        letter(fig, 1 + i * 40, 46, "bc"[i])
        if i == 0:
            a.set_ylabel("Test gain over\nGDAR (nats/sample)")
            a.set_xlabel("Validation gain over GDAR (nats/sample)", x=1.18)
            a.annotate("Chosen", (val[pick], test[pick]), xytext=(-7, 3), textcoords="offset points", ha="right",
                       va="bottom", fontsize=TICK_PT)
        NUM["fig2bc"][name] = dict(source=os.path.relpath(C22, ROOT), pairs=[list(map(float, k)) for k in pairs],
                                   validation_gain=[round(float(x), 4) for x in val],
                                   test_gain=[round(float(x), 4) for x in test],
                                   chosen=[ch["w"], ch["mu"]], hindsight_best=list(map(float, pairs[best])),
                                   chosen_is_hindsight_best=bool(pick == best))
    return finish(fig, "fig2_synthetic")


# ------------------------------------------------------------------------------------------------- figure 3: gains

def fig3(c13, c13n, c14):
    runs = [("11-12", c13)] + [(lab, c14[key]) for lab, key in SESSIONS[1:]] + [("Null", c13n)]
    models = ((2, "Rank 2", dict(marker="o", mfc="white", mec="0.1", color="0.1")),
              (3, "Rank 3", dict(marker="o", mfc="0.1", mec="0.1", color="0.1")),
              ("per", "16 separate fits", dict(marker="D", mfc="0.6", mec="0.6", color="0.6", ms=3)))
    H = 64
    fig = sls.figure(ONE, H)
    NUM["fig3"] = {}
    x0, w, gap = 19, 29, 8
    for c, (v, vname) in enumerate(VARIANTS):
        ax = axes_mm(fig, x0 + c * (w + gap), 10, w, 40)
        for y, (lab, run) in enumerate(runs):
            for dy, (key, mname, st) in zip((-0.28, 0, 0.28), models):
                g, se = pooled_gain(run[v], key)
                ax.errorbar(g, y + dy, xerr=se, fmt=st["marker"], ms=st.get("ms", 3.5), mfc=st["mfc"], mec=st["mec"],
                            ecolor=st["color"], elinewidth=0.8, capsize=0, clip_on=False)
                NUM["fig3"].setdefault(vname, {}).setdefault(lab, {})[mname] = [round(g, 4), round(se, 4)]
        category_axis(ax, [lab for lab, _ in runs] if c == 0 else [""] * len(runs))
        ticks(ax, [0, 0.4, 0.8], axis="x")
        ax.set_title(vname, fontsize=LABEL_PT, pad=2)
        letter(fig, 1 if c == 0 else x0 + w + 2, 56, "ab"[c])
        if c == 0:
            ax.set_xlabel("Gain over GDAR (nats/sample)", x=1 + gap / (2 * w))
    handles = [plt.Line2D([], [], ls="none", marker=st["marker"], ms=st.get("ms", 3.5), mfc=st["mfc"], mec=st["mec"])
               for _, _, st in models]
    fig.legend(handles, [m for _, m, _ in models], loc="upper center",
               bbox_to_anchor=((x0 + w + gap / 2) / ONE, 1.0), ncol=3, frameon=False, handletextpad=0.2,
               columnspacing=1.0, fontsize=TICK_PT, borderaxespad=0.3)
    NUM["fig3"]["sources"] = [os.path.relpath(p, ROOT) for p in (C13, C14, C13_NULL)]
    return finish(fig, "fig3_gain")


# ----------------------------------------------------------------------------------------------- figure 4: days

def fig4(c13, c14):
    pos, ch12, A12 = graph_1112()
    runs = [("11-12", dict(ch=ch12, A=A12, felix=c13["felix"], induced=c13["induced"]))]
    runs += [(lab, c14[key]) for lab, key in SESSIONS[1:]]
    H = 83
    fig = sls.figure(TWO, H)
    x0, w, h, gap = 15, 28, 26, 4
    y0 = 49                                                    # bottom of the top row, mm
    NUM["fig4"] = {}
    for r, (v, vname) in enumerate(VARIANTS):
        ref = None
        cors = []
        for c, (lab, run) in enumerate(runs):
            N = len(run["ch"])
            res = run[v]
            p = res["full"][2]["poly"]
            lam, se = p["lam"], res["full"][2]["lam_se"]
            roles = binned_roles(lam)
            ax = axes_mm(fig, x0 + c * (w + gap), y0 - r * (h + 12), w, h)
            x = np.arange(16) + 0.5
            for vv in sorted(roles, key=lambda q: ("hold", "move", "post", "other").index(roles[q])):
                col = ROLE_COL[roles[vv]]
                ax.fill_between(x, np.clip(lam[:, vv] - se[:, vv], 0, 1), np.clip(lam[:, vv] + se[:, vv], 0, 1), color=col,
                                alpha=0.25, lw=0)
                ax.plot(x, lam[:, vv], color=col, lw=1.1)
            phase_axis(ax)
            ticks(ax, [0, 1], axis="y")
            ax.set_ylim(-0.04, 1)
            if c == 0:
                ax.set_ylabel(f"{vname}\nweight")
            else:
                ax.set_yticklabels([])
            if r == 0:
                ax.set_title(lab, fontsize=LABEL_PT, pad=2)
            _, diff, _ = s14.rank2(res, N)
            iu, ju = np.where(np.triu(run["A"], 1))
            edges = {(int(run["ch"][a]), int(run["ch"][b])): diff[a, b] for a, b in zip(iu, ju)}
            if ref is None:
                ref = edges
            else:
                common = sorted(set(ref) & set(edges))
                cc = float(np.corrcoef([ref[e] for e in common], [edges[e] for e in common])[0, 1])
                cors.append((lab, cc, len(common)))
            NUM["fig4"].setdefault(vname, {})[lab] = dict(roles={int(q + 1): roles[q] for q in roles},
                                                         weights=[[round(float(a), 4) for a in row] for row in lam])
        bx = x0 + 4 * (w + gap) - gap + 22
        ax = axes_mm(fig, bx, y0 - r * (h + 12), TWO - bx - 5, h)
        for y, (lab, cc, n) in enumerate(cors):
            ax.plot([0, cc], [y, y], color="0.6", lw=0.8)
            ax.plot(cc, y, "o", ms=3.5, color="0.1", clip_on=False)
            NUM["fig4"][vname].setdefault("edge_r_with_11-12", {})[lab] = [round(cc, 3), n]
        category_axis(ax, [lab for lab, _, _ in cors])
        ticks(ax, [0, 0.5, 1], axis="x")
        sls.reference_line(ax, x=0)
        if r == 0:
            ax.set_title("Edge r with\n11-12", fontsize=LABEL_PT, pad=2)
            letter(fig, bx - 20, H - 1, "b")
        else:
            ax.set_xlabel("Correlation")
    letter(fig, 1, H - 1, "a")
    NUM["fig4"]["sources"] = [os.path.relpath(p, ROOT) for p in (C13, C14)]
    NUM["fig4"]["note"] = "rank 2; edge r: move-minus-rest edge map summed over lags, shared channel pairs (script 14 rank2)"
    return finish(fig, "fig4_weights")


# ------------------------------------------------------------------------------------------------ figure 5: model B

B_ROWS = (("clock", "Clock"), ("two-stage, chosen w", "Two-stage"), (("fixed + kicks", 3), "Fixed + kicks"),
          (("B", 0), "B, no kicks"), (("B", 3), "B + kicks"))
WINDOW_MS = (-600, 600)
MOVE_MS, AFTER_MS = (0, 300), (250, 450)
EQUAL = 0.25                     # four equal weights: the dashed line on the weight panels
RUNS_B = {"recordings": (s24.RES, s24.DATA),
          "null": (os.path.join(s24.OUTDIR, "24_ios_null.pkl"), os.path.join(s24.OUTDIR, "24_ios_f{f}_null.npz"))}
NULL_LOG = os.path.join(s24.OUTDIR, "24_ios_null.log")
NULL_COL = sls.CATEGORICAL[3]   # rose: the null data, in this figure only (gray is the "other" vertices in b to e)
B_STYLE = {"recordings": dict(pooled="0.1", fold="0.4", dy=-0.22),     # each row: recordings above, null below
           "null": dict(pooled=NULL_COL, fold=NULL_COL, dy=0.12)}
FOLD_DY = 0.14                   # a run's fold dots sit this far under its pooled point
assert s24.RES.endswith("24_ios.pkl"), "script 24 was imported with --null or --quick"


def b_curves(res, data):
    """Per test fold: B's mean causal weights on the test trials aligned at go and at touch, and the two colour roles with
    their window means (the rule in the docstring, as scripts/make_deck_figures_b.py applies it)."""
    lo, hi = (int(round(t / s24.DT)) for t in WINDOW_MS)
    out = []
    for f in range(s24.NF):
        ch = res["choice"][f]
        r = s24.fits_of(res, f, "outer", s24.L_CHOICE)[(ch["w"], ch["mu"])]
        d = np.load(data.format(f=f))
        sample = d["ts"] + 1
        sc = res["folds"][f]["info"]["outer"]["sc"]
        lam = r["lam_sc"].astype(float)
        cur = {q: s24.aligned(lam, sample, d["ev"][sc, s24.EVENTS.index(q)], lo, hi) for q in ("go", "touch")}
        t, m = cur["go"]
        k = (t >= MOVE_MS[0]) & (t <= MOVE_MS[1])
        early = np.nanmean(m[k], 0)
        move = int(np.argmax(early))
        t, m = cur["touch"]
        k = (t >= AFTER_MS[0]) & (t <= AFTER_MS[1])
        late = np.nanmean(m[k], 0)
        late[move] = -np.inf
        after = int(np.argmax(late))
        out.append(dict(fold=f, w=ch["w"], mu=ch["mu"], move=move, after=after, move_mean=float(early[move]),
                        after_mean=float(late[after]), **cur))
    return out


def logged_readout1():
    """MATH 15.12 readout 1 as script 24 --null wrote it: G_rec - G_null and its SE."""
    with open(NULL_LOG, encoding="utf-8") as fh:
        hit = re.search(r"G_rec - G_null ([+-]\d+\.\d+) \((\d+\.\d+)\)", fh.read())
    return float(hit.group(1)), float(hit.group(2))


def weight_panel(a, curves, q):
    for c in curves:
        t, m = c[q]
        for v in range(m.shape[1]):
            if v not in (c["move"], c["after"]):
                a.plot(t, m[:, v], color=sls.GRAY, lw=0.6, zorder=1)
    for c in curves:
        t, m = c[q]
        a.plot(t, m[:, c["after"]], color=ROLE_COL["after touch"], lw=0.9, zorder=2)
        a.plot(t, m[:, c["move"]], color=ROLE_COL["move"], lw=0.9, zorder=3)
    a.axvspan(*(MOVE_MS if q == "go" else AFTER_MS), color="0.92", lw=0, zorder=0)
    ticks(a, [-600, 0, 600], axis="x")
    ticks(a, [0, 0.5, 1], axis="y")
    sls.reference_line(a, x=0)
    sls.reference_line(a, y=EQUAL)


def fig5():
    res = {run: load(p) for run, (p, _) in RUNS_B.items()}
    folds = tuple(range(s24.NF))
    H = 110
    fig = sls.figure(TWO, H)
    ax = axes_mm(fig, 28, 11, 44, 88)
    NUM["fig5"] = dict(source=os.path.relpath(s24.RES, ROOT), gains={},
                       null_source=os.path.relpath(RUNS_B["null"][0], ROOT), null_gains={})
    pooled = {}
    for run, st in B_STYLE.items():
        out = NUM["fig5"]["gains" if run == "recordings" else "null_gains"]
        for y, (key, lab) in enumerate(B_ROWS):
            m, se, per_fold, n = s24.pooled(res[run], folds, key, "GDAR")
            yy = y + st["dy"]
            ax.plot(per_fold, [yy + FOLD_DY] * len(per_fold), "o", ms=2.5, mfc="white", mec=st["fold"], mew=0.6,
                    clip_on=False)
            ax.errorbar(m, yy, xerr=se, fmt="o", ms=4, color=st["pooled"], elinewidth=0.9, capsize=0, clip_on=False)
            out[lab] = dict(gain=round(m, 4), se=round(se, 4), per_fold=[round(x, 4) for x in per_fold], n_targets=int(n))
            pooled[run, lab] = (m, se)
        for a, b, lab in ((("B", 3), ("fixed + kicks", 3), "B + kicks less fixed + kicks"),
                          (("B", 3), "two-stage, chosen w", "B + kicks less two-stage")):
            m, se, per_fold, n = s24.pooled(res[run], folds, a, b)
            out[lab] = dict(gain=round(m, 4), se=round(se, 4), per_fold=[round(x, 4) for x in per_fold])
            pooled[run, lab] = (m, se)
    # MATH 15.12 readout 1: G_rec - G_null with SE sqrt(SE_rec^2 + SE_null^2), as script 24 --null computes and logs it
    (gr, ser), (gn, sen) = (pooled[run, "B + kicks less fixed + kicks"] for run in ("recordings", "null"))
    diff, se_diff = gr - gn, float(np.hypot(ser, sen))
    assert (round(diff, 4), round(se_diff, 4)) == logged_readout1(), "readout 1 differs from out/24_ios_null.log"
    NUM["fig5"]["readout1"] = dict(G_rec=round(gr, 4), se_rec=round(ser, 4), G_null=round(gn, 4), se_null=round(sen, 4),
                                   diff=round(diff, 4), se_diff=round(se_diff, 4), n_se=round(diff / se_diff, 2),
                                   checked_against=os.path.relpath(NULL_LOG, ROOT))
    sls.reference_line(ax, x=0)
    category_axis(ax, [lab for _, lab in B_ROWS])
    ticks(ax, [0, 0.2, 0.4], axis="x")
    ax.set_xlabel("Gain over GDAR (nats/sample)")
    for run, lab in (("recordings", "Recordings"), ("null", "Null")):     # direct labels on the first row
        m, se = pooled[run, B_ROWS[0][1]]
        ax.text(m + se + 0.02, B_STYLE[run]["dy"], lab, color=B_STYLE[run]["pooled"], va="center", ha="left",
                fontsize=TICK_PT)
    letter(fig, 1, H - 1, "a")

    NUM["fig5"]["roles"], NUM["fig5"]["null_roles"] = [], []
    rows = (("recordings", 63, "Recordings", ("b", "c"), 10), ("null", 11, "Null", ("d", "e"), 8))
    top = {}
    for run, y0, title, letters, dl in rows:
        curves = b_curves(res[run], RUNS_B[run][1])
        NUM["fig5"]["roles" if run == "recordings" else "null_roles"] = [
            dict(fold=c["fold"], w=c["w"], mu=c["mu"], move_vertex=c["move"] + 1, after_touch_vertex=c["after"] + 1,
                 move_window_mean=round(c["move_mean"], 4), after_window_mean=round(c["after_mean"], 4))
            for c in curves]
        top[run] = max(float(np.nanmax(c[q][1])) for c in curves for q in ("go", "touch"))
        for i, (x0, q) in enumerate(((90, "go"), (138, "touch"))):
            a = axes_mm(fig, x0, y0, 38, 36)
            weight_panel(a, curves, q)
            if run == "null":
                a.set_xlabel(f"Time from {q} (ms)")
            if i == 0:
                a.set_ylabel("Mean causal weight")
                a.set_title(title, loc="left", fontsize=LABEL_PT)
                letter(fig, 76, y0 + 36 + dl, letters[0])
            else:
                a.set_yticklabels([])
                letter(fig, 131, y0 + 36 + dl, letters[1])
            if run == "recordings":
                lab, col = (("Largest after go", ROLE_COL["move"]) if q == "go"
                            else ("Largest after touch", ROLE_COL["after touch"]))
                a.text(600, 1.0, lab, color=col, va="top", ha="right", fontsize=TICK_PT)
    NUM["fig5"]["largest_mean_weight_drawn"] = {k: round(v, 4) for k, v in top.items()}
    return finish(fig, "fig5_modelB")


# ------------------------------------------------------------------------------------------------ figure 6: control

OPEN_ST = dict(color="0.62", ls="-")          # one line style per controller, the same in both panels
POOLED_ST = dict(color="0.45", ls="--")
FAMILY_ST = dict(color="0.45", ls=":")
LMI_ST = dict(color="0.05", ls="-")


def fig6():
    c15 = load(s15.CACHE)["scenarios"]["two unstable"]
    c16 = load(s16.CACHE)
    H = 54
    fig = sls.figure(ONE, H)
    ax = axes_mm(fig, 13, 11, 30, 36)
    p = s15.P_DENSE
    styles = (("open loop", "Open loop", OPEN_ST), ("pooled LQR", "Pooled LQR", POOLED_ST), ("polytopic", "LMI", LMI_ST))
    NUM["fig6a"] = dict(source=os.path.relpath(s15.CACHE, ROOT), case="two unstable", n_plants=len(c15))
    for key, lab, st in styles:
        rho = np.array([r["rho"][key] for r in c15])
        ax.fill_between(p, rho.min(0), rho.max(0), color=st["color"], alpha=0.2, lw=0)
        ax.plot(p, np.median(rho, 0), lw=1.0, color=st["color"], ls=st["ls"])
        NUM["fig6a"][lab] = dict(median_worst=round(float(np.median(rho.max(1))), 3))
    sls.reference_line(ax, y=1)
    ticks(ax, [0, 0.5, 1], axis="x")
    ticks(ax, [0, 0.5, 1, 1.5], axis="y")
    ax.set_xlabel("Scheduling variable p")
    ax.set_ylabel("True spectral radius")
    ax.text(0.5, 1.05, "Open loop", color=OPEN_ST["color"], ha="center", va="bottom", fontsize=TICK_PT)
    ax.text(0.03, 0.66, "Pooled LQR", color=POOLED_ST["color"], ha="left", va="bottom", fontsize=TICK_PT)
    ax.text(0.5, 0.27, "LMI", color=LMI_ST["color"], ha="center", va="bottom", fontsize=TICK_PT)
    letter(fig, 1, H - 1, "a")

    ax = axes_mm(fig, 55, 11, 30, 36)
    Ms = sorted(s16.PLACEMENT)
    rs = [r for r in c16 if r["case"] == "two unstable"]
    series = (("LMI", lambda r: s16.stable(r["poly"]), dict(LMI_ST, marker="o")),
              ("LQR family", lambda r: s16.stable(r["pick"]), dict(FAMILY_ST, marker="s")),
              ("Pooled LQR", lambda r: s16.stable(r["lqr"]["pooled"][1.0]), dict(POOLED_ST, marker="^")))
    NUM["fig6b"] = dict(source=os.path.relpath(s16.CACHE, ROOT), case="two unstable", M=Ms)
    for lab, fn, st in series:
        n = [sum(fn(r) for r in rs if r["M"] == M) for M in Ms]
        ax.plot(Ms, n, ms=3, lw=1.0, clip_on=False, **st)
        NUM["fig6b"][lab] = n
    only_lmi = sum(s16.stable(r["poly"]) and not any(s16.stable(x) for x in r["family"])
                   for r in rs if r["M"] <= 3)
    NUM["fig6b"]["stabilised by the LMI and by no family gain, M <= 3"] = int(only_lmi)
    ticks(ax, [1, 2, 3, 5, 9], axis="x")
    ticks(ax, [0, 10, 20], axis="y")
    ax.set_xlabel("Inputs")
    ax.set_ylabel("Stable plants (of 20)")
    letter(fig, 45, H - 1, "b")
    handles = [plt.Line2D([], [], lw=1.0, ms=3, **st) for _, _, st in series]
    ax.legend(handles, [lab for lab, _, _ in series], loc="lower right", frameon=False, fontsize=TICK_PT,
              handlelength=1.6, handletextpad=0.4, borderpad=0, borderaxespad=0.3, labelspacing=0.3)
    return finish(fig, "fig6_control")


def main():
    os.makedirs(OUT, exist_ok=True)
    sls.use("paper", fontsize=LABEL_PT)
    plt.rcParams.update({"xtick.labelsize": TICK_PT, "ytick.labelsize": TICK_PT, "legend.fontsize": TICK_PT})
    c13, c13n, c14 = load(C13), load(C13_NULL), load(C14)
    made = []
    made += fig1(c13)
    made += fig2()
    made += fig3(c13, c13n, c14)
    made += fig4(c13, c14)
    made += fig5()
    made += fig6()
    with open(os.path.join(OUT, "numbers.json"), "w", encoding="utf-8") as fh:
        json.dump(NUM, fh, indent=1, ensure_ascii=False)
    with open(os.path.join(OUT, "checks.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(CHECKS) + "\n")
    print("wrote", os.path.join(OUT, "numbers.json"), "and checks.txt")
    if OPTS.copy_to:
        for pth in made:
            if str(pth).endswith(".pdf"):
                shutil.copy2(pth, OPTS.copy_to)
                print("copied", pth, "->", OPTS.copy_to)


if __name__ == "__main__":
    main()
