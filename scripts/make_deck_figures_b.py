r"""Talk figures of model B on H 2021-11-12 (MATH §15.11) for the IOS deck, in the lab style (steinmetzlab_style, talk).

Approved by Aditya 2026-12-14: "Approve" (gate block "a figure script for the deck's two model B slides; it reads the saved
recordings run and fits or scores nothing"), including the colour rule for the vertex roles below.

Nothing is fitted here.  Every number comes from the saved run of scripts/24_binless_ios.py (out/24_ios.pkl and
out/24_ios_f{0..4}.npz), read through script 24's own functions (test_rows, pooled, aligned), so the gains are the ones in
out/24_ios.log.

Run:  .venv\Scripts\python scripts/make_deck_figures_b.py
      (needs out/24_ios.pkl and out/24_ios_f{0..4}.npz from the full run of script 24 on the recordings)
Outputs (in figures/deck/, git-ignored like the other deck figures):
  b_gain.pdf, b_gain.png        held-out gain over one fixed network (GDAR) of four rows: the fixed network with kicks
                                (L = 3), the clock (start vertices, each target's bin weights), the two-stage row (start
                                vertices, causal weights, chosen w) and B with kicks (L = 3); filled dot = pooled over the
                                five test folds, error bar = SE over the 320 test trials, open dots = each test fold
  b_weights.pdf, b_weights.png  B's causal weights (L = 3) on the test trials, mean over trials aligned at go (left) and at
                                touch (right), every vertex of every test fold; the vertex with the largest mean weight from
                                go to 300 ms after go is drawn in indigo ("move state"), the one of the other three with the
                                largest mean weight from 250 to 450 ms after touch in ochre ("after-touch state"), the rest
                                in gray
  b_numbers.json                the numbers the deck's text quotes, so none is typed by hand
The figure checks (sls.check_figure) and the vertex roles are printed.
"""

import importlib
import json
import os
import pickle
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
s24 = importlib.import_module("24_binless_ios")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import steinmetzlab_style as sls  # noqa: E402

OUT = os.path.join(ROOT, "figures", "deck")
FOLDS = tuple(range(s24.NF))
L = s24.L_CHOICE
ROWS = ((("fixed + kicks", L), "One network\n+ event kicks"),
        ("clock", "16-bin states,\nclock blend"),
        ("two-stage, chosen w", "16-bin states,\nblend from data"),
        (("B", L), "Model B"))
WINDOW_MS = (-600, 600)          # both panels, so they compare by eye
MOVE_MS = (0, 300)               # after go: the move state's window
AFTER_MS = (250, 450)            # after touch: the after-touch state's window
MIN_FONT = 14
TALK_PT = 18                     # the deck's body text is 18 to 20 pt
GAIN_MM = (195, 112)             # drawn at the size it has on the slide (scripts/make_ios_update_deck.py reads these)
WEIGHTS_MM = (300, 122)
FOLD_DY = 0.3                    # the fold dots sit this far under their row's pooled point


def load():
    with open(s24.RES, "rb") as fh:
        return pickle.load(fh)


def gains(res):
    g = {}
    for key, _ in ROWS:
        m, se, per_fold, n = s24.pooled(res, FOLDS, key, "GDAR")
        g[s24.row_label(key)] = dict(gain=m, se=se, per_fold=per_fold, n_targets=n)
    for a, b in ((("B", L), ("fixed + kicks", L)), (("B", L), "two-stage, chosen w"), (("B", L), ("B", 0))):
        m, se, per_fold, n = s24.pooled(res, FOLDS, a, b)
        g[f"{s24.row_label(a)} less {s24.row_label(b)}"] = dict(gain=m, se=se, per_fold=per_fold, n_targets=n)
    return g


def weight_curves(res):
    """Per test fold: times (ms) and the mean causal weights of B's refit (L = 3), aligned at go and at touch."""
    lo, hi = (int(round(t / s24.DT)) for t in WINDOW_MS)
    out = []
    for f in FOLDS:
        ch = res["choice"][f]
        r = s24.fits_of(res, f, "outer", L)[(ch["w"], ch["mu"])]
        d = np.load(s24.DATA.format(f=f))
        sample = d["ts"] + 1
        sc = res["folds"][f]["info"]["outer"]["sc"]
        lam = r["lam_sc"].astype(float)
        cur, cnt = {}, {}
        for q in ("go", "touch"):
            ev = d["ev"][sc, s24.EVENTS.index(q)]
            cur[q] = s24.aligned(lam, sample, ev, lo, hi)
            cnt[q] = trials_per_offset(lam, sample, ev, lo, hi)
        out.append(dict(fold=f, w=ch["w"], mu=ch["mu"], n_trials=int(len(lam)), count=cnt, **cur))
    return out


def trials_per_offset(lam, sample, evq, lo, hi):
    """How many trials go into each point of script 24's aligned() mean (each trial has one target per offset)."""
    cnt = np.zeros(hi - lo + 1, int)
    for k in range(len(lam)):
        rel = sample - evq[k]
        m = (rel >= lo) & (rel <= hi) & ~np.isnan(lam[k, :, 0])
        cnt[np.unique(rel[m] - lo)] += 1
    return cnt


def window_mean(t, m, win):
    k = (t >= win[0]) & (t <= win[1])
    return np.nanmean(m[k], axis=0)


def roles(curves):
    """The vertex roles of each test fold, by the rule in the docstring."""
    for c in curves:
        t, m = c["go"]
        move = int(np.argmax(window_mean(t, m, MOVE_MS)))
        t, m = c["touch"]
        late = window_mean(t, m, AFTER_MS)
        late[move] = -np.inf
        c["move"], c["after"] = move, int(np.argmax(late))
    return curves


def spine_ok(ax, ticks, axis="x"):
    (ax.set_xticks if axis == "x" else ax.set_yticks)(ticks)
    (ax.set_xlim if axis == "x" else ax.set_ylim)(ticks[0], ticks[-1])
    sls.spines_to_ticks(ax)


def apart(ax, pt=8):
    """Move the two spines apart at the corner, so the first tick labels of x and y don't collide."""
    for side in ("left", "bottom"):
        ax.spines[side].set_position(("outward", pt))


def gain_figure(g):
    fig = sls.figure(GAIN_MM[0], GAIN_MM[1])
    ax = fig.add_axes([0.235, 0.18, 0.735, 0.80])
    sls.reference_line(ax, x=0)              # 0 = one fixed network (GDAR), no kicks
    labels = [lab for _, lab in ROWS]
    for y, (key, _) in enumerate(ROWS):
        row = g[s24.row_label(key)]
        color = sls.PAIR[0] if key == ("B", L) else "0.3"
        ax.plot(row["per_fold"], [y - FOLD_DY] * len(row["per_fold"]), "o", ms=6, mfc="white", mec=color, mew=1.3,
                zorder=2, clip_on=False)        # the five test folds, in a strip under the pooled point
        ax.errorbar(row["gain"], y, xerr=row["se"], fmt="o", ms=10, color=color, elinewidth=2, capsize=6, zorder=3,
                    clip_on=False)
    ax.text(0.006, len(ROWS) - 1.5, "One fixed network", color="0.45", va="center", ha="left", fontsize=MIN_FONT)
    ax.set_yticks(range(len(ROWS)), labels)
    lo, hi = -FOLD_DY - 0.1, len(ROWS) - 0.85
    ax.set_ylim(lo, hi)
    spine_ok(ax, [-0.1, 0.0, 0.1, 0.2, 0.3, 0.4])     # B's folds reach +0.307; the kicks row sits at -0.0006
    ax.spines["left"].set_bounds(lo, hi)    # rows are categories with a strip of fold dots under each, so the line
    #                                         runs past the first and last category tick (a lab preference, left on purpose)
    apart(ax)
    ax.set_xlabel("Gain over one fixed network (nats/sample)")
    return fig


def weights_figure(curves):
    fig = sls.figure(WEIGHTS_MM[0], WEIGHTS_MM[1])
    axes = [fig.add_axes([0.075, 0.17, 0.415, 0.80]), fig.add_axes([0.57, 0.17, 0.415, 0.80])]
    for ax, q in zip(axes, ("go", "touch")):
        for c in curves:
            t, m = c[q]
            for v in range(m.shape[1]):
                if v not in (c["move"], c["after"]):
                    ax.plot(t, m[:, v], color=sls.GRAY, lw=1.2, zorder=1)
        for c in curves:
            t, m = c[q]
            ax.plot(t, m[:, c["after"]], color=sls.PAIR[1], lw=1.8, zorder=2)
            ax.plot(t, m[:, c["move"]], color=sls.PAIR[0], lw=1.8, zorder=3)
        sls.reference_line(ax, x=0)
        spine_ok(ax, [-600, -300, 0, 300, 600])
        spine_ok(ax, [0.0, 0.4, 0.8], axis="y")
        apart(ax)
        ax.set_xlabel(f"Time from {q} (ms)")
    axes[0].set_ylabel("Mean weight")
    axes[1].set_yticklabels([])
    return fig, axes


def label_lines(axes, curves):
    """Labels on the data: the move state at its peak after go, the after-touch state at its right end, the rest low."""
    t, _ = curves[0]["go"]
    peak = np.nanmax([c["go"][1][(t >= 100) & (t <= 300), c["move"]].max() for c in curves])
    axes[0].text(330, peak, "Move state", color=sls.PAIR[0], va="center", ha="left")
    t, _ = curves[0]["touch"]
    hi = np.nanmax([c["touch"][1][t >= 0, c["after"]].max() for c in curves])
    axes[1].text(590, min(hi + 0.04, 0.76), "After-touch state", color=sls.PAIR[1], va="bottom", ha="right")
    t, _ = curves[0]["go"]
    start = np.nanmax([np.nanmax(c["go"][1][t <= -500][:, [v for v in range(4) if v not in (c["move"], c["after"])]])
                       for c in curves])
    axes[0].text(-590, min(start + 0.04, 0.76), "Other two states", color="0.45", va="bottom", ha="left")


def main():
    os.makedirs(OUT, exist_ok=True)
    res = load()
    g = gains(res)
    for k, v in g.items():
        print(f"{k}: {v['gain']:+.4f} ({v['se']:.4f}), per fold {' '.join(f'{x:+.4f}' for x in v['per_fold'])}, "
              f"{v['n_targets']} targets")
    curves = roles(weight_curves(res))
    numbers = dict(gains=g, folds=[])
    for c in curves:
        tg, mg = c["go"]
        tt, mt = c["touch"]
        mv = mg[:, c["move"]]
        k = int(np.nanargmax(mv))
        af = mt[:, c["after"]]
        last = int(np.flatnonzero(~np.isnan(af))[-1])
        row = dict(fold=c["fold"], w=c["w"], mu=c["mu"], n_trials=c["n_trials"], move_vertex=c["move"] + 1,
                   after_vertex=c["after"] + 1, move_peak=float(mv[k]), move_peak_ms=float(tg[k]),
                   move_at_go=float(mv[np.argmin(np.abs(tg))]), after_last=float(af[last]), after_last_ms=float(tt[last]),
                   after_at_touch=float(af[np.argmin(np.abs(tt))]),
                   min_trials_go=int(c["count"]["go"].min()), min_trials_touch=int(c["count"]["touch"].min()))
        numbers["folds"].append(row)
        print(f"test fold {row['fold']}: trials behind each point of the mean, at go {row['min_trials_go']} to "
              f"{int(c['count']['go'].max())}, at touch {row['min_trials_touch']} to {int(c['count']['touch'].max())} "
              f"(ends: go {c['count']['go'][0]}, {c['count']['go'][-1]}; touch {c['count']['touch'][0]}, "
              f"{c['count']['touch'][-1]})")
        print(f"test fold {row['fold']} (w {row['w']}, mu {row['mu']:g}, {row['n_trials']} test trials): move = vertex "
              f"{row['move_vertex']}, {row['move_at_go']:.2f} at go, peak {row['move_peak']:.2f} at {row['move_peak_ms']:+.0f} ms; "
              f"after-touch = vertex {row['after_vertex']}, {row['after_at_touch']:.2f} at touch, {row['after_last']:.2f} at "
              f"{row['after_last_ms']:+.0f} ms")

    sls.use("talk", fontsize=TALK_PT)
    fig = gain_figure(g)
    for issue in sls.check_figure(fig, min_font_pt=MIN_FONT):
        print("check b_gain:", issue)
    print("saved", [str(p) for p in sls.save(fig, os.path.join(OUT, "b_gain"))])

    fig, axes = weights_figure(curves)
    label_lines(axes, curves)
    for issue in sls.check_figure(fig, min_font_pt=MIN_FONT):
        print("check b_weights:", issue)
    print("saved", [str(p) for p in sls.save(fig, os.path.join(OUT, "b_weights"))])

    with open(os.path.join(OUT, "b_numbers.json"), "w") as fh:
        json.dump(numbers, fh, indent=1)
    print("wrote", os.path.join(OUT, "b_numbers.json"))


if __name__ == "__main__":
    main()
