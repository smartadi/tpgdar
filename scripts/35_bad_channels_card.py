r"""Bad-channel rule, proposed (not approved): the match of the bad-trial rule (MATH §1.1), compared across the channels of a run
instead of across one channel's trials. Which channels it would drop, what that changes, and the method card.

The bad-trial rule compares each channel with its own median, so it cannot find a channel that is off in every trial. Channel 0 on
11-12 is one (MATH §14, item 14). This script computes the proposed measure and what it would drop. It changes no fit and no
loader; the rule goes into the loaders only after Aditya approves its method block (L-2026-12-22-d).

  m_i   the median over all trials of the run of atanh c_{n,i}, with c the match of MATH §1.1 (the correlation about zero of
        channel i's change per sample with the mean change of its graph neighbours, outside the windows of that section)
  R_i   (m_i - M) / S, with M the median of m_j over the run's channels and S = 1.4826 times the median of |m_j - M|
  rule  drop channel i from the run if R_i < -4, the cut of the bad-trial rule. Then rebuild the graph without it and apply the
        bad-trial rule to what is left.
  g_i   the channel's size: the slope of its trace on its neighbours' mean trace, sum x xbar / sum xbar^2 over all trials and
        samples, data centred per trial. For description only; the rule does not use it.

Runs: H 2021-11-12 (script 12's loader); 2021-08-23 no stim, 2021-11-11 no light and 2021-11-11 light (script 14's), all trials.
Channel 0 also on 2021-07-28 and 2021-08-04, the only other sessions whose list of good channels has it.

Run:  .venv\Scripts\python scripts/35_bad_channels_card.py      (about 25 s; recordings read only)
Outputs:
  out/35_bad_channels.log        per run: every channel's median c, R, size and number of neighbours; the channels below 3, 4 and
                                 5 spreads; how many clean channels would cross the cut by chance (simulated); channel 0 on
                                 11-12: its match and size, its best match to any other channel, and the sessions whose list of
                                 good channels has it, with its match and size there; 11-12 without it: channels, edges, the
                                 trials the bad-trial rule then drops; check_figure's report on the card
  out/35_bad_channels_card.png   the method card: (1) channel 0 and a typical channel, each with its neighbours' mean, in the same
                                 trial of 11-12; (2) R for every channel of the four runs, with the cut. Also .pdf.
"""

from __future__ import annotations

import glob
import importlib
import os
import sys

import numpy as np
from scipy.stats import norm

ROOT =os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
s12 = importlib.import_module("12_tp_vs_gdar_ios")
s14 = importlib.import_module("14_tp_vertices_days")
s34 = importlib.import_module("34_bad_trials_card")
from gdar_tp.bad_trials import CUT, bad_trials, neighbour_match, robust_z, used_changes  # noqa: E402

import steinmetzlab_style as sls  # noqa: E402

OUTDIR = os.path.join(ROOT, "out")
LOG = os.path.join(OUTDIR, "35_bad_channels.log")
CARD = os.path.join(OUTDIR, "35_bad_channels_card")
OTHER_CUTS = (3.0, 5.0)              # for comparison only
CH = 0                               # the channel of MATH §14, item 14
N_SIM, SEED = 20000, 0               # repeats of the four runs in the chance check
KEEP, DROP, NEIGH = sls.PALETTE["indigo"], sls.PALETTE["ochre"], "0.55"


def log(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(msg + "\n")


def match(d):
    """c (trials, channels) as the bad-trial rule computes it."""
    return neighbour_match(d["X"], d["A"], used_changes(d["t"], d["windows"]))


def size(d):
    """g_i: the slope of each channel's trace on its neighbours' mean trace, over all trials and samples; NaN without a neighbour."""
    out = np.full(len(d["ch"]), np.nan)
    for i in np.flatnonzero(d["A"].any(1)):
        x, xb = d["X"][:, :, i], d["X"][:, :, d["A"][i]].mean(2)
        out[i] = (x * xb).sum() / (xb * xb).sum()
    return out


def across_channels(c):
    """R_i, and m_i, M and S, from the match c (trials, channels) of one run. A channel with no neighbour has no match: it is not
    tested and does not enter M or S (none in the four runs)."""
    tested = ~np.isnan(c).all(0)
    m, R = np.full(c.shape[1], np.nan), np.full(c.shape[1], np.nan)
    m[tested] = np.median(np.arctanh(c[:, tested]), 0)
    r, M, S = robust_z(m[tested][:, None])
    R[tested] = r[:, 0]
    return R, m, float(M[0]), float(S[0])


def connected(A):
    reach = np.linalg.matrix_power(A.astype(float) + np.eye(len(A)), len(A)) > 0
    return bool(reach.all())


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    if os.path.exists(LOG):
        os.remove(LOG)
    runs = s34.load_runs()
    res = {}
    log("per run, all trials: each channel's usual match m_i = median over trials of atanh c, and R_i, m_i against the run's other "
        "channels")
    for name, d in runs.items():
        c = match(d)
        R, m, M, S = across_channels(c)
        g, nb = size(d), d["A"].sum(1)
        res[name] = dict(c=c, R=R, m=m, g=g)
        log(f"\n{name}: {len(c)} trials, {len(R)} channels; M {M:.3f} (c {np.tanh(M):.3f}), S {S:.3f}")
        log("  channel: median c, R, size, neighbours")
        for i in np.argsort(R):
            log(f"  {int(d['ch'][i]):2d}: {np.tanh(m[i]):.2f}, {R[i]:+.2f}, {g[i]:.2f}, {int(nb[i])}")
        for k in (CUT,) + OTHER_CUTS:
            log(f"  {'PROPOSED ' if k == CUT else ''}R below -{k:g}: channels {[int(v) for v in d['ch'][R < -k]]}")
    every = np.sort(np.concatenate([v["R"] for v in res.values()]))
    rng = np.random.default_rng(SEED)
    sims = [robust_z(rng.standard_normal((len(v["R"]), N_SIM)))[0] for v in res.values()]
    log(f"\nall four runs: {len(every)} channels; the lowest R {', '.join(f'{v:+.2f}' for v in every[:4])}. Clean channels below the "
        f"cut by chance, in the four runs together (normal m_i, {N_SIM:,} simulated sets, seed {SEED}): "
        + "; ".join(f"-{k:g}: {sum((s < -k).sum() for s in sims) / N_SIM:.3f}" for k in (3.0, 4.0, 5.0)))

    d, q = runs["11-12"], res["11-12"]
    j = list(d["ch"]).index(CH)
    cj, X = q["c"][:, j], d["X"]
    others = np.arange(len(d["ch"])) != j
    rms = np.sqrt((X ** 2).mean((0, 1)))
    dX = np.diff(X, axis=1)[:, used_changes(d["t"], d["windows"])].reshape(-1, X.shape[2])
    norm2 = (dX ** 2).sum(0)
    cc = (dX.T @ dX) / np.sqrt(np.outer(norm2, norm2))
    np.fill_diagonal(cc, -1)
    log(f"\nchannel {CH} on 11-12: c over its {len(cj)} trials {cj.min():.2f} to {cj.max():.2f}, median {np.median(cj):.2f}; the other "
        f"channels' medians {np.median(q['c'][:, others], 0).min():.2f} to {np.median(q['c'][:, others], 0).max():.2f}")
    log(f"  size {q['g'][j]:.2f} of its neighbours' mean, the others {q['g'][others].min():.2f} to {q['g'][others].max():.2f}; RMS "
        f"{rms[j]:.1f} uV, the others {rms[others].min():.1f} to {rms[others].max():.1f} uV")
    b = int(np.argmax(cc[j]))
    log(f"  its changes match channel {int(d['ch'][b])} best, correlation {cc[j, b]:.2f}; every other channel's best match is "
        f"{cc[others].max(1).min():.2f} to {cc[others].max(1).max():.2f}")
    log(f"  in a symmetric GDAR with signals scaled this way, the weights of an edge in its two directions would have to differ "
        f"1 / size^2 = {1 / q['g'][j] ** 2:.1f} times")
    has, hasnt = [], []
    for path in sorted(glob.glob(os.path.join(os.path.dirname(s12.SEGS), "H_*.npz"))):
        date = os.path.basename(path)[2:-4]
        with np.load(path, allow_pickle=True) as z:
            (has if CH in z["channels"] else hasnt).append(date)
    log(f"  the lab's list of good channels has channel {CH} on {', '.join(has)}, and not on {', '.join(hasnt)}")
    for date in has:
        if date == "2021-11-12":
            continue
        e = s14.load(date, None, drop_bad=False)
        e["windows"] = s12.STEPS
        i = list(e["ch"]).index(CH)
        ce = match(e)
        log(f"  {date} ({len(ce)} trials, no stimulation): channel {CH} median c {np.median(ce[:, i]):.2f}, size {size(e)[i]:.2f}, "
            f"R {across_channels(ce)[0][i]:+.2f}, {int(e['A'][i].sum())} neighbours")

    A2, X2 = d["A"][np.ix_(others, others)], X[:, :, others]
    before, _ = bad_trials(X, d["A"], d["t"], d["windows"])
    after, _ = bad_trials(X2, A2, d["t"], d["windows"])
    R2 = across_channels(neighbour_match(X2, A2, used_changes(d["t"], d["windows"])))[0]
    log(f"\n11-12 without channel {CH}: {int(others.sum())} of {len(others)} channels, {int(A2.sum() / 2)} of {int(d['A'].sum() / 2)} "
        f"edges, {int(A2.sum(1).min())} to {int(A2.sum(1).max())} neighbours per channel, one connected graph {connected(A2)}; the "
        f"bad-trial rule drops trials {d['num'][after].tolist()} (with channel {CH}: {d['num'][before].tolist()}); the lowest R "
        f"among the channels left {R2.min():+.2f}")
    pairs = sum(v["c"].size for v in res.values()) - len(cj)
    whole = next(k for k in range(1, 10) if pairs * norm.cdf(-k) < 1)
    log(f"  the bad-trial rule's cut without channel {CH}: {pairs:,} channel-trials in the four runs, expected crossings at 4 "
        f"{pairs * norm.cdf(-4):.2f} (normal r), smallest whole number with fewer than one {whole}")

    typ = int(np.argsort(q["m"])[len(q["m"]) // 2])
    kept = np.flatnonzero(~before)
    n = int(kept[np.argsort(cj[kept])[len(kept) // 2]])
    log(f"card example: trial {int(d['num'][n])}, channel {CH}'s trial of median c among those the bad-trial rule keeps; channel "
        f"{int(d['ch'][typ])}, the channel of median match on 11-12, in the same trial")
    card(runs, res, j, typ, n, every)


def card(runs, res, j, typ, n, every):
    sls.use("talk")
    W, H = 203.0, 256.0
    fig = sls.figure(W, H)
    fig.set_layout_engine("none")
    head, body, eq, tick = 14, 12, 14, 11

    def text(x, top, s, **kw):
        kw.setdefault("fontsize", body)
        return fig.text(x / W, (H - top) / H, s, va="top", **kw)

    def axes(x, top, w, h):
        return fig.add_axes([x / W, (H - top - h) / H, w / W, h / H])

    d, q = runs["11-12"], res["11-12"]
    ch, t = d["ch"], d["t"]
    text(10, 6, f"Bad channels: channel {CH} is off in every trial of 11-12", fontsize=16, weight="bold")
    text(10, 15, "MATH §1.1 · proposed 2026-12-22 · H, four runs: 11-12, 08-23, 11-11 no light and light", fontsize=11, color="0.4")

    # 1: channel 0 and a typical channel, the same trial
    text(10, 25, f"1   Channel {CH} records about a third of the signal", fontsize=head, weight="bold")
    span = max(np.ptp(d["X"][n][:, d["A"][i]].mean(1)) for i in (typ, j))
    for top, i, col in zip((40.0, 72.0), (typ, j), (KEEP, DROP)):
        ax = axes(14, top, 166, 24)
        x, xb = d["X"][n, :, i], d["X"][n][:, d["A"][i]].mean(1)
        for a, b in d["windows"]:
            ax.axvspan(a, b, color="0.92", lw=0, zorder=0)
        ax.plot(t, xb, color=NEIGH, lw=0.9)
        ax.plot(t, x, color=col, lw=0.9)
        ax.set_xlim(t[0], t[-1])
        lo, hi = min(x.min(), xb.min()), max(x.max(), xb.max())
        ax.set_ylim(0.5 * (lo + hi) - 0.6 * span, 0.5 * (lo + hi) + 0.6 * span)
        ax.axis("off")
        text(14, top - 6, f"Channel {int(ch[i])}, trial {int(d['num'][n])}: c = {q['c'][n, i]:.2f}, size {q['g'][i]:.2f}", color=col)
        text(180, top - 6, "Mean of its neighbours", color=NEIGH, ha="right")
    y0 = ax.get_ylim()[0]
    ax.plot([t[-1] - 200, t[-1]], [y0, y0], color="k", lw=1.5, clip_on=False)
    ax.plot([t[-1], t[-1]], [y0, y0 + 50], color="k", lw=1.5, clip_on=False)
    ax.text(t[-1] - 100, y0 - 0.03 * span, "200 ms", ha="center", va="top", fontsize=body)
    ax.text(t[-1] + 15, y0 + 25, "50 µV", ha="left", va="center", fontsize=body)
    for a, b in d["windows"]:
        ax.text(0.5 * (a + b), y0 - 0.03 * span, "step, left out", ha="center", va="top", fontsize=body, color="0.5")
    cj = q["c"][:, j]
    text(10, 106, f"c is the match of the bad-trial rule. For channel {CH} it is {cj.min():.2f} to {cj.max():.2f} over the session, for the"
                  f"\nothers {np.median(np.delete(q['c'], j, 1), 0).min():.2f} to {np.median(np.delete(q['c'], j, 1), 0).max():.2f} "
                  "(medians). Size is the slope of a channel's trace on its neighbours' mean\n(shown only; the rule does not use it).",
         linespacing=1.5)

    # 2: the rule across channels
    text(10, 130, "2   The rule: compare each channel's usual match with the other channels'", fontsize=head, weight="bold")
    ax = axes(32, 141, 140, 54)
    rng = np.random.default_rng(0)
    for p, (name, v) in enumerate(res.items()):
        jit = p + 0.24 * (rng.permutation(len(v["R"])) / (len(v["R"]) - 1) - 0.5)
        out = v["R"] < -CUT
        ax.scatter(jit[~out], v["R"][~out], s=12, color=KEEP, lw=0, clip_on=False)
        ax.scatter(jit[out], v["R"][out], s=22, color=DROP, lw=0, clip_on=False)
        for i in np.flatnonzero(out):
            ax.text(jit[i] + 0.09, v["R"][i], f"channel {int(runs[name]['ch'][i])}", color=DROP, va="center", fontsize=body)
    ax.axhline(-CUT, color=DROP, lw=0.9, ls=(0, (4, 3)))
    yt = s34.cover(every[0], every[-1], 2.0)
    ax.set_yticks(yt)
    ax.set_ylim(yt[0], yt[-1])
    ax.set_xticks(range(len(res)), ["11-12", "08-23", "11-11\nno light", "11-11\nlight"])
    ax.set_xlim(-0.4, len(res) - 0.6)
    ax.text(len(res) - 0.57, -CUT, f"cut −{CUT:g}", color=DROP, va="center", ha="left", fontsize=body, clip_on=False)
    ax.set_ylabel("R, one dot per channel", fontsize=body)
    ax.tick_params(labelsize=tick)
    ax.tick_params(axis="x", length=0)
    sls.spines_to_ticks(ax)
    ax.spines["bottom"].set_visible(False)
    text(W / 2, 210, r"$R_i = \dfrac{m_i - M}{S}, \qquad M = \mathrm{median}_j\ m_j, \qquad "
                     r"S = 1.4826\ \mathrm{median}_j\ |m_j - M|$", fontsize=eq, ha="center")
    text(W / 2, 226, rf"drop channel $i$ from the run if $R_i < -{CUT:g}$", fontsize=eq, ha="center")
    text(10, 236, "$m_i$: the channel's median atanh c over all trials of the run, as in the bad-trial rule. The cut is\n"
                  f"the same. It drops {int((every < -CUT).sum())} of {len(every)} channels; the next lowest R is "
                  f"−{abs(every[1]):.1f}. No model's gain was used.", linespacing=1.5)

    issues = sls.check_figure(fig, min_font_pt=6)
    log("\ncheck_figure on the card: " + ("nothing reported" if not issues else "; ".join(str(i) for i in issues)))
    paths = sls.save(fig, CARD)
    log("wrote " + ", ".join(os.path.basename(str(p)) for p in paths))


if __name__ == "__main__":
    main()
