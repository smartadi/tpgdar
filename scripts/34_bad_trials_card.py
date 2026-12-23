r"""The bad-trial rule of MATH §1.1 (review finding 1): how closely each channel's changes follow its graph neighbours' in every
trial of the four runs, which trials the rule drops, a check that the loaders drop the same ones, and the method card.

Aditya, 2026-12-22, "Use the defaults", to three questions: drop the whole trial rather than one channel in it; measure each
channel's match to its graph neighbours, which uses no model's gain; fix the cut from that measure across all sessions before
any rerun. Math approved by Aditya 2026-12-22: "Approve" (the block in L-2026-12-22-b, whose numbers this script made). The rule
is `gdar_tp/bad_trials.py`, called in the loaders of scripts 12 and 14. Here it runs on all trials (drop_bad=False).

  c_{n,i}  sum_t dx_{n,i}(t) dbar_{n,i}(t) / sqrt(sum_t dx_{n,i}(t)^2 sum_t dbar_{n,i}(t)^2): dx the change of channel i from
           one sample to the next in trial n, dbar the mean change of its neighbours N_i in the GDAR graph, on the data as
           loaded (MATH §1.1). The sums leave out every change that touches a sample the step mask drops (MATH §1.1): the
           noart step windows (script 12's STEPS, every run) and, in the two 11-11 runs, the light artefact windows (script
           14's ART). Scripts 13, 14, 18 and 24 drop these samples; scripts 12, 12b, 12d and 19 keep the steps in. The
           review's measure (script 33, part 2) is the same over the whole segment; it is kept for comparison.
  r_{n,i}  (atanh c_{n,i} - m_i) / s_i, with m_i the median of atanh c over the run's trials and s_i = 1.4826 times the
           median absolute deviation from m_i.
  rule     drop trial n from every fit and score of its run if min_i r_{n,i} < -4. 4 is the smallest whole number at
           which r, were it normal, would cross the cut less than once in all channel-trials of the four runs.

Runs: H 2021-11-12 (script 12's loader); 2021-08-23 no stim, 2021-11-11 no light and 2021-11-11 light (script 14's).

Run:  .venv\Scripts\python scripts/34_bad_trials_card.py      (about 30 s; recordings read only)
Outputs:
  out/34_bad_trials.log        per run: the changes used, the channels' usual match and spread, the channels with the lowest
                               usual match and their number of neighbours, the trials the rule drops and the channel with
                               the lowest r in each, the same at 3 and 5 spreads, and three other rules for comparison (the
                               review's c over the whole segment, a fixed 0.90 on c, the robust cut on c without atanh);
                               channel 24's examples on 11-12; the trials the loaders of scripts 12 and 14 keep, against the
                               trial numbers of the approved block; check_figure's report on the card
  out/34_bad_trials_card.png   the method card: (1) channel 24 and its neighbours' mean in the trial of median c and the
                               trial of lowest c on 11-12; (2) channel 24's atanh c across 11-12's trials with its median and
                               the cut; (3) min_i r_{n,i} for every trial of the four runs, with the cut. Also .pdf.
"""

from __future__ import annotations

import importlib
import os
import sys

import numpy as np
from scipy.stats import norm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
s12 = importlib.import_module("12_tp_vs_gdar_ios")
s14 = importlib.import_module("14_tp_vertices_days")
from gdar_tp.bad_trials import CUT as CUT_SPREADS  # noqa: E402
from gdar_tp.bad_trials import bad_trials, neighbour_match, robust_z, used_changes  # noqa: E402

import steinmetzlab_style as sls  # noqa: E402

OUTDIR = os.path.join(ROOT, "out")
LOG = os.path.join(OUTDIR, "34_bad_trials.log")
CARD = os.path.join(OUTDIR, "34_bad_trials_card")
OTHER_SPREADS = (3.0, 5.0)   # for comparison only
FIXED_C = 0.90               # the review's cut on c itself, chosen after seeing the gains; for comparison only
EXAMPLE_CH = 24              # the channel of review finding 1
N_SIM, SEED = 2000, 0        # repeats of the four runs in the chance check
# the trial numbers that the approved block says the rule drops (L-2026-12-22-b)
APPROVED = {"11-12": (13, 17, 23, 28, 33, 34, 38, 40, 41), "08-23 no stim": (452,), "11-11 no light": (478,),
            "11-11 light": ()}
KEEP, DROP, NEIGH = sls.PALETTE["indigo"], sls.PALETTE["ochre"], "0.55"


def log(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(msg + "\n")


def load_runs():
    """All trials of the four runs, with their numbers and the windows (ms after target) whose samples the rule leaves out: the
    noart steps in every run and the light artefact in both 11-11 runs, as the loaders pass them."""
    runs = {"11-12": s12.load(drop_bad=False)}
    with np.load(s12.SEGS, allow_pickle=True) as z:
        runs["11-12"]["num"] = z["trial_num"][z["move_ms"] < 3000]
    runs["11-12"]["windows"] = s12.STEPS
    for name, (date, stimmed) in s14.RUNS.items():
        d = s14.load(date, stimmed, drop_bad=False)
        with np.load(s12.SEGS.replace("2021-11-12", date), allow_pickle=True) as z:
            ok = z["move_ms"] < 3000
            if stimmed is not None:
                ok &= z["stimmed"] == stimmed
            d["num"] = z["trial_num"][ok]
        d["windows"] = s12.STEPS + (s14.ART if stimmed is not None else ())
        runs[name] = d
    for name, d in runs.items():
        assert len(d["num"]) == len(d["X"]) and np.all(np.diff(d["num"]) > 0), f"{name}: trials are not in recording order"
    return runs


def chance(runs):
    """Channel-trials below the cut in the four runs when every atanh c is normal and no trial is bad, with m and s estimated from
    the run's own trials as the rule does: mean over N_SIM simulated sets of the four runs, and its SE."""
    rng = np.random.default_rng(SEED)
    count = np.zeros(N_SIM)
    for d in runs.values():
        n, N = len(d["X"]), int(d["A"].any(1).sum())
        for k in range(N_SIM):
            count[k] += (robust_z(rng.standard_normal((n, N)))[0] < -CUT_SPREADS).sum()
    return count.mean(), count.std(ddof=1) / np.sqrt(N_SIM)


def check_loaders(runs):
    """With the rule on, the loaders must return every trial except the approved block's, with the same data and event times."""
    log("\nthe loaders of scripts 12 and 14 with the rule on, against the trial numbers of the approved block:")
    for name, d in runs.items():
        got = s12.load() if name == "11-12" else s14.load(*s14.RUNS[name])
        stay = ~np.isin(d["num"], APPROVED[name])
        assert int((~stay).sum()) == len(APPROVED[name]), f"{name}: a trial number of the block is not in the run"
        same = all(np.array_equal(got[k], d[k][stay] if k in s12.PER_TRIAL else d[k]) for k in got)
        log(f"  {name}: {len(got['X'])} of {len(stay)} trials kept, numbers {list(APPROVED[name])} left out; every array "
            f"{'equals' if same else 'DIFFERS FROM'} the full run without them")
        assert same, f"{name}: the loader does not drop exactly the approved trials"


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    if os.path.exists(LOG):
        os.remove(LOG)
    runs = load_runs()
    res, n_pairs = {}, 0
    log("per run: c, the match of each channel's change per sample to its neighbours' mean change, over the changes outside "
        "the step mask's windows; r on the atanh scale")
    for name, d in runs.items():
        keep = used_changes(d["t"], d["windows"])
        c = neighbour_match(d["X"], d["A"], keep)
        c_all = neighbour_match(d["X"], d["A"])
        drop, r = bad_trials(d["X"], d["A"], d["t"], d["windows"])
        _, m, s = robust_z(np.arctanh(c))
        low = np.nanmin(r, 1)
        res[name] = dict(c=c, c_all=c_all, z=np.arctanh(c), r=r, m=m, s=s, low=low, arg=np.nanargmin(r, 1), drop=drop,
                         n_used=int(keep.sum()))
        n_pairs += int(np.isfinite(r).sum())
        cm = np.nanmedian(c, 0)
        n_nb = d["A"].sum(1)
        log(f"\n{name}: {len(c)} trials, {c.shape[1]} channels ({int(np.isnan(c[0]).sum())} without a neighbour); "
            f"{int(keep.sum())} of {len(keep)} changes per trial used, windows left out {list(d['windows'])} ms")
        log(f"  median c per channel {np.nanmin(cm):.2f} to {np.nanmax(cm):.2f}; the three lowest: "
            + ", ".join(f"channel {int(d['ch'][j])} {cm[j]:.2f} ({int(n_nb[j])} neighbours)" for j in np.argsort(cm)[:3])
            + f"; neighbours per channel {int(n_nb.min())} to {int(n_nb.max())}")
        _, _, sc = robust_z(c)
        log(f"  spread s of atanh c {np.nanmin(s):.3f} to {np.nanmax(s):.3f}; the same spread on c itself "
            f"{np.nanmin(sc):.3f} to {np.nanmax(sc):.3f}")
        for k in (CUT_SPREADS,) + OTHER_SPREADS:
            dk = low < -k
            chans = [int(d["ch"][j]) for j in res[name]["arg"][dk]]
            u, cnt = np.unique(chans, return_counts=True)
            log(f"  {'PROPOSED ' if k == CUT_SPREADS else ''}min_i r below -{k:g}: {int(dk.sum())} of {len(c)} trials dropped, "
                f"trial numbers {d['num'][dk].tolist()}; lowest r on channel(s) {dict(zip(u.tolist(), cnt.tolist()))}")
        ra, _, _ = robust_z(np.arctanh(c_all))
        da = np.nanmin(ra, 1) < -CUT_SPREADS
        rc, _, _ = robust_z(c)
        dc = np.nanmin(rc, 1) < -CUT_SPREADS
        log(f"  for comparison: the review's c over the whole segment, same rule: {int(da.sum())} trials, numbers "
            f"{d['num'][da].tolist()}, {int((da & drop).sum())} of them also dropped by the proposal; any channel with c below "
            f"{FIXED_C:.2f}: {int((np.nanmin(c, 1) < FIXED_C).sum())} trials; the robust cut at {CUT_SPREADS:g} spreads on c "
            f"itself (no atanh): {int(dc.sum())} trials, {int((dc & drop).sum())} of them also dropped by the proposal")

    log(f"\nall four runs: {n_pairs} channel-trials, {sum(len(v['low']) for v in res.values())} trials. The proposal drops "
        f"{sum(int(v['drop'].sum()) for v in res.values())} trials. Expected number of channel-trials below the cut if r were "
        "normal: " + "; ".join(f"{k:g} spreads {n_pairs * norm.cdf(-k):.3f}" for k in (3.0, 4.0, 5.0)))
    sim, se = chance(runs)
    log(f"the same count at {CUT_SPREADS:g} spreads with m and s estimated from each run's own trials, as the rule does: {sim:.2f} "
        f"(SE {se:.2f}; normal atanh c, {N_SIM:,} simulated sets of the four runs, seed {SEED})")
    whole = [k for k in range(1, 10) if n_pairs * norm.cdf(-k) < 1]
    assert whole[0] == CUT_SPREADS, "the cut is not the smallest whole number with fewer than one expected crossing"

    d, q = runs["11-12"], res["11-12"]
    j = list(d["ch"]).index(EXAMPLE_CH)
    nb = [int(x) for x in d["ch"][d["A"][j]]]
    review = np.flatnonzero(q["c_all"][:, j] < FIXED_C)    # the review's 13 trials: its measure, over the whole segment
    log(f"\n11-12, channel {EXAMPLE_CH}: neighbours {nb}; median c {np.nanmedian(q['c'][:, j]):.3f}, m {q['m'][j]:.3f}, "
        f"s {q['s'][j]:.3f}")
    log(f"  the review's {len(review)} trials with its c below {FIXED_C:.2f} (numbers {d['num'][review].tolist()}): the rule "
        f"drops {int(q['drop'][review].sum())}, keeps numbers {d['num'][review][~q['drop'][review]].tolist()}; their r on "
        f"channel {EXAMPLE_CH}: {np.round(np.sort(q['r'][review, j]), 2).tolist()}; trials the rule drops outside them: "
        f"{d['num'][q['drop'] & ~np.isin(np.arange(len(q['drop'])), review)].tolist()}")
    typ = int(np.argsort(q["c"][:, j])[len(q["c"]) // 2])
    bad = int(np.argmin(q["c"][:, j]))
    keep = used_changes(d["t"], d["windows"])
    for label, n in (("median c", typ), ("lowest c", bad)):
        x, xb = d["X"][n, :, j], d["X"][n][:, d["A"][j]].mean(1)
        raw = float((x * xb).sum() / np.sqrt((x * x).sum() * (xb * xb).sum()))
        log(f"  {label}: trial number {int(d['num'][n])}, c {q['c'][n, j]:.3f}, r {q['r'][n, j]:.2f}, dropped "
            f"{bool(q['drop'][n])}; the same correlation on the traces themselves, not their changes, {raw:.3f}")
    check_loaders(runs)
    card(runs, res, j, nb, typ, bad, n_pairs, len(review), int(q["drop"][review].sum()), int(keep.sum()))


def cover(lo, hi, step):
    """Ticks from the step at or below lo to the step at or above hi, so no point lies past an axis end."""
    return np.arange(np.floor(lo / step) * step, np.ceil(hi / step) * step + step / 2, step)


def card(runs, res, j, nb, typ, bad, n_pairs, n_review, n_review_dropped, n_used):
    sls.use("talk")
    W, H = 203.0, 398.0
    fig = sls.figure(W, H)
    fig.set_layout_engine("none")
    head, body, eq, tick = 14, 12, 14, 11

    def text(x, top, s, **kw):
        kw.setdefault("fontsize", body)
        return fig.text(x / W, (H - top) / H, s, va="top", **kw)

    def axes(x, top, w, h):
        return fig.add_axes([x / W, (H - top - h) / H, w / W, h / H])

    text(10, 6, "Bad trials: a channel stops following its neighbours", fontsize=16, weight="bold")
    text(10, 15, "MATH §1.1 · proposed 2026-12-22 · H, four runs: 11-12, 08-23, 11-11 no light and light",
         fontsize=11, color="0.4")

    # 1: the measure, on channel 24 of 11-12
    d, q = runs["11-12"], res["11-12"]
    t = d["t"]
    text(10, 25, "1   c: how closely a channel follows its neighbours", fontsize=head, weight="bold")
    span = max(np.ptp(d["X"][n, :, j]) for n in (typ, bad))
    for top, n, col, what in zip((39.0, 69.0), (typ, bad), (KEEP, DROP), ("median", "lowest")):
        ax = axes(14, top, 166, 22)
        xb = d["X"][n][:, d["A"][j]].mean(1)
        for a, b in d["windows"]:
            ax.axvspan(a, b, color="0.92", lw=0, zorder=0)
        ax.plot(t, xb, color=NEIGH, lw=0.9)
        ax.plot(t, d["X"][n, :, j], color=col, lw=0.9)
        ax.set_xlim(t[0], t[-1])
        mid = 0.5 * (d["X"][n, :, j].max() + d["X"][n, :, j].min())
        ax.set_ylim(mid - 0.55 * span, mid + 0.55 * span)
        ax.axis("off")
        text(14, top - 5, f"Channel {EXAMPLE_CH}, trial {int(d['num'][n])} ({what} c): c = {q['c'][n, j]:.2f}", color=col)
        if n == typ:
            text(180, top - 5, f"Mean of its neighbours {', '.join(map(str, nb))}", color=NEIGH, ha="right")
    y0 = ax.get_ylim()[0]
    ax.plot([t[-1] - 200, t[-1]], [y0, y0], color="k", lw=1.5, clip_on=False)
    ax.plot([t[-1], t[-1]], [y0, y0 + 50], color="k", lw=1.5, clip_on=False)
    ax.text(t[-1] - 100, y0 - 0.03 * span, "200 ms", ha="center", va="top", fontsize=body)
    ax.text(t[-1] + 15, y0 + 25, "50 µV", ha="left", va="center", fontsize=body)
    for a, b in d["windows"]:
        ax.text(0.5 * (a + b), y0 - 0.03 * span, "step", ha="center", va="top", fontsize=body, color="0.5")
    text(W / 2, 101, r"$c_{n,i} = \dfrac{\sum_t\, \Delta x_{n,i}(t)\ \overline{\Delta x}_{n,i}(t)}"
                     r"{\Vert \Delta x_{n,i} \Vert\ \Vert \overline{\Delta x}_{n,i} \Vert}, \qquad "
                     r"\Vert v \Vert^2 = \sum_t\, v(t)^2$", fontsize=eq, ha="center")
    text(10, 119, r"$\Delta x_{n,i}(t)$: channel $i$'s change from one sample to the next in trial $n$."
                  "\n" r"$\overline{\Delta x}_{n,i}(t)$: the mean change of its neighbours in the GDAR graph. The sums"
                  "\nleave out the samples the step mask drops (MATH §1.1): the noart steps (gray), and in"
                  f"\nthe 11-11 runs the light artefact too; {n_used} changes per trial on 11-12 are left."
                  "\nChanges show the sharp edges of a contact fault, as in the review of 2026-12-19.", linespacing=1.5)

    # 2: each channel against its own median
    text(10, 153, "2   r: each channel against its own usual match", fontsize=head, weight="bold")
    ax = axes(32, 163, 128, 46)
    num, zj, out = d["num"], q["z"][:, j], q["drop"]
    ax.scatter(num[~out], zj[~out], s=9, color=KEEP, lw=0, clip_on=False)
    ax.scatter(num[out], zj[out], s=14, color=DROP, lw=0, clip_on=False)
    m, s = q["m"][j], q["s"][j]
    ax.axhline(m, color="0.6", lw=0.9)
    ax.axhline(m - CUT_SPREADS * s, color=DROP, lw=0.9, ls=(0, (4, 3)))
    yt = cover(zj.min(), zj.max(), 0.5)
    xt = cover(num.min(), num.max(), 100)
    ax.set_yticks(yt)
    ax.set_xticks(xt)
    ax.set_ylim(yt[0], yt[-1])
    ax.set_xlim(xt[0], xt[-1])
    ax.text(xt[-1] * 1.01, m, "median m", va="center", ha="left", fontsize=body, color="0.45", clip_on=False)
    ax.text(xt[-1] * 1.01, m - CUT_SPREADS * s, f"m − {CUT_SPREADS:g} s", va="center", ha="left", fontsize=body,
            color=DROP, clip_on=False)
    ax.set_xlabel("Trial number, 11-12", fontsize=body)
    ax.set_ylabel(f"atanh c, channel {EXAMPLE_CH}", fontsize=body)
    ax.tick_params(labelsize=tick)
    sls.spines_to_ticks(ax)
    text(W / 2, 228, r"$r_{n,i} = \dfrac{\mathrm{atanh}\ c_{n,i} - m_i}{s_i}$", fontsize=eq, ha="center")
    text(W / 2, 245, r"$m_i = \mathrm{median}_n\ \mathrm{atanh}\ c_{n,i}, \qquad "
                     r"s_i = 1.4826\ \mathrm{median}_n\ |\mathrm{atanh}\ c_{n,i} - m_i|$", fontsize=eq, ha="center")
    cm = [np.nanmedian(v["c"], 0) for v in res.values()]
    sz = [v["s"] for v in res.values()]
    text(10, 255, f"Channels differ in their usual match: median c from {min(np.nanmin(v) for v in cm):.2f} to "
                  f"{max(np.nanmax(v) for v in cm):.2f} across\nchannels and runs, so one cut on c cannot serve them all. "
                  "Each channel is compared\nwith its own median over its run. On the atanh scale the spread s is similar "
                  f"across\nchannels ({min(np.nanmin(v) for v in sz):.3f} to {max(np.nanmax(v) for v in sz):.3f}). "
                  "Orange: trials the rule drops, for any channel (section 3).", linespacing=1.5)

    # 3: the rule, on every trial of the four runs
    text(10, 286, f"3   The rule: drop the trial if any r is below −{CUT_SPREADS:g}", fontsize=head, weight="bold")
    lo = min(np.nanmin(v["low"]) for v in res.values())
    hi = max(np.nanmax(v["low"]) for v in res.values())
    yt = cover(lo, hi, 2.0)
    for p, (name, v) in enumerate(res.items()):
        ax = axes(34 + p * 42, 308, 34, 36)
        num, low, out = runs[name]["num"], v["low"], v["drop"]
        ax.scatter(num[~out], low[~out], s=5, color=KEEP, lw=0, clip_on=False)
        ax.scatter(num[out], low[out], s=10, color=DROP, lw=0, clip_on=False)
        ax.axhline(-CUT_SPREADS, color=DROP, lw=0.9, ls=(0, (4, 3)))
        ax.set_yticks(yt)
        ax.set_ylim(yt[0], yt[-1])
        ax.set_xticks([num[0], num[-1]])
        ax.set_xlim(num[0], num[-1])
        ax.tick_params(labelsize=tick - 1)
        sls.spines_to_ticks(ax)
        text(34 + p * 42 + 17, 295, f"{name}\n{int(out.sum())} of {len(low)} dropped", fontsize=tick, ha="center",
             linespacing=1.3)
        ax.set_xlabel("Trial number", fontsize=tick)
        if p == 0:
            ax.set_ylabel("Lowest r\nover channels", fontsize=body)
        else:
            ax.set_yticklabels([])
    text(W / 2, 360, rf"drop trial $n$ if $\mathrm{{min}}_i\ r_{{n,i}} < -{CUT_SPREADS:g}$", fontsize=eq, ha="center")
    text(10, 370, f"{CUT_SPREADS:g} is the smallest whole number at which a normal r would cross the cut less than once in\n"
                  rf"all four runs together: $N\,\Phi(-{CUT_SPREADS:g})$ = {n_pairs * norm.cdf(-CUT_SPREADS):.2f} for "
                  f"N = {n_pairs:,} channel-trials. No model's gain was\nused. On 11-12 the rule drops {n_review_dropped} "
                  f"of the {n_review} trials the review found with c below 0.90.", linespacing=1.5)

    issues = sls.check_figure(fig, min_font_pt=6)
    log("\ncheck_figure on the card: " + ("nothing reported" if not issues else "; ".join(str(i) for i in issues)))
    paths = sls.save(fig, CARD)
    log("wrote " + ", ".join(os.path.basename(str(p)) for p in paths))


if __name__ == "__main__":
    main()
