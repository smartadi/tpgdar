r"""Checks behind docs/REVIEW_2026-12-19.md: which trials carry the gains on H 2021-11-12, how sure the standard errors
are, one unsteady channel, how far the noart steps spread, and which vertices the control example uses.

Nothing is fitted or scored again and no approved method changes.  The script reads saved fits and saved per-target
log-likelihoods, and the recordings through the loaders of scripts 12 and 14 (read only).  The block SE, the coupling
measure and its cuts are diagnostics of this review, not methods of the paper.

  part 1  Gain per trial (mean over the trial's scored targets) of script 24's rows, recordings and null.  Its SE three
          ways: over trials (the paper's, model B section), over the 5 test folds (the paper's, Table III) and over
          consecutive blocks of trials, which keeps slow changes over the session.  Autocorrelation across trials.
  part 2  Coupling of every channel to its graph neighbours: per trial, the correlation of the channel's sample-to-sample
          change with the mean change of its neighbours.  All four session-conditions.
  part 3  Model B's gain on 11-12 in the trials where channel 24's coupling is low and in the rest, for several cuts; the
          rows and the null comparison without those trials (the same trials left out of both runs).
  part 4  Size of noart - lfp after the decimation, per 3 ms step, around the step mask.
  part 5  The control example of scripts 15 and 16: the number of vertices, and the plants only the LMI gain stabilised.
  part 6  Channel 24 against the mean of its neighbours: size of its changes and of the difference, in the low-coupling
          trials and in the rest.

Run:  .venv\Scripts\python scripts/33_review_checks.py          (about 10 s; needs out/24_ios.pkl and _null.pkl)
Outputs:
  out/33_review_checks.log          the printed checks, part by part
  out/33_review_checks.png          11-12: B's gain per trial and channel 24's coupling, against trial number
  out/33_review_checks_traces.png   11-12: channel 24 and its neighbours' mean in the 3 trials with the largest gain of B
                                    and in the trial with the median coupling among the rest
"""

from __future__ import annotations

import importlib
import os
import pickle
import sys

import numpy as np
from scipy.signal import decimate
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
s12 = importlib.import_module("12_tp_vs_gdar_ios")
s13 = importlib.import_module("13_tp_vertices_ios")
s14 = importlib.import_module("14_tp_vertices_days")
s15 = importlib.import_module("15_nine_node_control")
s24 = importlib.import_module("24_binless_ios")

OUTDIR = os.path.join(ROOT, "out")
LOG = os.path.join(OUTDIR, "33_review_checks.log")
FIG = os.path.join(OUTDIR, "33_review_checks")
B3, FK3, CLOCK, TWO = ("B", 3), ("fixed + kicks", 3), "clock", "two-stage, chosen w"
BLOCKS = (10, 20, 40)                # trials per block
CUTS = (0.85, 0.88, 0.90, 0.92)
CUT = 0.90                           # the cut the review page quotes
UNSTEADY = 24


def log(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(msg + "\n")


def load_pickle(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def per_trial(res, a, b="GDAR"):
    """Per trial of the session: the mean over its scored targets of row a less row b, and the number of targets."""
    n = sum(len(res["folds"][f]["info"]["outer"]["sc"]) for f in res["choice"])
    mean, cnt = np.full(n, np.nan), np.zeros(n)
    for f in res["choice"]:
        rows, mask, _ = s24.test_rows(res, f)
        diff = rows[a] - rows[b]
        for k, i in enumerate(res["folds"][f]["info"]["outer"]["sc"]):
            if mask[k].any():
                mean[i], cnt[i] = diff[k][mask[k]].mean(), mask[k].sum()
    return mean, cnt


def block_se(x, size):
    """SE of the mean from the means of consecutive blocks of ``size`` trials."""
    m = np.array([np.nanmean(b) for b in np.array_split(x, round(len(x) / size))])
    return m.std(ddof=1) / np.sqrt(len(m))


def trial_se(x):
    x = x[~np.isnan(x)]
    return x.std(ddof=1) / np.sqrt(len(x))


def weighted(x, c, keep):
    return float(np.nansum((x * c)[keep]) / c[keep].sum())


def coupling(X, A):
    """(trials, channels): correlation of each channel's change per sample with its neighbours' mean change."""
    dX = np.diff(X, axis=1)
    out = np.zeros((len(X), X.shape[2]))
    for c in range(X.shape[2]):
        a, nb = dX[:, :, c], dX[:, :, A[c]].mean(2)
        out[:, c] = (a * nb).sum(1) / np.sqrt((a * a).sum(1) * (nb * nb).sum(1))
    return out


def part1(runs):
    log("=== part 1: gain over GDAR per trial, H 2021-11-12, nats/sample")
    for name, res in runs.items():
        for row in (CLOCK, TWO, B3):
            x, c = per_trial(res, row)
            g = s24.pooled(res, list(res["choice"]), row, "GDAR")
            pf = np.array(g[2])
            y = x - np.nanmean(x)
            ac = [np.nanmean(y[:-k] * y[k:]) / np.nanmean(y * y) for k in (1, 2, 5, 10)]
            srt = np.sort(x * c)[::-1]
            log(f"  {name}, {s24.row_label(row)}: {g[0]:+.4f}; SE over trials {g[1]:.4f}, over folds "
                f"{pf.std(ddof=1) / np.sqrt(len(pf)):.4f}, over blocks of "
                + ", ".join(f"{s} trials {block_se(x, s):.4f}" for s in BLOCKS)
                + f"; median trial {np.nanmedian(x):+.4f}; quarters of the session "
                + " ".join(f"{np.nanmean(q):+.3f}" for q in np.array_split(x, 4))
                + f"; autocorrelation at 1, 2, 5, 10 trials {' '.join(f'{v:+.2f}' for v in ac)}; share of the summed gain in "
                + f"the top 10 trials {srt[:10].sum() / np.nansum(x * c):.1%}")


def part2():
    log("\n=== part 2: coupling of each channel to its graph neighbours, median over trials (lowest trial)")
    D = s12.load(drop_bad=False)         # the review looked at all trials, before the bad-trial rule it led to
    with np.load(s12.SEGS, allow_pickle=True) as z:
        num = z["trial_num"][z["move_ms"] < 3000]
    assert np.all(np.diff(num) > 0), "trials are not in recording order"
    sessions = {"11-12": D}
    for name, (date, stimmed) in s14.RUNS.items():
        sessions[name] = s14.load(date, stimmed, drop_bad=False)
    cp = {}
    for name, d in sessions.items():
        cp[name] = coupling(d["X"], d["A"])
        med, low = np.median(cp[name], 0), cp[name].min(0)
        log(f"  {name} ({len(d['X'])} trials): "
            + "  ".join(f"ch {int(c)} {m:.2f} ({v:.2f})" for c, m, v in zip(d["ch"], med, low)))
    return D, num, cp["11-12"]


def part3(runs, D, num, cp):
    ch = [int(c) for c in D["ch"]]
    r = cp[:, ch.index(UNSTEADY)]
    log(f"\n=== part 3: channel {UNSTEADY} on 11-12 and model B's gain")
    rec, null = runs["recordings"], runs["null"]
    x, c = per_trial(rec, B3)
    top = np.argsort(-x)[:10]
    log(f"  ten trials with the largest gain of B (trial number in the session: gain, coupling of channel {UNSTEADY}): "
        + ", ".join(f"{num[i]}: {x[i]:+.2f}, {r[i]:.2f}" for i in top))
    for cut in CUTS:
        bad = r < cut
        log(f"  coupling below {cut:.2f}: {int(bad.sum())} trials, numbers {num[bad].min()} to {num[bad].max()}, "
            f"{int((num[bad] <= 45).sum())} of them up to trial 45; B's gain there {weighted(x, c, bad):+.4f}, in the rest "
            f"{weighted(x, c, ~bad):+.4f}")
    good = r >= CUT
    log(f"  without the {int((~good).sum())} trials below {CUT:.2f} (scores only, the fits still saw them), nats/sample:")
    for row, base in ((CLOCK, "GDAR"), (TWO, "GDAR"), (B3, "GDAR"), (B3, TWO), (B3, FK3)):
        out = []
        for name, res in runs.items():
            y, cy = per_trial(res, row, base)
            out.append(f"{name} {weighted(y, cy, good):+.4f} (trials {trial_se(y[good]):.4f}, blocks of 20 "
                       f"{block_se(y[good], 20):.4f})")
        log(f"    {s24.row_label(row)} less {s24.row_label(base)}: " + "; ".join(out))
    log(f"  {s24.row_label(B3)} less {s24.row_label(FK3)}, recordings less null:")
    a, ca = per_trial(rec, B3, FK3)
    b, cb = per_trial(null, B3, FK3)
    for name, keep in (("all trials", np.ones(len(r), bool)), (f"without the {int((~good).sum())}", good)):
        d = weighted(a, ca, keep) - weighted(b, cb, keep)
        st, sb = np.hypot(trial_se(a[keep]), trial_se(b[keep])), np.hypot(block_se(a[keep], 20), block_se(b[keep], 20))
        log(f"    {name}: {d:+.4f}, {d / st:.2f} SE over trials ({st:.4f}), {d / sb:.2f} SE over blocks of 20 trials ({sb:.4f})")
    early = num <= 45
    log(f"  Spearman correlation of B's gain with channel {UNSTEADY}'s coupling: trials 1 to 45 "
        f"{spearmanr(x[early], r[early])[0]:+.2f} (n = {int(early.sum())}), later trials "
        f"{spearmanr(x[~early], r[~early])[0]:+.2f} (n = {int((~early).sum())})")
    return x, r


def part4():
    log("\n=== part 4: change of noart - lfp over one 3 ms sample after the decimation, rms over trials and channels, uV")
    sig = np.sqrt(np.diag(load_pickle(s13.CACHE)["felix"]["Sigma"]))
    log(f"  for scale, GDAR's one-step error on 11-12: median SD over channels {np.median(sig):.2f} uV")
    for date in ("2021-11-12", "2021-08-23"):
        with np.load(s12.SEGS.replace("2021-11-12", date), allow_pickle=True) as z:
            keep, ok = ~np.isin(z["channels"], s12.BAD), z["move_ms"] < 3000
            raw = z["noart"][keep][:, :, ok].astype(float) - z["lfp"][keep][:, :, ok].astype(float)
        d = np.diff(decimate(raw, s12.DEC, axis=1, zero_phase=True), axis=1)
        t = (np.arange(2000) - 500)[::s12.DEC].astype(float)
        q, m = np.sqrt((d ** 2).mean((0, 2))), s13.step_mask(t)[1:]
        use = ~m & (t[1:] >= -400) & (t[1:] <= 1400)
        near = use & (((t[1:] > -30) & (t[1:] < 90)) | ((t[1:] > 870) & (t[1:] < 990)))
        log(f"  {date}: largest inside the mask {q[m].max():.1f}; largest on a kept target within 30 ms of the mask "
            f"{q[near].max():.2f}; median over kept targets {np.median(q[use]):.2f}")


def part5():
    log("\n=== part 5: the control example")
    for case, plants in load_pickle(s15.CACHE)["scenarios"].items():
        log(f"  {case}: rank 2 fit on {sorted({len(p['poly']['phi']) for p in plants})} vertices, largest sum-to-one miss "
            f"{max(p['poly']['affine_err'] for p in plants):.4f}")
    r16 = load_pickle(os.path.join(ROOT, "cache", "16_few_inputs.pkl"))
    r16 = r16 if isinstance(r16, list) else next(iter(r16.values()))
    few = [r for r in r16 if r["case"] == "two unstable" and r["M"] <= 3]
    only = [r for r in few if r["poly"]["worst_rho"] < 1 and not any(g["worst_rho"] < 1 for g in r["family"])]
    log(f"  two unstable ends, at most 3 inputs: {len(only)} of {len(few)} plants stabilised by the LMI gain and by no LQR "
        f"gain tried")


def part6(D, num, x, r):
    """Channel 24 against its neighbours in the low-coupling trials.  Returns the trials drawn."""
    c = [int(k) for k in D["ch"]].index(UNSTEADY)
    d = np.diff(D["X"], axis=1)
    own, nb = d[:, :, c], d[:, :, D["A"][c]].mean(2)
    low = r < CUT
    miss = (own - nb) ** 2
    top = np.sort(miss, axis=1)[:, ::-1][:, :round(0.05 * miss.shape[1])].sum(1) / miss.sum(1)
    log(f"\n=== part 6: channel {UNSTEADY}'s traces on 11-12; neighbours: channels "
        + ", ".join(str(int(k)) for k in D["ch"][D["A"][c]]))
    for name, keep in ((f"the {int(low.sum())} trials below {CUT:.2f}", low), ("the rest", ~low)):
        log(f"  {name}, median over trials: rms change per sample, channel {UNSTEADY} {np.median(np.sqrt((own[keep] ** 2).mean(1))):.2f} uV, "
            f"neighbours' mean {np.median(np.sqrt((nb[keep] ** 2).mean(1))):.2f} uV, their difference "
            f"{np.median(np.sqrt(miss[keep].mean(1))):.2f} uV; share of the squared difference in its largest 5% of samples "
            f"{np.median(top[keep]):.0%}")
    rest = np.flatnonzero(~low)
    typical = rest[np.argsort(r[rest])[len(rest) // 2]]
    return [int(i) for i in np.argsort(-x)[:3]] + [int(typical)]


def trace_figure(D, num, r, trials):
    import steinmetzlab_style as sls
    c = [int(k) for k in D["ch"]].index(UNSTEADY)
    fig = sls.figure(160, 100)
    lim = max(np.abs(D["X"][i][:, [c]]).max() for i in trials) * 1.05
    for k, i in enumerate(trials):
        ax = fig.add_axes([0.16, 0.77 - 0.235 * k, 0.82, 0.215])
        ax.plot(D["t"], D["X"][i][:, D["A"][c]].mean(1), color="0.6", lw=0.8)
        ax.plot(D["t"], D["X"][i][:, c], color=sls.PAIR[0], lw=0.8)
        ax.set_xlim(-500, 1500)
        ax.set_ylim(-lim, lim)
        ax.axis("off")
        ax.text(-0.02, 0.5, f"Trial {num[i]}\nr = {r[i]:.2f}", transform=ax.transAxes, ha="right", va="center")
        if k == 0:
            ax.text(0.0, 1.0, f"Channel {UNSTEADY}", color=sls.PAIR[0], transform=ax.transAxes, va="top")
            ax.text(0.13, 1.0, "Mean of its neighbours", color="0.45", transform=ax.transAxes, va="top")
        if k == len(trials) - 1:
            ax.plot([1300, 1500], [-0.95 * lim] * 2, color="k", lw=1.5, solid_capstyle="butt")
            ax.text(1400, -0.9 * lim, "200 ms", ha="center", va="bottom")
            ax.plot([1300, 1300], [-0.95 * lim, -0.95 * lim + 100], color="k", lw=1.5, solid_capstyle="butt")
            ax.text(1290, -0.95 * lim + 50, "100 µV", ha="right", va="center")
    for issue in sls.check_figure(fig, min_font_pt=6):
        log("  trace figure check:", issue)
    sls.save(fig, FIG + "_traces")


def figure(x, r, num):
    import matplotlib
    matplotlib.use("Agg")
    import steinmetzlab_style as sls
    sls.use("paper")
    fig = sls.figure(120, 75)
    ax = fig.subplots(2, 1, sharex=True)
    low = r < CUT
    for a, y in zip(ax, (x, r)):
        a.plot(num[~low], y[~low], "o", ms=2, color="0.55", mew=0)
        a.plot(num[low], y[low], "o", ms=3, color=sls.PAIR[1], mew=0)
    ax[0].set_yticks([0, 1, 2, 3, 4])
    ax[0].set_ylabel("Gain of model B\n(nats/sample)")
    ax[1].set_yticks([0.7, 0.8, 0.9, 1.0])
    ax[1].set_ylabel("Channel 24 coupling\nto neighbours (r)")
    ax[1].set_xticks([0, 100, 200, 300, 400])
    ax[1].set_xlabel("Trial number in the session")
    ax[0].text(60, 2.5, f"Channel 24 coupling below {CUT:.1f}", color=sls.PAIR[1])
    for a in ax:
        sls.spines_to_ticks(a)
    fig.align_ylabels(ax)
    for issue in sls.check_figure(fig, min_font_pt=6):
        log("  figure check:", issue)
    sls.save(fig, FIG)


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    if os.path.exists(LOG):
        os.remove(LOG)
    runs = {"recordings": load_pickle(os.path.join(OUTDIR, "24_ios.pkl")),
            "null": load_pickle(os.path.join(OUTDIR, "24_ios_null.pkl"))}
    part1(runs)
    D, num, cp = part2()
    x, r = part3(runs, D, num, cp)
    part4()
    part5()
    trials = part6(D, num, x, r)
    figure(x, r, num)
    trace_figure(D, num, r, trials)


if __name__ == "__main__":
    main()
