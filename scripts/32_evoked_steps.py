r"""Check 3 of the 3 ms evoked kernels (MATH §3), with the verdicts of checks 1 and 2 read from their logs.

Math approved by Aditya 2026-12-21: "Approve" (the 3 ms kernels; gate block "fit the evoked-response kernels with one value
per 3 ms sample in place of one per 9 ms (MATH §3), check it first, then rerun every result that uses them", L-2026-12-19-c),
and 2026-12-22: "Approve" (this script; gate block "write scripts/32_evoked_steps.py, check 3 of the 3 ms kernels you
approved; it also prints the verdicts of checks 1 and 2 from their logs", L-2026-12-21-b).

The kernels of MATH §3 are fitted to all 320 trials of H 2021-11-12 twice, with 9 ms bins (the method until 2026-12-21) and
with one value per 3 ms sample (now); trial n's wave is m_n = (Z beta^)_n, as in script 20. Nothing else is fitted. GDAR is
the saved pooled fit of script 13's default run, evoked response left in (MATH §4.3, K = 16). The spectra use MATH §11.3's
estimator (`make_deck_figure_spectra.trial_power`, `phase_db`).

  part 1  Checks 1 and 2 from their logs, 9 ms (`_9ms`) and 3 ms, against the block's limits. Check 1: the rank 3 gain on
          the simulated network without a wave, evoked removed, below +0.005 (script 13 --null-nowave --overlap 0
          --no-mask). Check 2: GDAR's held-out log-likelihood at K = 16 with the response removed within 1 nat per sample of
          the value with it left in (script 12b, four phases). Also script 12b's other K and TP r2's gain by phase.
  part 2  The design: kernel values per event and reach direction, 9 and 3 ms.
  part 3  Each wave's size and its change from one sample to the next, by phase: RMS over trials, samples and channels.
  part 4  GDAR's one-step error e(k+1) = s(k+1) - sum_{m=1}^{16} A_m s(k-m+1) on the recordings, on each wave and on the
          trial average of the recordings per reach direction (aligned on target onset), by phase: RMS as in part 3.
  part 5  Spectra by phase (MATH §11.3) of the recordings and both waves, at the bin nearest 1000/9 Hz.
Phases are script 12's labels of the target sample. The waves and errors are diagnostics of this check, not paper methods.

Run:  .venv\Scripts\python scripts/32_evoked_steps.py    (about 15 s; reads cache/12b_run*.log, cache/13_run_nullnowave*.log,
      cache/13_vertices_H_2021-11-12_overlap1_mask.pkl, and the recordings through script 12's loader, read only)
Outputs:
  out/32_evoked_steps.log   parts 1 to 5
  out/32_evoked_steps.png   (a) the first trial, the channel of median RMS of the 3 ms wave: both waves from -40 to 120 ms
                            after target onset; (b) the waves' RMS change from one sample to the next against time;
                            (c) GDAR's RMS one-step error on each wave and on the trial average against time, log scale;
                            (d to g) spectra by phase of the recordings and both waves. Also .pdf.
"""

from __future__ import annotations

import importlib
import os
import pickle
import re
import sys

import numpy as np
from matplotlib.ticker import MaxNLocator, NullLocator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
s12 = importlib.import_module("12_tp_vs_gdar_ios")
spec = importlib.import_module("make_deck_figure_spectra")
from gdar_tp.sym_tp import theta_of  # noqa: E402

import steinmetzlab_style as sls  # noqa: E402

CACHE = os.path.join(ROOT, "cache")
OUTDIR = os.path.join(ROOT, "out")
LOG = os.path.join(OUTDIR, "32_evoked_steps.log")
FIG = os.path.join(OUTDIR, "32_evoked_steps")
FIT13 = os.path.join(CACHE, "13_vertices_H_2021-11-12_overlap1_mask.pkl")
LIMIT_1 = 0.005             # check 1: rank 3 gain on the null without a wave must be below this (the approved block)
LIMIT_2 = 1.0               # check 2: GDAR's ell with the response removed within this of the value left in (the block)
SPANS = ((-500, 1500), (-300, 800), (-400, 600))   # ms around target onset, go and touch, as in script 12's evoked_design
EVENTS = ("target onset", "go", "touch")
PHASES = ("hold", "plan", "move", "post")
K = 16
EXAMPLE_MS = (-40.0, 120.0)
F_STEP = 1000.0 / 9.0
F_RANGE = (2.0, 150.0)
INK = "#000000"
OLD, NEW = sls.PALETTE["ochre"], sls.PALETTE["indigo"]
GRAY_TEXT = "#7A7A7A"


def log(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(msg + "\n")


def read_13(path):
    """{(variant, rank): (held-out gain, fold SE)} from a script 13 log."""
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            m = re.search(r"\[(felix|induced)\] rank (\d) held-out gain ([+-][\d.]+) \(fold SE ([\d.]+)\)", line)
            if m:
                out[m.group(1), int(m.group(2))] = (float(m.group(3)), float(m.group(4)))
    return out


def read_12b(path):
    """{(variant, K): dict(ell, tp, tp_phase)} from the order runs of a script 12b log."""
    with open(path, encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    out, section = {}, ""
    for i, line in enumerate(lines):
        if line.startswith("=== "):
            section = line
        m = re.match(r"(felix|induced) K=(\d+)\s+GDAR ell (-?[\d.]+)", line)
        if not (m and section.endswith(": order ===")):
            continue
        row = dict(ell=float(m.group(3)), tp=None, tp_phase=None)
        for j in range(i + 1, min(i + 5, len(lines))):
            mm = re.match(r"\s+TP r2\s+shared-Sigma ([+-][\d.]+) \[([^\]]+)\]", lines[j])
            if mm:
                row["tp"], row["tp_phase"] = float(mm.group(1)), [float(x) for x in mm.group(2).split()]
                break
        out[m.group(1), int(m.group(2))] = row
    return out


def part1():
    log("part 1: checks 1 and 2, read from their logs (9 ms = the _9ms copies, 3 ms = the runs of 2026-12-21)")
    c1 = {"9 ms": read_13(os.path.join(CACHE, "13_run_nullnowave_9ms.log")),
          "3 ms": read_13(os.path.join(CACHE, "13_run_nullnowave.log"))}
    for r in (2, 3):
        for b, res in c1.items():
            g, se = res["induced", r]
            gl, sel = res["felix", r]
            log(f"  check 1, rank {r}, {b}: evoked removed {g:+.4f} (fold SE {se:.4f}); evoked left in {gl:+.4f} ({sel:.4f})")
    g3 = c1["3 ms"]["induced", 3][0]
    ok1 = g3 < LIMIT_1
    log(f"  check 1 verdict: rank 3 gain with 3 ms kernels {g3:+.4f}, limit below {LIMIT_1:+.3f}: {'PASS' if ok1 else 'FAIL'}")

    c2 = {"9 ms": read_12b(os.path.join(CACHE, "12b_run_9ms.log")),
          "3 ms": read_12b(os.path.join(CACHE, "12b_run.log"))}
    ks = sorted({key[1] for key in c2["3 ms"]})
    for k in ks:
        left = c2["3 ms"]["felix", k]["ell"]
        assert left == c2["9 ms"]["felix", k]["ell"], "evoked-left-in lines differ between the runs"
        parts = [f"left in {left:.3f}"]
        for b in ("9 ms", "3 ms"):
            e = c2[b]["induced", k]["ell"]
            parts.append(f"removed, {b} {e:.3f} ({e - left:+.3f})")
        log(f"  check 2 data, K = {k}: GDAR's ell " + "; ".join(parts))
    for k in ks:
        rows = [("left in", c2["3 ms"]["felix", k])] + [(f"removed, {b}", c2[b]["induced", k]) for b in ("9 ms", "3 ms")]
        log(f"  TP r2 gain, K = {k} (hold, plan, move, post): " + "; ".join(
            f"{name} {row['tp']:+.4f} [{' '.join(f'{x:+.3f}' for x in row['tp_phase'])}]" for name, row in rows))
    left, new = c2["3 ms"]["felix", K]["ell"], c2["3 ms"]["induced", K]["ell"]
    ok2 = abs(new - left) <= LIMIT_2
    log(f"  check 2 verdict: K = {K}, removed with 3 ms kernels {new:.3f}, left in {left:.3f}, difference {new - left:+.3f}, "
        f"limit within {LIMIT_2:g}: {'PASS' if ok2 else 'FAIL'}")
    return ok1, ok2


def wave(D, Z):
    """m = X - X_removed: every trial's fitted wave, kernels fitted to all trials (MATH §3, as script 20)."""
    X = D["X"]
    return X - s12.remove_evoked(X, Z, np.ones(len(X), bool))


def trial_average(D):
    """The mean over trials of each reach direction, aligned on target onset, given to every trial of that direction."""
    X, ang = D["X"], D["ang"]
    out = np.empty_like(X)
    for a in np.unique(ang):
        out[ang == a] = X[ang == a].mean(0)
    return out


def one_step_error(s, Theta):
    """e(k+1) = s(k+1) - sum_{m=1}^{K} A_m s(k-m+1) for k = K-1 .. T-2, with Theta = [A_1 ... A_K]: (trials, T-K, N).

    The lag blocks are in script 12's order (trial_cond_stats: z(k) = [s(k); s(k-1); ...]), prediction z(k) Theta^T."""
    T, N = s.shape[1], s.shape[2]
    ts = np.arange(K - 1, T - 1)
    pred = np.zeros((s.shape[0], len(ts), N))
    for m in range(K):
        pred += s[:, ts - m] @ Theta[:, m * N:(m + 1) * N].T
    return s[:, ts + 1] - pred


def rms_by_phase(v, lab):
    """sqrt(mean of v^2) over trials, samples and channels, per phase; lab (trials, samples) aligned with v."""
    return [float(np.sqrt((v[lab == g] ** 2).mean())) for g in range(len(PHASES))]


def fmt(vals):
    return " ".join(f"{x:.3f}" for x in vals)


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    if os.path.exists(LOG):
        os.remove(LOG)
    ok1, ok2 = part1()

    D = s12.load(drop_bad=False)                        # reported on all 320 trials, before the bad-trial rule
    X, t = D["X"], D["t"]
    n, T, N = X.shape
    n_dir = len(np.unique(D["ang"]))
    assert s12.EVOKED_BIN_MS == 3
    Z = {"9 ms": s12.evoked_design(D, bin_ms=9), "3 ms": s12.evoked_design(D)}
    log(f"\npart 2: the design, H 2021-11-12: {n} trials, {T} samples of {1000 / s12.FS:g} ms, {N} channels, "
        f"{n_dir} reach directions")
    for b, ms in (("9 ms", 9), ("3 ms", 3)):
        per = [int((hi - lo) // ms) for lo, hi in SPANS]
        assert sum(per) * n_dir == Z[b].shape[1], "SPANS do not match script 12's evoked_design"
        log(f"  {b}: {Z[b].shape[1]} columns; per reach direction {sum(per)} "
            f"({', '.join(f'{e} {p}' for e, p in zip(EVENTS, per))})")

    m = {b: wave(D, Z[b]) for b in Z}
    avg = trial_average(D)
    lab = s12.labels(D)["phase"]
    log("\npart 3: RMS of each wave and of its change from one sample to the next, by phase (uV; hold, plan, move, post)")
    for b in m:
        d = np.diff(m[b], axis=1)
        log(f"  {b} wave: size {fmt(rms_by_phase(m[b], lab))}; change per sample {fmt(rms_by_phase(d, lab[:, 1:]))}")
    log(f"  recordings: size {fmt(rms_by_phase(X, lab))}; "
        f"change per sample {fmt(rms_by_phase(np.diff(X, axis=1), lab[:, 1:]))}")
    t1 = t[1:]                                          # the time of the later sample of each pair
    for name, s in (("9 ms wave", m["9 ms"]), ("3 ms wave", m["3 ms"]), ("trial average", avg)):
        r = np.sqrt((np.diff(s, axis=1) ** 2).mean((0, 2)))
        i1 = int(np.argmax(r))
        far = np.abs(t1 - t1[i1]) > 100
        i2 = int(np.flatnonzero(far)[np.argmax(r[far])])
        log(f"  {name}, largest RMS change per sample (over trials and channels): {r[i1]:.2f} uV at {t1[i1]:+.0f} ms; "
            f"largest more than 100 ms from it: {r[i2]:.2f} uV at {t1[i2]:+.0f} ms")

    with open(FIT13, "rb") as fh:
        fit = pickle.load(fh)["felix"]
    Theta = theta_of(fit["phi0"], fit["R"], N)
    assert Theta.shape == (N, K * N)
    lab_e = lab[:, K:]
    err = {"recordings": one_step_error(X, Theta), "9 ms": one_step_error(m["9 ms"], Theta),
           "3 ms": one_step_error(m["3 ms"], Theta), "trial average": one_step_error(avg, Theta)}
    log(f"\npart 4: GDAR's one-step error, RMS by phase (uV; hold, plan, move, post). GDAR from {os.path.basename(FIT13)}, "
        f"evoked left in, K = {K}; its fitted noise SD, mean over channels, {np.sqrt(np.diag(fit['Sigma'])).mean():.3f} uV")
    for name, e in err.items():
        log(f"  {name}: {fmt(rms_by_phase(e, lab_e))}")

    log(f"\npart 5: spectra by phase (MATH §11.3), dB re 1 uV^2/Hz, mean over channels, at the bin nearest {F_STEP:.1f} Hz")
    sig = {"recordings": X, "9 ms": m["9 ms"], "3 ms": m["3 ms"]}
    dbs, freqs = {}, None
    for name, s in sig.items():
        power, freqs, _ = spec.trial_power(dict(X=s, t=t, go=D["go"], touch=D["touch"]))
        dbs[name] = spec.phase_db(power)
    i_step = int(np.argmin(np.abs(freqs - F_STEP)))
    log(f"  nearest bin {freqs[i_step]:.2f} Hz")
    for name, db in dbs.items():
        log(f"  {name}: " + "; ".join(f"{p} {db[g, i_step]:.1f}" for g, p in enumerate(PHASES)))

    c = int(np.argsort(np.sqrt((m["3 ms"] ** 2).mean((0, 1))))[N // 2])
    log(f"\nfigure: panel a shows trial 1 of {n} (index 0) and channel {int(D['ch'][c])}, "
        f"the channel of median RMS of the 3 ms wave")
    figure(D, m, err, dbs, freqs, c)
    log(f"\nverdicts: check 1 {'PASS' if ok1 else 'FAIL'}, check 2 {'PASS' if ok2 else 'FAIL'}")


def cover(ax, lo, hi, nbins=5):
    """Y ticks that cover [lo, hi], with the limits on the end ticks, so nothing runs past the axis line."""
    ticks = MaxNLocator(nbins=nbins, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi)
    ticks = ticks[(ticks >= ticks[ticks <= lo].max()) & (ticks <= ticks[ticks >= hi].min())]
    ax.set_yticks(ticks)
    ax.set_ylim(ticks[0], ticks[-1])


def figure(D, m, err, dbs, freqs, c):
    t = D["t"]
    sls.use("paper")
    fig = sls.figure(180, 110)
    gs = fig.add_gridspec(2, 12, height_ratios=(1.15, 1))
    ax_a, ax_b, ax_c = fig.add_subplot(gs[0, 0:4]), fig.add_subplot(gs[0, 4:8]), fig.add_subplot(gs[0, 8:12])
    ax_d = [fig.add_subplot(gs[1, 3 * g:3 * g + 3]) for g in range(4)]

    w = (t >= EXAMPLE_MS[0]) & (t <= EXAMPLE_MS[1])
    ys = []
    for b, col in (("9 ms", OLD), ("3 ms", NEW)):
        y = m[b][0, w, c]
        ax_a.plot(t[w], y, "-o", color=col, lw=0.8, ms=1.6, mew=0)
        ys.append(y)
    ax_a.text(0.02, 0.98, "9 ms bins", color=OLD, transform=ax_a.transAxes, va="top")
    ax_a.text(0.02, 0.88, "3 ms", color=NEW, transform=ax_a.transAxes, va="top")
    ax_a.set_xlabel("Time from target onset (ms)")
    ax_a.set_ylabel("Wave (µV)")
    ax_a.set_xticks([-40, 0, 40, 80, 120])
    ax_a.set_xlim(EXAMPLE_MS)
    cover(ax_a, min(y.min() for y in ys), max(y.max() for y in ys))

    top = 0.0
    for b, col in (("9 ms", OLD), ("3 ms", NEW)):
        d = np.sqrt((np.diff(m[b], axis=1) ** 2).mean((0, 2)))
        ax_b.plot(t[1:], d, color=col, lw=0.6)
        top = max(top, float(d.max()))
    ax_b.set_xlabel("Time from target onset (ms)")
    ax_b.set_ylabel("RMS change per sample (µV)")
    cover(ax_b, 0.0, top)

    te = t[K:]
    curves = {name: np.sqrt((err[name] ** 2).mean((0, 2))) for name in ("trial average", "9 ms", "3 ms")}
    for name, col in (("trial average", sls.GRAY), ("9 ms", OLD), ("3 ms", NEW)):
        ax_c.plot(te, curves[name], color=col, lw=0.6)
    ax_c.set_yscale("log")
    lo = 10.0 ** np.floor(np.log10(min(v.min() for v in curves.values())))
    hi = 10.0 ** np.ceil(np.log10(max(v.max() for v in curves.values())))
    decades = 10.0 ** np.arange(np.log10(lo), np.log10(hi) + 0.5)
    ax_c.set_yticks(decades)
    ax_c.set_yticklabels([f"{v:g}" for v in decades])
    ax_c.yaxis.set_minor_locator(NullLocator())
    ax_c.set_ylim(lo, hi)
    ax_c.text(0.98, 0.03, "Trial average", color=GRAY_TEXT, transform=ax_c.transAxes, va="bottom", ha="right")
    ax_c.set_xlabel("Time from target onset (ms)")
    ax_c.set_ylabel("RMS one-step error (µV)")
    for ax in (ax_b, ax_c):
        ax.set_xticks([-500, 0, 500, 1000, 1500])
        ax.set_xlim(-500, 1500)

    keep = (freqs >= F_RANGE[0]) & (freqs <= F_RANGE[1])
    for g, ax in enumerate(ax_d):
        for name, col in (("recordings", INK), ("9 ms", OLD), ("3 ms", NEW)):
            ax.plot(freqs[keep], dbs[name][g, keep], color=col, lw=0.7)
        ax.set_title(PHASES[g].capitalize())
        ax.set_xticks([0, 50, 100, 150])
        ax.set_xlim(0, F_RANGE[1])
        ax.set_xlabel("Frequency (Hz)")
    vals = np.concatenate([dbs[name][:, keep].ravel() for name in dbs])
    for ax in ax_d:
        cover(ax, float(vals.min()), float(vals.max()), nbins=4)
    for ax in ax_d[1:]:
        ax.set_yticklabels([])
    ax_d[0].set_ylabel("Power (dB re 1 µV²/Hz)")
    i_lab = int(np.argmin(np.abs(freqs - 65.0)))
    ax_d[0].text(freqs[i_lab], dbs["recordings"][0, i_lab] + 3.0, "Recordings", color=INK, va="bottom", ha="left")

    for ax in [ax_a, ax_b, ax_c] + ax_d:
        sls.spines_to_ticks(ax)
    for ax, letter in zip((ax_a, ax_b, ax_c, ax_d[0]), "abcd"):
        sls.panel_label(ax, letter)
    for issue in sls.check_figure(fig, min_font_pt=6):
        log("  check_figure:", issue)
    paths = sls.save(fig, FIG)
    log("wrote " + ", ".join(os.path.basename(str(p)) for p in paths))


if __name__ == "__main__":
    main()
