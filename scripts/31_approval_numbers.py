r"""Counts and filter facts for the approval page of the paper's nine methods (docs/APPROVALS_PAPER_2026-12-19.md).

The page quotes logs for every result.  These are the few numbers it needs that no log holds.  Nothing is fitted or
scored here: the script reads the trial tables of the recordings (read only), the saved default fits of scripts 13 and 14,
and what scipy's decimation does to a single unit sample.

Run:  .venv\Scripts\python scripts/31_approval_numbers.py        (about 5 s)
Outputs:
  out/31_approval_numbers.log   1: trials and channels that the exclusion rules drop, per session
                                2: how far each kept sample reaches in time through the decimation filter, and which
                                   frequencies the filter removes
                                3: trials whose post phase is cut at 1400 ms
                                4: size of the evoked-kernel fit
                                5: training and test targets per fold, default fit of 2021-11-12
                                6: which vertices the movement and rest rules pick, and how clear the pick is
"""

from __future__ import annotations

import importlib
import os
import pickle
import sys

import numpy as np
from scipy.signal import decimate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.argv = sys.argv[:1]                     # scripts 13 and 14 read their options from sys.argv at import
s12 = importlib.import_module("12_tp_vs_gdar_ios")
s13 = importlib.import_module("13_tp_vertices_ios")
s14 = importlib.import_module("14_tp_vertices_days")

OUT = os.path.join(ROOT, "out", "31_approval_numbers.log")
SESSIONS = ("2021-11-12", "2021-08-23", "2021-11-11")
KERNELS = {"target": (-500, 1500), "go": (-300, 800), "touch": (-400, 600)}      # ms, script 12's evoked design
KERNEL_BINS = (9, 3)                        # ms: script 12's bin, and the bin proposed in its place (one sampling step)
LINES = []


def say(text=""):
    print(text, flush=True)
    LINES.append(text)


def trial_tables():
    say("1. Trials and channels dropped (script 12 and 14: movement time of 3000 ms or more; channel 29)")
    tables = {}
    for date in SESSIONS:
        z = np.load(s12.SEGS.replace("2021-11-12", date), allow_pickle=True)
        move, lit, ch = z["move_ms"], z["stimmed"], z["channels"]
        kept = move < 3000
        parts = [f"{int(kept.sum())} kept of {len(move)} trials ({int((~kept).sum())} dropped)"]
        if lit.sum():
            parts.append(f"kept unlit {int((kept & (lit == 0)).sum())}, lit {int((kept & (lit == 1)).sum())}")
        parts.append(f"{len(ch)} channels, {int(np.isin(ch, s12.BAD).sum())} dropped")
        say(f"   {date}: " + "; ".join(parts))
        tables[date] = dict(go=z["plan_ms"][kept].astype(float), touch=(z["plan_ms"] + z["move_ms"])[kept].astype(float),
                            angle=z["angle"][kept].astype(int) % 360)
    return tables


def decimation_filter(n=6000):
    """Weight of every raw sample in one kept sample, read off the function the loaders call: g[q] is the weight of the
    raw sample q ms after the kept one."""
    say("\n2. Decimation by 3 with scipy.signal.decimate(zero_phase=True), as in the loaders")
    centre = n // 2 - (n // 2) % s12.DEC
    lags = np.arange(-600, 601)
    g = np.zeros(len(lags))
    for i, q in enumerate(lags):
        x = np.zeros(n)
        x[centre + q] = 1.0
        g[i] = decimate(x, s12.DEC, zero_phase=True)[centre // s12.DEC]
    power = g ** 2 / np.sum(g ** 2)
    say(f"   share of a kept sample's squared weight on raw samples later than its own time: {power[lags > 0].sum():.3f} "
        f"(its own time {power[lags == 0][0]:.3f}, earlier {power[lags < 0].sum():.3f})")
    for ms in (3, 6, 9, 15, 30):
        say(f"   within {ms:2d} ms either side: {power[np.abs(lags) <= ms].sum():.4f}")
    freq = np.arange(0.0, 200.5, 0.5)
    gain = np.abs(np.exp(-2j * np.pi * np.outer(freq, lags) / 1000.0) @ g)
    db = 20 * np.log10(gain)
    say(f"   gain in dB: " + ", ".join(f"{f:g} Hz {db[freq == f][0]:.1f}" for f in (100, 120, 130, 135, 140, 150, 160)))
    say(f"   first frequency below -3 dB {freq[db < -3][0]:g} Hz, below -20 dB {freq[db < -20][0]:g} Hz; the kept rate's "
        f"Nyquist frequency is {s12.FS / 2:.1f} Hz")


def post_cut(tables):
    say("\n3. Post phase, touch to touch + 500 ms, cut at 1400 ms (script 13's labels)")
    t = (np.arange(2000) - 500)[::s12.DEC].astype(float)
    for date, tab in tables.items():
        lab = s13.warped_labels(dict(t=t, go=tab["go"], touch=tab["touch"]))
        none_last = int((~(lab == 15).any(1)).sum())
        none_post = int((~(lab >= 12).any(1)).sum())
        cut = int((tab["touch"] + 500 > 1400).sum())
        say(f"   {date}: cut on {cut} of {len(lab)} trials; no target in post 4/4 on {none_last}, none in post at all on {none_post}")


def kernel_size(tables):
    say("\n4. Evoked kernels: numbers fitted per channel")
    totals = []
    for width in KERNEL_BINS:
        bins = {e: (hi - lo) // width for e, (lo, hi) in KERNELS.items()}
        totals.append(sum(bins.values()))
        say(f"   {width} ms bins per direction: " + ", ".join(f"{e} {b}" for e, b in bins.items()) + f", together {totals[-1]}")
    for date, tab in tables.items():
        dirs, count = np.unique(tab["angle"], return_counts=True)
        say(f"   {date}: {len(dirs)} directions ({', '.join(f'{d} deg: {c}' for d, c in zip(dirs, count))}); numbers per channel "
            + ", ".join(f"{k * len(dirs)} at {w} ms" for w, k in zip(KERNEL_BINS, totals)) + f", from {len(tab['go'])} trials")


def targets_per_split():
    say("\n5. Targets per fold, default fit of 2021-11-12 (script 13's cache)")
    with open(s13.CACHE, "rb") as f:
        saved = pickle.load(f)
    test = saved["felix"]["cnt"].sum(1)
    say(f"   test targets per fold {[int(c) for c in test]}; training targets {[int(test.sum() - c) for c in test]}; "
        f"all {int(test.sum())}")
    return saved


def vertex_rule(saved_1112):
    say("\n6. Movement and rest vertex of every rank 2 default fit (script 14's rule)")
    say("   mean weight of each of the 3 vertices over the 4 move bins and the 4 hold bins; distance of the picked vertices")
    say("   from the nearest bin, as a fraction of the spread of the bins")
    with open(s14.CACHE, "rb") as f:
        days = pickle.load(f)
    margins = []
    for name, res in [("11-12 no stim", saved_1112)] + list(days.items()):
        for variant, label in (("felix", "evoked left in"), ("induced", "evoked removed")):
            poly = res[variant]["full"][2]["poly"]
            in_move, in_hold = poly["lam"][8:12].mean(0), poly["lam"][0:4].mean(0)
            mover = int(np.argmax(in_move))
            others = [v for v in range(len(in_hold)) if v != mover]
            rest = others[int(np.argmax(in_hold[others]))]
            last = [v for v in others if v != rest][0]
            margins.append((in_hold[rest] - in_hold[last], in_move[mover] - np.sort(in_move)[-2]))
            say(f"   {name:15s} {label:15s} movement vertex {mover + 1}: move {in_move[mover]:.2f}, distance {poly['dist'][mover]:.2f}; "
                f"rest vertex {rest + 1}: hold {in_hold[rest]:.2f} (the third {in_hold[last]:.2f}), distance {poly['dist'][rest]:.2f}; "
                f"{'all stable' if poly['stable'] else 'no stable rotation'}")
    margins = np.array(margins)
    say(f"   smallest lead of the picked vertex over the next: rest {margins[:, 0].min():.2f}, movement {margins[:, 1].min():.2f}")


def main():
    tables = trial_tables()
    decimation_filter()
    post_cut(tables)
    kernel_size(tables)
    vertex_rule(targets_per_split())
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
