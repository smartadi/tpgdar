"""AL_0048 2026-07-10, block 6 (52-site grid): widefield to 52 channels for GDAR / TP-GDAR.

The math and the choices are in docs/MATH.md section 1.3 (approved by Aditya 2026-12-02). Nothing is fitted here.

Reads, never writes, the lab server: corr V and its timestamps (the correction recomputed 2026-11-03), the blue
spatial components and mean image. Pulse times, sites and the stored behaviour come from the GDM_capsule export.
Writes cache/mouse_grid_AL0048_0710.npz (git-ignored) and prints the checks listed in section 1.3.

    python scripts/mouse_01_load_grid.py
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "blue" if "--blue" in sys.argv else "corr"     # --blue: the uncorrected blue V through the same steps (MATH 1.4)
CACHE = ROOT / "cache" / ("mouse_grid_AL0048_0710.npz" if SOURCE == "corr" else "mouse_grid_AL0048_0710_blue.npz")
V_FILE = {"corr": ("corr", "svdTemporalComponents_corr"), "blue": ("blue", "svdTemporalComponents")}[SOURCE]
REC = Path(r"\\sahale.biostr.washington.edu\data\Subjects\AL_0048\2026-07-10\3")       # read only
EXPORT = Path(r"C:\Users\aditya\Documents\projects\GDM_capsule\data\AL0048_widefield_opto\2026-07-10_exp6")  # read only

N_COMPS = 500
ROI_RAD = 10          # px: rows y-10 .. y+9, columns x-10 .. x+9 (20 x 20), as brain_paper's grid work
DEC = 2
SEG_S = 30.0
PAD_S = 5.0
POWERS = (1.0, 2.0)   # mW


def patch_mean(img, xp, yp):
    """Mean over each site's patch of the last-axis stack ``img`` (rows, columns, ...)."""
    out = []
    for x, y in zip(xp, yp):
        cx, cy = int(round(x)), int(round(y))
        out.append(np.asarray(img[cy - ROI_RAD:cy + ROI_RAD, cx - ROI_RAD:cx + ROI_RAD], float).mean((0, 1)))
    return np.array(out)


def read_tables():
    sites = list(csv.DictReader(open(EXPORT / "sites.csv")))
    trials = list(csv.DictReader(open(EXPORT / "trials.csv")))
    meta = json.load(open(EXPORT / "meta.json"))
    t0 = meta["window"]["timeline_s_at_t0"]          # Timeline time of the export's first frame
    return sites, trials, t0


def build():
    sites, trials, t0 = read_tables()
    xp, yp = [float(s["x_px"]) for s in sites], [float(s["y_px"]) for s in sites]
    onset = t0 + np.array([float(r["onset_s"]) for r in trials])     # Timeline s, from the laser-command pulse
    site = np.array([int(r["site"]) for r in trials])
    power = np.array([float(r["power_mW"]) for r in trials])
    ok = np.array([int(r["cmd_ok"]) for r in trials]) == 1
    assert ok.all() and set(power) == set(POWERS)

    ft = np.load(REC / V_FILE[0] / f"{V_FILE[1]}.timestamps.npy").ravel()
    f0, f1 = np.searchsorted(ft, onset.min() - PAD_S), np.searchsorted(ft, onset.max() + PAD_S)
    t = ft[f0:f1]
    dt = np.diff(t)
    print(f"frames {f0} to {f1} of {ft.size}: {t.size}; interval ms median {np.median(dt) * 1e3:.4f} "
          f"min {dt.min() * 1e3:.4f} max {dt.max() * 1e3:.4f}")
    assert dt.max() < 1.5 * np.median(dt), "the corrected frames have a gap: decimation assumes even spacing"
    fs = (t.size - 1) / (t[-1] - t[0])                              # the stamps are rounded to 0.5 ms, so not 1 / median

    V = np.load(REC / V_FILE[0] / f"{V_FILE[1]}.npy", mmap_mode="r")
    assert V.shape[0] == ft.size and V.shape[1] >= N_COMPS, V.shape
    print(f"source {SOURCE}: V {V.shape} on the server, first {N_COMPS} components read")
    V = np.asarray(V[f0:f1, :N_COMPS], float)
    U = np.load(REC / "blue" / "svdSpatialComponents.npy", mmap_mode="r")
    print("spatial components on the server:", U.shape, "| reading the first", N_COMPS)
    U = np.asarray(U[:, :, :N_COMPS])
    mean_img = np.load(REC / "blue" / "meanImage.npy").astype(float)
    Ubar, M = patch_mean(U, xp, yp), patch_mean(mean_img[..., None], xp, yp)[:, 0]

    y = 100.0 * (Ubar @ V.T) / M[:, None]                           # (N, T), % dF/F at 35 Hz
    ybar = y[:, ::DEC].T                                            # (T', N): every other frame, no filter (MATH 1.3)
    ts = t[::DEC]
    assert ybar.shape[0] == ts.size

    n = int(round(SEG_S * fs / DEC))
    seg = np.arange(ts.size) // n                                   # the last segment may be shorter
    x = ybar.copy()
    for k in range(seg.max() + 1):
        x[seg == k] -= x[seg == k].mean(0)

    s_m = np.searchsorted(ts, onset)                                # first sample stamped at or after the onset
    inside = s_m < ts.size
    u = np.zeros((ts.size, len(sites), len(POWERS)), np.int8)
    for m in np.flatnonzero(inside):
        u[s_m[m] - 1, site[m], POWERS.index(power[m])] += 1         # u(s) = 1 when s_m = s + 1
    assert (s_m > 0).all() and u.max() == 1

    beh = {k: np.load(EXPORT / "behavior" / f"{k}.npy").ravel() for k in ("pupil_diameter", "face_motion")}
    beh_t = t0 + np.load(EXPORT / "t.npy").ravel()

    np.savez_compressed(
        CACHE, x=x.astype(np.float32), ybar=ybar.astype(np.float32), seg=seg.astype(np.int32), t=ts, fs=fs / DEC,
        u=u, s_m=s_m, onset=onset, site=site, power=power,
        ml=np.array([float(s["ml_mm"]) for s in sites]), ap=np.array([float(s["ap_mm"]) for s in sites]),
        hemi=np.array([s["hemi"] for s in sites]), mean_img=M, beh_t=beh_t, **beh)
    return dict(x=x, ybar=ybar, seg=seg, t=ts, fs=fs / DEC, u=u, s_m=s_m, onset=onset, site=site, power=power,
                ml=np.array([float(s["ml_mm"]) for s in sites]), ap=np.array([float(s["ap_mm"]) for s in sites]),
                hemi=np.array([s["hemi"] for s in sites]), M=M, Ubar=Ubar, y35=y, t35=t, n_seg=n)


def blue_channels(D):
    """The same 52 patches from the uncorrected blue V (no hemodynamic correction, no filter), for check 7 only."""
    tb = np.load(REC / "blue" / "svdTemporalComponents.timestamps.npy").ravel()
    f0, f1 = np.searchsorted(tb, D["t35"][0]), np.searchsorted(tb, D["t35"][-1], side="right")
    Vb = np.load(REC / "blue" / "svdTemporalComponents.npy", mmap_mode="r")
    print(f"   blue V on the server: {Vb.shape}, fortran {Vb.flags.f_contiguous}; frames {f0} to {f1}")
    Vb = np.asarray(Vb[f0:f1, :N_COMPS], float)
    return 100.0 * (D["Ubar"] @ Vb.T) / D["M"][:, None], tb[f0:f1]


def export_channels():
    """The same 52 patches from the local export (old correction, 50 components), for check 5 only."""
    sites, _, t0 = read_tables()
    xp, yp = [float(s["x_px"]) for s in sites], [float(s["y_px"]) for s in sites]
    sp = np.load(EXPORT / "spatial.npy", mmap_mode="r")
    V = np.load(EXPORT / "V.npy").astype(float)
    M = patch_mean(np.load(EXPORT / "mean_image.npy").astype(float)[..., None], xp, yp)[:, 0]
    return 100.0 * (patch_mean(sp, xp, yp) @ V.T) / M[:, None], t0 + np.load(EXPORT / "t.npy").ravel()


def onset_mean(y, t, onset, site, power, hemi, H, p, lags):
    """Mean over pulses of the stimulated site's trace around its onset frame, minus the 3 frames before it."""
    k = np.searchsorted(t, onset)
    out = []
    for j in np.flatnonzero((hemi[site] == H) & (power == p)):
        if k[j] + lags[0] < 0 or k[j] + lags[-1] >= t.size:
            continue
        v = y[site[j], k[j] + lags]
        out.append(v - v[:3].mean())
    return np.mean(out, 0), len(out)


def checks(D):
    x, seg = D["x"], D["seg"]
    print("\n== checks ==")
    print(f"1. x {x.shape} at {D['fs']:.4f} Hz, {seg.max() + 1} segments of {D['n_seg']} samples, last one "
          f"{(seg == seg.max()).sum()}")
    w = np.linalg.eigvalsh(np.cov(x.T))[::-1]
    print(f"   rank: condition {w[0] / w[-1]:.3g}, components for 90/99/99.9% of variance "
          f"{[int(np.searchsorted(np.cumsum(w) / w.sum(), q) + 1) for q in (.9, .99, .999)]}, "
          f"smallest eigen-sd {np.sqrt(w[-1]):.3f} %")
    sd = x.std(0)
    print(f"2. units % dF/F: channel sd min/median/max {sd.min():.3f}/{np.median(sd):.3f}/{sd.max():.3f}; "
          f"mean image at sites min/median/max {D['M'].min():.0f}/{np.median(D['M']):.0f}/{D['M'].max():.0f}")
    worst = max(abs(x[seg == k].mean(0)).max() for k in range(seg.max() + 1))
    print(f"   largest |segment mean|: {worst:.2e} %")
    first = np.unique(seg, return_index=True)[1]
    at_first = int(np.isin(D["s_m"], first).sum())
    print(f"3. pulses: {D['u'].sum()} of {D['onset'].size} in u; {at_first} land on a segment's first sample "
          f"(their drive would cross a boundary)")
    print("4. light-to-sample delay ms (sample time minus onset): median "
          f"{np.median(D['t'][D['s_m']] - D['onset']) * 1e3:.1f}, max {np.max(D['t'][D['s_m']] - D['onset']) * 1e3:.1f}")
    lags = np.arange(-3, 9)
    ye, te = export_channels()
    print("5 and 7. stimulated site, 2 mW, 35 Hz frames, lags -3..8, minus the mean of lags -3..-1 (% dF/F)")
    yb, tb = blue_channels(D)
    for H, p in (("L", 2.0), ("R", 2.0)):
        a, n = onset_mean(D["y35"], D["t35"], D["onset"], D["site"], D["power"], D["hemi"], H, p, lags)
        b, _ = onset_mean(ye, te, D["onset"], D["site"], D["power"], D["hemi"], H, p, lags)
        c, nb = onset_mean(yb, tb, D["onset"], D["site"], D["power"], D["hemi"], H, p, lags)
        print(f"   {H}, n={n}: this source ({SOURCE:4s})              {np.round(a, 3)}")
        print(f"   {H}: the export (old corr, 50 comps)       {np.round(b, 3)}")
        print(f"   {H}, n={nb}: uncorrected blue, 500 comps  {np.round(c, 3)}")
    from scipy.signal import welch
    f, P = welch(D["ybar"], D["fs"], nperseg=1024, axis=0)
    P = np.median(P, 1)
    print("6. median-channel PSD at 17.5 Hz (%^2/Hz):",
          {f"{lo}-{lo + 1} Hz": f"{P[(f >= lo) & (f < lo + 1)].mean():.2e}" for lo in range(0, 9)})


if __name__ == "__main__":
    CACHE.parent.mkdir(exist_ok=True)
    checks(build())
    print("\nwrote", CACHE.name)
