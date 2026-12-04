"""AL_0046 2026-02-12/1 (spontaneous): widefield to 52 channels, rewards, and the pupil and face-motion p.

The math and the choices are in docs/MATH.md section 1.5 (approved by Aditya 2026-12-03). Nothing is fitted here.

Reads, never writes, the lab server: corr V and its timestamps, the blue spatial components and mean image, reward times,
facemap's face_proc.npy. Site positions in mm come from the AL_0048 grid export. The pupil comes from
cache/mouse_04_behaviour_AL0046_0212.npz (`mouse_04_behaviour_al0046.py`); without it p_pupil is left empty and the
script says so. Writes cache/mouse_spont_AL0046_0212.npz (git-ignored) and figures/mouse_05_*.png.

    python scripts/mouse_05_load_spont.py                       # bregma = Aditya's DataBrowser mark (bregma.npy, MATH 1.5)
    python scripts/mouse_05_load_spont.py --bregma 301.2,227.9  # bregma in widefield px (x, y); this one is the dark spot
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REC = Path(r"\\sahale.biostr.washington.edu\data\Subjects\AL_0046\2026-02-12\1")        # read only
SITES = Path(r"C:\Users\aditya\Documents\projects\GDM_capsule\data\AL0048_widefield_opto\2026-07-10_exp6\sites.csv")
BEH = ROOT / "cache" / "mouse_04_behaviour_AL0046_0212.npz"
CACHE = ROOT / "cache" / "mouse_spont_AL0046_0212.npz"

N_COMPS = 500
ROI_RAD = 10          # px, as MATH 1.3
PX_PER_MM = 57.8
BREGMA_SPOT = (301.2, 227.9)    # provisional: centroid of the dark midline spot in the blue mean image (MATH 1.5)
DEC = 2
SEG_S = 30.0
REWARD_S = 5.0
P_WIN_S = 2.0
GAP_FILL_S = 0.5


def patch_mean(img, xp, yp):
    out = []
    for x, y in zip(xp, yp):
        cx, cy = int(round(x)), int(round(y))
        assert cy - ROI_RAD >= 0 and cx - ROI_RAD >= 0 and cy + ROI_RAD <= img.shape[0] and cx + ROI_RAD <= img.shape[1]
        out.append(np.asarray(img[cy - ROI_RAD:cy + ROI_RAD, cx - ROI_RAD:cx + ROI_RAD], float).mean((0, 1)))
    return np.array(out)


def bregma():
    """--bregma x,y if given; else Aditya's DataBrowser mark (REC/bregma.npy: x, y in mean-image px, 0-based); else the
    provisional dark spot (MATH 1.5)."""
    if "--bregma" in sys.argv:
        bx, by = (float(v) for v in sys.argv[sys.argv.index("--bregma") + 1].split(","))
        return (bx, by), "given"
    f = REC / "bregma.npy"
    if f.is_file():
        bx, by = np.asarray(np.load(f, allow_pickle=False), float).ravel()
        return (bx, by), "DataBrowser bregma.npy"
    return BREGMA_SPOT, "provisional dark spot"


def fill_short_gaps(v, max_len):
    """Linear interpolation over runs of NaN of at most max_len frames that have a value on both sides; longer runs and
    runs at either end stay NaN."""
    v = v.copy()
    bad = np.isnan(v)
    if not bad.any():
        return v, np.zeros(0, int)
    d = np.diff(np.r_[0, bad.astype(int), 0])
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)        # run is [start, end)
    lens = ends - starts
    good = np.flatnonzero(~bad)
    for a, b in zip(starts, ends):
        if b - a <= max_len and a > 0 and b < v.size:
            v[a:b] = np.interp(np.arange(a, b), good, v[good])
    return v, lens


def window_mean(v, cam_t, ts):
    """p_s: mean of v over camera frames in (t_s - 2 s, t_s]; NaN if any is NaN or there is none (MATH 1.5)."""
    c = np.r_[0.0, np.cumsum(np.nan_to_num(v))]
    cn = np.r_[0, np.cumsum(np.isnan(v))]
    hi = np.searchsorted(cam_t, ts, side="right")
    lo = np.searchsorted(cam_t, ts - P_WIN_S, side="right")
    n = hi - lo
    p = np.full(ts.size, np.nan)
    ok = (n > 0) & (cn[hi] - cn[lo] == 0)
    p[ok] = (c[hi] - c[lo])[ok] / n[ok]
    return p, int(np.sum(ts - P_WIN_S < cam_t[0]))


def build():
    (bx, by), how = bregma()
    sites = list(csv.DictReader(open(SITES)))
    ml = np.array([float(s["ml_mm"]) for s in sites])
    ap = np.array([float(s["ap_mm"]) for s in sites])
    x48, y48 = np.array([float(s["x_px"]) for s in sites]), np.array([float(s["y_px"]) for s in sites])
    b48 = (x48 - PX_PER_MM * ml).mean(), (y48 + PX_PER_MM * ap).mean()
    err = max(np.abs(b48[0] + PX_PER_MM * ml - x48).max(), np.abs(b48[1] - PX_PER_MM * ap - y48).max())
    print(f"site convention: AL_0048 sites.csv is reproduced by x = {b48[0]:.1f} + {PX_PER_MM} ML, "
          f"y = {b48[1]:.1f} - {PX_PER_MM} AP to within {err:.2f} px")
    xp, yp = bx + PX_PER_MM * ml, by - PX_PER_MM * ap
    print(f"bregma ({bx:.1f}, {by:.1f}) px ({how}); sites x {xp.min():.1f} to {xp.max():.1f}, y {yp.min():.1f} to "
          f"{yp.max():.1f}")

    ft = np.load(REC / "corr" / "svdTemporalComponents_corr.timestamps.npy").ravel()
    dt = np.diff(ft)
    print(f"corr frames {ft.size}, {ft[0]:.2f} to {ft[-1]:.2f} s; interval ms median {np.median(dt) * 1e3:.3f} "
          f"min {dt.min() * 1e3:.3f} max {dt.max() * 1e3:.3f}")
    assert dt.max() < 1.5 * np.median(dt), "gap in the corrected frames"
    fs = (ft.size - 1) / (ft[-1] - ft[0])
    V = np.load(REC / "corr" / "svdTemporalComponents_corr.npy", mmap_mode="r")
    assert V.shape[0] == ft.size and V.shape[1] >= N_COMPS, V.shape
    print(f"corr V {V.shape} on the server, first {N_COMPS} components read")
    V = np.asarray(V[:, :N_COMPS], float)
    U = np.load(REC / "blue" / "svdSpatialComponents.npy", mmap_mode="r")
    print("spatial components", U.shape)
    U = np.asarray(U[:, :, :N_COMPS])
    mean_img = np.load(REC / "blue" / "meanImage.npy").astype(float)
    Ubar, M = patch_mean(U, xp, yp), patch_mean(mean_img[..., None], xp, yp)[:, 0]

    y = 100.0 * (Ubar @ V.T) / M[:, None]
    ybar = y[:, ::DEC].T
    ts = ft[::DEC]
    n = int(round(SEG_S * fs / DEC))
    seg = np.arange(ts.size) // n
    x = ybar.copy()
    for k in range(seg.max() + 1):
        x[seg == k] -= x[seg == k].mean(0)

    reward_t = np.load(REC / "rewardTimes.npy").ravel().astype(float)
    drop_reward = np.zeros(ts.size, bool)
    for r in reward_t:
        drop_reward |= (ts >= r) & (ts < r + REWARD_S)

    cam_t = np.load(REC / "frameTimes.timestamps.npy").ravel().astype(float)
    face = np.load(REC / "face_proc.npy", allow_pickle=True).item()
    face_motion = np.asarray(face["motion"][1], float)
    assert face_motion.size == cam_t.size
    p_face, short = window_mean(face_motion, cam_t, ts)
    beh = dict(cam_t=cam_t, face_motion=face_motion)
    if BEH.exists():
        z = np.load(BEH)
        assert np.array_equal(z["cam_t"], cam_t)
        d_raw = z["pupil_diam"]
        max_len = int(round(GAP_FILL_S / np.median(np.diff(cam_t))))      # 34 frames at 68.97 Hz
        d_fill, gap_lens = fill_short_gaps(d_raw, max_len)
        p_pupil, _ = window_mean(d_fill, cam_t, ts)
        beh.update(pupil_raw=d_raw, pupil_fill=d_fill, gap_lens=gap_lens, eye_bright=z["eye_bright"],
                   n_decoded=int(z["n_decoded"]), gap_max_frames=max_len)
    else:
        p_pupil = np.full(ts.size, np.nan)
        print(f"!! {BEH.name} not found: p_pupil not built (run mouse_04_behaviour_al0046.py first)")

    np.savez_compressed(CACHE, x=x.astype(np.float32), ybar=ybar.astype(np.float32), seg=seg.astype(np.int32), t=ts,
                        fs=fs / DEC, ml=ml, ap=ap, xp=xp, yp=yp, bregma=np.array([bx, by]), mean_img=M,
                        drop_reward=drop_reward, reward_t=reward_t, p_face=p_face, p_pupil=p_pupil)
    return dict(x=x, ybar=ybar, seg=seg, t=ts, fs=fs / DEC, M=M, ml=ml, ap=ap, xp=xp, yp=yp, n_seg=n, img=mean_img,
                drop_reward=drop_reward, reward_t=reward_t, p_face=p_face, p_pupil=p_pupil, short=short, **beh)


def checks(D):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.signal import welch
    from scipy.stats import spearmanr

    x, seg = D["x"], D["seg"]
    print("\n== checks ==")
    print(f"1. x {x.shape} at {D['fs']:.4f} Hz, {seg.max() + 1} segments of {D['n_seg']} samples, last one "
          f"{(seg == seg.max()).sum()}")
    w = np.linalg.eigvalsh(np.cov(x.T))[::-1]
    print(f"   rank: condition {w[0] / w[-1]:.3g}, components for 90/99/99.9% of variance "
          f"{[int(np.searchsorted(np.cumsum(w) / w.sum(), q) + 1) for q in (.9, .99, .999)]}")
    sd = x.std(0)
    print(f"2. channel sd (% dF/F) min/median/max {sd.min():.3f}/{np.median(sd):.3f}/{sd.max():.3f}; mean image at "
          f"sites min/median/max {D['M'].min():.0f}/{np.median(D['M']):.0f}/{D['M'].max():.0f}; largest |segment mean| "
          f"{max(abs(x[seg == k].mean(0)).max() for k in range(seg.max() + 1)):.1e}")
    f, P = welch(D["ybar"], D["fs"], nperseg=1024, axis=0)
    P = np.median(P, 1)
    print("3. median-channel PSD (%^2/Hz):", {f"{lo}-{lo + 1} Hz": f"{P[(f >= lo) & (f < lo + 1)].mean():.2e}"
                                              for lo in range(0, 9)})
    first = np.zeros(x.shape[0], bool)
    for k in range(seg.max() + 1):
        first[np.flatnonzero(seg == k)[:24]] = True                     # never targets (MATH 1.5, Samples)
    cand = ~first
    print(f"4. rewards: {D['reward_t'].size}; samples within 5 s after one {D['drop_reward'].mean():.4f} of all, "
          f"{D['drop_reward'][cand].mean():.4f} of the possible targets")
    print(f"5. face p: {np.isnan(D['p_face']).sum()} samples without p; {D['short']} samples have less than 2 s of camera "
          f"frames before them")
    if "pupil_raw" in D:
        raw, gl = D["pupil_raw"], D["gap_lens"]
        dtc = np.median(np.diff(D["cam_t"]))
        print(f"6. pupil: {D['n_decoded']} eye frames decoded for {raw.size} camera times; found in "
              f"{np.isfinite(raw).mean():.4f} of frames; NaN runs {gl.size}, of which {np.sum(gl > D['gap_max_frames'])} "
              f"longer than {D['gap_max_frames']} frames ({np.sum(gl[gl > D['gap_max_frames']]) * dtc:.1f} s in total); "
              f"after filling, NaN in {np.isnan(D['pupil_fill']).mean():.4f} of frames")
        d = D["pupil_fill"]
        print(f"   diameter px percentiles 1/25/50/75/99: "
              f"{' '.join(f'{v:.1f}' for v in np.nanpercentile(d, [1, 25, 50, 75, 99]))}")
        b = D["eye_bright"]
        q = np.nanpercentile(b, np.arange(0, 101, 10))
        k = np.clip(np.searchsorted(q, b, side="right") - 1, 0, 9)
        print("   share of frames with no pupil by ROI-brightness decile (dark to bright): "
              + " ".join(f"{np.isnan(raw[k == j]).mean():.3f}" for j in range(10)))
        pp = D["p_pupil"]
        print(f"   pupil p: no p for {np.isnan(pp).mean():.4f} of samples, {np.isnan(pp[cand]).mean():.4f} of the possible "
              f"targets")
        ok = ~np.isnan(pp) & ~np.isnan(D["p_face"])
        r = np.corrcoef(pp[ok], D["p_face"][ok])[0, 1]
        print(f"7. pupil p vs face p over {ok.sum()} samples: Pearson r {r:.3f}, Spearman rho "
              f"{spearmanr(pp[ok], D['p_face'][ok])[0]:.3f}")
        drop = D["drop_reward"] | np.isnan(pp)
        print(f"   pupil run: targets dropped (reward or no p) {drop[cand].mean():.4f} of the possible targets")

    fig, ax = plt.subplots(1, 1, figsize=(6, 5))
    ax.imshow(D["img"], cmap="gray")
    ax.plot(D["xp"], D["yp"], "o", mfc="none", mec="y", ms=6)
    ax.plot(*np.load(CACHE)["bregma"], "c+", ms=14, mew=2)
    ax.set_title("AL_0046 2026-02-12/1: 52 sites, bregma (cyan +)")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "mouse_05_sites.png", dpi=80)

    fig, ax = plt.subplots(2 if "pupil_raw" in D else 1, 1, figsize=(14, 6), sharex=True, squeeze=False)
    tm = (D["t"] - D["t"][0]) / 60
    ax[0, 0].plot(tm, D["p_face"], lw=0.5, c="k")
    ax[0, 0].set_ylabel("face p (facemap units)")
    for r in D["reward_t"]:
        ax[0, 0].axvline((r - D["t"][0]) / 60, c="tab:blue", lw=0.5)
    if "pupil_raw" in D:
        ax[1, 0].plot(tm, D["p_pupil"], lw=0.5, c="k")
        ax[1, 0].set_ylabel("pupil p (px)")
    ax[-1, 0].set_xlabel("min from first sample (blue lines: rewards)")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "mouse_05_p_traces.png", dpi=70)


if __name__ == "__main__":
    CACHE.parent.mkdir(exist_ok=True)
    checks(build())
    print("\nwrote", CACHE.name)
