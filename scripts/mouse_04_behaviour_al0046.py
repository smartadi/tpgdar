"""AL_0046 2026-02-12/1 (spontaneous, no stimulation): pupil diameter and face motion per camera frame.

The math and the choices are in docs/MATH.md section 1.5 (approved by Aditya 2026-12-03). Nothing is fitted here.

Runs in the facemap conda env, which has OpenCV for decoding the videos (the tpgdar .venv has no video reader):

    C:\\Users\\aditya\\anaconda3\\envs\\facemap\\python.exe scripts/mouse_04_behaviour_al0046.py --check
    C:\\Users\\aditya\\anaconda3\\envs\\facemap\\python.exe scripts/mouse_04_behaviour_al0046.py

--check: the pupil finder on 24 frames spread over the session, and the facemap face ROI over the mean face frame
         (figures/mouse_04_pupil_check.png, figures/mouse_04_face_roi.png). Look at both before the full run.
default: one pass over all eye frames; writes cache/mouse_04_behaviour_AL0046_0212.npz (git-ignored).

Reads, never writes, the lab server.
"""
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
REC = Path(r"\\sahale.biostr.washington.edu\data\Subjects\AL_0046\2026-02-12\1")        # read only
OUT = ROOT / "cache" / "mouse_04_behaviour_AL0046_0212.npz"
CKPT = ROOT / "cache" / "_mouse_04_pupil_ckpt.npz"
# Eye ROI [x1, y1, x2, y2] in the 624 x 598 eye frame, set by inspection on 4 frames (0.03, 0.34, 0.69, 0.98 of the
# session): it holds the pupil wherever it moved there. The rig's eye_ROI.mat [280, 10, 624, 598] cuts through the pupil.
EYE_ROI = (130, 70, 430, 410)
N_CHECK = 24
CKPT_EVERY = 20000


# --------------------------------------------------------------------------------------------------------------------
# Pupil finder, copied unchanged from GDM_capsule code/analysis/al0048_grid/extract_behavior_al0048.py (seg_pupil),
# itself adapted from brain_paper/presentation/pupil_seg.py. Same defaults; nothing retuned for this camera.
# --------------------------------------------------------------------------------------------------------------------
def seg_pupil(gray, prev=None, dark_pct=22, min_area=150, max_area=7000,
              min_contrast=0.06, max_jump=60, min_circ=0.42):
    """Pupil = darkest round compact CENTRAL blob (ROI is centered on the eye).
    Returns (diameter_px, cx, cy, mask); nan diameter when no valid pupil (blink)."""
    g = ndimage.gaussian_filter(gray.astype(np.float32), 2)
    thr = np.percentile(g, dark_pct)
    dark = g < thr
    dark = ndimage.binary_closing(dark, iterations=3)
    dark = ndimage.binary_opening(dark, iterations=2)
    lbl, n = ndimage.label(dark)
    if n == 0:
        return np.nan, np.nan, np.nan, np.zeros_like(dark)
    h, w = g.shape
    cx0, cy0, maxd = w / 2, h / 2, np.hypot(w, h) / 2
    best, best_score = None, -np.inf
    for i in range(1, n + 1):
        m = lbl == i
        area = int(m.sum())
        if area < min_area or area > max_area:
            continue
        ys, xs = np.nonzero(m)
        if ys.min() == 0 or xs.min() == 0 or ys.max() == h - 1 or xs.max() == w - 1:
            continue
        cy, cx = ys.mean(), xs.mean()
        bb = (np.ptp(ys) + 1) * (np.ptp(xs) + 1)
        circ = area / bb                                        # ~pi/4 for a disc
        if circ < min_circ:
            continue
        dil = ndimage.binary_dilation(m, iterations=6)
        ring = dil & ~m
        contrast = (g[ring].mean() - g[m].mean()) / (g.std() + 1e-6) if ring.any() else 0
        if contrast < min_contrast:
            continue
        cen = 1.0 - np.hypot(cx - cx0, cy - cy0) / maxd         # pupil is central here
        if prev is not None:
            jump = np.hypot(cx - prev[0], cy - prev[1])
            if jump > max_jump:
                continue
            cont = max(0.0, 1 - jump / max_jump)
        else:
            cont = 0.0
        score = circ + 0.3 * np.clip(contrast, 0, None) + 1.0 * cen + 1.0 * cont
        if score > best_score:
            best_score, best = score, m
    if best is None:
        return np.nan, np.nan, np.nan, np.zeros_like(dark)
    filled = ndimage.binary_fill_holes(best)
    ys, xs = np.nonzero(filled)
    diam = 2.0 * np.sqrt(filled.sum() / np.pi)   # equivalent-circle diameter
    return diam, xs.mean(), ys.mean(), filled


def gray_crop(frame, roi=EYE_ROI):
    x1, y1, x2, y2 = roi
    return frame[y1:y2, x1:x2, :3].mean(-1)


def check():
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    cam_t = np.load(REC / "frameTimes.timestamps.npy").ravel()
    idx = np.linspace(0.01, 0.99, N_CHECK) * cam_t.size
    cap = cv2.VideoCapture(str(REC / "eye.mp4"))
    print(f"eye.mp4: {int(cap.get(cv2.CAP_PROP_FRAME_COUNT))} frames in the container, {cam_t.size} camera times")
    fig, ax = plt.subplots(4, 6, figsize=(18, 13))
    d_all = []
    for a, i in zip(ax.flat, idx.astype(int)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        g = gray_crop(f)
        d, cx, cy, m = seg_pupil(g)
        d_all.append(d)
        a.imshow(g, cmap="gray")
        if np.isfinite(d):
            a.contour(m, [0.5], colors="r", linewidths=1)
        a.set_title(f"frame {i} ({cam_t[i] / 60:.1f} min): d {d:.1f} px", fontsize=9)
        a.axis("off")
    cap.release()
    fig.suptitle(f"AL_0046 2026-02-12/1 eye, ROI x {EYE_ROI[0]}-{EYE_ROI[2]}, y {EYE_ROI[1]}-{EYE_ROI[3]}: "
                 "pupil found by seg_pupil (red), no previous frame")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "mouse_04_pupil_check.png", dpi=60)
    d_all = np.array(d_all)
    print(f"pupil found in {np.isfinite(d_all).sum()} of {N_CHECK} frames; diameter px min/median/max "
          f"{np.nanmin(d_all):.1f}/{np.nanmedian(d_all):.1f}/{np.nanmax(d_all):.1f}")

    d = np.load(REC / "face_proc.npy", allow_pickle=True).item()
    r = d["rois"][0]
    cap = cv2.VideoCapture(str(REC / "face.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(0.5 * cam_t.size))
    ok, f = cap.read()
    cap.release()
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].imshow(f[..., :3].mean(-1), cmap="gray")
    ax[0].add_patch(Rectangle((r["xrange"].min(), r["yrange"].min()), np.ptp(r["xrange"]), np.ptp(r["yrange"]),
                              fill=False, ec="c", lw=2))
    ax[0].set_title(f"face frame {int(0.5 * cam_t.size)}, facemap ROI (cyan)")
    ax[1].imshow(d["avgmotion"][0], cmap="magma")
    ax[1].add_patch(Rectangle((r["xrange_bin"].min(), r["yrange_bin"].min()), np.ptp(r["xrange_bin"]),
                              np.ptp(r["yrange_bin"]), fill=False, ec="c", lw=2))
    ax[1].set_title("facemap mean motion (4x binned), ROI (cyan)")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "mouse_04_face_roi.png", dpi=70)
    print(f"facemap ROI: {r['rtype']}, x {r['xrange'].min()}-{r['xrange'].max()}, y {r['yrange'].min()}-"
          f"{r['yrange'].max()} px of {d['Lx'][0]} x {d['Ly'][0]}; motion[1] (ROI) {d['motion'][1].size} frames")


def run():
    import cv2
    cam_t = np.load(REC / "frameTimes.timestamps.npy").ravel().astype(float)
    n = cam_t.size
    diam, cx, cy, bright = (np.full(n, np.nan) for _ in range(4))
    cap = cv2.VideoCapture(str(REC / "eye.mp4"))
    prev, i, t0 = None, 0, time.time()
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i < n:
            g = gray_crop(f)
            d, x, y, _ = seg_pupil(g, prev=prev)
            diam[i], cx[i], cy[i], bright[i] = d, x, y, g.mean()    # mean ROI gray level: a check, not used in p
            prev = (x, y) if np.isfinite(x) else prev
        i += 1
        if i % CKPT_EVERY == 0:
            np.savez(CKPT, diam=diam, cx=cx, cy=cy, bright=bright, done=i)
            print(f"  {i}/{n} ({100 * i / n:.0f}%), pupil found in {np.isfinite(diam[:i]).mean():.3f}, "
                  f"{time.time() - t0:.0f} s", flush=True)
    cap.release()
    print(f"decoded {i} eye frames for {n} camera times ({time.time() - t0:.0f} s); pupil found in "
          f"{np.isfinite(diam).mean():.4f} of camera times")
    face = np.load(REC / "face_proc.npy", allow_pickle=True).item()
    face_motion = np.asarray(face["motion"][1], float)                     # facemap ROI 1 motion energy
    assert face_motion.size == n, (face_motion.size, n)
    np.savez_compressed(OUT, cam_t=cam_t, pupil_diam=diam, pupil_cx=cx, pupil_cy=cy, eye_bright=bright,
                        face_motion=face_motion, n_decoded=i, eye_roi=np.array(EYE_ROI))
    CKPT.unlink(missing_ok=True)
    print("wrote", OUT.name)


if __name__ == "__main__":
    OUT.parent.mkdir(exist_ok=True)
    check() if "--check" in sys.argv else run()
