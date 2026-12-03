"""AL_0048 2026-07-10 grid: maps of the rank 2 vertices (edges, laser gains, predicted pulse response) and their split-half check.

The math is docs/MATH.md section 1.4, "Vertex maps" (approved by Aditya 2026-12-02). Reads the caches of
`mouse_01_load_grid.py` and `mouse_02_tp_vs_gdar.py` (new correction and `--blue`), refits rank 2 on even and odd segments,
and writes cache/mouse_03_maps.pkl and figures/mouse_03_*.png.

    python scripts/mouse_03_vertex_maps.py
"""
import pickle
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import mouse_02_tp_vs_gdar as m2  # noqa: E402
from gdar_tp.bins import overlap_weights  # noqa: E402
from gdar_tp.sym_tp import _quad, fit_gls_pooled, fit_sym_tp, gls_quads, stable_regular_hull, theta_of  # noqa: E402

RES = {"corr": ROOT / "cache" / "mouse_02_results.pkl", "blue": ROOT / "cache" / "mouse_02_results_blue.pkl"}
OUT = ROOT / "cache" / "mouse_03_maps.pkl"
FIG = ROOT / "figures"
R_RANK = 2
H = 10                      # samples of the pulse response, 0 to 571 ms
LOW_BINS, HIGH_BIN = (0, 1, 2), 7
CMAP = LinearSegmentedColormap.from_list("div", ["#0e3d7e", "#338ced", "#efefef", "#ec4647", "#8f1d1e"])
INK, MUTED = "#1f1f1f", "#6b6b6b"


def log(*a):
    print(*a, flush=True)


def name_vertices(lam):
    high = int(np.argmax(lam[HIGH_BIN]))
    low = int(np.argmax(lam[list(LOW_BINS)].mean(0)))
    assert high != low, "the naming rule gives one vertex for both"
    other = [v for v in range(lam.shape[1]) if v not in (high, low)]
    return dict(low=low, high=high, other=other)


def parts(phi, R, N, K, M):
    Th = theta_of(phi, R, N)
    A = np.stack([Th[:, k * N:(k + 1) * N] for k in range(K)])
    B = np.stack([Th[:, K * N + q * M:K * N + (q + 1) * M] for q in range(m2.Q)])
    return A, B


def maps_of(phi, R, N, K, M):
    A, B = parts(phi, R, N, K, M)
    E = A.sum(0)
    lit = np.tile(np.arange(N), M // N)                     # the lit site of input column (j, a)
    b = B.sum(0)[lit, np.arange(M)]
    x = np.zeros((H + 1, N, M))                             # x[h] for h = 0..H, x[0] = 0
    for h in range(1, H + 1):
        acc = sum(A[k - 1] @ x[h - k] for k in range(1, min(K, h) + 1) if h - k >= 1)
        acc = acc + (B[0] if h == 1 else 0) + (B[1] if h == 2 else 0)
        x[h] = acc
    Rv = x[1:, lit, np.arange(M)].mean(0)
    return dict(E=E, b=b, R=Rv, B_cols=B.sum(0))


def edge_vec(E, A):
    iu, ju = np.where(np.triu(A, 1))
    return np.r_[E[iu, ju], np.diag(E)]


def data_response(D, tau):
    """Mean over 0..571 ms of x at the lit site after each pulse, by (site, power), for low and high face-motion bins."""
    z = np.load(m2.DATA)
    s_m, site, power = z["s_m"], z["site"], z["power"]
    x, seg = D["x"], D["seg"]
    N = x.shape[1]
    out = {k: np.full(2 * N, np.nan) for k in ("low", "high")}
    cnt = {k: np.zeros(2 * N, int) for k in ("low", "high")}
    acc = {k: np.zeros(2 * N) for k in ("low", "high")}
    lab = np.where(np.isnan(tau), -1, np.minimum(np.floor(np.nan_to_num(tau, nan=-1)), m2.P - 1)).astype(int)
    for s, j, pw in zip(s_m, site, power):
        if s + H - 1 >= len(seg) or seg[s + H - 1] != seg[s]:
            continue
        col = (0 if pw == 1.0 else 1) * N + j
        key = "low" if lab[s] in LOW_BINS else ("high" if lab[s] == HIGH_BIN else None)
        if key:
            acc[key][col] += x[s:s + H, j].mean()
            cnt[key][col] += 1
    for k in out:
        ok = cnt[k] > 0
        out[k][ok] = acc[k][ok] / cnt[k][ok]
    return out, cnt


def refit_half(D, tau, K, half):
    """Rank 2 and its stable hull on even (half 0) or odd (half 1) segments, same K, bins and rules (MATH 1.4)."""
    x, u, seg = D["x"], D["u"], D["seg"]
    N = x.shape[1]
    M = u.shape[1]
    fold = np.arange(seg.max() + 1) % 2
    hard = m2.seg_stats(x, u, seg, overlap_weights(tau, 0.0, m2.P), fold, K)
    wtd = m2.seg_stats(x, u, seg, overlap_weights(tau, m2.DELTA, m2.P), fold, K)
    hh = {k: v[half] for k, v in hard.items()}
    ww = {k: v[half] for k, v in wtd.items()}
    R = m2.basis(D["A"], K, M)
    tot = m2.pooled(hh)
    phi0, Sig = fit_gls_pooled(tot["Gzz"], tot["Gzy"], tot["Syy"], tot["n"], R)
    Hbar = _quad(tot["Gzz"], tot["Gzy"], R, np.linalg.pinv(Sig))[0] / tot["n"]
    m = fit_sym_tp(ww, R, Sig, R_RANK, np.arange(float(m2.P)), n_iter=m2.N_ITER, quads=gls_quads(ww, R, Sig))
    hull = stable_regular_hull(m, Hbar, R, N, K)
    log(f"  half {'even' if half == 0 else 'odd'}: {int(tot['n'])} targets, {len(m.objective) - 1} sweeps, "
        f"{'stable hull' if hull['stable'] else 'NO STABLE ROTATION'}, vertex radii {' '.join(f'{r:.3f}' for r in hull['rho'])}")
    return hull, R


def draw_map(ax, pos, A, node, edge, nnorm, enorm, title):
    iu, ju = np.where(np.triu(A, 1))
    segs = [[pos[i], pos[j]] for i, j in zip(iu, ju)]
    lc = LineCollection(segs, cmap=CMAP, norm=enorm, linewidths=3.0, capstyle="round", zorder=1)
    lc.set_array(edge)
    ax.add_collection(lc)
    sc = ax.scatter(pos[:, 0], pos[:, 1], c=node, cmap=CMAP, norm=nnorm, s=70, edgecolors="#ffffff", linewidths=1.5, zorder=2)
    ax.axvline(0, color=MUTED, lw=0.6, ls=":", zorder=0)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_aspect("equal")
    ax.set_xlim(-4.1, 4.1)
    ax.set_ylim(-4.6, 3.6)
    ax.tick_params(labelsize=8, colors=MUTED)
    for s in ax.spines.values():
        s.set_visible(False)
    return lc, sc


def sym_norm(*arrays):
    v = max(np.nanmax(np.abs(a)) for a in arrays)
    return TwoSlopeNorm(vcenter=0.0, vmin=-v, vmax=v)


def fig_edges(pos, A, mp, names, path):
    iu, ju = np.where(np.triu(A, 1))
    panels = [(f"vertex {v + 1} (third)", mp[v]["E"]) for v in names["other"]]
    panels += [(f"low face motion (vertex {names['low'] + 1})", mp[names["low"]]["E"]),
               (f"high face motion (vertex {names['high'] + 1})", mp[names["high"]]["E"]),
               ("high minus low", mp[names["high"]]["E"] - mp[names["low"]]["E"])]
    enorm = sym_norm(*[E[iu, ju] for _, E in panels])
    nnorm = sym_norm(*[np.diag(E) for _, E in panels])
    fig, axs = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.6))
    for ax, (t, E) in zip(axs, panels):
        lc, sc = draw_map(ax, pos, A, np.diag(E), E[iu, ju], nnorm, enorm, t)
    fig.colorbar(lc, ax=axs, fraction=0.015, pad=0.01).set_label("edge (lines), summed over lags", fontsize=8, color=MUTED)
    fig.colorbar(sc, ax=axs, orientation="horizontal", fraction=0.04, pad=0.12, aspect=60).set_label(
        "self term (dots), summed over lags", fontsize=8, color=MUTED)
    axs[0].set_xlabel("ML (mm), left hemisphere excitatory, right inhibitory", fontsize=8, color=MUTED)
    axs[0].set_ylabel("AP (mm)", fontsize=8, color=MUTED)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_laser(pos, mp, names, data, path):
    N = len(pos)
    lo, hi = mp[names["low"]]["R"], mp[names["high"]]["R"]
    fig, axs = plt.subplots(2, 6, figsize=(22, 8.4))
    for a, pw in enumerate(("1 mW", "2 mW")):
        c = slice(a * N, (a + 1) * N)
        cols = [("model, low", lo[c]), ("model, high", hi[c]), ("model, high minus low", hi[c] - lo[c]),
                ("data, low (bins 1 to 3)", data["low"][c]), ("data, high (bin 8)", data["high"][c]),
                ("data, high minus low", data["high"][c] - data["low"][c])]
        norm = sym_norm(*[v for _, v in cols])
        for ax, (t, v) in zip(axs[a], cols):
            sc = ax.scatter(pos[:, 0], pos[:, 1], c=v, cmap=CMAP, norm=norm, s=110, edgecolors="#ffffff", linewidths=1.5)
            ax.axvline(0, color=MUTED, lw=0.6, ls=":")
            ax.set_title(f"{pw}: {t}", fontsize=10, color=INK, loc="left")
            ax.set_aspect("equal")
            ax.set_xlim(-4.1, 4.1)
            ax.set_ylim(-4.6, 3.6)
            ax.tick_params(labelsize=8, colors=MUTED)
            for s in ax.spines.values():
                s.set_visible(False)
        fig.colorbar(sc, ax=axs[a], fraction=0.012, pad=0.01).set_label("% dF/F at the lit site, mean 0 to 571 ms",
                                                                         fontsize=8, color=MUTED)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_repeat(pairs, path):
    fig, axs = plt.subplots(1, len(pairs), figsize=(4.2 * len(pairs), 4.2))
    for ax, (t, a, b, xl, yl) in zip(axs, pairs):
        ax.scatter(a, b, s=14, color="#2370cd", edgecolors="none")
        v = max(np.nanmax(np.abs(a)), np.nanmax(np.abs(b))) * 1.05
        ax.plot([-v, v], [-v, v], color=MUTED, lw=0.8, ls=":")
        ax.axhline(0, color="#d9d9d9", lw=0.6)
        ax.axvline(0, color="#d9d9d9", lw=0.6)
        ax.set_xlim(-v, v)
        ax.set_ylim(-v, v)
        ax.set_aspect("equal")
        ax.set_title(f"{t}\nr = {np.corrcoef(a, b)[0, 1]:.2f}", fontsize=10, color=INK, loc="left")
        ax.set_xlabel(xl, fontsize=8, color=MUTED)
        ax.set_ylabel(yl, fontsize=8, color=MUTED)
        ax.tick_params(labelsize=8, colors=MUTED)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def summary(tag, mp, names, A, pos, N):
    iu, ju = np.where(np.triu(A, 1))
    left = pos[:, 0] < 0
    kinds = {"left-left": left[iu] & left[ju], "right-right": ~left[iu] & ~left[ju], "across midline": left[iu] != left[ju]}
    for nm in ("low", "high"):
        E = mp[names[nm]]["E"]
        log(f"  [{tag}] {nm:4s} (vertex {names[nm] + 1}): self terms mean {np.diag(E).mean():.3f} (range "
            f"{np.diag(E).min():.3f} to {np.diag(E).max():.3f}); edges mean "
            + ", ".join(f"{k} {E[iu, ju][m].mean():+.4f}" for k, m in kinds.items()))
    dE = mp[names["high"]]["E"] - mp[names["low"]]["E"]
    log(f"  [{tag}] high minus low: self terms mean {np.diag(dE).mean():+.4f}, {np.mean(np.diag(dE) > 0):.0%} positive; edges "
        + ", ".join(f"{k} {dE[iu, ju][m].mean():+.4f}" for k, m in kinds.items())
        + f"; {np.mean(dE[iu, ju] > 0):.0%} of edges positive")
    for nm in ("low", "high"):
        b, Rv = mp[names[nm]]["b"], mp[names[nm]]["R"]
        log(f"  [{tag}] {nm:4s}: lit-site laser gain b, mean over sites (left / right): "
            + "; ".join(f"{pw} {b[a * N:(a + 1) * N][left].mean():+.3f} / {b[a * N:(a + 1) * N][~left].mean():+.3f}"
                        for a, pw in enumerate(("1 mW", "2 mW")))
            + "; predicted response R: "
            + "; ".join(f"{pw} {Rv[a * N:(a + 1) * N][left].mean():+.3f} / {Rv[a * N:(a + 1) * N][~left].mean():+.3f}"
                        for a, pw in enumerate(("1 mW", "2 mW"))))
    for nm in ("low", "high"):
        Bc = mp[names[nm]]["B_cols"]
        nb = [Bc[i, a * N + j] for a in range(2) for i, j in zip(np.r_[iu, ju], np.r_[ju, iu])]
        log(f"  [{tag}] {nm:4s}: neighbour laser gains (both powers, {len(nb)} entries) mean {np.mean(nb):+.4f}, "
            f"range {np.min(nb):+.3f} to {np.max(nb):+.3f}")


def main():
    D = m2.load()
    x, u = D["x"], D["u"]
    N, M = x.shape[1], u.shape[1]
    A, pos = D["A"], D["pos"]
    res = {k: pickle.load(open(p, "rb")) for k, p in RES.items()}
    K = res["corr"]["K"]
    assert res["blue"]["K"] == K
    R = m2.basis(A, K, M)
    out = {}
    for src in ("corr", "blue"):
        hull = res[src]["full"]["models"][R_RANK]["hull"]
        names = name_vertices(hull["lam"])
        mp = [maps_of(ph, R, N, K, M) for ph in hull["phi"]]
        out[src] = dict(names=names, maps=mp, lam=hull["lam"])
        log(f"[{src}] rank {R_RANK}: low = vertex {names['low'] + 1}, high = vertex {names['high'] + 1}, "
            f"third = vertex {names['other'][0] + 1} (largest weight {hull['lam'][:, names['other'][0]].max():.2f})")
        summary(src, mp, names, A, pos, N)

    p, _, _ = m2.face_p(D)
    tau = m2.quantile_tau(p)
    data, cnt = data_response(D, tau)
    left = pos[:, 0] < 0
    for k in ("low", "high"):
        log(f"[data] {k:4s}: pulses per (site, power) median {int(np.median(cnt[k]))} (range {cnt[k].min()} to "
            f"{cnt[k].max()}); response mean over sites (left / right): "
            + "; ".join(f"{pw} {np.nanmean(data[k][a * N:(a + 1) * N][left]):+.3f} / "
                        f"{np.nanmean(data[k][a * N:(a + 1) * N][~left]):+.3f}" for a, pw in enumerate(("1 mW", "2 mW"))))
    c, nm = out["corr"]["maps"], out["corr"]["names"]
    dR_model = c[nm["high"]]["R"] - c[nm["low"]]["R"]
    dR_data = data["high"] - data["low"]
    ok = ~np.isnan(dR_data)
    okl = ~np.isnan(data["low"])
    log(f"[data vs model] r between model R_high - R_low and data high - low over {ok.sum()} (site, power): "
        f"{np.corrcoef(dR_model[ok], dR_data[ok])[0, 1]:.2f}; r of the levels, model R_low vs data low "
        f"{np.corrcoef(c[nm['low']]['R'][okl], data['low'][okl])[0, 1]:.2f}")

    log("split half (rank 2, stable hull):")
    halves = []
    for h in (0, 1):
        hull, _ = refit_half(D, tau, K, h)
        nmh = name_vertices(hull["lam"])
        mph = [maps_of(ph, R, N, K, M) for ph in hull["phi"]]
        log(f"    low = vertex {nmh['low'] + 1}, high = vertex {nmh['high'] + 1}; lam by bin: "
            + " | ".join(" ".join(f"{v:.2f}" for v in row) for row in hull["lam"]))
        halves.append(dict(names=nmh, maps=mph, lam=hull["lam"]))

    def dE(o):
        return edge_vec(o["maps"][o["names"]["high"]]["E"] - o["maps"][o["names"]["low"]]["E"], A)

    def dR(o):
        return o["maps"][o["names"]["high"]]["R"] - o["maps"][o["names"]["low"]]["R"]

    E0, E1, R0_, R1_ = dE(halves[0]), dE(halves[1]), dR(halves[0]), dR(halves[1])
    Ec, Eb, Rc, Rb = dE(out["corr"]), dE(out["blue"]), dR(out["corr"]), dR(out["blue"])
    ne = int(np.triu(A, 1).sum())
    r = dict(dE_halves=np.corrcoef(E0, E1)[0, 1], dE_edges_halves=np.corrcoef(E0[:ne], E1[:ne])[0, 1],
             dE_self_halves=np.corrcoef(E0[ne:], E1[ne:])[0, 1], dR_halves=np.corrcoef(R0_, R1_)[0, 1],
             dE_blue=np.corrcoef(Ec, Eb)[0, 1], dR_blue=np.corrcoef(Rc, Rb)[0, 1])
    log(f"  r between halves: high - low edge map {r['dE_halves']:.2f} (edges {r['dE_edges_halves']:.2f}, self terms "
        f"{r['dE_self_halves']:.2f}); high - low pulse response {r['dR_halves']:.2f}")
    log(f"  r new correction vs blue: edge map {r['dE_blue']:.2f}; pulse response {r['dR_blue']:.2f}")

    FIG.mkdir(exist_ok=True)
    fig_edges(pos, A, out["corr"]["maps"], out["corr"]["names"], FIG / "mouse_03_edges.png")
    fig_laser(pos, out["corr"]["maps"], out["corr"]["names"], data, FIG / "mouse_03_laser.png")
    fig_repeat([("high - low edge map: even vs odd segments", E0, E1, "even", "odd"),
                ("high - low pulse response: even vs odd", R0_, R1_, "even", "odd"),
                ("high - low edge map: corrected vs blue", Ec, Eb, "new correction", "uncorrected blue"),
                ("high - low response: model vs data", dR_model[ok], dR_data[ok], "model", "data")],
               FIG / "mouse_03_repeat.png")
    with open(OUT, "wb") as fh:
        pickle.dump(dict(out=out, halves=halves, data=data, cnt=cnt, r=r, K=K), fh)
    log(f"wrote {OUT.name} and figures/mouse_03_edges.png, mouse_03_laser.png, mouse_03_repeat.png")


if __name__ == "__main__":
    main()
