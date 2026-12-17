r"""Fit TP-GDAR to MATH §17's simulated cortex-like sheet and score what it recovers against the truth (MATH §17.6).

MATH §17.6 was approved by Aditya on 2026-12-17 (L-2026-12-17-a).  Its steps are §16.5's (script 26), here on MATH §2.3's
16 warped bins: one model per bin by plain least squares on G, pooled over the 320 trials, with each transition in the bin
of its target; the HOSVD along the bin mode; the rank at the largest drop after the first (script 08's gap_rank); the
tensor rebuilt at that rank; an SPA hull with that many vertices.  The fit reads only the activity X, each trial's go and
touch times (the target is at 0 ms) and G from script 28's output.  The true networks A and weights W are read afterwards,
to score it.

Run:  .venv\Scripts\python scripts/29_cortex_fit.py          (fit, score and draw, under a minute; needs script 28's npz)
      .venv\Scripts\python scripts/29_cortex_fit.py --plot   (draw again from out/29_cortex_fit.npz)
Outputs:
  out/29_cortex_fit.log        transitions per bin; singular values and the rank; the hull's vertex bins, residual and
                               warnings; the pairing with each pair's |corr| and relative error over the links, the wrong
                               pairs and the true networks against each other; the true and recovered weights per bin,
                               and the weight scores; figure checks
  out/29_cortex_fit.npz        A_hat (the 16 per-bin models), sv, rank, vertex_bins, recovered (vertex networks, bin order),
                               hull_weights (bin x vertex), order (the vertex paired with each true network), corr,
                               corr_signed and rel_err (true network x vertex, columns in paired order), wbar (pooled true
                               mean weights per bin), count (transitions per bin)
  out/29_cortex_pairing.csv    |corr| and relative error over the links, every true network against every vertex
  figures/talk/cortex_recovery_networks.png/.pdf   the true networks above the recovered ones, r under each recovered one
  figures/talk/cortex_recovery_weights.png/.pdf    the true and recovered weights over the 16 warped bins
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import os
import sys
import warnings

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from gdar_tp import cortex as cx  # noqa: E402
from gdar_tp.bins import weighted_bin_stats  # noqa: E402
from gdar_tp.tp import convex_hull, hosvd  # noqa: E402
from gdar_tp.tpgdar import fit_per_condition, row_columns  # noqa: E402

OUT = os.path.join(ROOT, "out")
SIM = os.path.join(OUT, "28_cortex_sim.npz")
NPZ = os.path.join(OUT, "29_cortex_fit.npz")
LOG = os.path.join(OUT, "29_cortex_fit.log")
CSV = os.path.join(OUT, "29_cortex_pairing.csv")
FIG = os.path.join(ROOT, "figures", "talk")
NBINS = 4 * cx.NSUB          # MATH §2.3: hold, plan, move and post, 4 equal fractions each
RIDGE = 0.0                  # MATH §17.6: plain least squares, as §16.5 (tpgdar._ridge then adds only 1e-300)
HULL_ENERGY = 0.9999         # MATH §17.6: the SPA hull's PCA coordinates keep this fraction of the variance (script 26)
SIZE_MM = (163, 112)         # the talk's figure box, the bottom 25 mm left for the caption (as script 28)
MIN_FONT = 14
SHEET_MM = 32.0              # side of each network drawing
OUTLINE = dict(color="0.72", lw=0.4)   # area borders: thin and pale, no fills (critique, L-2026-12-17-c)
BAND_TINT = 0.35             # the true weights' bands: this share of the network's colour on white, opaque
PHASE_NAMES = ("Hold", "Plan", "Move", "Post")


class Log:
    def __init__(self, path):
        self.fh = open(path, "w", encoding="utf-8")

    def __call__(self, *parts):
        line = " ".join(str(p) for p in parts)
        print(line)
        self.fh.write(line + "\n")
        self.fh.flush()


def load_script(name, filename):
    """A numbered script as a module: script 08 for gap_rank and _match (MATH §17.6), script 28 for its drawing code."""
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def bin_label(g):
    return f"{PHASE_NAMES[g // cx.NSUB].lower()} {g % cx.NSUB + 1}/{cx.NSUB}"


# ---------------------------------------------------------------------------------------------------------------------
# the fit (MATH §17.6): the truth is not used here
# ---------------------------------------------------------------------------------------------------------------------
def bin_stats(X, lab):
    """MATH §17.6, "Bins" and "One model per bin": sums over every transition x(t) -> x(t+1) whose target x(t+1) is in
    bin g, pooled over trials.  Hard bins are one-hot weights in bins.weighted_bin_stats.  Gzz[g] = sum x(t) x(t)^T,
    Gzy[g] = sum x(t) x(t+1)^T, n[g] = the number of transitions."""
    n_tr, T = lab.shape
    onehot = np.zeros((n_tr, T, NBINS))
    i, t = np.nonzero(lab >= 0)
    onehot[i, t, lab[i, t]] = 1.0
    s = weighted_bin_stats(X, onehot, K=1, K0=1, fold=np.zeros(n_tr, dtype=int), nfold=1)
    return {k: v[0] for k, v in s.items()}


def fit(s08, stats, G):
    """MATH §17.6: per-bin plain least squares on G; HOSVD along the bin mode; the rank at the largest drop after the
    first; the tensor rebuilt at that rank; an SPA hull with that many vertices.  The calls of script 26's fit_and_pair."""
    A_hat = fit_per_condition(stats, row_columns(G, 1, 0), ridge=RIDGE)       # (16, N, N), zero off G
    sv = hosvd(A_hat, n_param_modes=1, energy=1.0).singular_values[0]
    r = s08.gap_rank(sv)
    rebuilt = hosvd(A_hat, n_param_modes=1, max_rank=r, energy=1.0).reconstruct()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        poly = convex_hull(rebuilt, n_param_modes=1, method="spa", energy=HULL_ENERGY, n_vertices=r)
    return dict(A_hat=A_hat, sv=sv, rank=r, rebuilt=rebuilt, poly=poly, warnings=[str(w.message) for w in caught])


# ---------------------------------------------------------------------------------------------------------------------
# the scores (MATH §17.6): the truth is read here
# ---------------------------------------------------------------------------------------------------------------------
def true_bin_weights(W, lab):
    """MATH §17.6, "Weight scores": wbar[g, v] is the weight w_v(t) that drove each transition t -> t+1 whose target is
    in bin g, averaged over those transitions, pooled over trials.  count[g] is their number."""
    src = np.moveaxis(W[:, :, :-1], 1, 0)           # (4, trials, T - 1): w(t) of the transition from t
    tgt = lab[:, 1:]                                 # (trials, T - 1): the bin of its target x(t+1)
    wbar = np.array([src[:, tgt == g].mean(axis=1) for g in range(NBINS)])
    count = np.array([int((tgt == g).sum()) for g in range(NBINS)])
    return wbar, count


def abs_corr(s08, true, rec, links):
    """rho[v, k] of MATH §17.6: |corr| over the links of true network v and network k of ``rec`` (script 08's measure)."""
    return np.array([[s08._match([true[v]], rec[[k]], links)[1][0] for k in range(len(rec))]
                     for v in range(len(true))])


def signed_corr(true, rec, links):
    """The same correlation with its sign: the figure is labelled r when every paired one is positive."""
    return np.array([[np.corrcoef(true[v][links], rec[k][links])[0, 1] for k in range(len(rec))]
                     for v in range(len(true))])


def rel_error(true, rec, links):
    """eps[v, k] of MATH §17.6: ||rec_k - A_v||_F / ||A_v||_F over the links."""
    return np.array([[np.linalg.norm(rec[k][links] - true[v][links]) / np.linalg.norm(true[v][links])
                      for k in range(len(rec))] for v in range(len(true))])


def run(log):
    s08 = load_script("five_graph_recovery", "08_five_graph_recovery.py")
    sim = np.load(SIM)
    X, t, go, touch, G = sim["X"], sim["t"], sim["go"], sim["touch"], sim["G"]
    N = G.shape[0]
    lab = cx.warped_labels(t, go, touch)
    assert np.array_equal(lab, sim["lab"]), "the bins differ from script 28's"
    log(f"MATH §17.6 on {os.path.relpath(SIM, ROOT)}: {X.shape[0]} trials x {X.shape[1]} samples x {N} electrodes")

    stats = bin_stats(X, lab)
    count = stats["n"].astype(int)
    log("transitions per bin (target in the bin), pooled over trials:")
    for g in range(NBINS):
        log(f"  {g:3d}  {bin_label(g):<10} {count[g]:7d}")
    lmin = min(np.linalg.eigvalsh(stats["Gzz"][g])[0] for g in range(NBINS))
    log(f"smallest eigenvalue of a bin's full sum x(t) x(t)^T, over the 16 bins: {lmin:.1f}")

    res = fit(s08, stats, G)
    sv, r, poly = res["sv"], res["rank"], res["poly"]
    log("singular values of the 16 per-bin models along the bin mode, first 10:", " ".join(f"{x:.4f}" for x in sv[:10]))
    log("ratios s(k+1) / s(k):", "  ".join(f"{k + 1}->{k + 2} {sv[k + 1] / sv[k]:.4f}" for k in range(9)))
    log(f"rank (largest drop after the first, script 08's gap_rank): {r}")
    vb = np.asarray(poly.vertex_grid_index)
    rel_res = poly.residual / np.sqrt((res["rebuilt"] ** 2).sum(axis=(1, 2))).max()
    log(f"SPA hull: {poly.n_vertices} vertices at bins {[int(g) for g in vb]} ({', '.join(bin_label(g) for g in vb)}); "
        f"affine dimension {poly.affine_dim}; largest residual {poly.residual:.4g} ({rel_res:.3g} of the largest "
        f"rebuilt model's norm)")
    for w in res["warnings"]:
        log("  warning:", w)

    # --- scores: the truth is read from here on ---
    A, W = sim["A"], sim["W"]
    links = G & ~np.eye(N, dtype=bool)
    wbar, count_w = true_bin_weights(W, lab)
    assert np.array_equal(count_w, count), "the transition counts differ"
    out = dict(A_hat=res["A_hat"], sv=sv, rank=r, vertex_bins=vb, recovered=poly.vertex_systems,
               hull_weights=poly.weights, wbar=wbar, count=count, paired=False)
    log(f"{int(links.sum())} link entries on G (each of its {int(links.sum()) // 2} links in both directions)")
    log("true weights (Rest, Plan, Move, Feedback) at the vertex bins:")
    for g in vb:
        log(f"  {bin_label(g):<10}" + "".join(f"{x:8.3f}" for x in wbar[g]))
    if poly.n_vertices != len(A):
        log(f"the hull has {poly.n_vertices} vertices and the simulation {len(A)} networks: no pairing, no figure")
        np.savez(NPZ, **out)
        return out

    order, paired = s08._match(A, poly.vertex_systems, links)
    order = np.asarray(order)
    rec = poly.vertex_systems[order]                     # the vertex paired with each true network, in network order
    rho = abs_corr(s08, A, rec, links)
    assert np.allclose(np.diag(rho), paired), "pairwise |corr| differs from the assignment's"
    rsign = signed_corr(A, rec, links)
    eps = rel_error(A, rec, links)
    log("pairing, the one-to-one assignment on |corr| over the links (script 08's _match):")
    for v, name in enumerate(cx.NETWORKS):
        g = vb[order[v]]
        log(f"  {name:<9} <- vertex at bin {g:2d} ({bin_label(g)}): |corr| {rho[v, v]:.4f} (signed {rsign[v, v]:+.4f}), "
            f"relative error over the links {eps[v, v]:.4f}")
    wrong = ~np.eye(len(A), dtype=bool)
    log(f"wrong pairs (n = {int(wrong.sum())}): |corr| {rho[wrong].min():.3f} to {rho[wrong].max():.3f}; relative "
        f"error {eps[wrong].min():.3f} to {eps[wrong].max():.3f}")
    rho_tt = abs_corr(s08, A, A, links)
    log(f"true networks against each other ({int(wrong.sum()) // 2} pairs): |corr| {rho_tt[wrong].min():.3f} to "
        f"{rho_tt[wrong].max():.3f}")
    for v, name in enumerate(cx.NETWORKS):
        x = rec[v][links]
        log(f"  {name:<9} recovered link weights {x.min():+.4f} to {x.max():.4f}, {int((x < 0).sum())} of {x.size} "
            f"below 0; true {A[v][links].min():.4f} to {A[v][links].max():.4f}")

    w_hat = poly.weights[:, order]                       # (16, 4), network order
    log("weights per bin, true (pooled mean of the weight that drove each transition) | recovered (hull):")
    log("  " + " " * 10 + "".join(f"{n[:5]:>8}" for n in cx.NETWORKS) + "   |" + "".join(f"{n[:5]:>8}" for n in cx.NETWORKS))
    for g in range(NBINS):
        log(f"  {bin_label(g):<10}" + "".join(f"{x:8.3f}" for x in wbar[g]) + "   |"
            + "".join(f"{x:8.3f}" for x in w_hat[g]))
    wcorr = np.array([np.corrcoef(w_hat[:, v], wbar[:, v])[0, 1] for v in range(len(A))])
    dev = np.abs(w_hat - wbar)
    for v, name in enumerate(cx.NETWORKS):
        log(f"  {name:<9} corr over the 16 bins {wcorr[v]:.4f}; largest |w_hat - w_bar| {dev[:, v].max():.4f} "
            f"({bin_label(int(np.argmax(dev[:, v])))})")

    out.update(order=order, corr=rho, corr_signed=rsign, rel_err=eps, weight_corr=wcorr, weight_maxdev=dev.max(0),
               paired=True)
    np.savez(NPZ, **out)
    with open(CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["true_network", "measure"] + [f"vertex_bin_{int(vb[k])}" for k in order])
        for v, name in enumerate(cx.NETWORKS):
            w.writerow([name, "abs_corr_links"] + [f"{x:.6f}" for x in rho[v]])
            w.writerow([name, "rel_error_links"] + [f"{x:.6f}" for x in eps[v]])
    log("saved", os.path.relpath(NPZ, ROOT), os.path.relpath(CSV, ROOT))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------------------------------------
def draw_area_outlines(ax, label, pos):
    """The four areas as thin pale outlines only: every border between two areas, and the edge of the sheet."""
    for i in range(cx.N):
        for j in cx.neighbours4(i):
            if j > i and label[i] != label[j]:
                (x0, y0), (x1, y1) = pos[i], pos[j]
                if y0 == y1:
                    seg = ([(x0 + x1) / 2] * 2, [y0 - 0.5, y0 + 0.5])
                else:
                    seg = ([x0 - 0.5, x0 + 0.5], [(y0 + y1) / 2] * 2)
                ax.plot(*seg, solid_capstyle="butt", zorder=0.6, **OUTLINE)
    lo, hi = -0.5, cx.NX - 0.5
    ax.plot([lo, hi, hi, lo, lo], [lo, lo, hi, hi, lo], solid_joinstyle="miter", zorder=0.6, **OUTLINE)


def fig_networks(s28, sim, res):
    """The true networks (top) and the vertex paired with each (bottom), on script 28's line-width scale (its largest
    true link weight drawn LW_MAX wide, with its key), and r under each recovered network.  Weights below 0 are not
    drawn.  The network names are in their colours, as on the weights figure."""
    import steinmetzlab_style as sls

    col = s28.network_colors()
    pos, label, A = sim["pos"], sim["label"], sim["A"]
    rec = res["recovered"][res["order"]]
    off = ~np.eye(cx.N, dtype=bool)
    wmax = float(max(A[k][off].max() for k in range(len(A))))
    fig = sls.figure(*SIZE_MM)
    x0, gap, s, ys = 11.0, 4.0, SHEET_MM, (68.0, 33.0)
    for row, (mats, name) in enumerate(((A, "True"), (rec, "Recovered"))):
        fig.text(4.5 / SIZE_MM[0], (ys[row] + s / 2) / SIZE_MM[1], name, rotation=90, ha="center", va="center",
                 fontsize=16)
        for v, net in enumerate(cx.NETWORKS):
            ax = s28.mm_axes(fig, x0 + v * (s + gap), ys[row], s, s)
            draw_area_outlines(ax, label, pos)
            s28.draw_links(ax, pos, sim, M=mats[v], color=col[net], wmax=wmax)
            s28.finish_sheet(ax, pos, node_size=2)
            if row == 0:
                ax.set_title(net, pad=2, fontsize=16, color=col[net])
            else:
                ax.text(0.5, -0.04, f"r = {res['corr_signed'][v, v]:.2f}", transform=ax.transAxes, ha="center",
                        va="top", fontsize=14)
    # the width key, script 28's, right-aligned above the network names
    keys = [x for x in (0.02, 0.05, 0.1, 0.2, 0.5) if x <= wmax][-3:]
    right = x0 + 4 * s + 3 * gap
    key = s28.mm_axes(fig, right - 74, 106, 74, 5)          # laid out in mm, 0 to 74
    key.text(17, 0.5, "Weight", ha="right", va="center", fontsize=14)
    for n, x in enumerate(keys):
        xk = 19 + n * 20.5
        key.plot([xk, xk + 5], [0.5, 0.5], color="0.1", lw=s28.LW_MAX * x / wmax, solid_capstyle="butt")
        key.text(xk + 6.5, 0.5, f"{x:g}", ha="left", va="center", fontsize=14)
    key.set_xlim(0, 74)
    key.set_ylim(0, 1)
    key.axis("off")
    return fig, wmax


def tint(color, share=BAND_TINT):
    """``share`` of ``color`` on white, as an opaque colour."""
    from matplotlib.colors import to_rgb

    return tuple(1 - share * (1 - c) for c in to_rgb(color))


def fig_weights(s28, res):
    """True (thick pale bands) and recovered (dots) weights of each network over the 16 warped bins, each network named
    over the phase it leads; target, go and touch at the bin boundaries.  The y axis starts below 0 so that the dots at
    0 clear the x axis."""
    import steinmetzlab_style as sls

    col = s28.network_colors()
    wbar, w_hat = res["wbar"], res["hull_weights"][:, res["order"]]
    fig = sls.figure(*SIZE_MM)
    ax = s28.mm_axes(fig, 28, 38, 122, 54)
    g = np.arange(NBINS) + 0.5
    for v, net in enumerate(cx.NETWORKS):
        ax.plot(g, wbar[:, v], color=tint(col[net]), lw=7, solid_capstyle="round", zorder=1)
    for v, net in enumerate(cx.NETWORKS):
        ax.plot(g, w_hat[:, v], color=col[net], lw=1.5, marker="o", ms=6, mew=0, zorder=2)
        ax.text(2 + 4 * v, 1.08, net, color=col[net], ha="center", va="bottom", fontsize=16)
    ax.set_xlim(0, NBINS)
    ax.set_ylim(-0.06, 1.06)
    ax.set_yticks([0, 1])
    ax.set_xticks([0, 4, 8, 12, 16], labels=["", "target", "go", "touch", ""])   # the axis runs over all 16 bins
    ax.tick_params(axis="x", direction="out")
    sls.spines_to_ticks(ax)
    for b in (4, 8, 12):
        sls.reference_line(ax, x=b, color="0.35", lw=1.0)
    # the key for the two line styles, one row above the network names (no empty space inside the axes is wide enough)
    key = s28.mm_axes(fig, 28, 104, 80, 6)                  # laid out in mm, 0 to 80
    key.plot([0, 7], [0.5, 0.5], color=tint("0.35"), lw=7, solid_capstyle="round")
    key.text(9.5, 0.5, "True", ha="left", va="center", fontsize=14)
    key.plot([24, 31], [0.5, 0.5], color="0.35", lw=1.5)
    key.plot([27.5], [0.5], color="0.35", marker="o", ms=6, mew=0)
    key.text(33.5, 0.5, "Recovered", ha="left", va="center", fontsize=14)
    key.set_xlim(0, 80)
    key.set_ylim(0, 1)
    key.axis("off")
    ax.set_xlabel("Warped time")
    ax.set_ylabel("Network weight")
    return fig


def plot(log, npz=NPZ):
    import matplotlib

    matplotlib.use("Agg")
    import steinmetzlab_style as sls

    sls.use("talk")
    s28 = load_script("cortex_sim", "28_cortex_sim.py")
    sim, res = np.load(SIM), np.load(npz)
    if not bool(res["paired"]):
        log("no figure: the hull's vertices were not paired with the networks")
        return
    if (res["corr_signed"].diagonal() <= 0).any():
        raise SystemExit("a paired correlation is negative: label the figure with |r|")
    os.makedirs(FIG, exist_ok=True)
    fig, wmax = fig_networks(s28, sim, res)
    log(f"cortex_recovery_networks: line width {s28.LW_MAX:g} pt = weight {wmax:.4f} (script 28's scale); weights below "
        f"0 not drawn; r = the paired correlation over the links")
    figs = [("cortex_recovery_networks", fig), ("cortex_recovery_weights", fig_weights(s28, res))]
    for name, fig in figs:
        issues = sls.check_figure(fig, min_font_pt=MIN_FONT)
        log(f"{name}: sls.check_figure", "no issues" if not issues else f"{len(issues)} issues")
        for issue in issues:
            log("   ", issue)
        log("   saved", [os.path.relpath(str(p), ROOT) for p in sls.save(fig, os.path.join(FIG, name))])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plot", action="store_true", help="only redraw the figures from out/29_cortex_fit.npz")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    os.makedirs(OUT, exist_ok=True)
    log = Log(LOG.replace(".log", "_plot.log") if args.plot else LOG)
    if not args.plot:
        run(log)
    plot(log)


if __name__ == "__main__":
    main()
