r"""Brain-like simulation for the Arbor talk: record 24 sites in 4 modules while p moves the network between five
states, with single pulses at 4 sites; fit TP-GDAR; pair the recovered states with the true ones (MATH §16).

Math approved by Aditya 2026-12-16: "Approve" (L-2026-12-16-e); equations in MATH §16.2 to §16.5.  The ridge of §16.5
set to 0 (plain least squares): Math approved by Aditya 2026-12-16: "Approve" (L-2026-12-16-i).
- The network (wiring G, the five states, the hat-weight mixing, the stimulated sites) is gdar_tp/brain_net.py, the
  definitions the approved card draws (tests/test_brain_net.py checks that).
- Recording (§16.4): x(t+1) = A(p) x(t) + B u(t) + e(t); B has unit columns at sites 0, 12, 7, 20; u_m(t) in {0, 1}
  with probability 0.05; e ~ N(0, 0.1^2 I); 21 values of p, 30 trials of 200 samples each from x(0) = 0.  The trials
  at grid point g use np.random.default_rng([26, g]).
- Fit (§16.5): per p, edge-wise least squares on G plus the 4 inputs, summed over trials (tpgdar.trial_stats,
  fit_per_condition), plain least squares (RIDGE = 0; tpgdar._ridge then adds only 1e-300).  Until L-2026-12-16-i the
  ridge was 1e-4 times each regressor's summed square; scripts/26b_ridge_check.py compares the two.  Then script 08's steps: HOSVD of the
  21 x 24 x 24 tensor of A_hat(p), the rank from the largest drop after the first (script 08's gap_rank), the HOSVD
  truncated to that rank, an SPA hull with that many vertices.  B_hat is the mean of B_hat(p) over p.
- Pairing (§16.5): best one-to-one assignment on |corr| of the off-diagonal weights on G (script 08's _match with the
  self-weights left out of its mask), plus each pair's relative error ||A_hat_v - A_v||_F / ||A_v||_F.  The |corr| of
  the 20 wrong pairs is the reference.

The figure (§16.8, slide 23 of the Arbor talk; claim: "TP-GDAR recovers the five network states the simulation was
built from"): the true states (top) and the recovered states in pairing order (bottom) as network drawings
(gdar_tp/viz.draw_network), line width = weight on one scale for all ten, the relative error under each recovered
state.  sls.use("talk"), 163 x 112 mm with about the bottom 25 mm free for the slide's caption.  Display choices are
in draw_recovery's docstring.

Run:  .venv\Scripts\python scripts/26_brain_network.py           (about 15 s)
      .venv\Scripts\python scripts/26_brain_network.py --plot    (redraws the figure from out/26_brain_network.npz)
Outputs:
  out/26_brain_network.log              printed checks: the states' radii and the path's, the recording's size, the
                                        HOSVD spectrum and rank, the hull and its containment warning, B_hat, the
                                        pairing with each pair's |corr|, relative error and radius, the wrong pairs
  out/26_brain_network.npz              the true states, A_hat(p) and B_hat(p), B_hat, the recovered vertices (hull
                                        order) and the pairing, the hull weights, the |corr| and relative-error tables,
                                        the summed statistics per p (read by scripts/27_brain_control.py)
  out/26_pairing.csv                    |corr| (off-diagonal weights on G) and relative error of every true state
                                        against every recovered vertex, columns in pairing order
  figures/talk/brain_recovery.pdf, .png the slide 23 figure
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

from gdar_tp import brain_net as bn  # noqa: E402
from gdar_tp.tp import convex_hull, hosvd  # noqa: E402
from gdar_tp.tpgdar import fit_per_condition, row_columns, stack_stats, trial_stats  # noqa: E402

OUT = os.path.join(ROOT, "out")
FIG = os.path.join(ROOT, "figures", "talk", "brain_recovery")
NPZ = os.path.join(OUT, "26_brain_network.npz")
LOG = os.path.join(OUT, "26_brain_network.log")

P_GRID = np.linspace(0.0, 1.0, 21)     # MATH §16.4
N_TRIALS, N_SAMPLES = 30, 200
RIDGE = 0.0                            # MATH §16.5 as changed 2026-12-16 (L-2026-12-16-i): plain least squares
SEED = 26

SIZE_MM = (163, 112)                   # slide 23's figure box (Hub control for the Arbor session, 2026-12-16)
FREE_MM = 25                           # the bottom strip left for the slide's caption
MIN_FONT = 14


class Log:
    def __init__(self, path):
        self.fh = open(path, "w", encoding="utf-8")

    def __call__(self, *parts):
        line = " ".join(str(p) for p in parts)
        print(line)
        self.fh.write(line + "\n")
        self.fh.flush()


def load_script_08():
    """Script 08 as a module, for its gap_rank and _match (the steps §16.5 takes from it)."""
    spec = importlib.util.spec_from_file_location("five_graph_recovery",
                                                  os.path.join(ROOT, "scripts", "08_five_graph_recovery.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def corr_table(s08, states, recovered, off):
    """|corr| of every true state (rows) with every recovered vertex (columns), script 08's measure on ``off``."""
    return np.array([[s08._match([states[i]], recovered[[j]], off)[1][0] for j in range(len(recovered))]
                     for i in range(len(states))])


def rel_error_table(states, recovered):
    return np.array([[np.linalg.norm(recovered[j] - states[i]) / np.linalg.norm(states[i])
                      for j in range(len(recovered))] for i in range(len(states))])


def record(states, B):
    """MATH §16.4: the recording at every grid point, as summed statistics per p, plus a few sizes for the log."""
    per_cond, rms, pulses = [], [], 0
    for g, p in enumerate(P_GRID):
        X, U = bn.simulate_trials(bn.mix(states, p), B, N_TRIALS, N_SAMPLES, np.random.default_rng([SEED, g]))
        per_cond.append([trial_stats(X[n], U[n], K=1, Q=1) for n in range(N_TRIALS)])
        rms.append(np.sqrt(np.mean(X ** 2)))
        pulses += int(U.sum())
    return stack_stats(per_cond), np.array(rms), pulses


def fit_and_pair(s08, stats, states, G, sites, ridge):
    """MATH §16.5: per-p fit, HOSVD, rank, SPA hull, B_hat, pairing.  Returns a dict; ``paired`` is False when the hull
    has a different number of vertices from the true states."""
    N = G.shape[0]
    off = G & ~np.eye(N, dtype=bool)
    cols = row_columns(G, 1, len(sites))
    Theta = fit_per_condition(stats, cols, ridge=ridge)
    A_p, B_p = Theta[:, :, :N], Theta[:, :, N:]
    out = dict(A_p=A_p, B_p=B_p, B_hat=B_p.mean(0))
    tp = hosvd(A_p, n_param_modes=1, energy=1.0)
    s = tp.singular_values[0]
    r = s08.gap_rank(s)
    denoised = hosvd(A_p, n_param_modes=1, max_rank=r, energy=1.0).reconstruct()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        poly = convex_hull(denoised, n_param_modes=1, method="spa", energy=0.9999, n_vertices=r)
    out.update(sv=s, rank=r, poly=poly, recovered=poly.vertex_systems, warnings=[str(w.message) for w in caught],
               rel_residual=poly.residual / np.sqrt((denoised ** 2).sum(axis=(1, 2))).max(), paired=False)
    if poly.n_vertices != len(states):
        return out
    order, paired = s08._match(states, poly.vertex_systems, off)
    table = corr_table(s08, states, poly.vertex_systems, off)[:, list(order)]
    assert np.allclose(np.diag(table), paired), "pairwise |corr| differs from the assignment's"
    out.update(order=np.array(order), corr=table, rel_err=rel_error_table(states, poly.vertex_systems)[:, list(order)],
               paired=True)
    return out


def run(log):
    s08 = load_script_08()
    pos, cls, border, G, states = bn.network()
    N = bn.N_SITES
    off = G & ~np.eye(N, dtype=bool)
    sites = bn.stimulated_sites(border)
    B = bn.input_matrix(sites)
    log("=== Brain-like simulation (MATH §16): recording, fit, pairing ===")
    log(f"wiring: {N} sites, {int(off.sum())} directed links, {N} self-weights; facing pairs (module, from, to) "
        f"{[(m + 1, s, d) for m, s, d in border]}")
    for name, A in zip(bn.STATE_NAMES, states):
        log(f"  {name:>11}: spectral radius {bn.spectral_radius(A):.6f}, largest link {A[off].max():.3f}")
    p41 = np.linspace(0, 1, 41)
    path = np.array([bn.spectral_radius(bn.mix(states, p)) for p in p41])
    log(f"path A(p), 41 values of p: radius {path.min():.3f} to {path.max():.3f}; above 1 at p = "
        f"{np.round(p41[path > 1], 3).tolist()}")
    log(f"stimulated during the recording: sites {sites}; pulse rate {bn.PULSE_RATE}, noise s.d. {bn.NOISE_SD}")

    stats, rms, pulses = record(states, B)
    log(f"recording: {len(P_GRID)} values of p x {N_TRIALS} trials x {N_SAMPLES} samples; "
        f"{int(stats['n'].sum())} targets; {pulses} pulses; rms x per p {rms.min():.3f} to {rms.max():.3f} "
        f"(largest at p = {P_GRID[int(np.argmax(rms))]:.2f})")
    res = fit_and_pair(s08, stats, states, G, sites, RIDGE)
    s, r, poly, B_hat = res["sv"], res["rank"], res["poly"], res["B_hat"]
    log(f"fit: per-p least squares on G plus {len(sites)} inputs, ridge {RIDGE:g} times each regressor's summed square"
        + (" (plain least squares)" if RIDGE == 0 else ""))
    log(f"HOSVD singular values / first: {np.round(s[:8] / s[0], 4).tolist()}")
    log(f"rank from the largest drop after the first: {r} (true 5); sv{r}/sv1 {s[r - 1] / s[0]:.4f}, "
        f"sv{r + 1}/sv1 {s[r] / s[0]:.4f}, a {s[r - 1] / s[r]:.1f}x drop")
    log(f"SPA hull: {poly.n_vertices} vertices at p = {P_GRID[poly.vertex_grid_index].round(2).tolist()}, "
        f"affine dimension {poly.affine_dim}, relative residual {res['rel_residual']:.2e}")
    log("hull containment warning: " + ("; ".join(res["warnings"]) if res["warnings"] else "none"))

    # --- B_hat (check: near the unit columns) ---
    on = np.array([B_hat[sites[m], m] for m in range(len(sites))])
    B_off = B_hat.copy()
    B_off[sites, np.arange(len(sites))] = 0.0
    log(f"B_hat at the stimulated sites {sites}: {np.round(on, 4).tolist()}; largest |entry| elsewhere "
        f"{np.abs(B_off).max():.4f}; largest |B_hat - B| {np.abs(B_hat - B).max():.4f}")

    if not res["paired"]:
        log(f"STOP: the hull has {poly.n_vertices} vertices, not {len(states)}; no one-to-one pairing, no figure")
        np.savez(NPZ, states=np.array(states), A_p=res["A_p"], B_p=res["B_p"], B_hat=B_hat, sv=s, rank=r,
                 recovered=res["recovered"])
        return None
    recovered, order, table, errs = res["recovered"], res["order"], res["corr"], res["rel_err"]
    wrong = ~np.eye(len(states), dtype=bool)
    log("pairing, best one-to-one assignment on |corr| of the off-diagonal weights on G:")
    for v, name in enumerate(bn.STATE_NAMES):
        Ah = recovered[order[v]]
        log(f"  {name:>11} <- hull vertex {order[v]} (p = {P_GRID[poly.vertex_grid_index[order[v]]]:.2f}): "
            f"|corr| {table[v, v]:.4f}, relative error {errs[v, v]:.4f}, radius {bn.spectral_radius(Ah):.4f} "
            f"(true {bn.TARGET_RADIUS[name]}), negative weights {int((Ah[off] < 0).sum())} "
            f"(most negative {min(Ah[off].min(), 0):.4f})")
    log(f"paired |corr|: mean {np.mean(np.diag(table)):.4f}, min {np.min(np.diag(table)):.4f}; "
        f"relative error: mean {np.mean(np.diag(errs)):.4f}, max {np.max(np.diag(errs)):.4f}")
    log(f"wrong pairs (n = {int(wrong.sum())}): |corr| {table[wrong].min():.3f} to {table[wrong].max():.3f}, median "
        f"{np.median(table[wrong]):.3f}; relative error {errs[wrong].min():.3f} to {errs[wrong].max():.3f}, "
        f"median {np.median(errs[wrong]):.3f}")
    log(f"true states against each other (n = {int(wrong.sum())}): |corr| of the off-diagonal weights "
        f"{corr_table(s08, states, np.array(states), off)[wrong].max():.3f} at most")

    with open(os.path.join(OUT, "26_pairing.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["true_state", "measure"] + [f"vertex_{v}" for v in order])
        for v, name in enumerate(bn.STATE_NAMES):
            w.writerow([name, "abs_corr_links"] + [f"{c:.6f}" for c in table[v]])
            w.writerow([name, "relative_error"] + [f"{c:.6f}" for c in errs[v]])

    np.savez(NPZ, state_names=np.array(bn.STATE_NAMES), states=np.array(states), pos=pos, G=G, sites=np.array(sites),
             B=B, p_grid=P_GRID, A_p=res["A_p"], B_p=res["B_p"], B_hat=B_hat, sv=s, rank=r, recovered=recovered,
             order=order, corr=table, rel_err=errs, hull_weights=poly.weights,
             vertex_grid_index=poly.vertex_grid_index, Gzz=stats["Gzz"], Gzy=stats["Gzy"], Syy=stats["Syy"],
             n=stats["n"], path_p=p41, path_radius=path, ridge=RIDGE)
    log(f"saved {NPZ}")
    return NPZ


def draw_recovery(res):
    """Slide 23: true states (top row), recovered states in pairing order (bottom row), relative error under each.

    Display choices (no method choice): gdar_tp/viz.draw_network's rules; one line-width scale for the ten drawings,
    set by the largest off-diagonal weight among them; sites coloured by module (the lab palette's first four colours),
    hubs larger; the state names are MATH §16.3's.
    """
    import matplotlib

    matplotlib.use("Agg")
    import steinmetzlab_style as sls

    from gdar_tp.viz import draw_network

    sls.use("talk")
    names = [str(n) for n in res["state_names"]]
    states, recovered, order = res["states"], res["recovered"], res["order"]
    rec = [recovered[order[v]] for v in range(len(names))]
    off = res["G"] & ~np.eye(len(res["pos"]), dtype=bool)
    wmax = max(float(A[off].max()) for A in list(states) + rec)
    groups = [[bn.HUBS[m]] + bn.RING[m] for m in range(bn.N_MOD)]
    colors = sls.CATEGORICAL[:bn.N_MOD]

    W, H = SIZE_MM
    left, right, gap_x = 9.0, 1.5, 2.0
    side = (W - left - right - 4 * gap_x) / 5
    top, gap_y = 9.0, 1.0
    y_true = H - top - side
    y_rec = y_true - gap_y - side
    lw_max = 3.0
    fig = sls.figure(W, H)
    for row, (mats, y, label) in enumerate(((states, y_true, "True"), (rec, y_rec, "Recovered"))):
        for j in range(5):
            x = left + j * (side + gap_x)
            ax = fig.add_axes([x / W, y / H, side / W, side / H])
            draw_network(ax, mats[j], res["pos"], wmax, groups, colors, big=bn.HUBS, lw_max=lw_max, node_size=16)
            if row == 0:
                ax.set_title(names[j], pad=3, fontsize=14)
            else:
                ax.text(0.5, -0.02, f"{100 * res['rel_err'][j, j]:.0f}% error", transform=ax.transAxes,
                        ha="center", va="top", fontsize=14)
            if j == 0:
                fig.text((left - 2.5) / W, (y + side / 2) / H, label, rotation=90, ha="center", va="center",
                         fontsize=16)

    # line-width key, centred under the middle column
    key_w = 80.0
    key = fig.add_axes([(W / 2 - key_w / 2 + 6) / W, (y_rec - 16) / H, key_w / W, 7 / H])
    for k, w in enumerate((0.1, 0.25, 0.5)):
        x0 = 0.1 + k * 0.3
        key.plot([x0, x0 + 0.1], [0.5, 0.5], color="0.3", lw=lw_max * w / wmax, solid_capstyle="butt")
        key.text(x0 + 0.12, 0.5, f"{w:g}", ha="left", va="center", fontsize=14)
    key.text(0.07, 0.5, "Weight", ha="right", va="center", fontsize=14)
    key.set_xlim(0, 1)
    key.set_ylim(0, 1)
    key.axis("off")
    return fig, wmax


def plot(npz=NPZ):
    import steinmetzlab_style as sls

    res = np.load(npz)
    fig, wmax = draw_recovery(res)
    issues = sls.check_figure(fig, min_font_pt=MIN_FONT)
    print(f"line width 3 pt = weight {wmax:.3f} (the largest off-diagonal weight in the ten drawings)")
    print("sls.check_figure:", "no issues" if not issues else "")
    for issue in issues:
        print("  ", issue)
    os.makedirs(os.path.dirname(FIG), exist_ok=True)
    print("saved", [str(p) for p in sls.save(fig, FIG)])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plot", action="store_true", help="only redraw the figure from out/26_brain_network.npz")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if not args.plot:
        log = Log(LOG)
        if run(log) is None:
            sys.exit(1)
    plot()


if __name__ == "__main__":
    main()
