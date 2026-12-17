r"""Why script 26 recovers the two runaway states with large errors: its ridge, checked against smaller ridges and plain
least squares.  Evidence for a method decision; nothing here changes script 26 or its outputs.

Script 26 fits each p with ridge 1e-4 times each regressor's summed square (MATH §16.5, approved 2026-12-16,
L-2026-12-16-e).  In Focal and Global the recording grows within each trial, so every regressor's summed square is
dominated by the one growing pattern.  The ridge then outweighs the data in every other direction, and the fit
shrinks those directions.  This script reruns script 26's own fit and pairing (its fit_and_pair) on its saved
statistics with other ridges, and prints for each: the rank, the hull, each paired state's |corr|, relative error and
spectral radius, and B_hat's largest error.  It also prints, at the five knots, the smallest eigenvalue of the Gram
matrix of x (how much the data say about the least excited direction) next to the largest ridge weight that 1e-4
puts on a regressor of x there.

Run:  .venv\Scripts\python scripts/26b_ridge_check.py   (after script 26; a few seconds)
Outputs:
  out/26b_ridge_check.log   the comparison, ridge by ridge
"""

from __future__ import annotations

import importlib.util
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gdar_tp import brain_net as bn  # noqa: E402

RIDGES = (1e-4, 1e-6, 1e-8, 0.0)       # 1e-4 is script 26's (MATH §16.5); 0 is plain least squares


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), os.path.join(ROOT, "scripts", name))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    s26 = load("26_brain_network.py")
    s08 = s26.load_script_08()
    saved = np.load(s26.NPZ)
    stats = {k: saved[k] for k in ("Gzz", "Gzy", "Syy", "n")}
    states, G, sites, B = list(saved["states"]), saved["G"], [int(s) for s in saved["sites"]], saved["B"]
    N = G.shape[0]
    log = s26.Log(os.path.join(s26.OUT, "26b_ridge_check.log"))
    log("=== Script 26's fit with other ridges (evidence for a method decision; script 26 unchanged) ===")
    log(f"statistics from {s26.NPZ} (script 26's ridge {float(saved['ridge']):g})")
    log("at the knots: smallest eigenvalue of the Gram matrix of x, and the largest ridge weight 1e-4 puts on x there")
    for v, name in enumerate(bn.STATE_NAMES):
        g = int(np.argmin(np.abs(s26.P_GRID - bn.KNOTS[v])))
        Gxx = stats["Gzz"][g][:N, :N]
        log(f"  p = {s26.P_GRID[g]:.2f} ({name}): smallest eigenvalue {np.linalg.eigvalsh(Gxx).min():.3g}, "
            f"largest summed square {np.diagonal(Gxx).max():.3g}, so a ridge weight up to {1e-4 * np.diagonal(Gxx).max():.3g}")
    smallest = [np.linalg.eigvalsh(stats["Gzz"][g]).min() for g in range(len(s26.P_GRID))]
    log(f"over all 21 values of p: the smallest eigenvalue of the full Gram matrix (x and u) is {min(smallest):.3g} "
        f"or more (at p = {s26.P_GRID[int(np.argmin(smallest))]:.2f}), so plain least squares is well posed at every p")
    for ridge in RIDGES:
        res = s26.fit_and_pair(s08, stats, states, G, sites, ridge)
        s, r, poly = res["sv"], res["rank"], res["poly"]
        log(f"\nridge {ridge:g}" + ("  (script 26, MATH §16.5)" if ridge == float(saved["ridge"]) else "")
            + ("  (plain least squares)" if ridge == 0 else ""))
        log(f"  rank {r}: sv{r}/sv1 {s[r - 1] / s[0]:.4f}, sv{r + 1}/sv1 {s[r] / s[0]:.4f}, a {s[r - 1] / s[r]:.1f}x drop; "
            f"hull vertices at p = {s26.P_GRID[poly.vertex_grid_index].round(2).tolist()}, relative residual "
            f"{res['rel_residual']:.2e}; containment warning: {'yes' if res['warnings'] else 'none'}")
        log(f"  largest |B_hat - B| {np.abs(res['B_hat'] - B).max():.4f}")
        raw = [np.linalg.norm(res["A_p"][g] - bn.mix(states, p)) / np.linalg.norm(bn.mix(states, p))
               for g, p in enumerate(s26.P_GRID)]
        log(f"  per-p fits before the HOSVD: relative error {min(raw):.3f} to {max(raw):.3f} "
            f"(largest at p = {s26.P_GRID[int(np.argmax(raw))]:.2f})")
        if not res["paired"]:
            log(f"  the hull has {poly.n_vertices} vertices; no pairing")
            continue
        for v, name in enumerate(bn.STATE_NAMES):
            Ah = res["recovered"][res["order"][v]]
            log(f"  {name:>11}: |corr| {res['corr'][v, v]:.4f}, relative error {res['rel_err'][v, v]:.4f}, "
                f"radius {bn.spectral_radius(Ah):.4f} (true {bn.TARGET_RADIUS[name]})")
        wrong = ~np.eye(len(states), dtype=bool)
        log(f"  wrong pairs: |corr| {res['corr'][wrong].min():.3f} to {res['corr'][wrong].max():.3f}")


if __name__ == "__main__":
    main()
