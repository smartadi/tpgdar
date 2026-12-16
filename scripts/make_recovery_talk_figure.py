r"""Talk-size redraw of script 08's true-against-recovered maps, for slide 24 of the Arbor job talk (2026-12-18).

Claim: TP-GDAR recovers the five linear models a simulation was built from.

Script 08 (scripts/08_five_graph_recovery.py) plants five graph operators on an 8 x 8 array, simulates data from their
blend, fits TP-GDAR and pairs each recovered hull vertex with a planted operator.  This script runs script 08's main()
unchanged and keeps the objects that main() passes to script 08's own plotting function (_figures), so every value drawn
here comes from that run.  Nothing is fitted or scored here.  The figure shows the same quantity as script 08's
figures/08_recovery_maps.png, redrawn with steinmetzlab_style (sls.use("talk")) at 163 x 112 mm, the figure's box on the
slide.

Map value of electrode i: the sum over j != i of |A_ij|.  gdar_tp/sim/linear.py steps x(t+1) = A x(t), so row i of A
holds the weights of the other electrodes onto electrode i, and the sum is the summed |weight| into electrode i (its
in-strength).  Script 08's comment calls this "out-strength"; the code sums rows, which is the coupling in.
Display choices (no method choice): one colour scale for all ten maps, 0 to the largest value rounded up to 0.1, viridis;
each electrode drawn as its own tile, row 0 at the top as in script 08's figure; recovered vertices shown in script 08's
pairing (best one-to-one assignment on |corr|, script 08 `_match`).  The maps fill the width, so at 112 mm tall the
bottom of the box is left free for the slide's caption.
The |corr| table is printed, not drawn: each recovered vertex's |corr| with its own true operator should be read against
its |corr| with the other four, which the measure keeps high because the self-weights dominate it.

Run:  .venv\Scripts\python scripts/make_recovery_talk_figure.py   (about 10 s; it re-runs script 08's simulation and fit)
Outputs (git-ignored):
  figures/talk/recovery_maps.pdf, .png  the five true operators (top) and the recovered vertex paired with each
                                        (bottom), summed |weight| into each electrode on one colour scale;
                                        163 x 112 mm, vector PDF and a PNG on white
  out/recovery_match.csv                |corr| of every true operator with every recovered vertex, script 08's measure
                                        (entries on the graph support, self-weights included); columns in pairing order
Printed: script 08's own output, the |corr| table, the colour limit and the sls.check_figure issues.
"""

import csv
import importlib.util
import os
import sys

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402

import steinmetzlab_style as sls  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "figures", "talk")
RESULTS = os.path.join(ROOT, "out")
SCRIPT_08 = os.path.join(ROOT, "scripts", "08_five_graph_recovery.py")

NAMES = ("Isotropic", "Rightward", "Upward", "Focal", "Synchrony")   # script 08's names, in build_operators' order
SIZE_MM = (163, 112)        # the figure's box on the slide (Hub control for the Arbor session, 2026-12-16)
MIN_FONT = 14               # talk style: 16 pt labels, 14 pt tick and value text
CMAP = "viridis"


def run_script_08():
    """Run script 08's main() as it is; keep what it hands to its plotting function instead of drawing its figures."""
    spec = importlib.util.spec_from_file_location("five_graph_recovery", SCRIPT_08)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    kept = {}

    def keep(g, ops, recovered, order, tp, poly, p_grid, knots):
        kept.update(g=g, ops=ops, recovered=recovered, order=order, tp=tp, poly=poly, p_grid=p_grid, knots=knots)

    mod._figures = keep
    mod.main()
    print("(this run kept script 08's objects; its own figures in figures/ were not redrawn)\n")
    return mod, kept


def coupling_into(A):
    """sum over j != i of |A_ij| for each electrode i, as script 08's _figures computes it."""
    B = np.abs(A).copy()
    np.fill_diagonal(B, 0.0)
    return B.sum(axis=1)


def match_table(mod, kept):
    """|corr| of every true operator with every recovered vertex, through script 08's own _match on one pair at a time.

    Returns the table with its columns in pairing order (column j is the vertex paired with true operator j), so the
    diagonal holds the pairs script 08 reports."""
    ops, recovered, order = kept["ops"], kept["recovered"], kept["order"]
    mask = mod.support_mask(kept["g"].adjacency)
    n_true, n_vert = len(ops), recovered.shape[0]
    table = np.array([[mod._match([ops[i]], recovered[[v]], mask)[1][0] for v in range(n_vert)]
                      for i in range(n_true)])
    _, paired = mod._match(ops, recovered, mask)
    assert np.allclose([table[i, order[i]] for i in range(n_true)], paired), "pairwise |corr| differs from script 08"
    return table[:, list(order)]


def tile_map(ax, values, rows, cols, norm):
    """One electrode per tile, white between tiles, row 0 at the top (script 08 draws with imshow's default origin)."""
    img = np.asarray(values, dtype=float).reshape(rows, cols)
    mesh = ax.pcolormesh(np.arange(cols + 1), np.arange(rows + 1), img, cmap=CMAP, norm=norm,
                         edgecolors="white", linewidth=0.75)
    ax.set_xlim(0, cols)
    ax.set_ylim(rows, 0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    return mesh


def draw(maps_true, maps_rec, rows, cols, vmax):
    W, H = SIZE_MM
    left, right, gap_x = 8.5, 2.0, 2.5                       # mm; left holds the row labels
    side = (W - left - right - 4 * gap_x) / 5
    top, gap_y = 8.5, 4.0                                    # mm; top holds the column titles
    y_true = H - top - side
    y_rec = y_true - gap_y - side
    norm = Normalize(0.0, vmax)

    fig = sls.figure(W, H)
    mesh = None
    for maps, y, row_label in ((maps_true, y_true, "True"), (maps_rec, y_rec, "Recovered")):
        for j in range(5):
            x = left + j * (side + gap_x)
            ax = fig.add_axes([x / W, y / H, side / W, side / H])
            mesh = tile_map(ax, maps[j], rows, cols, norm)
            if maps is maps_true:
                ax.set_title(NAMES[j])
            if j == 0:
                ax.set_ylabel(row_label)

    # one colour key for the ten maps, under the middle three columns
    x0 = left + side + gap_x
    width = 3 * side + 2 * gap_x
    cax = fig.add_axes([x0 / W, (y_rec - 10.5) / H, width / W, 3.5 / H])
    sls.colorbar(mesh, cax, cax=cax, orientation="horizontal", end_values=True,
                 label="Summed |weight| into each electrode")
    return fig


def main():
    mod, kept = run_script_08()
    g, ops, recovered, order = kept["g"], kept["ops"], kept["recovered"], kept["order"]
    if len(ops) != len(NAMES):
        raise SystemExit(f"script 08 planted {len(ops)} operators; this figure is laid out for {len(NAMES)}")

    table = match_table(mod, kept)
    paired = np.diag(table)
    off = table[~np.eye(len(ops), dtype=bool)]
    print("|corr| of each true operator (rows) with each recovered vertex (columns, in pairing order):")
    print("            " + " ".join(f"{'v' + str(v):>9}" for v in order))
    for i, name in enumerate(NAMES):
        print(f"{name:>11} " + " ".join(f"{c:9.3f}" for c in table[i]))
    print(f"paired: {np.round(paired, 3)}, mean {paired.mean():.3f}")
    print(f"unpaired: min {off.min():.3f}, max {off.max():.3f}, median {np.median(off):.3f} (n = {off.size})")

    maps_true = [coupling_into(ops[j]) for j in range(len(ops))]
    maps_rec = [coupling_into(recovered[order[j]]) for j in range(len(ops))]
    largest = max(float(np.max(m)) for m in maps_true + maps_rec)
    vmax = np.ceil(largest * 10 - 1e-9) / 10
    print(f"\nsummed |weight| into each electrode: largest {largest:.3f} over the ten maps; colour scale 0 to {vmax:g}")

    os.makedirs(OUT, exist_ok=True)
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "recovery_match.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["true_operator"] + [f"vertex_{v}" for v in order])
        for i, name in enumerate(NAMES):
            w.writerow([name.lower()] + [f"{c:.6f}" for c in table[i]])

    sls.use("talk")
    fig = draw(maps_true, maps_rec, g.rows, g.cols, vmax)
    issues = sls.check_figure(fig, min_font_pt=MIN_FONT)
    print("\nsls.check_figure:", "no issues" if not issues else "")
    for issue in issues:
        print("  ", issue)
    print("saved", [str(p) for p in sls.save(fig, os.path.join(OUT, "recovery_maps"))])


if __name__ == "__main__":
    main()
