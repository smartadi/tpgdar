# Five-graph recovery at talk size, for the Arbor job talk

Built from the repo at commit 79ec014 (the figure script), with `scripts/08_five_graph_recovery.py` unchanged since 8ccfd18.
Asked through Hub control for the Arbor talk session on 2026-12-16; no issue. Log entries: L-2026-12-16-a (re-run, figure,
critique) and L-2026-12-16-b (this page). No math changed: script 08's method runs as it is, and the figure script fits and
scores nothing.

## Finding

**Asked.** Azadeh asked Aditya not to show unpublished, patentable Yazdan lab work. Aditya: "azadeh wants me to not show
unpublished patentable work, but i want to show off some work like tp gdar and metion i am doing lti stuf on ecog, we can do
gdar on simulations i thinks", then "Yes, go ahead" to a plan that moves slide 24 of the Arbor talk from the reach data to
script 08's simulation. Hub control asked for script 08 re-run as it is, its numbers checked against RESULTS.md, and its
true-against-recovered maps redrawn in the lab style at 163 × 112 mm, the figure's box on the slide.

**Found.**

| quantity | RESULTS.md (8ccfd18, 2026-09-21) | re-run, 2026-12-16 |
|---|---|---|
| gap-detected rank | 5 | 5 |
| sv5/sv1, then sv6/sv1 | 0.042, 0.014 | 0.042, 0.014 |
| hull vertices, affine dimension | 5, 4 | 5, 4 |
| residual of A(p) from the 5 vertices | 6e-3 | 6.06e-03 |
| \|corr\| isotropic, rightward, upward, focal, synchrony | 0.998, 1.000, 1.000, 0.995, 0.997 | the same |
| mean \|corr\| | 0.998 | 0.998 |

- Every number repeats. The re-run prints one warning that ae32455 added to `convex_hull`: the 5 vertices do not contain
  the whole trajectory (max distance outside 0.0348, spread 2.7).
- The maps show the summed |weight| into each electrode, $c_i = \sum_{j \ne i} |A_{ij}|$, not out of it. Script 08's
  comment calls the map out-strength.
- Each recovered vertex correlates 0.995 to 1.000 with its own true operator and 0.768 to 0.949 with the other four
  (median 0.859, 20 pairings). The pairing is clear, but the measure is high for any pair of these operators because the
  self-weights dominate it.

**Not verified.**
- One simulation (script 08's seeds). Recovery on other draws, noise levels or recording lengths was not run.
- How closely the recovered weights $w_v(p)$ follow the true hat functions. Script 08 draws them
  (`figures/08_recovery_spectrum.png`) but prints no number for them.
- The size of the box on the slide: Hub control gave 163 × 112 mm; the Arbor build folder's `fig_boxes.csv` lists
  160 × 66 mm.

## Method

**1. Five operators on one graph.** An 8 × 8 grid with 8-neighbour edges (420 directed edges), adjacency $\mathcal A$,
graph Laplacian $L$. Each operator is scaled to spectral radius 0.8.
- Isotropic: $A_1 = 0.7 I - 0.05 L$.
- Rightward: $A_2$ has 0.7 on the diagonal, $+0.30$ from each electrode's left neighbour and $-0.10$ from its right one.
- Upward: $A_3$ has 0.7 on the diagonal, $+0.30$ from the neighbour below and $-0.10$ from the one above (row 0 at the top).
- Focal: $A_4 = 0.5 I + 0.25\,\mathcal A_Q$, with $\mathcal A_Q$ the adjacency inside the top-left 4 × 4 quadrant.
- Synchrony: $A_5 = 0.45 I + 0.45\,D^{-1}\mathcal A$, with $D$ the diagonal of neighbour counts.

Code: [`build_operators`](https://github.com/smartadi/tpgdar/blob/79ec014/scripts/08_five_graph_recovery.py#L61).

**2. The blend and the data.** $A(p) = \sum_{j=1}^{5} h_j(p)\,A_j$, with hat functions $h_j$ on five knots evenly spaced
from 0 to 1, so each $A_j$ is the only operator at its knot. At 21 values of $p$ from 0 to 1 the data follow
$x(t+1) = A(p)\,x(t) + e(t)$ with $e(t) \sim \mathcal N(0, 0.1^2 I)$, 6000 samples after a 300-sample burn-in. Code:
[`hat_weights`](https://github.com/smartadi/tpgdar/blob/79ec014/scripts/08_five_graph_recovery.py#L104),
[`main`](https://github.com/smartadi/tpgdar/blob/79ec014/scripts/08_five_graph_recovery.py#L121).

**3. The fit.** At each $p$, GDAR with one lag on the graph's edges and self-weights, edge-wise weights, ridge
$10^{-4}$. The 21 fits are stacked into a tensor and decomposed by HOSVD along $p$. The rank is set at the largest drop
between consecutive singular values, leaving out the drop from the first to the second, so the number of models comes
from the data. The tensor is truncated to that rank, and SPA picks that many corners of the trajectory as the vertices. Code: [`gap_rank`](https://github.com/smartadi/tpgdar/blob/79ec014/scripts/08_five_graph_recovery.py#L49)
and lines [148 to 163](https://github.com/smartadi/tpgdar/blob/79ec014/scripts/08_five_graph_recovery.py#L148-L163).

**4. Pairing.** For true operator $A_i$ and recovered vertex $V_v$, $|\rho_{iv}|$ is the absolute Pearson correlation of
their entries on the graph's support (the self-weights and the 420 edges), each mean-centred. A one-to-one assignment
maximises the summed $|\rho|$. Code: [`_match`](https://github.com/smartadi/tpgdar/blob/79ec014/scripts/08_five_graph_recovery.py#L184).
The figure script computes $|\rho_{iv}|$ for all 25 pairs by calling `_match` on one pair at a time, and checks that the
five paired values equal script 08's:
[`match_table`](https://github.com/smartadi/tpgdar/blob/79ec014/scripts/make_recovery_talk_figure.py#L81).

**5. Map value.** $c_i = \sum_{j \ne i} |A_{ij}|$ for each electrode $i$, for each true operator and each paired vertex.
`gdar_tp/sim/linear.py` steps $x(t+1) = A\,x(t)$, so row $i$ of $A$ holds the weights onto electrode $i$ and $c_i$ sums
the weights into it. Code: [`coupling_into`](https://github.com/smartadi/tpgdar/blob/79ec014/scripts/make_recovery_talk_figure.py#L74).

## Data flow

No recordings. `scripts/08_five_graph_recovery.py` builds the operators and simulates through `gdar_tp/sim/linear.py`,
fits through `gdar_tp/qlpv.py` (`fit_grid`) and `gdar_tp/tp.py` (`hosvd`, `convex_hull`), and pairs with `_match`.
`scripts/make_recovery_talk_figure.py` runs script 08's `main()` and keeps the objects `main()` hands to `_figures`
([`run_script_08`](https://github.com/smartadi/tpgdar/blob/79ec014/scripts/make_recovery_talk_figure.py#L58)), then writes
`figures/talk/recovery_maps.pdf`, `figures/talk/recovery_maps.png` and `out/recovery_match.csv`. Printed output of the
runs: `out/08_five_graph_recovery_2026-12-16.txt` and `out/make_recovery_talk_figure_2026-12-16.txt`.

## Decisions

From L-2026-12-16-a:
- one colour scale for the ten maps, not one per column (the old figure's per-panel scales stretched the synchrony
  column's small spread into full-range noise) · Claude · display · open
- each electrode drawn as its own tile, with white between tiles · Claude · display · open
- the |corr| values and their reference kept off the figure (printed, and in the CSV) · Claude · display · open
- figure text drafted by Claude: "Isotropic", "Rightward", "Upward", "Focal", "Synchrony" (script 08's names), "True",
  "Recovered", "Summed |weight| into each electrode" · Claude · display · open
- 163 x 112 mm as Hub control gave it, although the Arbor build folder's `fig_boxes.csv` lists 160 x 66 mm for this
  slide · Hub control and the Arbor session · layout · open

## Open threads

From L-2026-12-16-b, the newest entry.
- **State.** The figure is built, checked and critiqued; placing it on the slide is the Arbor session's step. The Arbor
  slide's caption and notes call the maps "out-strength" and "total coupling out of each electrode"; the code computes
  the summed |weight| into each electrode. The slide's "correlation 0.998" has no reference on the slide; wrong pairings
  score 0.768 to 0.949.
- **Resume.** Redraw with `.venv\Scripts\python scripts/make_recovery_talk_figure.py` (about 10 s; layout in `draw`).
  If Aditya wants the reference on the figure, a strip under each recovered map (its |corr| with its own operator against
  the other four) fits in the free bottom strip. A match measure on the edge weights alone, self-weights left out, would
  separate the pairs more; that is a scoring change and goes through the gate.

## Figures

- `figures/talk/recovery_maps.png`: the five true operators (top) and the recovered vertex paired with each (bottom),
  summed |weight| into each electrode on one colour scale from 0 to 0.9; 163 × 112 mm, talk style. The bottom 25.3 mm
  of the box is left empty for the slide's caption.

## Self-checks

- Numbers: `scripts/check_explainer_numbers.py docs/explainers/recovery-talk-figure.md` checked 38 decimal numbers on
  this page against the logs and found all 38.
- Decisions: each bullet above is copied from L-2026-12-16-a.
- Flow: each link above opens the function or lines it names at 79ec014.
