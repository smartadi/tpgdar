# General TP-GDAR API: plan (draft 2026-12-03, waiting for Aditya)

Asked by Aditya 2026-12-03: "standardizing and making the code universal ie usable for any kinda dataset, like someone calls
methods and we ask dimensions or vertex etc or have a mode for self detection and then we make it so that we spit out the
dynamical system with graph vertices and the weight set combo"; "its actually a convex hull constraint dont be idotic and allow
weights(-2 and +3)"; "i like the rotations tightness demo though made".

**On hold (2026-12-03):** Aditya: "hold off, i need to finalize math first". Neither block has been put through the gate yet.

Nothing here is built yet. Block A (the API on the approved math) and block B (self-detection rules) go through the method gate.
This plan replaces the restructure block of 2026-11-07 (`docs/REVIEW_2026-11-06.md` §4), which never got an answer.

## 1. What a user calls

```python
import gdar_tp as gt

data = gt.Dataset(X, condition, mask=None, folds=None, strata=None, adjacency=None, positions=None, inputs=None)

fit = gt.fit(data, rank=3, K=16, overlap=1.0, rotation="stable", tightness=1.0)     # everything given
fit = gt.fit(data, rank="auto", K="auto")                                            # self-detection (block B)
fit = gt.fit(data, vertices=4)                                                       # same as rank=3
```

**Inputs**

| argument | shape | meaning |
|---|---|---|
| `X` | (trials, T, N), (T, N), or a list of (T_i, N) | recordings; each trial or segment is mean-centred per channel, as now |
| `condition` | (trials, T) | per target sample: an integer bin (−1 = unused), or warped time τ in bins (NaN = unused) when `overlap > 0` |
| `mask` | (trials, T) bool | True drops that target from fitting and scoring (MATH §1.1 rule, now general) |
| `folds` | (trials,) int | fold of each trial; if absent, 5 folds stratified by `strata` (reach direction for IOS), seed 0 (§8.3) |
| `adjacency` or `positions` | (N, N) bool, or (N, d) | the graph; see block B for positions alone |
| `inputs` | (trials, T, m) | optional stimulation, `x(t+1) = Σ_k A_k x(t−k) + B u(t)` (input at t drives t + 1) |

Helpers that turn a dataset's own events into these arrays:

- `gt.warp(t, events, n_sub)`: warped time τ from per-trial event times, each interval cut into `n_sub` equal fractions of its
  own duration (generalises script 13's `warped_time`; IOS uses events −400 ms, target, go, touch, touch + 500 ms).
- `gt.window_mask(t, windows, K)`: drops every target whose own sample or any of its K lags falls in a window (generalises
  `step_mask` and script 14's `artefact_targets`).

**Output: `fit`, a `TPGDARFit`**

| field | shape | meaning |
|---|---|---|
| `graph` | (N, N) bool | the adjacency every operator lives on |
| `K`, `rank`, `n_vertices` | int | n_vertices = rank + 1 (§9.6) |
| `A` | (V, K, N, N) | vertex v is the LTI graph system `x(t+1) = Σ_k A[v, k] x(t−k)`, symmetric on the graph (§5.1) |
| `B` | (V, N, m) | per-vertex input gains, if `inputs` were given |
| `weights` | (P, V) | convex weights of each bin: every entry ≥ 0, every row sums to 1 (section 2) |
| `Sigma` | (N, N) | noise covariance (§8.2) |
| `rho`, `stable` | (V,), bool | each vertex's spectral radius (§11.1); whether all are below 1 |
| `rotation`, `tightness`, `h` | | the hull's parameters and size (§9.6) |
| `gain` | (folds, P) | held-out gain over GDAR, nats/sample (§8.1) |
| `gdar` | (K, N, N) | the pooled GDAR baseline (§4) |

Methods: `fit.weights_at(p)`, `fit.A_at(p)` (= Σ_v λ_v(p) A_v), `fit.predict(X, condition)`, `fit.trial_weights(X, window)`
(§10), `fit.rehull(rotation=, tightness=)` (same fitted family, new vertices; no refit), `fit.sweep()`, `fit.save(path)`,
`gt.load(path)`.

## 2. The weights are convex, always

The vertex weights λ must lie on the simplex: λ_v ≥ 0 and Σ_v λ_v = 1. Weights such as (−2, +3) sum to 1 but are not
convex, and the API never returns them.

- **What returns weights.** Only the §9.6 hull weights λ. On the 11-12 default fit (`cache/13_vertices_H_2021-11-12_overlap1_mask.pkl`,
  ranks 2 and 3, both variants) their smallest entry is −6.0e-17 (rounding) and every row sums to 1 within 6.7e-16.
- **What stays internal.** The joint fit's own coordinates W (§6, gauge: unit-RMS columns) are not weights. On the same fits
  they run from −1.68 to +1.88 and their row sums from −1.95 to +3.62. They stay inside the fitter under the name `coords`.
- **Every path that makes weights keeps them on the simplex:**
  - bins: §9.6, convex by construction (every bin lies inside the simplex);
  - p between bins: linear interpolation between the two neighbouring bins, clamped at the ends (a mix of two points on the
    simplex is on the simplex);
  - a new trial or window: the simplex QP of §9.5 and §10;
  - a fold's fit on the full-data vertices: NNLS with the sum-to-one row (§8.5).
- **Tightness τ ≥ 1 keeps them convex** (it moves every weight toward 1/V). τ < 1 is refused, as now.
- **A check on every returned weight array:** smallest entry ≥ −1e-12 and |row sum − 1| ≤ 1e-9, or it raises. Within that
  tolerance, entries below 0 are set to 0 and rows renormalised.
- **Not exposed:** the HOSVD weight functions of `tp.py` and the §9.1 sum-to-one projection (scripts 12c, 15, 16). Neither
  gives exact convex weights of the fitted model.

## 3. Rotation and tightness stay as user parameters

- `rotation="stable"` (default: the §9.6 rule, the smallest tight simplex with every vertex stable), `"smallest"`, or explicit
  angles (one at rank 2, a rotation vector at rank 3).
- `tightness=τ`, default 1.
- `fit.sweep()` returns script 13's table: for each rotation and τ, the size h, each vertex's distance from the nearest bin,
  its spectral radius and its largest weight.
- `gt.viz.plot_hull(fit, tightness=(1, 1.5))` and `gt.viz.plot_rotation_sweep(fit)` draw the two panels of the stable-vertices
  deck (`hull_r2_geometry`, `hull_rotation_r2` in `scripts/make_deck_figures_hull.py`) for any fit.

## 4. Self-detection (block B, needs approval)

- **N, P and the number of trials:** read from the data.
- **K:** §8.4 now takes the K with the largest held-out ℓ of GDAR over {1, 2, 3, 5, 8, 12, 16}. On 11-12 that was 16, the top of
  the grid. Proposed: the same score over {1, 2, 3, 5, 8, 12, 16, 24, 32}, then the one-SE rule below, and a warning if the pick
  is the top of the grid.
- **Rank:** proposed: held-out gain over GDAR for r = 1 to 5, then the one-SE rule.
- **Graph from positions alone:** an edge between two channels closer than √2 × (median nearest-neighbour distance) × (1 + 1e-6),
  the 8-neighbour graph on a square array. On IOS H 11-12 the spacing is 1.06 units, so the radius is 1.5, the current
  `GRAPH_TH`: 50 edges, degree 3 to 7. Without positions the user passes `adjacency` or `"full"`. A graph learned from the data
  is not proposed.

One-SE rule, for a list of candidate values c (K or r) ordered from simplest to most complex:

```
G_f(c) = held-out score of candidate c on fold f            (f = 1..F; nats/sample)
Ḡ(c)   = mean_f G_f(c)
s(c)   = sd_f(G_f(c)) / √F
c*     = argmax_c Ḡ(c)
pick   = the simplest c with Ḡ(c) ≥ Ḡ(c*) − s(c*)
```

In words: take the simplest model whose held-out score is within one fold standard error of the best. The reference for the
rule gets checked before it goes into MATH.md.

## 5. What stays dataset-specific

`gdar_tp/data/ios_reach.py` keeps the IOS loader (paths in one config object), the phase events, reach-direction strata, the
evoked kernels of §3 and the artefact windows. It is the worked example of turning a dataset into a `Dataset`. Evoked removal
stays IOS-only: its design is per reach direction, and a general version would be new math.

## 6. Build order and checks

1. **Block A (no new math).** `gdar_tp/data.py` (`Dataset`, `warp`, `window_mask`, folds), `gdar_tp/evaluate.py` (statistics,
   Σ, held-out ℓ and gain, moved from scripts 12 and 12b), `gdar_tp/fit.py` (`fit`, `TPGDARFit`), `gdar_tp/data/ios_reach.py`.
   Scripts 13, 14 and 18 then call the package instead of `importlib` of numbered scripts.
   Check: `gt.fit` on 11-12 with K = 16, rank 2 and 3, overlap 1 and the mask gives the cached gains (rank 3: +0.2242 evoked
   left in, +0.3197 removed) and the same λ to the last digit; scripts 13, 14 and 18 give the same logs apart from run times.
2. **Block B** after approval of the rules.
3. **Tests:** the convexity check; input shapes (one long recording, a list of segments of different lengths); a synthetic
   dataset with a planted rank-2 family on a known graph, where the fit recovers the operator of every bin. The vertices are
   one choice of coordinates for the family (§9.6), so the test checks the family, not the vertices.
