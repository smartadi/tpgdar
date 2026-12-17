# A cortex-like simulation for the Arbor talk: four networks through a reach, and what TP-GDAR recovers

Built from the repo at commit 564a007. Asked through Hub control for the Arbor job talk (Fri 2026-12-18); no issue. Log
entries: L-2026-12-16-l (questions), L-2026-12-16-m and L-2026-12-16-n (proposal and revision), L-2026-12-16-o (approval and
picture card), L-2026-12-16-p (script 28), L-2026-12-16-q (the fit proposed), L-2026-12-16-r (script 28's figures after their
critique), L-2026-12-17-a (the fit approved), L-2026-12-17-b (script 29), L-2026-12-17-c (its figures after their critique)
and L-2026-12-17-d (this page). Equations: MATH §17. Math approved by Aditya 2026-12-16: "Approve" for §17, and 2026-12-17:
"Approve" for its fit (§17.6).

## Finding

**Asked.** After §16's figures, Aditya: "explain the example you picked, seems a bit off from what i want lets retry, give me a
10 by 10 electrode map such that 4 networks exist and drive dynamics, with smooth mixing and we fit tpgdar to it, point it is
to identify a convext vertiex betwork structure that explains what is happening". Then: "i want it look like the ios reach
where we can detect phases while all networks do thier own things, they can even have differnet edges but mix together the
overall network should look like a cortex lets simulate first then procedd". On the first write-up: "more random looking than
columns" and "also this is only for the job talk purposes so not too complicated". Simulation only: Azadeh asked that no
unpublished data be shown.

**Found: the simulation** (script 28, L-2026-12-16-p).
- Four networks on one sheet of 100 electrodes and 350 links. All four have self-weight 0.5 and largest eigenvalue 0.95; they
  differ in their links. Rest uses 342 links with weights 0.0494 to 0.0699, Plan 121 (0.0520 to 0.1471, the largest on the
  bundle), Move 159 (0.0294 to 0.0830) and Feedback 237 (0.0294 to 0.0831).
- Over the 320 trials, go came 401 to 699 ms after target (median 538), the movement took 251 to 450 ms (median 349), and
  touch came 655 to 1137 ms after target.
- In the two middle bins of each phase, the phase's network has 0.941 to 0.948 of the weight; in the bins next to a hand-off,
  0.798 to 0.850.
- The activity's s.d. is 1.221 a.u. over all trials, samples and electrodes, and 1.15 to 1.30 for every area in every phase. The networks change which
  electrodes move together, not how much each one moves, so the leading network is not obvious by eye in the activity.

**Found: the fit** (script 29, L-2026-12-17-b). The rank is 4: the singular values of the 16 per-bin models are 20.3718,
1.9332, 1.6225 and 1.2163, then 0.2632 and below, and the ratio from the 4th to the 5th (0.2164) is the largest drop after the
first; every other ratio after the first is 0.7496 or more. The SPA hull's four vertices are one bin in each phase, and each
pairs with the network of its phase:

| true network | vertex bin | its true weight there | \|corr\| over the links | relative error over the links | weight correlation over the 16 bins | largest \|ŵ − w̄\| |
|---|---|---|---|---|---|---|
| Rest | hold 1/4 | 0.948 | 0.9525 | 0.0734 | 0.9996 | 0.0521 |
| Plan | plan 2/4 | 0.947 | 0.9938 | 0.1005 | 0.9999 | 0.0530 |
| Move | move 2/4 | 0.941 | 0.9872 | 0.1271 | 0.9999 | 0.0587 |
| Feedback | post 3/4 | 0.947 | 0.9874 | 0.1069 | 0.9999 | 0.0596 |

- The 12 wrong pairs score 0.167 to 0.460 on \|corr\| and 0.605 to 1.230 on relative error. The true networks score 0.193 to
  0.460 against each other.
- Rest has the lowest \|corr\| and the lowest relative error. Its links have similar weights (0.0494 to 0.0699, and 0 on the
  bundle), so the same noise is a larger share of their spread.
- The recovered weights are stretched, as §17.6 expects: a vertex bin gets 1 where the truth is 0.941 to 0.948, and the largest
  differences are at the vertex bins or next to them.

**Not verified.**
- One simulation: one noise level, 320 trials, the draws of seed 28. Other draws, noise levels and trial counts were not run.
- The fit is given each trial's event times, through the bins. Nothing here shows that the networks can be found on single
  trials, or without the task clock.
- Only the easy case was fitted: undirected networks with one self-weight and one radius, each leading its phase with about
  0.95 of the weight. The case where the networks never appear alone ($\beta = 2$, MATH §17.7) was not simulated.
- The hull does not contain the whole fitted trajectory (max distance outside 0.021, spread 0.875). That matters for an LMI
  certificate, which this piece does not use.
- Recovered link weights below 0 are not drawn: 8 (Rest), 147 (Plan), 127 (Move) and 62 (Feedback) of the 700 link entries,
  the lowest −0.0102.
- None of the five figures is in the deck yet.

## Method

**1. The sheet** (MATH §17.1). 100 electrodes on a 10 × 10 grid, electrode $i = 10r + c$. Four areas, PM, M1, S1 and PPC, grow
from one seed electrode each: in each round, in a random order, every area takes one free electrode next to it, chosen at
random (`default_rng(1)`). Each pair of the 8 neighbours is linked with factor $f_{ij} = 1/d_{ij}$, and its class is its area
or the border it crosses; 8 more links join PM to PPC as a bundle, with $f_{ij} = 1$. $L_c$ holds the factors of class $c$, and
$G$ is the 350 links plus the self-weights. Code: [`positions`](https://github.com/smartadi/tpgdar/blob/564a007/gdar_tp/cortex.py#L34), [`neighbours4`](https://github.com/smartadi/tpgdar/blob/564a007/gdar_tp/cortex.py#L40),
[`grow_areas`](https://github.com/smartadi/tpgdar/blob/564a007/gdar_tp/cortex.py#L45), [`bundle_pairs`](https://github.com/smartadi/tpgdar/blob/564a007/gdar_tp/cortex.py#L59), [`links`](https://github.com/smartadi/tpgdar/blob/564a007/gdar_tp/cortex.py#L70),
[`support`](https://github.com/smartadi/tpgdar/blob/564a007/gdar_tp/cortex.py#L85).

**2. The networks** (MATH §17.2). $A_v = 0.5\,I + \lambda_v M_v$ with $M_v = \sum_c r_{v,c} L_c$ and
$\lambda_v = (0.95 - 0.5) / \lambda_{\max}(M_v)$, so each $A_v$ has its eigenvalues in $[0.05, 0.95]$ and its largest at 0.95.
The relative weights $r_{v,c}$ are §17.2's table: Rest 1 on every local class; Plan 1 on PM and PPC and 2 on the bundle; Move
0.5 on PM, 1 on M1 and 1 on the PM–M1 border; Feedback 0.5 on M1, 1 on S1, 0.5 on PPC, 1 on the M1–S1 border and 0.5 on the
S1–PPC border. Code: [`relative_weight`](https://github.com/smartadi/tpgdar/blob/564a007/gdar_tp/cortex.py#L94), [`relative_networks`](https://github.com/smartadi/tpgdar/blob/564a007/gdar_tp/cortex.py#L100),
[`networks`](https://github.com/smartadi/tpgdar/blob/564a007/gdar_tp/cortex.py#L111). A test checks the sheet, the networks, the drives and the mix against the approved card's script
([`test_same_as_card`](https://github.com/smartadi/tpgdar/blob/564a007/tests/test_cortex.py#L33)).

**3. The trial and the mix** (MATH §17.3). Time runs from −500 to 1498 ms after target in 3 ms steps (667 samples). Go comes
at $U(400, 700)$ ms and touch $U(250, 450)$ ms after go. With the logistic step $s(t; t_0) = 1/(1 + e^{-(t - t_0)/\tau})$,
$\tau = 30$ ms, each network's drive $d_v(t)$ is 1 in its phase and 0 outside (Rest holds before target and after post), and
$w_v(t) = e^{\beta d_v(t)} / \sum_u e^{\beta d_u(t)}$ with $\beta = 4$. Code: [`trial_time`](https://github.com/smartadi/tpgdar/blob/564a007/gdar_tp/cortex.py#L123),
[`draw_events`](https://github.com/smartadi/tpgdar/blob/564a007/gdar_tp/cortex.py#L128), [`drives`](https://github.com/smartadi/tpgdar/blob/564a007/gdar_tp/cortex.py#L133), [`mix`](https://github.com/smartadi/tpgdar/blob/564a007/gdar_tp/cortex.py#L143).

**4. The activity** (MATH §17.4). $x_n(t+1) = \big(\sum_v w_{n,v}(t)\,A_v\big)\,x_n(t) + e_n(t)$ with
$e_n(t) \sim \mathcal N(0, I)$. Each trial runs 2,000 samples at its first sample's weights before its 667 samples, and trial
$n$ draws from `default_rng([28, n])`. Every mix has norm at most 0.95, so the activity cannot grow. Code:
[`simulate_trial`](https://github.com/smartadi/tpgdar/blob/564a007/gdar_tp/cortex.py#L151), [`simulate`](https://github.com/smartadi/tpgdar/blob/564a007/gdar_tp/cortex.py#L169), [`run`](https://github.com/smartadi/tpgdar/blob/564a007/scripts/28_cortex_sim.py#L62).

**5. The bins** (MATH §2.3 and §17.6). Hold is −400 to 0 ms, plan 0 to go, move go to touch, post touch to touch + 500 ms with
nothing after 1400 ms, and each is cut into 4 equal fractions on each trial. A transition $x(t) \to x(t+1)$ goes to the bin of
its target $x(t+1)$. Code: [`warped_labels`](https://github.com/smartadi/tpgdar/blob/564a007/gdar_tp/cortex.py#L187), [`bin_stats`](https://github.com/smartadi/tpgdar/blob/564a007/scripts/29_cortex_fit.py#L87),
[`weighted_bin_stats`](https://github.com/smartadi/tpgdar/blob/564a007/gdar_tp/bins.py#L38).

**6. The fit** (MATH §17.6). For bin $g$ and electrode $i$, plain least squares on the columns $c_i$ that $G$ allows:
$\hat\theta_{g,i} = \big(\sum_{(n,t) \in g} x_{n,c_i}(t)\,x_{n,c_i}(t)^\top\big)^{-1} \sum_{(n,t) \in g} x_{n,c_i}(t)\,x_{n,i}(t+1)$.
The 16 models $\hat A_g$ go through the HOSVD along the bin mode; the rank is
$\hat r = \arg\min_{2 \le k \le 9} s_{k+1}/s_k$; the tensor is rebuilt at rank $\hat r$. The SPA hull takes as its first
vertex the bin farthest from the mean and as each next one the bin farthest from the affine span of those already taken; each
bin's weights on the vertices come from nonnegative least squares with their sum held at 1. Code:
[`row_columns`](https://github.com/smartadi/tpgdar/blob/564a007/gdar_tp/tpgdar.py#L64), [`fit_per_condition`](https://github.com/smartadi/tpgdar/blob/564a007/gdar_tp/tpgdar.py#L123), [`hosvd`](https://github.com/smartadi/tpgdar/blob/564a007/gdar_tp/tp.py#L80),
[`gap_rank`](https://github.com/smartadi/tpgdar/blob/564a007/scripts/08_five_graph_recovery.py#L49), [`convex_hull`](https://github.com/smartadi/tpgdar/blob/564a007/gdar_tp/tp.py#L161), [`_spa_vertices`](https://github.com/smartadi/tpgdar/blob/564a007/gdar_tp/tp.py#L253),
[`_barycentric`](https://github.com/smartadi/tpgdar/blob/564a007/gdar_tp/tp.py#L139), [`fit`](https://github.com/smartadi/tpgdar/blob/564a007/scripts/29_cortex_fit.py#L99).

**7. The scores** (MATH §17.6). Over the 700 link entries $L$ of $G$ (self-weights left out):
$\rho_{vk} = \lvert \mathrm{corr}_L(A_v, \hat A^{(k)}) \rvert$ and
$\varepsilon_{vk} = \lVert \hat A^{(k)}_L - (A_v)_L \rVert_F / \lVert (A_v)_L \rVert_F$. The pairing is the one-to-one
assignment that maximises the summed $\rho$. The true mean weight of a bin, $\bar w_{g,v}$, averages the weight that drove each
of its transitions, pooled over trials; the weight scores are the correlation of $\hat w_{g,\pi(v)}$ with $\bar w_{g,v}$ over
the 16 bins and their largest difference. Code: [`_match`](https://github.com/smartadi/tpgdar/blob/564a007/scripts/08_five_graph_recovery.py#L184),
[`true_bin_weights`](https://github.com/smartadi/tpgdar/blob/564a007/scripts/29_cortex_fit.py#L115), [`abs_corr`](https://github.com/smartadi/tpgdar/blob/564a007/scripts/29_cortex_fit.py#L125), [`rel_error`](https://github.com/smartadi/tpgdar/blob/564a007/scripts/29_cortex_fit.py#L137),
[`run`](https://github.com/smartadi/tpgdar/blob/564a007/scripts/29_cortex_fit.py#L143).

## Data flow

No recordings. `gdar_tp/cortex.py` builds the sheet, the networks, the trials and the bins. `scripts/28_cortex_sim.py`
simulates the 320 trials and writes `out/28_cortex_sim.npz` (t, X, W, go, touch, A, G, the links and the bins),
`out/28_cortex_sim.log`, and `figures/talk/cortex_networks`, `cortex_weights` and `cortex_activity` (`.pdf` and `.png`).
`scripts/29_cortex_fit.py` reads that npz: X, t, go, touch and G for the fit, through `gdar_tp/bins.py`
(`weighted_bin_stats`), `gdar_tp/tpgdar.py` (`row_columns`, `fit_per_condition`), `gdar_tp/tp.py` (`hosvd`, `convex_hull`) and
script 08 (`gap_rank`, `_match`); then A and W, for the scores and the figures. It writes `out/29_cortex_fit.log`, `out/29_cortex_fit.npz`,
`out/29_cortex_pairing.csv` and `figures/talk/cortex_recovery_networks` and `cortex_recovery_weights` (`.pdf` and `.png`),
drawn with script 28's [`draw_links`](https://github.com/smartadi/tpgdar/blob/564a007/scripts/28_cortex_sim.py#L165) and [`finish_sheet`](https://github.com/smartadi/tpgdar/blob/564a007/scripts/28_cortex_sim.py#L181) and its own
[`draw_area_outlines`](https://github.com/smartadi/tpgdar/blob/564a007/scripts/29_cortex_fit.py#L240).

## Decisions

From L-2026-12-16-m:
- the design of MATH §17: the sheet and its areas, the PM-PPC bundle, the networks' relative weights, one self-weight with the links scaled to radius 0.95, the event-time ranges, the softmax mix with each network's own drift, 320 trials, K = 1, no evoked kicks · Claude · method · open (waiting for Aditya)
- β = 2 and β = 4 both simulated, with the same draws · Claude · method · open (waiting for Aditya)
- simulation first, the fit proposed after Aditya has seen the data · Aditya · scope · done

From L-2026-12-16-n:
- areas grown at random in place of column bands · Aditya · method · open (the design waits for approval)
- one mixing level (β = 4) and no drift, to keep it simple for the talk · Claude (for Aditya's "not too complicated") · method · open
- the seed electrodes and the growth seed picked by eye for front-to-back order · Claude · display · open
- the card draws relative weights in place of scaled ones · Claude · display · done

From L-2026-12-16-o:
- MATH §17 as in L-2026-12-16-n's block · Aditya · method · done

From L-2026-12-16-p:
- the example trials are the first three simulated, not chosen · Claude · display · open
- activity colour limits ± the 99th percentile of |x| on trial 1 (3.17 a.u.) · Claude · display · open
- a bin that is empty on a trial (past 1400 ms) leaves that trial out of the bin's mean · Claude · display · open
- the three figures drawn at the talk's figure size, with the slide's caption strip left free · Claude · display · done

From L-2026-12-16-q:
- the fit: §16.5's steps (plain least squares on G, HOSVD, rank at the largest drop, SPA hull, pairing on |corr| of link weights) on §2.3's hard warped bins · Claude · method · open (waiting for approval)
- relative error over the links only, because the four networks share the 0.5 self-weights · Claude · method · open
- the recovered weights scored by their correlation with the true bin means and the largest difference · Claude · method · open

From L-2026-12-16-r:
- the critique's three main changes, and the others listed above · Claude · display · done
- area names at each area's seed electrode · Claude · display · done

From L-2026-12-17-a:
- the fit, scores and talk figure of L-2026-12-16-q · Aditya · method · done (approved)

From L-2026-12-17-b:
- the recovery shown as two talk figures in place of one · Claude · display · open (Aditya may want one)
- recovered weights below 0 not drawn; r (the paired correlation, all positive) under each recovered network · Claude · display · open

From L-2026-12-17-c:
- the critique's main change for the networks figure, and the smaller ones listed above · Claude · display · done
- the offset left on the weights figure and explained in the caption, not removed · Claude (the critique: "a scientific choice") · display · open (Aditya's)
- the two caption drafts · Claude · text · open (Aditya's)

## Open threads

From L-2026-12-17-c.

**State:** the two recovery figures are final unless Aditya asks for changes; the captions are drafts. The explainer page for §17 is next.

**Resume:** write `docs/explainers/cortex-simulation.md` at this commit, run both explainer checks, commit; hub worklog; report to Aditya.

## Figures

Captions from the scripts' `Outputs` lists.
- `figures/talk/cortex_networks`: the areas, and the four networks with line width = weight after scaling (script 28).
- `figures/talk/cortex_weights`: true weights on trials 1 to 3 (ms) and their mean in the 16 warped bins (script 28).
- `figures/talk/cortex_activity`: trial 1's activity, electrodes grouped by area, with target, go and touch (script 28).
- `figures/talk/cortex_recovery_networks`: the true networks above the recovered ones, r under each recovered one (script 29).
- `figures/talk/cortex_recovery_weights`: the true and recovered weights over the 16 warped bins (script 29).

## Self-checks

- Numbers: `scripts/check_explainer_numbers.py docs/explainers/cortex-simulation.md` reports "86 decimal numbers checked, 0 not
  found; 1 grouped integers checked, 0 not found". Its sources are MATH.md and the research log, where every number on this page
  was copied from `out/28_cortex_sim.log` and `out/29_cortex_fit.log` (L-2026-12-16-p, L-2026-12-17-b). A number with two
  decimals can also be matched by an unrelated logged number (L-2026-12-15-c), so the check is weaker for those.
- Code links: `scripts/check_explainer_links.py docs/explainers/cortex-simulation.md` reports "36 links checked, 0 not landing
  on their name": each opens, at 564a007, the line that defines the function it names.
- Decisions and open threads: copied word for word from the log entries named above each list.
- Data flow: each file and function named there is read or written by the code at 564a007 (scripts 28 and 29's `Run`/`Outputs`
  headers and their `np.load`, `np.savez` and `sls.save` calls).
