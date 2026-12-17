# A brain-like simulation for the Arbor talk: recovery and two-hub control

Built from the repo at commit a509411. Asked through Hub control for the Arbor job talk (Fri 2026-12-18) on 2026-12-16; no
issue. Log entries: L-2026-12-16-c (proposal), L-2026-12-16-d (question 4), L-2026-12-16-e (approval and picture card),
L-2026-12-16-f (script 26 and the ridge check), L-2026-12-16-g (script 27 and the critiques), L-2026-12-16-h (the first
version of this page), L-2026-12-16-i (plain least squares approved), L-2026-12-16-j (the rerun) and L-2026-12-16-k (this
version). Equations: MATH §16. Math approved by Aditya 2026-12-16: "Approve" for §16, and "Approve" again for plain least
squares in §16.5.

## Finding

**Asked.** Aditya to the Arbor session, relayed by Hub control: "make the simulation more brain looking"; "by that i mean make
the candidate vertices network like"; "add flavor to the stim as well and make the control simulation also more intribuing
instead of all site stimulation". Then "Yes, add a slide" for a control slide right after slide 23, "Approve" for §16 with
its defaults, and "Approve" for fitting each p by plain least squares in place of the ridge. Simulation only: Azadeh asked
that no unpublished data be shown.

**Found: recovery** (script 26 with plain least squares; the last column is the first fit, with the ridge).

| state | true radius | \|corr\| of the links | relative error | recovered radius | relative error, first fit |
|---|---|---|---|---|---|
| Segregated | 0.9 | 0.9874 | 0.0266 | 0.9028 | 0.037 |
| Feedforward | 0.9 | 0.9987 | 0.0152 | 0.9119 | 0.018 |
| Focal | 1.03 | 0.9965 | 0.0280 | 1.0310 | 0.265 |
| Hubs | 0.9 | 0.9961 | 0.0381 | 0.9039 | 0.056 |
| Global | 1.03 | 0.9906 | 0.0249 | 1.0298 | 0.511 |

- The rank comes out at 5 (sv5/sv1 0.0467, sv6/sv1 0.0126, a 3.7x drop), and each recovered vertex pairs with the state at its
  own knot. The 20 wrong pairs score 0.034 to 0.644 on |corr| and 0.223 to 1.359 on relative error; the true states score at
  most 0.639 against each other.
- $\hat B$ at the four stimulated sites is 0.9989, 0.9991, 1.002 and 0.9983; its largest other entry is 0.0028.
- Why the ridge was dropped. In Focal and Global the recording grows, a regressor's summed square reaches 3.39e7 (p = 0.5) and
  1.03e7 (p = 1), and the first fit's ridge put weights up to 3.39e3 and 1.03e3 on the coefficients. The smallest eigenvalue
  of the data's Gram matrix there is 58.7 and 59.7. Over all 21 values of p the smallest eigenvalue of the full Gram matrix is
  56.6 or more, so plain least squares is well posed.

**Found: control** (script 27 on the plain fit).

| design | stimulated sites | $\alpha$ | gain size \|F\| | closed loop on the true network, radius over p | drift, largest window rms per module |
|---|---|---|---|---|---|
| none | none | | | 0.822 to 1.030 | 2.24 in module 1, 0.19 to 0.20 elsewhere |
| §12.2's LMI | hubs 0 and 12 | 0.95 | 0.708 | 0.5339 to 0.9379 | 0.153, 0.18, 0.17, 0.185 |
| §12.2's LMI | ring sites 7 and 20 | none holds | | | |
| LQR on one operator fitted blind to p | hubs 0 and 12 | | 7.229 | 0.5259 to 1.1041 | 22902.478, 12367.837, 161217.681, 12367.888 |

- With the hub design the rms stimulation over the drift run is 0.071 at site 0 and 0.067 at site 12 (largest window 0.084 and
  0.089). The rival's is 8165.362 and 57616.946.
- At the hubs, $\alpha = 0.9$ does not hold: Clarabel returned infeasible_inaccurate, and SCS returned optimal_inaccurate with
  LMI residual 0.004. The first fit held at 0.9, with $|F|$ 1.510.
- The rival blind to p leaves the true network unstable at p = 0.9 to 1. With the first fit it kept every p below 1 (0.506 to
  0.939).

**Not verified.**
- One simulation: one recording (seed 26) and one drift run (seed 27). Other draws, noise levels and trial counts were not run.
- The ring-site result. At each $\alpha$ Clarabel stopped with a SolverError and SCS returned optimal_inaccurate, with LMI
  residuals 0.219, 0.0497, 0.0182 and 0.0043. The result is "no controller found by this rule", not "no controller exists".
- Why $\alpha = 0.9$ no longer holds at the hubs. In the true Segregated state the modules have no links between them (§16.3),
  so the hubs cannot reach modules 2 and 4 at p = 0. On the fit any reach comes from small weights between modules, and these
  differ between the two fits. Nothing further was checked.
- The hull. The five SPA vertices do not contain the whole fitted trajectory (max distance outside 0.0307, spread 1.19), so the
  LMI's guarantee on the hull does not cover every fitted $\hat A(p)$. Test 1 checks the true network at 41 values of p instead.
- How closely the hull weights follow the true hat weights: script 26 saves them but prints no number.
- Neither figure is in the deck yet.

## Method

**1. The wiring** (MATH §16.2). 24 sites in 4 modules of 6: a hub and five ring sites. $G$ holds the hub-to-ring and
ring-to-ring links in each module, every pair of hubs, and the two ring sites that face each other between neighbouring
modules: 100 directed links plus the 24 self-weights. $a_{ij}$ is the weight from site $j$ onto site $i$. Code:
[`positions`](https://github.com/smartadi/tpgdar/blob/a509411/gdar_tp/brain_net.py#L41),
[`wiring`](https://github.com/smartadi/tpgdar/blob/a509411/gdar_tp/brain_net.py#L52).

**2. The five states** (MATH §16.3). Each state $\tilde A_v$ has one weight per class of link (the table in §16.3), and is
scaled to its spectral radius: $A_v = (\rho_v / \rho(\tilde A_v))\,\tilde A_v$, with $\rho_v = 0.9$ for Segregated,
Feedforward and Hubs and 1.03 for Focal and Global. Global is $\tilde A_5 = 0.45\,I + 0.45\,D^{-1} A_G$, each site averaging
its neighbours. The states are mixed by hat weights on the knots $0, 0.25, 0.5, 0.75, 1$:
$A(p) = \sum_{v=1}^{5} w_v(p)\,A_v$, so each state is the only one active at its knot. Code:
[`WEIGHTS`](https://github.com/smartadi/tpgdar/blob/a509411/gdar_tp/brain_net.py#L28),
[`build_states`](https://github.com/smartadi/tpgdar/blob/a509411/gdar_tp/brain_net.py#L87),
[`hat_weights`](https://github.com/smartadi/tpgdar/blob/a509411/gdar_tp/brain_net.py#L129),
[`mix`](https://github.com/smartadi/tpgdar/blob/a509411/gdar_tp/brain_net.py#L145). A test checks these against the approved
card's script entry for entry
([`test_same_as_card`](https://github.com/smartadi/tpgdar/blob/a509411/tests/test_brain_net.py#L63)).

Feedforward's radius is 0.8999818, not 0.9. Its four module blocks are chained one way, so its eigenvalues repeat, and numpy's
radius of the whole matrix (0.8999970), which the scaling divides by, is off by 2e-5.

**3. The recording** (MATH §16.4). $x(t+1) = A(p)\,x(t) + B\,u(t) + e(t)$, $e(t) \sim \mathcal N(0, 0.1^2 I)$. $B$ has unit
columns at sites 0 and 12 (the hubs of modules 1 and 3) and 7 and 20 (ring sites of modules 2 and 4 with no link outside their
module). Each $u_m(t)$ is a single pulse, 1 with probability 0.05. At each of 21 values of p, 30 trials of 200 samples start
from $x(0) = 0$: 125,370 targets and 25,011 pulses in all. The input at sample $t$ first shows in the state at $t + 1$, which a
test checks. Code:
[`stimulated_sites`](https://github.com/smartadi/tpgdar/blob/a509411/gdar_tp/brain_net.py#L116),
[`simulate_trials`](https://github.com/smartadi/tpgdar/blob/a509411/gdar_tp/brain_net.py#L151),
[`record`](https://github.com/smartadi/tpgdar/blob/a509411/scripts/26_brain_network.py#L104).

**4. The fit** (MATH §16.5). For each p and each site $i$, plain least squares on the columns $G$ allows for row $i$ plus the
four inputs, summed over trials so that no sum crosses a trial boundary:
$\hat\theta_i = \big(\sum_{n,t} z_{n,c_i}(t)\, z_{n,c_i}(t)^\top\big)^{-1} \sum_{n,t} z_{n,c_i}(t)\, x_{n,i}(t+1)$, with
$z(t) = [x(t); u(t)]$. The first version had a ridge $\lambda_c = 10^{-4} \sum_{n,t} z_{n,c}(t)^2$ on coefficient $c$; Aditya
approved dropping it on 2026-12-16 (L-2026-12-16-i), after script 26b showed what it did to the two runaway states (Finding).
Script 26 sets `RIDGE = 0.0`. The 21 fitted $\hat A(p)$ are stacked and decomposed by HOSVD along p; the rank is the largest
drop in the singular values after the first (script 08's `gap_rank`); an SPA hull with that many vertices gives
$\hat A_1, \dots, \hat A_{\hat r}$. $\hat B$ is the mean of $\hat B(p)$ over p. Code:
[`trial_stats`](https://github.com/smartadi/tpgdar/blob/a509411/gdar_tp/tpgdar.py#L33),
[`_ridge`](https://github.com/smartadi/tpgdar/blob/a509411/gdar_tp/tpgdar.py#L73),
[`fit_per_condition`](https://github.com/smartadi/tpgdar/blob/a509411/gdar_tp/tpgdar.py#L123),
[`fit_and_pair`](https://github.com/smartadi/tpgdar/blob/a509411/scripts/26_brain_network.py#L115).
Script 26b reruns `fit_and_pair` on script 26's saved sums with ridges 1e-4, 1e-6, 1e-8 and 0 and changes nothing in script 26
([`main`](https://github.com/smartadi/tpgdar/blob/a509411/scripts/26b_ridge_check.py#L41)).

**5. Pairing and scores** (MATH §16.5). Each recovered vertex is paired with a true state by the one-to-one assignment that
maximises the summed |corr| of the off-diagonal weights on $G$ (script 08's `_match`, with the self-weights left out). Each pair
also gets its relative error $\lVert \hat A_v - A_v \rVert_F / \lVert A_v \rVert_F$ over the whole matrix, self-weights
included. Code: [`corr_table`](https://github.com/smartadi/tpgdar/blob/a509411/scripts/26_brain_network.py#L93),
[`rel_error_table`](https://github.com/smartadi/tpgdar/blob/a509411/scripts/26_brain_network.py#L99).

**6. The controller** (MATH §16.6, with §12.2's LMI approved for this use only). $u_S(t) = F\,x(t)$ at $S = \lbrace 0, 12
\rbrace$, all 24 sites recorded. Find $Q \succeq I$ and $Y$ with

$$\begin{bmatrix} \alpha Q & (\hat A_v Q + \hat B_S Y)^\top \\ \hat A_v Q + \hat B_S Y & \alpha Q \end{bmatrix} \succ 0
\quad \text{at every recovered vertex } v,$$

minimising $\mathrm{tr}\,Q$, and set $F = Y Q^{-1}$. With $P = Q^{-1}$ this gives
$(\hat A_v + \hat B_S F)^\top P\,(\hat A_v + \hat B_S F) \prec \alpha^2 P$ at every vertex, and so for every $\hat A(p)$ inside
the hull: with no noise, $x^\top P x$ shrinks by at least $\alpha^2$ per sample whatever p does. $\alpha$ is the smallest of 0.9,
0.95, 0.98 and 0.995 at which the solver returns a solution whose LMI residual is at most $10^{-6}$; Clarabel is tried first,
then SCS, and the log names every solver tried. Code:
[`synthesize_quadratic_feedback`](https://github.com/smartadi/tpgdar/blob/a509411/gdar_tp/control.py#L82),
[`_lmi_residual`](https://github.com/smartadi/tpgdar/blob/a509411/gdar_tp/control.py#L178),
[`solve_lmi`](https://github.com/smartadi/tpgdar/blob/a509411/scripts/27_brain_control.py#L81),
[`design`](https://github.com/smartadi/tpgdar/blob/a509411/scripts/27_brain_control.py#L99).

**7. Tests, on the true network only** (MATH §16.7). (1) $\rho(A(p) + B_S F)$ against $\rho(A(p))$ at 41 values of p. (2) A
drift $p(t) = t / 2000$ with one shared noise draw and no pulses; rms $x$ per module and rms $u$ per stimulated site over
windows of 50 samples. (3) The same design at the ring sites 7 and 20. (4) A rival blind to p: one operator fitted to the 21
conditions pooled, and LQR with $Q = I$, $R = 1$ on it at the hubs. Code:
[`rho_curve`](https://github.com/smartadi/tpgdar/blob/a509411/scripts/27_brain_control.py#L112),
[`drift`](https://github.com/smartadi/tpgdar/blob/a509411/scripts/27_brain_control.py#L116),
[`window_rms`](https://github.com/smartadi/tpgdar/blob/a509411/scripts/27_brain_control.py#L128),
[`lqr`](https://github.com/smartadi/tpgdar/blob/a509411/scripts/27_brain_control.py#L136),
[`run`](https://github.com/smartadi/tpgdar/blob/a509411/scripts/27_brain_control.py#L141).

## Data flow

No recordings. `gdar_tp/brain_net.py` builds the wiring, the states and the trials. `scripts/26_brain_network.py` records
every p, sums each trial's statistics (`gdar_tp/tpgdar.py`), fits each p (`fit_per_condition`), runs HOSVD and the SPA hull
(`gdar_tp/tp.py`: `hosvd`, `convex_hull`) with script 08's `gap_rank`, pairs with script 08's `_match`, and writes
`out/26_brain_network.log`, `out/26_brain_network.npz`, `out/26_pairing.csv` and `figures/talk/brain_recovery.pdf`/`.png`.
`scripts/26b_ridge_check.py` reads that npz and writes `out/26b_ridge_check.log`. `scripts/27_brain_control.py` reads the same
npz (the recovered vertices, $\hat B$, the ridge and the summed statistics for the pooled fit), builds the true network from
`gdar_tp/brain_net.py`, solves the LMI with `gdar_tp/control.py`, and writes `out/27_brain_control.log`,
`out/27_brain_control.npz` and `figures/talk/brain_control.pdf`/`.png`. Network drawings: `gdar_tp/viz.py`
([`draw_network`](https://github.com/smartadi/tpgdar/blob/a509411/gdar_tp/viz.py#L63)).

## Decisions

From L-2026-12-16-d:
- a control slide right after slide 23 · Aditya · "Yes, add a slide" (Arbor session, relayed by Hub control) · settled
- its figure: about 163 x 112 mm in the talk style, bottom 25 mm free, the recovery figure's network and sites · Hub control
  and the Arbor session · layout · settled

From L-2026-12-16-e:
- 24 sites in 4 modules with hubs, in place of the 8 × 8 array · Aditya · "Approve" (question 1's default) · settled
- the five states, with Focal and Global running away · Aditya · "Approve" (question 2's default) · settled
- single pulses at 4 sites during the recording, plus the controller's stimulation at the 2 hubs · Aditya · "Approve"
  (question 3's default) · settled
- pairing on the links' |corr| without the self-weights, plus each pair's relative error · Aditya · "Approve" · settled
- §12.2's LMI, minimum trace of Q, α by the rule of §16.6 · Aditya · "Approve", for this use only · settled

From L-2026-12-16-f:
- the network in a library module, checked entry for entry against the approved card · Claude · scope · done
- script 26 keeps the approved ridge (1e-4 per regressor); the evidence for plain least squares goes to Aditya as a gate block ·
  Claude · method gate · open
- display: one line-width scale for the ten drawings; an arrow only on a strong one-way link (the weaker direction below 0.15 of
  the stronger, the stronger at least 0.2 of the largest weight); negative weights and self-weights not drawn (at most 7
  negative weights per recovered state, the most negative −0.020); modules coloured with the lab palette's first four colours,
  hubs larger; errors rounded to whole percent; a line-width key · Claude · display · open
- figure text drafted by Claude: the state names (MATH §16.3), "True", "Recovered", "N% error", "Weight" · Claude · display · open

From L-2026-12-16-g:
- script 27 as approved; the ring-site and rival results reported as they came out, with no other controller put in their
  place · Claude · method gate · done
- display: the radius curves labelled on the data, "Spectral radius" as the panel title, the shading named "Unstable" once, one
  log scale for both activity panels (ticks 0.1 and 1), the stimulation on 0 to 0.2, the same grey for "No control" in every
  panel · Claude · display · open
- figure text drafted by Claude: "Stimulated hub", "Spectral radius", "No control", "Control", "Control at 2 hubs", "Unstable",
  "Activity (a.u.)", "Stimulation (a.u.)", "Sample", "p" · Claude · display · open

From L-2026-12-16-i:
- plain least squares in §16.5, everything after the per-p fit unchanged · Aditya · "Approve" · settled
- the first fit's numbers stay in L-2026-12-16-f, L-2026-12-16-g and MATH §16.9, marked as the ridge fit's; the rerun's go in a
  new entry · Claude · record · done

From L-2026-12-16-j:
- the first runs' logs kept beside the new ones, not committed (out/ is ignored) · Claude · record · done
- control figure: the stimulation panel on 0 to 0.1, with the same guard that stops the drawing if the stimulation leaves the
  range · Claude · display · open
- control figure: the shading light gray in place of rose (module 4's colour), "Unstable" black, a white backing on the radius
  panel's "No control", "Control" off the spine · Claude · display · open
- the rival's failure reported in the log and to Aditya; the control figure does not show it · Claude · display · open

## Open threads

From L-2026-12-16-j, the newest entry before this page.
- **State.** Both talk figures redrawn with plain least squares, checked, viewed and critiqued; not in the deck yet. Open
  scientific choices for Aditya: (1) whether the control slide shows the rival blind to p, which now makes the true network
  unstable at p = 0.9 to 1 (it is saved in `out/27_brain_control.npz` as `lqr_pooled_closed_rho`, so a third curve in the
  radius panel is a drawing change only); (2) slide 23's error measure (relative error of the whole matrix with self-weights,
  or |corr| of the links); (3) the log scale for activity; (4) one noise draw for the drift run; (5) the drafted figure text
  and caption; (6) whether slide 23 adds a row of recovered minus true, as its critique suggested.
- **Resume.** Redraw only: `.venv\Scripts\python scripts/26_brain_network.py --plot` and
  `.venv\Scripts\python scripts/27_brain_control.py --plot`.

## Figures

- `figures/talk/brain_recovery.png` (slide 23): the five true states above the recovered states in pairing order, as network
  drawings with line width for weight on one scale, and each recovered state's relative error under it. 163 × 112 mm, talk
  style, the bottom of the box left for the caption.
- `figures/talk/brain_control.png` (the control slide after slide 23): the network with the two stimulated hubs ringed; the
  spectral radius against p without and with control; the drift run, with activity per module without and with control on one
  log scale, and the stimulation at each hub. The stretches where the network without control is unstable are shaded light
  gray and named "Unstable" once. Same size and style.

## Self-checks

- Numbers: `scripts/check_explainer_numbers.py docs/explainers/brain-simulation.md` (result in L-2026-12-16-k).
- Decisions: each bullet above is copied from the entry named before it.
- Flow: each link above opens the function it names at a509411.
