# GDAR-TP: the math as the code runs it

This is the one math document for the repo. It replaces `docs/MODEL.md` (2026-10-26), whose content is kept here in §1.2, §4.4,
§5.2, §6.8 and §7.4. Each section describes what the code does (last checked against commit 55a4708), with every symbol defined, and names the code
(`file: function`). Where an older document, log entry or slide says something different, the section says so under **Differs**.
Each section ends with its approval status (research-hub `rules/hub-math.md`), and §13 collects them. A change to anything here
goes through the method gate first. Code comments cite sections as `MATH §n`.

Written 2026-11-21 from the code, not from earlier descriptions. Checked again against the code and the run logs on 2026-12-03
(L-2026-12-03-a): §1.1, §3, §6.6, §8.6, §9.6, §10, §13 and §14 brought up to date. §15 is a proposal (L-2026-12-03-b); its model B
was coded on 2026-12-04, approved for synthetic checks only, and run on them the same day (§15.9, L-2026-12-04-b and -c).
Check 3 with a stability rule for B's vertices (§15.10, proposed in L-2026-12-07-c) was approved on 2026-12-10 and is coded in
`scripts/22_binless_check3.py` (L-2026-12-10-a). It ran the same day; results at the end of §15.10 (L-2026-12-10-b).
B on H 2021-11-12 (§15.11, proposed in L-2026-12-11-a) was approved on 2026-12-11 and is coded in `scripts/24_binless_ios.py`
(L-2026-12-11-b). It ran the same day; results at the end of §15.11 (L-2026-12-11-d).
The null (check 5), rewritten with the evoked wave in place of the kicks (§15.12, proposed in L-2026-12-13-a), was approved on
2026-12-14 and is coded in `scripts/25_null_scaled.py` and the `--null` option of `scripts/24_binless_ios.py` (L-2026-12-14-a).
§16, a brain-like simulation for the Arbor talk (proposed in L-2026-12-16-c), was approved on 2026-12-16 with its four
defaults (L-2026-12-16-e). Scripts 26 and 27 ran on 2026-12-16 (L-2026-12-16-f, L-2026-12-16-g) and were rerun the same day with plain least squares in §16.5 (L-2026-12-16-j); results at the end of §16.9.
§17, a cortex-like sheet whose four networks follow a reach trial (Aditya's redesign of §16 for the same talk), proposed in
L-2026-12-16-m and revised in L-2026-12-16-n, was approved on 2026-12-16 (L-2026-12-16-o). Script 28 ran the same day
(L-2026-12-16-p). Its fit (§17.6, proposed in L-2026-12-16-q) was approved on 2026-12-17 (L-2026-12-17-a).
Nothing in this document changes a method.

**Reading it.** The equations are LaTeX, which GitHub renders. `scripts/render_math.py` writes the same document as one HTML page
(`docs/MATH.html`, not tracked). The first part below, "The data and the optimization problem in one place", states the whole
default problem; the numbered sections give the details (equations rendered and the first part added 2026-12-03, L-2026-12-03-c).
When editing: a displayed equation goes in a ```` ```math ```` fence and an inline one between dollar signs. Where GitHub drops the
plain inline form (after a hyphen, inside italics, on some lines with several `_`), a backtick goes inside each dollar sign. Inside
math, write `\lt`, `\gt`, `\cr`, `\thinspace` and `\lbrace` in place of `<`, `>`, `\\`, `\,` and `\{`, which GitHub's Markdown pass changes.

## The data and the optimization problem in one place

This part states the whole problem as the code solves it by default (scripts 13, 14 and 18, since 2026-12-01). The numbered
sections after it give each step's code, its alternatives, what differs from older documents, and its approval. Their numbers are
unchanged, because code comments cite them as `MATH §n`. Written 2026-12-03 (L-2026-12-03-c) from those sections and the code.
Since 2026-12-07 the model is stated in convex form only (M2), at Aditya's request (L-2026-12-07-b). The free coordinates appear
only where the code computes in them: O2, §5 and §6.

### D. Data

**D1. Sessions.** Monkey H, IOS Reach task, no stimulation except on 2021-11-11. One segment per trial, −500 to +1500 ms around
target onset, sampled at 1 kHz, from the `noart` signal (µV) in `yazdanlab/iosreach/cache/segs/H_<date>.npz` (read only).

| session | trials $M$ | channels $N$ | edges $E$ | target times dropped | targets used | targets per bin |
|---|---|---|---|---|---|---|
| 2021-11-12 | 320 | 22 | 50 | 44 of 667 (step mask) | 166,332 | 4,167 to 11,586 |
| 2021-08-23 | 403 | 16 | 24 | 44 of 667 (step mask) | 202,940 | 3,512 to 16,081 |
| 2021-11-11, light off | 302 | 22 | 48 | 92 of 667 (light artefact windows) | 143,376 | 243 to 12,407 |
| 2021-11-11, light on | 307 | 22 | 48 | 92 of 667 (light artefact windows) | 145,470 | 228 to 12,132 |

Sources: `cache/13_run_default.log`, `cache/14_run_overlap1_mask.log`, `cache/13_vertices_H_2021-11-12_overlap1_mask.pkl`,
`out/36_rerun_compare.log`. Targets are counted in their own bin (D6), summed over trials. 08-23 and 11-11 are counted after the
bad-trial rule of 2026-12-22 (§1.1). The 11-12 row is from before it: the rule leaves 311 of the 320 trials, and the other columns
change when 11-12 is refitted.

**D2. Preprocessing** (§1.1). Channel 29 (B14) and trials with a movement time of 3000 ms or more are dropped. Since 2026-12-22 the
trials found by the bad-trial rule of §1.1 are dropped too. Each segment is
decimated by 3 (`scipy.signal.decimate`, zero phase), so $f_s = 1000/3$ Hz and sample $k = 0, \dots, T-1$ sits at
$t_k = -500 + 3k$ ms, with $T = 667$. Each trial's channel means over the whole segment are then subtracted:

```math
x_i(k) \leftarrow x_i(k) - \frac{1}{T}\sum_{k'=0}^{T-1} x_i(k'), \qquad x_i(k) \in \mathbb{R}^{N}\ (\mu\text{V}),\quad i = 1, \dots, M .
```

**D3. Events.** Per trial $i$: target onset at $t = 0$, go at $t^{\mathrm{go}}_i$ (`plan_ms`), touch at $t^{\mathrm{touch}}_i$ (go
plus `move_ms`), all in ms re target onset, and the reach direction $d_i$ (`angle` mod 360; 4 directions on 11-12).

**D4. Graph.** From the electrode positions $p_j$:

```math
A_{jl} = 1 \iff 0 \lt \lVert p_j - p_l \rVert \le 1.5, \qquad \mathcal{E} = \lbrace (j, l) : j \lt l,\ A_{jl} = 1 \rbrace, \qquad E = \lvert \mathcal{E} \rvert .
```

On 11-12 the nearest-neighbour spacing is 1.06 position units, so this joins electrodes that sit side by side or diagonally on the
grid (degree 3 to 7).

**D5. Regressors and targets.** With $K = 16$ lags (48 ms),

```math
z_i(k) = \begin{bmatrix} x_i(k) \cr x_i(k-1) \cr \vdots \cr x_i(k-K+1) \end{bmatrix} \in \mathbb{R}^{KN},
\qquad \text{target } x_i(k+1), \qquad k + 1 \ge K_0 = 33 .
```

Statistics are summed within a trial, never across a trial boundary. A target belongs to the bin of its own time $t_{k+1}$.

*Why.* This is the regression itself. GDAR and TP-GDAR both predict $x_i(k+1)$ from $z_i(k)$ and differ only in the operator. Lags
stop at the trial's edge, because joining one trial's end to the next trial's start would add $K$ false transitions at every
boundary (§1.2). $K_0$ removes no target from the default fit. Hold starts at −400 ms, so the first target in a phase is sample 34
(−398 ms), and no target in a phase comes before sample 33 (checked on 11-12, 2026-12-04).

**D6. Warped time and bins** (§2.3, §2.4). The four phases $q = 0, 1, 2, 3$ (hold, plan, move, post) have limits, in ms,

```math
[a_0, b_0) = [-400, 0), \quad [a_1, b_1) = [0, t^{\mathrm{go}}_i), \quad [a_2, b_2) = [t^{\mathrm{go}}_i, t^{\mathrm{touch}}_i), \quad [a_3, b_3) = [t^{\mathrm{touch}}_i, t^{\mathrm{touch}}_i + 500),
```

and only targets at $t \le 1400$ ms are used. A target at time $t \in [a_q, b_q)$ has warped time and own bin

```math
\tau = 4q + 4\thinspace \frac{t - a_q}{b_q - a_q} \in [0, 16), \qquad g(\tau) = \min\big(\lfloor \tau \rfloor,\ 4q + 3\big) \in \lbrace 0, \dots, P-1 \rbrace, \qquad P = 16 .
```

The bins are named "hold 1/4" to "post 4/4". Targets outside the four phases are not used.

*Why.* TP-GDAR writes the operator as $\Theta(p)$, and D6 defines $p$. The joint fit (O2) needs the targets grouped into bins to form
each bin's statistics (D11). Time is warped because go and touch times differ between trials. On 11-12, go falls 269 to 568 ms
after target onset and touch 658 to 1,214 ms (5th to 95th percentile of the 320 trials), so on the plain clock a bin at 400 to
500 ms holds planning on some trials and moving on others. In warped time, plan 2/4 is the second quarter of the plan phase on
every trial. In a fit without bins (§15, model B) the weights come from the data, and D6's bins only give the starting vertices.

**D7. Overlap weights** (§2.4, $\Delta = 1$). A target with warped time $\tau$ counts in bin $g$ with weight

```math
a_g(\tau) = \frac{\big\lvert [\tau - \tfrac12, \tau + \tfrac12] \cap [g, g+1) \big\rvert}{\big\lvert [\tau - \tfrac12, \tau + \tfrac12] \cap [0, 16) \big\rvert}, \qquad a_g(\tau) \ge 0, \qquad \sum_{g} a_g(\tau) = 1 .
```

These are the weights of linear interpolation between the bin centres $g + \tfrac12$, constant on $[0, \tfrac12)$ and
$[15\tfrac12, 16)$ (checked numerically, §15.2). They are used to fit; scoring uses the own bin $g(\tau)$.

*Why.* A choice, not a requirement (approved 2026-11-23, the default since 2026-12-01, §2.4). Each bin also fits on the nearer half
of each neighbouring bin, with weights that fall linearly from ½ at the shared edge to 0 at the neighbour's centre, so a target near
a bin edge counts in both bins it borders. It did not change prediction. On 11-12 (rank 3, evoked left in, steps masked) the gain
was +0.2252 with hard bins and +0.2242 with $\Delta = 1$. It changed the vertices (steps not masked). With hard bins one vertex had
spectral radius 0.997 and carried plan 1/4 and late post. With any overlap that vertex went away, and the largest radius was 0.975
to 0.980 (RESULTS.md, 2026-11-23).

**D8. Mask** (§1.1). Target $x_i(k+1)$ is dropped when its own time or the time of any of its $K$ lags falls in a step window:

```math
t_{k+1-j} \in [-3, 15) \cup [897, 915)\ \text{ms for some } j \in \lbrace 0, \dots, K \rbrace .
```

On 11-11 the light artefact windows $[-20, 60) \cup [860, 960)$ ms are used the same way; they contain the step windows. A dropped
target has weight 0 in every bin.

*Why.* `noart` has jumps at 0, 10, 900 and 910 ms after target onset that the raw LFP does not have (script 12c, on 11-12 and
08-23), so they come from the processing that made `noart`. A jump cannot be predicted from the 48 ms before it, so a fit without
the mask would treat it as network dynamics. On 11-12 the mask drops 14,080 of the 180,412 targets in the four phases. The jumps
at 0 and 10 ms touch hold 4/4 and plan 1/4 only; those at 900 and 910 ms touch move 2/4 to post 4/4, mostly post 1/4 and 2/4
(checked 2026-12-04). The mask increased the rank 3 gain from +0.2222 to +0.2252, on fewer scored targets, and script 18's 30 ms
window from +0.1669 to +0.2027 (RESULTS.md, 2026-11-23). Every model needs it. In §15's model B an unmasked jump at 0 ms would
probably be absorbed by the target-onset kick.

**D9. Targets used and folds** (§8.3). $\mathcal{T}$ is the set of pairs $(i, k)$ whose target $x_i(k+1)$ lies in one of the four
phases and is not masked. The trials are split into $F = 5$ folds: within each reach direction a random permutation (seed 0),
assigned to the folds in turn. Fold $f$ tests on its own trials and trains on the rest, $\mathcal{T}_{-f}$.

**D10. Two versions of the data** (§3). "Evoked left in" uses $x$ as above. "Evoked removed" subtracts a ridge fit of event-locked
kernels (target, go and touch, per reach direction, one value per 3 ms sample since 2026-12-21; 9 ms bins before), fitted on the
training trials of each fold (on all trials for the full-data fits): $x \leftarrow x - Z\beta$.

**D11. Sufficient statistics** (§0, §2.4). For bin $g$, over the training targets,

```math
G_g = \sum_{(i,k)} a_g(\tau_{ik})\thinspace z_i(k) z_i(k)^\top, \qquad
C_g = \sum_{(i,k)} a_g(\tau_{ik})\thinspace z_i(k) x_i(k+1)^\top, \qquad
S_g = \sum_{(i,k)} a_g(\tau_{ik})\thinspace x_i(k+1) x_i(k+1)^\top, \qquad
n_g = \sum_{(i,k)} a_g(\tau_{ik}),
```

with $\tau_{ik}$ the warped time of target $x_i(k+1)$. Scoring uses the same sums with $a_g(\tau_{ik})$ replaced by
$\mathbb{1}[g = g(\tau_{ik})]$. Pooled sums ($G = \sum_g G_g$, and so on) are the same either way, since $\sum_g a_g = 1$.

### M. Model

**M1. One operator, GDAR** (§4.1). Felix Schwock's model class:

```math
x(k+1) = \Theta\thinspace z(k) + e(k), \qquad e(k) \sim \mathcal{N}(0, \Sigma)\ \text{independent}, \qquad
\Theta = [A_1\ A_2\ \cdots\ A_K] \in \mathbb{R}^{N \times KN},
```

so $\Theta z(k) = \sum_{m=1}^{K} A_m x(k-m+1)$. Every $A_m$ is symmetric and is zero off the graph and its diagonal:
$`(A_m)_{jl} = 0`$ unless $`j = l`$ or $`A_{jl} = 1`$. One number per node and one per edge, per lag:

```math
\mathrm{vec}\thinspace \Theta = R\thinspace \varphi, \qquad \varphi \in \mathbb{R}^{n_\varphi}, \qquad n_\varphi = K(N + E) \quad (1{,}152 \text{ on 11-12}).
```

**M2. TP-GDAR in convex form** (§9.6). One operator per bin, a convex mix of $V = r + 1$ vertex systems:

```math
\Theta_g = \sum_{v=1}^{V} \lambda_{gv}\thinspace \Theta(\psi_v), \qquad
\lambda_g \in \Delta_V = \Big\lbrace \lambda \in \mathbb{R}^{V} : \lambda_v \ge 0,\ \sum_{v} \lambda_v = 1 \Big\rbrace, \qquad g = 0, \dots, P-1 .
```

A target in bin $g$ follows $x(k+1) = \Theta_g z(k) + e(k)$. Each vertex $\Theta(\psi_v)$, with $\psi_v \in \mathbb{R}^{n_\varphi}$, is a
lag-$`K`$ graph system of class M1, and the bin operators lie in the $r$-dimensional simplex of the vertices. The scripts use
$V = 3$ and $V = 4$ ($r = 2$ and 3). The weights $\lambda$ are the only weights reported, plotted or passed to control.

### O. The optimization problems, in the order the code solves them

**O1. GDAR, generalised least squares** (§4.2, §4.3). For a fixed $\Sigma$, over the training targets,

```math
L(\varphi; \Sigma) = \sum_{(i,k)} \big\lVert x_i(k+1) - \Theta(\varphi)\thinspace z_i(k) \big\rVert^2_{\Sigma^{-1}}
= \varphi^\top H \varphi - 2\thinspace \varphi^\top h + \mathrm{tr}\big(\Sigma^{-1} S\big),
\qquad H = R^\top (G \otimes \Sigma^{-1}) R, \qquad h = R^\top \mathrm{vec}\big(\Sigma^{-1} C^\top\big),
```

with $\lVert e \rVert^2_{\Sigma^{-1}} = e^\top \Sigma^{-1} e$. Three steps:

```math
\hat\varphi_{\mathrm{OLS}} = \arg\min_{\varphi} L(\varphi; I), \qquad
\hat\Sigma = \frac{1}{n}\thinspace S\big(\Theta(\hat\varphi_{\mathrm{OLS}})\big), \qquad
\hat\varphi_{\mathrm{GDAR}} = \arg\min_{\varphi} L(\varphi; \hat\Sigma),
```

where $S(\Theta) = S - \Theta C - C^\top \Theta^\top + \Theta G \Theta^\top$ is the residual outer-product sum and $n = \sum_g n_g$
the number of training targets. Each minimiser solves $H\varphi = h$ (Cholesky, with a jitter of $10^{-10}$ times the mean diagonal
of $H$; no ridge). $\hat\Sigma$ stays fixed as the metric of every fit below.

**O2. The joint TP fit** (§5.1, §6). The code finds the bin operators first in free coordinates, $\Theta_g = \Theta(W_g \Phi)$,
with $W \in \mathbb{R}^{P \times r}$ ($W_g$ its $g$-th row) and $\Phi = [\varphi_1^\top; \dots; \varphi_r^\top] \in \mathbb{R}^{r \times n_\varphi}$.
They are coordinates for the computation, not a second model: $W$ are not convex weights, and O3 writes the fitted operators
exactly in the convex form of M2. O2 fits a subset of M2. Its operators lie in an $r$-dimensional linear subspace, which contains
the zero operator, while the $r + 1$ vertices of M2 can span any $r$-dimensional affine set. The convex form fitted directly (O6,
and model B of §15) has no such restriction. The problem:

```math
\min_{W \in \mathbb{R}^{P \times r},\ \Phi \in \mathbb{R}^{r \times n_\varphi}} \quad
J(W, \Phi) = \sum_{g=0}^{P-1}\ \sum_{(i,k)} a_g(\tau_{ik}) \big\lVert x_i(k+1) - \Theta(W_g \Phi)\thinspace z_i(k) \big\rVert^2_{\hat\Sigma^{-1}} .
```

There are no constraints. In the statistics of D11,

```math
J(W, \Phi) = \sum_{g} \Big[ (W_g \Phi)\thinspace H_g\thinspace (W_g \Phi)^\top - 2\thinspace (W_g \Phi)\thinspace h_g \Big] + \text{const},
\qquad H_g = R^\top (G_g \otimes \hat\Sigma^{-1}) R, \qquad h_g = R^\top \mathrm{vec}\big(\hat\Sigma^{-1} C_g^\top\big).
```

Since each bin's loss is $\lVert \varphi - \hat\varphi_g \rVert^2_{H_g} + \text{const}$ with $\hat\varphi_g = H_g^{-1} h_g$ the bin's
own fit, the joint fit is the rank-$`r`$ approximation of the 16 separate fits, each bin in its own data metric. $J$ is not jointly
convex, but it is quadratic in $W$ for fixed $\Phi$ and in $\Phi$ for fixed $W$:

```math
\text{W-step, each } g: \quad \big(\Phi H_g \Phi^\top\big)\thinspace W_g^\top = \Phi\thinspace h_g ;
\qquad
\Phi\text{-step:} \quad \Big(\sum_g W_g^\top W_g \otimes H_g\Big) \begin{bmatrix} \varphi_1 \cr \vdots \cr \varphi_r \end{bmatrix} = \sum_g W_g^\top \otimes h_g .
```

Both are exact block minimisers, so $J$ never increases. The family $W\Phi$ is unchanged by $W \mapsto WM$,
$\Phi \mapsto M^{-1}\Phi$; after every sweep each column of $W$ is scaled to unit root mean square. Start: the pooled operator with
weight 1 in every bin plus the leading per-bin deviations (§6.5). Stop: $\lvert J_{s-1} - J_s \rvert \le 10^{-7} \lvert J_s \rvert$, or
40 sweeps (25 in the fold fits).

With $\Delta = 1$ each target enters the terms of two bins, but it is scored with its own bin's operator, so $J$ is not the
likelihood of the scored model (§15.1).

**O3. Vertices of the convex form** (§9.6). Given the fitted $(W, \Phi)$, nothing more is fitted; the fitted operators are written
exactly in the convex form of M2, on $r + 1$ vertices that form a regular simplex.

*Step 1.* Coordinates in which distance is the difference in prediction per sample:
$y_g = W_g L$ with $L L^\top = \Phi \bar H \Phi^\top$ and $\bar H = \frac{1}{n}\sum_g H_g$, then centred and turned onto
their principal axes, $\tilde y_g = (y_g - \bar y)\thinspace U$.

*Step 2.* For a rotation $\mathcal{R}$ of $\mathbb{R}^r$ and the outward unit facet normals $\nu_1, \dots, \nu_{r+1}$ of a reference
regular simplex ($\sum_u \nu_u = 0$), facet $u$ has normal $n_u$, reach $m_u$ (how far the bins extend along $n_u$), and the
simplex has centre-to-facet distance $h^\star$ and centre $c$:

```math
n_u = \mathcal{R}\thinspace \nu_u, \qquad m_u = \max_g\thinspace n_u^\top \tilde y_g, \qquad h^\star(\mathcal{R}) = \frac{1}{r+1} \sum_{u} m_u, \qquad n_u^\top c = m_u - h^\star \quad (u = 1, \dots, r+1).
```

*Step 3.* The tight simplex of that rotation (every facet touches a bin) has vertex $v$ opposite facet $v$, with vertices and weights

```math
\alpha_v = c - r\thinspace h^\star\thinspace n_v, \qquad
\lambda_{gv} = \frac{h^\star - n_v^\top (\tilde y_g - c)}{(r + 1)\thinspace h^\star}, \qquad
\psi_v^\top = \big(\alpha_v U^\top + \bar y\big) L^{-1} \Phi ,
```

so $\lambda_g \in \Delta_{r+1}$ and $\sum_v \lambda_{gv} \psi_v = W_g \Phi$ in every bin. A tightness above 1 inflates the
simplex about $c$ (§9.6); the default is the tight one.

*Step 4.* The rotation (approved 2026-11-22): over a finite candidate set $\mathcal{C}$ (at $r = 2$ every 0.1° of the 120° period;
at $r = 3$, 2,000 random rotations, seed 0; plus the rotation of smallest $h^\star$),

```math
\mathcal{R}^\ast = \arg\min_{\mathcal{R} \in \mathcal{C}}\ h^\star(\mathcal{R})
\quad \text{subject to} \quad \max_v \rho\big(\Theta(\psi_v(\mathcal{R}))\big) \lt 1 ,
```

with $\rho(\Theta)$ the spectral radius of the companion matrix of $\Theta$ (§11.1). If no candidate meets the constraint,
$\mathcal{R}^\ast = \arg\min_{\mathcal{R} \in \mathcal{C}} \max_v \rho\big(\Theta(\psi_v(\mathcal{R}))\big)$, and
the fit is flagged.

**O4. Held-out score** (§8). For each fold $f$, O1 to O3 (and the evoked kernels of D10) are fitted on the training trials only.
Each test target is predicted with its own bin's operator $\Theta_{g(\tau)}$:

```math
\ell = -\frac{1}{2} \sum_{(i,k)\ \text{test}} \Big[ \big\lVert x_i(k+1) - \Theta_{g(\tau_{ik})}\thinspace z_i(k) \big\rVert^2_{\Sigma_{\mathrm s}^{-1}} + N \log 2\pi + \log\det \Sigma_{\mathrm s} \Big],
\qquad
\Sigma_{\mathrm s} = 0.99\thinspace \hat S + 0.01 \mathrm{diag}(\hat S),
```

with $\hat S$ the model's own training residual covariance, each training target under its own bin's operator. The gain is
$(\ell_{\text{model}} - \ell_{\text{GDAR}})$ divided by the number of test targets, in nats per target summed over channels, pooled
over the 5 folds, with the fold standard error.

**O5. Single-trial weights** (§10, script 18). With a fold's vertices and its $\hat\Sigma$ fixed, on every trial and target index $k$,

```math
\hat\lambda_i(k) = \arg\min_{\lambda \in \Delta_V}\ \sum_{k' \in \omega(k)} \Big\lVert x_i(k'+1) - \sum_{v} \lambda_v\thinspace \Theta(\psi_v)\thinspace z_i(k') \Big\rVert^2_{\hat\Sigma^{-1}},
```

where $\omega(k)$ holds the $w \in \lbrace 10, 20, 40 \rbrace$ targets before $k$ (for prediction) or centred on $k$ (for timing and
agreement). It is a quadratic program on the simplex, solved exactly by enumerating its faces.

**O6. Vertex form fitted directly** (§9.5, script 19; approved 2026-11-21, not the default):

```math
\min_{\lambda_0, \dots, \lambda_{P-1},\ \psi_1, \dots, \psi_V} \quad \sum_g L_g\Big(\sum_v \lambda_{gv} \psi_v\Big) + \mu\thinspace n \sum_v \lVert \psi_v - \bar\psi \rVert^2_{\bar H}
\qquad \text{subject to} \quad \lambda_g \in \Delta_V ,
```

with $L_g$ bin $g$'s loss, $\bar\psi$ the mean vertex and $\mu \ge 0$ chosen on held-out data inside the training folds.

**O7. Proposed** (§15): the clock without bins (model A) and weights read from the data with event kicks (model B). B is coded
and approved for synthetic checks only (2026-12-04, §15.9); A and B on the recordings are not approved.

### S. The choices in the default fit and their status

| choice | default | § | status (§13) |
|---|---|---|---|
| preprocessing and graph | D2 to D4 | 1.1 | preprocessing approved 2026-12-21; the graph threshold (D4) was not asked |
| step mask | D8 | 1.1 | approved 2026-11-23; default 2026-12-01 |
| bad-trial rule | D2 | 1.1 | approved 2026-12-22; 08-23 and 11-11 refitted with it, 11-12 not yet |
| 16 warped bins | D6 | 2.3 | approved 2026-12-21 |
| overlap | $\Delta = 1$ | 2.4 | approved 2026-11-23; default 2026-12-01 |
| evoked kernels | D10 | 3 | approved 2026-12-21 with 3 ms bins; 08-23 and 11-11 refitted, 11-12 and both nulls still from 9 ms bins |
| model class and GLS estimator | M1, O1 | 4 | approved 2026-12-21 (4.1 to 4.3) |
| TP model and joint fit (free coordinates) | M2, O2 | 5, 6 | joint fit approved 2026-12-21; Φ-step numerics 2026-11-05 |
| lags | $K = 16$ | 8.4 | approved 2026-12-21 (the top of the grid tried) |
| rank | $r = 2, 3$ | 5 | set by hand; not in the register |
| scoring: likelihood, 1% shrink, 5 folds | O4 | 8 | approved 2026-12-21 (8.1 to 8.3) |
| convex form on $r + 1$ vertices | M2, O3 | 9.6 | approved 2026-11-22 |
| rotation rule | O3 item 4 | 9.6 | approved 2026-11-22 |
| single-trial weights | O5 | 10 | approved 2026-11-05 |

## 0. Notation and conventions

| symbol | meaning |
|---|---|
| $N$, $E$ | channels, graph edges (undirected, $i \lt j$) |
| $K$ | state lags; lag $k$ is $3k$ ms at 333.33 Hz |
| $Q$, $M$ | input lags, inputs (OS-Pulse only; the IOS Reach work has no input) |
| $g = 1..P$ | grid points (bins) of the scheduling variable $p$ |
| $r$ | TP rank |
| $x(t) \in \mathbb{R}^{N}$ | channel vector at sample $t$ |
| $z(t) = [x(t); x(t-1); \ldots; x(t-K+1)] \in \mathbb{R}^{KN}$ | regressor; with input, $[\ldots; u(t); \ldots; u(t-Q+1)]$ is appended |
| $\Theta \in \mathbb{R}^{N\times KN}$ | one-step operator, $\Theta = [A_1 \ldots A_K]$; $A_k$ multiplies $x(t-k+1)$ |
| $\Sigma \in \mathbb{R}^{N\times N}$ | noise covariance |

Model at one operating point: $x(t+1) = \Theta z(t) + e(t)$, $e(t) \sim \mathcal{N}(0, \Sigma)$. **Input timing:** $u(t)$ drives $x(t+1)$, in every simulator
and fitter.

**Sufficient statistics,** summed within a trial (never across a trial boundary) and per bin. A sample belongs to the bin of its
target $x(t+1)$:

```math
\begin{aligned}
G &= \sum_t z(t) z(t)^\top & C &= \sum_t z(t) x(t+1)^\top \cr 
S_{yy} &= \sum_t x(t+1) x(t+1)^\top & n &= \text{number of targets}
\end{aligned}
```

Code names: `Gzz`, `Gzy` (= $C$, shape $KN \times N$), `Syy`, `n`. The residual outer-product sum of an operator $\Theta$ is
$S(\Theta) = S_{yy} - \Theta C - C^\top \Theta^\top + \Theta G \Theta^\top$ (`tpgdar.py: resid_cov_sum`).

**First target.** Targets start at sample index $K_0$ so that every $K \le K_0$ sees the same samples: $K_0 = 16$ in script 12
(`max(KS)`), $K_0 = 33$ in scripts 12b, 12d, 13, 14 and 18 (`12b: fold_stats`). The two sample sets differ, so script 12's tables
and script 13's are not comparable.

## 1. Data and preprocessing

### 1.1 IOS Reach (scripts 12 to 18)

- **Source:** `yazdanlab/iosreach/cache/segs/H_<date>.npz`, key `noart` (µV), one segment per trial from −500 to +1500 ms re
  target onset at 1 kHz (2000 samples). Read only.
- **Days:** H 2021-11-12 and H 2021-08-23 (no stimulation); H 2021-11-11 (stimulation day, lit and unlit trials fitted
  separately). Trial and channel counts are in `RESULTS.md`.
- **Exclusions:** channel 29 (B14) dropped (`BAD`); trials with movement time ≥ 3000 ms dropped; since 2026-12-22, trials found by
  the bad-trial rule at the end of this section dropped.
- **Decimation:** by 3 with `scipy.signal.decimate(..., zero_phase=True)` (default IIR filter), giving 333.33 Hz.
- **Centring:** each trial's channel means over the whole 2 s segment are subtracted. No other scaling (data stay in µV).
- **Event times:** go = `plan_ms`, touch = go + `move_ms`, both re target onset. Reach direction = `angle` mod 360.
- **Graph:** electrode positions from Felix's `32ch_mmad` file; channels $i$, $j$ share an edge if $0 \lt \lVert \text{pos}_i - \text{pos}_j \rVert \le 1.5$
  position units (`GRAPH_TH`).
- **Stimulation day (script 14):** a target is dropped, on lit and unlit trials alike, if it or any of its $K$ lags falls in
  −20..60 ms or 860..960 ms re target (`ART`, `artefact_targets`).
- **Step mask (scripts 13, 14 and 18; on by default since 2026-12-01, `--no-mask` turns it off):** `noart` has steps at 0→1,
  10→11, 900→901 and 910→911 ms re target that raw `lfp` doesn't (script 12c found them at the same times on 11-12 and 08-23).
  Every target whose sample or any of its $K$ lags falls in −3..15 or 897..915 ms is dropped, as in script 12c: 44 of 667 target
  times on 11-12 (−2 to 61 and 898 to 961 ms). With overlapping bins (§2.4) a dropped target has weight 0 in every bin. On the
  stimulation day these windows lie inside the light artefact windows above. In script 18 the dropped targets also leave the
  weight windows (§10); a window with none left gets no estimate, and a target whose causal window has none is scored in no row.
  Approved by Aditya 2026-11-23, "Approve" (gate block "add scripts/20_null_evoked.py ...; keep the step mask (a) and the --null
  options already added to scripts 13 and 18"); made the default by Aditya 2026-12-01 (§2.4). Scripts 12, 12b, 12d and 19 keep
  the steps in.

**Bad-trial rule (every fit and score, since 2026-12-22).** A trial is dropped when one channel follows its graph neighbours far less
closely than that channel usually does. With $`\Delta x_{n,i}(t) = x_{n,i}(t+1) - x_{n,i}(t)`$ the change of channel $i$ from one
sample to the next in trial $n$ (µV, after the centring), $`\mathcal{N}_i`$ its neighbours in the graph above, and $U$ the changes used:

```math
\begin{aligned}
\overline{\Delta x}_{n,i}(t) &= \frac{1}{|\mathcal{N}_i|} \sum_{j \in \mathcal{N}_i} \Delta x_{n,j}(t) \cr
c_{n,i} &= \frac{\sum_{t \in U} \Delta x_{n,i}(t)\ \overline{\Delta x}_{n,i}(t)}{\sqrt{\sum_{t \in U} \Delta x_{n,i}(t)^2\ \sum_{t \in U} \overline{\Delta x}_{n,i}(t)^2}} \cr
r_{n,i} &= \frac{\mathrm{atanh}(c_{n,i}) - m_i}{s_i}, \qquad m_i = \mathrm{median}_n\ \mathrm{atanh}(c_{n,i}), \qquad s_i = 1.4826\ \mathrm{median}_n\ |\mathrm{atanh}(c_{n,i}) - m_i|
\end{aligned}
```

Trial $n$ is dropped from every fit and score of its run if $`\min_i r_{n,i} \lt -4`$.

- **Changes used.** $U$ leaves out every change that touches a sample in the step windows (every run) or in the light artefact
  windows (both 11-11 runs). It holds 652 of 666 changes on 11-12 and 08-23, and 604 on 11-11, with or without `--no-mask`.
- **Medians** are over all trials of the run, before any is dropped. A channel with no neighbour is not tested (there is none in the
  four runs). The loader stops with an error if a tested channel's match is undefined in a trial, for example on a flat channel.
- **The cut** is the smallest whole number $k$ with $`N\thinspace\Phi(-k) \lt 1`$, where $N$ = 26,924 channel-trials in the four runs and $\Phi$
  is the standard normal CDF: 0.85 at 4, 36.3 at 3. It stays at 4 for these runs.
- **Chance.** The 0.85 takes $r$ as normal with $m_i$ and $s_i$ known. With both estimated from the run's own trials, as the rule does,
  a simulation of clean normal data gives 1.46 channel-trials below −4 in the four runs (SE 0.03). One or two of the dropped trials
  may therefore be clean.
- **Dropped:** 11 of 1,334 trials. On 11-12, 9 of 320 (numbers 13, 17, 23, 28, 33, 34, 38, 40 and 41; lowest $r$ on channel 24 in 8
  and on channel 21 in 1); on 08-23, 1 of 404 (452, channel 2); on 11-11, 1 of 303 unlit (478, channel 25) and 0 of 307 lit.
- **Folds** are drawn on the trials that remain, so other trials can change fold too.
- **Limit.** Each channel is compared with its own median, so the rule cannot find a channel that is off in every trial (§14, item 14).
- **Kept on all trials** (`drop_bad=False`): the synthetic sets of scripts 21 and 22, and the checks, cards and slides already
  reported (scripts 23, 32, 33, 34 and the finished card and deck figures).

Approved by Aditya 2026-12-22, "Approve" (gate block "drop a trial from every fit and score when one channel follows its graph
neighbours far less closely than that channel usually does (a new exclusion in MATH §1.1)", L-2026-12-22-b; coded in
L-2026-12-22-c). Numbers: `out/34_bad_trials.log`. Picture card: `docs/method-cards/L-2026-12-22-c.png`. Results on these runs from
before 2026-12-22, here and in `RESULTS.md`, are from all trials.

Code: `scripts/12_tp_vs_gdar_ios.py: load, drop_bad_trials`, `scripts/14_tp_vertices_days.py: load, artefact_targets`,
`scripts/13_tp_vertices_ios.py: step_mask`, `gdar_tp/bad_trials.py: bad_trials` (tests in `tests/test_bad_trials.py`).

**Differs:** none from the code. On 11-11 the artefact drop leaves plan 1/4 (§2.3) with 243 unlit and 228 lit targets, against
5,698 to 12,407 (unlit) and 6,227 to 12,132 (lit) in the other bins; with $\Delta = 1$ (§2.4) its weighted count, its own samples plus
the shares it borrows from its neighbours, is 1,226 and 1,266. On 08-23 the step mask leaves plan 1/4 with 3,512 targets
(`cache/14_run_overlap1_mask.log`, rerun 2026-12-22).

**Status:** exclusions, decimation and centring approved by Aditya 2026-12-21, "Approve" (number 1 of
`docs/APPROVALS_PAPER_2026-12-19.md`, L-2026-12-21-a). The graph threshold was not on that page. The step mask and the bad-trial rule
have their own approvals (above).

### 1.2 OS-Pulse rules (scripts 10 and 11)

Kept from `MODEL.md` §5. Each changes the fitted operator if broken.

| rule | why |
|---|---|
| Accumulate $G$, $C$ per trial; never concatenate trials into one series | concatenation adds $K$ false transitions per boundary |
| Don't z-score per condition; scale every condition by one per-channel std from training data | per-condition scaling turns $A$ into $D_g^{-1} A D_g$, a false $p$-dependence |
| Mean-centre per segment (or include an intercept column) | the linear model describes deviations from the operating point |
| Stimulation window 1.0 to 2.0 s | the response locked to the stimulation frequency is present only in 1.0 to 2.0 s; the export README's 1 to 6 s is wrong |
| $u(t) \to x(t+1)$ | a one-sample shift makes the fitted $B$ absorb nothing |

Script 09 broke rules 1, 2 and 4 and is superseded by script 11.

**Status:** not yet approved (written 2026-10-26, before the gate).

## 2. The scheduling variable $p$

Labels are per target sample; −1 means the sample is not used. Times $t$ are in ms re target onset.

### 2.1 Four task phases (script 12, grid `phase`)

```math
\begin{aligned}
&\text{hold} & -400 &\le t \lt 0 \cr 
&\text{plan} & 0 &\le t \lt \text{go} \cr 
&\text{move} & \text{go} &\le t \lt \text{touch} \cr 
&\text{post} & \text{touch} &\le t \lt \text{touch} + 500, \quad \text{and } t \le 1400
\end{aligned}
```

$p_{\text{grid}} = (0, 1, 2, 3)$. Categorical: no interpolation between phases.

### 2.2 Twelve go-locked bins (script 12, grid `time`)

Bin $b = \lfloor (t - \text{go})/100 \rfloor + 4$ for $-400 \le t - \text{go} \lt 800$ and $-400 \le t \le 1400$, so $b = 0..11$. $p_{\text{grid}}$ = bin centres, −350 to +750 ms
re go. Ordered: used for leave-one-bin-out (§8.6), with linear interpolation of the weights between bins (`SymTP.theta_at`).

### 2.3 Sixteen warped bins (script 13, `warped_labels`; also 12c, 12d, 14, 18)

Each phase interval $[a, b)$ of §2.1 is cut into 4 equal fractions of its own duration on that trial:
$q = \min\big(\lfloor 4 (t - a)/(b - a) \rfloor, 3\big)$, $\text{label} = 4 \cdot \text{phase} + q$, for $t \le 1400$. For post, $b = \text{touch} + 500$ even when samples past 1400 ms
are cut, so late-touch trials have a short or empty post 4/4. $p_{\text{grid}} = (0, \ldots, 15)$, named "hold 1/4" to "post 4/4".

**Status:** approved by Aditya 2026-12-21, "Approve" (number 2 of `docs/APPROVALS_PAPER_2026-12-19.md`, L-2026-12-21-a). §2.1 and
§2.2 are not yet approved.

### 2.4 Overlapping bins (scripts 13, 14 and 18, `--overlap Δ`, default $\Delta = 1$ since 2026-12-01; `gdar_tp/bins.py`)

Each bin's bowl (§6.1) draws on part of its neighbours' samples, across target, go and touch, so the bin after an event also has
to predict the end of the phase before it. Warped time of a target sample at time $t$ in phase $k = 0..3$ with the limits $[a, b)$ of
§2.1:

```math
\tau(t) = 4k + \frac{4(t - a)}{b - a} \in [0, 16), \qquad \text{its §2.3 bin} = \min(\lfloor \tau \rfloor, 4k + 3)
```

Weight of the sample in bin $g = 0..15$, for a width $\Delta \gt 0$ measured in bins:

```math
a_g(\tau) = \frac{\lvert [\tau - \Delta/2, \tau + \Delta/2] \cap [g, g + 1) \rvert}{\lvert [\tau - \Delta/2, \tau + \Delta/2] \cap [0, 16) \rvert}, \qquad \sum_g a_g(\tau) = 1
```

$\Delta = 0$ is §2.3: weight 1 in the sample's own bin. Bin $g$ draws on samples up to $\Delta/2$ bins into each neighbour. At $\Delta = 1$ a sample $d$
bins from its own bin's centre ($0 \le d \le \tfrac{1}{2}$) counts $1 - d$ in its own bin and $d$ in the nearer neighbour, so a sample on a bin edge
counts ½ in each. At $\Delta = 2$ bin $g$ draws on all of bins $g - 1$ and $g + 1$. At the two ends of the axis the window is clipped, so hold
1/4 and post 4/4 borrow from one side only. Because the weights split, each sample counts once over all bins.

The bowls take each sample's terms with these weights:

```math
\begin{aligned}
G_g &= \sum_s a_g(\tau_s) z(s) z(s)^\top & C_g &= \sum_s a_g(\tau_s) z(s) x(s+1)^\top \cr 
S_{yy,g} &= \sum_s a_g(\tau_s) x(s+1) x(s+1)^\top & n_g &= \sum_s a_g(\tau_s)
\end{aligned}
```

and $H_g$, $h_g$ follow by §4.2. The joint fit (§6), the separate per-bin fits (§7.1) and the hull (§9.6) run unchanged on these
bowls. The pooled statistics don't change, since the weights sum to 1, so GDAR and $\hat\Sigma$ are the same as at $\Delta = 0$.

Scoring doesn't change (§8): a held-out sample is predicted with the operator of its own §2.3 bin, and each model's scoring $\Sigma$ comes
from the training samples' residuals under their own bins' operators. Script 18's clock weights are the own bin's $\lambda_g$. So $\Delta = 0$
gives the earlier results exactly (`bins.overlap_weights` returns the §2.3 one-hot weights, and the scripts then use the hard
statistics).

Runs: $\Delta = 0, 0.5, 1, 2$ on H 2021-11-12, evoked left in and removed (RESULTS.md, 2026-11-23).

**Default (2026-12-01):** $\Delta = 1$ with the step mask of §1.1, in scripts 13, 14 and 18. `--overlap 0 --no-mask` gives the hard bins
of §2.3 with the steps left in, the fit used before; its caches carry no suffix, the default's end in `_overlap1_mask`. Reasons
given in the gate block, all from 11-12: held-out gain about the same (rank 3, evoked left in, +0.2242 against +0.2222), every
vertex's spectral radius 0.985 or less (0.997 before), lowest fold-to-full vertex match 0.91 and 0.98 (left in, removed) against
0.70 and 0.92.

**Status:** approved by Aditya 2026-11-23, "Approve" (gate block "fit each bin's operator on its own samples plus part of its left
and right neighbours' (crossing target, go and touch), with borrowed samples' weight split; predict each sample with its own bin's
operator"). Default $\Delta = 1$ with the step mask approved by Aditya 2026-12-01, "ok lets finalize the method, dont do the ppt anymore"
(gate block "make 1-bin overlapping bins plus the step mask the default fit in scripts 13, 18 and 14").

## 3. Evoked kernels (the "evoked removed" variant)

The task-evoked response is an input the model doesn't have, and a state-dependent operator can absorb it. The "evoked removed"
variant subtracts a linear fit of event-locked kernels first.

**Design** (`evoked_design`). For event $e \in \lbrace \text{target onset } (t = 0), \text{go}, \text{touch} \rbrace$, window $[\text{lo}_e, \text{hi}_e)$ = [−500, 1500), [−300, 800),
[−400, 600) ms, and bins of $\Delta$ ms: a sample at time $t$ of a trial with direction $d$ and event time $t_e$ gets a 1 in column
$(e, d, \lfloor (t - t_e - \text{lo}_e)/\Delta \rfloor)$ when that bin index lies in $0..\lfloor (\text{hi}_e - \text{lo}_e)/\Delta \rfloor - 1$. $Z$ is sparse, $(\text{trials} \times \text{samples}) \times \text{columns}$.
$\Delta = 3$ ms, the sampling step, since 2026-12-21 (`EVOKED_BIN_MS` in script 12): one kernel value per sample, 666, 366 and 333
values per event and 1,365 per reach direction; 5,460 per channel on 11-12, which has 4 reach directions. Before, $\Delta = 9$ ms:
455 values per reach direction, 1,820 per channel (`out/31_approval_numbers.log`, part 4).

**Fit** (`remove_evoked`), on training trials only, every channel at once:

```math
\begin{aligned}
\beta &= (Z_{\text{tr}}^\top Z_{\text{tr}} + \lambda d I)^{-1} Z_{\text{tr}}^\top Y_{\text{tr}}, \cr 
d &= \text{median of the positive diagonal entries of } Z_{\text{tr}}^\top Z_{\text{tr}}, \qquad \lambda = 10^{-2} \cr 
X_{\text{removed}} &= X - Z \beta \quad \text{(applied to training and test trials)}
\end{aligned}
```

Held-out scores refit $\beta$ on the training trials of each fold (scripts 12, 12b, 12c, 12d, 13 and 14 folds, 18). Full-data fits use all
trials: script 12's interpretation operators and split-half check, and the vertex fits of scripts 13 and 14. The kernels sit at
each trial's own go and touch, so the removed data carry those event times (why script 18 skips its timing test for this variant).

**Status:** approved by Aditya 2026-12-21, "Approve", with $\Delta = 3$ ms (number 3 of `docs/APPROVALS_PAPER_2026-12-19.md`; gate
block "fit the evoked-response kernels with one value per 3 ms sample in place of one per 9 ms (MATH §3), check it first, then rerun
every result that uses them", in L-2026-12-19-c; L-2026-12-21-a). The design followed `iosreach lti_stim` until then.

**Why the bin changed (L-2026-12-19-c).** A 9 ms bin covers three samples, so the subtracted wave $Z \beta$ was constant for three
samples and then jumped. GDAR predicts one sample ahead and cannot predict a jump. On 11-12 GDAR's held-out log-likelihood was
−41.639 nats per sample with the evoked response left in and −45.642 with it removed (`cache/12b_run_9ms.log`, $K = 16$), and the
removal left a gain on data whose network is fixed (§8.7). With $\Delta = 3$ ms the wave has no steps inside a window; small jumps
remain where a window begins or ends. The checks set before any rerun, and their results, are in "The 3 ms checks" below. 08-23 and
11-11 were refitted on 2026-12-22 (RESULTS.md, last section): most of the extra gain with the evoked response removed is gone. Until
11-12 is refitted, every other evoked-removed number in RESULTS.md, both nulls (§8.7, §15.12) and every evoked-removed number in the
paper come from 9 ms bins.
Both nulls take their network, noise and waves from this removal. The 9 ms outputs are kept as `cache/*_9ms.*` and
`out/*_9ms.*`.

**The 3 ms checks (2026-12-21, L-2026-12-21-a).** Set in the approved block before any rerun; the limits, +0.005 and 1 nat per
sample, were Claude's choice.

1. The simulated network that never changes, without a wave (§8.7; script 13 `--null-nowave --overlap 0 --no-mask`), evoked
   removed: rank 3 gain −0.0058 (fold SE 0.0002) and rank 2 −0.0024 (0.0002). With 9 ms bins they were +0.0207 (0.0004) and
   +0.0205 (0.0003); with the response left in −0.0058 (0.0003) and −0.0029 (0.0001). Below +0.005: passed. Only the bin width
   differs between the runs, so the 9 ms steps made the gain of §8.7 (`cache/13_run_nullnowave.log`, `_9ms.log`).
2. GDAR's held-out log-likelihood on 11-12, response removed, $K = 16$, four phases (script 12b): −42.165 nats per sample,
   against −41.639 left in and −45.642 with 9 ms bins; difference −0.526 (script 32). Within 1: passed. TP rank 2's gain is +0.1390 (hold +0.261),
   against +0.1379 (+0.244) left in and +0.2177 (+0.597) with 9 ms bins (`cache/12b_run.log`, `_9ms.log`).
3. The old and the new wave (script 32, approved by Aditya 2026-12-22, "Approve", L-2026-12-22-a; `out/32_evoked_steps.log`
   and `.png`). The waves have the same size: RMS 4.09, 12.09, 5.29 and 6.26 µV in hold, plan, move and post with 9 ms bins,
   4.19, 12.22, 5.43 and 6.46 µV with 3 ms. GDAR's one-step error on the wave alone (the fit with the response left in,
   $K = 16$) is 4.23, 12.52, 7.89 and 9.52 µV with 9 ms bins and 0.86, 2.55, 1.23 and 1.81 µV with 3 ms. On the recordings it is
   4.84, 5.02, 4.55 and 4.86 µV. So in plan, move and post GDAR predicts the 9 ms wave alone worse than it predicts the
   recordings. The 9 ms wave's spectrum has extra power on either side of 111 Hz (1/9 ms) rather than at it: at the bin nearest
   111 Hz it is above the 3 ms wave in hold and plan and below it in move and post. GDAR's one-step error on the 3 ms wave is
   above its error on the trial average of the recordings (0.61, 1.39, 0.90 and 1.06 µV) in every phase; not explained. Both
   waves change most at +13 and +913 ms, as the trial average does: the `noart` jumps of §1.1.

Not one of the checks: at $K = 24$ and 32 the removal still differs from leaving the response in. GDAR's log-likelihood is
−41.007 and −40.830 against −39.459 and −38.652, and TP rank 2's gain in hold is +0.572 and +0.856 against +0.215 and +0.224
(9 ms bins: +0.646 and +0.701). Not explained. Every result in the paper uses $K = 16$.

## 4. GDAR baseline: Felix's model and estimator

Reference: Schwock, Bloch, Khateeb, Zhou, Atlas, Yazdan-Shahmorad, "Inferring neural communication dynamics from field
potentials using graph diffusion autoregression", bioRxiv 2024, doi:10.1101/2024.02.26.582177 (PDF in `docs/`).

### 4.1 Model class

Each $A_k$ is symmetric and is zero off the graph and its diagonal. Parameterisation $\mathrm{vec}\thinspace \Theta = R\thinspace \varphi$ (column-major vec), where $\varphi$ holds
per lag the $N$ self terms, then one number per edge $i \lt j$ used at both $(i, j)$ and $(j, i)$: $n_\varphi = K (N + E)$ numbers
(`sym_tp.py: symmetric_basis`). Script 15 adds one input gain per listed node (`node_inputs`).

### 4.2 GLS loss for a fixed $\Sigma$

```math
L(\varphi) = \sum_t \lVert x(t+1) - \Theta(\varphi) z(t) \rVert^2_{\Sigma^{-1}} = \mathrm{tr}(\Sigma^{-1} S(\Theta(\varphi))) = \varphi^\top H \varphi - 2 \varphi^\top h + \mathrm{tr}(\Sigma^{-1} S_{yy})
```

```math
H = R^\top (G \otimes \Sigma^{-1}) R, \qquad h = R^\top \mathrm{vec}(\Sigma^{-1} C^\top)
```

(`sym_tp.py: _quad`.) Linear systems are solved as $\big(H + 10^{-10} (\mathrm{tr}\thinspace H / \dim H)\thinspace I\big)\thinspace x = h$ by Cholesky, falling back to LU
(`_solve`). That jitter is the only regularisation: the symmetric fits have no ridge.

### 4.3 Estimator (`fit_gls_pooled`)

1. $\varphi_{\text{OLS}}$ minimises $L$ with $\Sigma = I$.
2. $\hat\Sigma = S(\Theta(\varphi_{\text{OLS}})) / n$.
3. $\varphi_{\text{GDAR}}$ minimises $L$ with $\Sigma = \hat\Sigma$.

One operator for the whole day, from statistics summed over all training trials and bins. On one trial it matches
`CVARModel.fit_gdar` to a relative 1e-11 (L-2026-11-02-a). $\hat\Sigma$ is returned and reused as the fixed metric of every TP fit (§6.1).

### 4.4 Edge-wise class (`tpgdar.py`, OS-Pulse work, "edge-wise" rows of script 12)

Row $i$ of every $A$ block may be nonzero on $\Omega_i = \mathcal{N}(i) \cup \lbrace i \rbrace$; input columns are free. Fitted row by row by ridge least squares
($\Sigma = I$) with one weight per coefficient, $\lambda_{ic} = \rho G_{cc}$ (`_ridge`), so the ridge has no units and keeps its meaning across data
lengths. $\rho$ must be chosen by validation inside the training data. In script 12 $\rho \in$ {1e-6, 1e-8, 1e-10, 1e-12} is chosen by
`pick_ridge`. Completing the square gives $L(\Theta) = \lVert (\Theta - \hat\Theta)\thinspace G^{1/2} \rVert_F^2 + \text{const}$: the data measure operator distance in the $G$
metric. A strict-diffusion form $A_k = a_k I - b_k L$ ($L$ the graph Laplacian) is also implemented (`gdar.py`).

**Differs:** `pick_ridge` validates on fold 1, which is later a test fold (review M1, `docs/REVIEW_2026-11-06.md` §3). It affects
the edge-wise rows only.

**Status:** 4.1 to 4.3 approved by Aditya 2026-12-21, "Approve" (number 4 of `docs/APPROVALS_PAPER_2026-12-19.md`,
L-2026-12-21-a; reimplemented 2026-11-02, before the gate). 4.4 (written 2026-10-26) is not yet approved.

## 5. The TP-GDAR model

### 5.1 Symmetric class (all IOS Reach results)

```math
\begin{aligned}
&\Theta(p_g) = \sum_{j=1}^{r} W_{gj} \Theta_j, \qquad \Theta_j = \Theta(\varphi_j), \quad \text{so} \quad \varphi(p_g) = \sum_j W_{gj} \varphi_j = (W \Phi)_g \cr 
&W \in \mathbb{R}^{P\times r}, \qquad \Phi = [\varphi_1; \dots; \varphi_r] \in \mathbb{R}^{r\times n_\varphi}
\end{aligned}
```

Every $\Theta(p)$ is symmetric and graph-supported. The rank is along $p$ only; the channel and lag structure of each $\Theta_j$ is never
compressed, so each $\Theta_j$ is a complete lag-$`K`$ system. Off the grid, $w(p)$ is linear between grid points (`SymTP.theta_at`).
Parameter count: $r n_\varphi + P r - r^2$ (`SymTP.n_params`; $r^2$ for the gauge, §6.4).

### 5.2 Stacked $[A \mid B]$ form (edge-wise, OS-Pulse)

Kept from `MODEL.md` §2. $\Theta(p) = [A_1(p) \dots A_K(p) \mid B_1(p) \dots B_Q(p)]$ with its own rank per block:
$\Theta(p) = \big[\sum_j h_j(p) A^{(j)} \mid \sum_l f_l(p) B^{(l)}\big]$, ranks $(r_A, r_B)$. $r_A = 1$ is a shared $A$ with a $p$-dependent input (script 10's
model); $r_A = r_B$ with $h = f$ is one joint mode set.

**Status:** not yet approved. Context: on 2026-11-05 Aditya wrote "so for now lets stick with joint fit setup", which keeps the
joint fit as the working setup; it was not a gate approval of these equations. L-2026-11-04-m records that the joint fit was
first chosen without asking him.

## 6. Learning the TP-GDAR (`sym_tp.py: fit_sym_tp`)

### 6.1 Objective

$H_g$, $h_g$ are §4.2's quadratic form on bin $g$'s training statistics, with $\Sigma$ fixed at $\hat\Sigma$ from the pooled fit (§4.3, step 2; not
shrunk):

```math
\begin{aligned}
J(W, \Phi) &= \sum_g \bigl[ (W_g \Phi) H_g (W_g \Phi)^\top - 2 (W_g \Phi) h_g \bigr] = \sum_g L_g(\varphi(p_g)) - \text{const} \cr 
L_g(\varphi) &= \lVert \varphi - \hat\varphi_g \rVert^2_{H_g} + \text{const}, \qquad \hat\varphi_g = H_g^{-1} h_g \quad \text{(the separate GLS fit of bin } g\text{)}
\end{aligned}
```

So the joint fit is the $H_g$-weighted rank-$`r`$ approximation of the per-bin fits, each bin in its own data metric.

### 6.2 W-step ($\Phi$ fixed)

For each $g$ separately: $(\Phi H_g \Phi^\top)\thinspace w_g = \Phi h_g$, an $r \times r$ system (least squares, rcond 1e-12).

### 6.3 $\Phi$-step ($W$ fixed)

```math
\Bigl( \sum_g w_g w_g^\top \otimes H_g \Bigr) \mathrm{vec}\thinspace \Phi = \sum_g w_g \otimes h_g \qquad \text{(block } (j, k) = \sum_g W_{gj} W_{gk} H_g \text{)}
```

Assembled block by block and solved by Cholesky with the §4.2 jitter (L-2026-11-05-d). Both steps are exact block minimisers
(`tests/test_tpgdar_units.py`, `tests/test_sym_tp_units.py`), so $J$ never increases.

**Differs** at the first sweep: on the recordings $J$ can rise there (11 of the 12 fits of 08-23 and 11-11 on 2026-12-22, by 0.034% to
0.16%; `out/36_rerun_compare.log`). From the second sweep on it only falls, and every fit ends below its starting value. §14, item 15.

### 6.4 Gauge

$W \mapsto W M$, $\Phi \mapsto M^{-1} \Phi$ leaves $\Theta(p)$ unchanged. After every sweep each weight column is rescaled to unit RMS:
$s_j = \lVert W_{:,j}\rVert / \sqrt{P}$, $W_{:,j} \leftarrow W_{:,j} / s_j$, $\varphi_j \leftarrow s_j \varphi_j$. No rotation.

### 6.5 Starts

- `pooled` (default in every IOS script): $\varphi_1 = \bar H^{-1} \bar h$ with $\bar H = \sum_g H_g$, $\bar h = \sum_g h_g$; $W_{:,1} = \mathbf{1}$, other columns 0. $\varphi_2, \dots, \varphi_r$ are
  the leading right singular vectors of the deviations $[\hat\varphi_g - \varphi_1]$ in the pooled metric (SVD of the deviations times
  $`\mathrm{chol}(\bar H)`$), mapped back. The first W-step sets the other weights.
- `svd`: $\Phi$ = the top $r$ singular vectors of $[\hat\varphi_1; \dots; \hat\varphi_P]$ scaled by their singular values (unweighted); $W$ by the W-step.

With several starts the lowest final $J$ wins (`starts=("pooled", "svd")` in scripts 15 to 17). On H 2021-11-12 the svd start and a
strict stop moved the held-out gains by at most 0.0001 (L-2026-11-04-d); other days weren't checked.

### 6.6 Stopping

Stop when $\lvert J_{k-1} - J_k\rvert \le 10^{-7} \lvert J_k\rvert$ or after $n_{\text{iter}}$ sweeps: 60 by default (script 12, leave-one-bin-out), 25 in the fold fits
of scripts 12d, 13 and 18, 40 in script 13's full-data fit (also script 14's). With the default fit (§2.4) the full-data fits stopped
after 5 to 9 sweeps on 11-12 (`cache/13_run_default.log`) and 5 to 24 on 08-23 and 11-11 (rerun of 2026-12-22,
`out/36_rerun_compare.log`), so the tolerance, not the cap, ended them. The fold fits do not save their number of sweeps, so it is
not known whether the cap of 25 ended any of them.

### 6.7 Bracket

On the same objective, separate per-bin fits $\le$ joint $\le$ pooled. A test checks it for the edge-wise learner
(`test_joint_objective_bracketed_by_per_condition_and_pooled`); a gauge leak in a ridge breaks the lower bound.

### 6.8 Edge-wise joint learner (`tpgdar.py: fit_joint`)

Kept from `MODEL.md` §3b. $\Sigma = I$ (row-wise least squares). The ridge sits on the grid-point operators as an augmented Gram
$G_g + \rho \mathrm{diag}\thinspace G_g$, never on the factors, where rescaling $W$ against $\Theta_j$ would escape it.

```math
\begin{aligned}
&\Theta\text{-step, row } i\text{:} && \Bigl( \sum_g (w_g w_g^\top) \otimes \tilde G_g[\Omega_i, \Omega_i] \Bigr) \varphi_i = \sum_g w_g \otimes C_g[\Omega_i, i], \qquad \tilde G_g = G_g + \rho \mathrm{diag}\thinspace G_g \cr 
&\text{W-step, per } g\text{:} && H_g w_g = h_g, \qquad H_g[j, l] = \mathrm{tr}(\Theta_j G_g \Theta_l^\top), \qquad h_g[j] = \mathrm{tr}(\Theta_j C_g)
\end{aligned}
```

Start: the pooled operator with constant weight, plus the leading unweighted deviations. Gauge: each block's $W$ is rotated to
orthonormal columns by QR (`_normalize_gauge`). $n_{\text{iter}}$ 200, tol 1e-8 by default; script 12 uses $n_{\text{iter}}$ 40.

**Differs:** `MODEL.md` §3b gave the orthonormal gauge as the TP-GDAR convention. That holds for the edge-wise learner only; the
symmetric learner rescales (§6.4). The choice matters for the convex form (§9.1). `MODEL.md` §1's validated ridge also applies to
the edge-wise class only (§4.2).

**Status:** 6.1 to 6.7 approved by Aditya 2026-12-21, "Approve" (number 5 of `docs/APPROVALS_PAPER_2026-12-19.md`,
L-2026-12-21-a), with the `pooled` start alone on the recordings. 6.3's numerics (block assembly, Cholesky, the CPU route) were
approved 2026-11-05 (§13). 6.8, the edge-wise learner, is not yet approved.

## 7. Low-rank alternatives kept as baselines

### 7.1 Separate per-bin fits

$\hat\varphi_g = H_g^{-1} h_g$ with the GDAR $\hat\Sigma$ ("per-condition" in script 12, "separate" in 12d and 13). $P n_\varphi$ numbers.

### 7.2 HOSVD (script 12d)

SVD of the stacked entries $[\mathrm{vec}\thinspace \hat\Theta_1; \dots; \mathrm{vec}\thinspace \hat\Theta_P]$ in the Frobenius metric, truncated to rank $r$. With one parameter mode HOSVD is
this one SVD, the TP model transformation step of Baranyi, "TP model transformation as a way to LMI-based controller design",
IEEE Trans. Ind. Electron. 51(2), 2004, doi:10.1109/TIE.2003.822037. That paper transforms a known model and has no
identification from data (L-2026-11-04-l).

### 7.3 Metric SVD (script 12d)

The same SVD in the pooled data metric: with $L L^\top = \bar H$ (Cholesky, $\bar H = \sum_g H_g$), truncate the SVD of $[\hat\varphi_g L]$ to rank $r$ and map
back by $L^{-1}$. Closed form; one metric for all bins, where the joint fit (§6) uses each bin's own.

### 7.4 Two-stage (edge-wise, script 11)

Per-condition ridge fits, then the unweighted SVD over $p$. It minimises $\sum_g \lVert \Theta - \hat\Theta_g\rVert^2_F$, which equals the data loss only when every
$G_g$ is the same multiple of $I$. Real recordings break this (different trial counts and power per condition, correlated channels,
$A$ and $B$ columns in different units), so it spends rank on poorly determined directions. Kept from `MODEL.md` §3a.

**Status:** not yet approved (baselines).

## 8. Scoring

### 8.1 Held-out log-likelihood

For an operator $\Theta_g$, a noise covariance $\Sigma$ and a test trial's statistics in bin $g$:

```math
\ell = -\tfrac{1}{2} \bigl[ \mathrm{tr}(\Sigma^{-1} S(\Theta_g)) + n (N \log 2\pi + \log \det \Sigma) \bigr]
```

(`12: ll_matrix`, `12b: ll`.) **Gain** = $(\sum \ell_{\text{model}} - \sum \ell_{\text{GDAR}}) / (\text{test targets})$, in nats per sample, summed over channels.

### 8.2 Which $\Sigma$

- **Default:** each model gets one $\Sigma$ from its own training residuals over all bins, shrunk 1% toward its diagonal:
  $\Sigma = 0.99 \hat S + 0.01 \mathrm{diag}(\hat S)$, $\hat S = \sum_g S(\Theta_g) / n_{\text{train}}$ (`12: sigma_of`, `SIG_SHRINK = 0.01`). Scripts 12 (phase and time grids),
  12b, 12d, 13 and 14.
- **Per-bin $\Sigma$** (12b's `per-phase-Sigma` rows): the same, one per bin (`12b: sigma_per`).
- **GDAR's $\Sigma$ for every row:** leave-one-bin-out (§8.6) and all of script 18 (§10).

The fit's metric (§6.1, unshrunk GLS $\hat\Sigma$) is not the scoring $\Sigma$.

### 8.3 Folds

5 folds over trials, stratified by reach direction: within each direction a random permutation (seed 0), assigned in turn
(`12: folds`).

### 8.4 Order $K$

Chosen by held-out $\ell$ of GDAR alone, evoked left in, on one sample set ($K_0 = 16$), over $K \in \lbrace 1, 2, 3, 5, 8, 12, 16\rbrace$; the best is 16,
the top of the grid (`12: select_K`, `cache/12_run.log`). Then fixed for every model. 12b re-checks $K = 5, 16, 24, 32$.

### 8.5 Uncertainty

- Script 12: mean and SE over test trials of each trial's per-sample gain; $p$ from a Wilcoxon signed-rank test over trials.
- Scripts 13, 14, 18: fold SE, the SD over the 5 folds of each fold's gain divided by $\sqrt{5}$.
- Weights in script 13: jackknife SE $\sqrt{(F-1)/F \sum_f (\lambda_f - \bar\lambda)^2}$ over the $F = 5$ training-split fits, each expressed on the full-data
  vertices (`in_vertices`). The splits share 3 of 4 folds.

### 8.6 Leave-one-bin-out (12 go-locked bins, interior bins $h = 1, \dots, 10$)

With bin $h$ removed from training: GDAR and its $\hat\Sigma$ on the other bins; TP rank $r$ on the other bins, its operator at $p_h$ by linear
interpolation of $w$; "nearest bin" = the GLS fit on bin $h - 1$ alone (always the earlier neighbour); "oracle" = the GLS fit on bin
$h$'s training data (seen, for reference). Each is scored on bin $h$ of the test trials with GDAR's $\Sigma$ from the other bins
(`12: leave_one_bin_out`). The sensitivity row "nearest bin, own Sigma" uses that fit's own $\Sigma$ on bin $h - 1$.

**Differs:** `MODEL.md` §3c said each model always uses its own $\Sigma$. §8.6 and §10 don't, and `RESULTS.md` mixes the two rules: the
same sum-to-one rank 3 model scores +0.214 / +0.313 with its own $\Sigma$ (review checks, 2026-11-05) and +0.156 / +0.207 with GDAR's
(script 18's clock row before 2026-11-22, `cache/18_run.2026-11-05.log`).

**Status:** §8.1 to 8.3 approved by Aditya 2026-12-21, "Approve" (number 6 of `docs/APPROVALS_PAPER_2026-12-19.md`: each model's
own $\Sigma$ in the paper's Table III, one shared $\Sigma$ in its model B section), and §8.4's $K = 16$ (number 7), L-2026-12-21-a.
§8.6's shared $\Sigma$ approved 2026-11-05 (§13). Of §8.5, the fold SE was in number 6's text; script 12's trial SE and Wilcoxon
test and script 13's jackknife SE are not yet approved.

### 8.7 Null test for the evoked response (`scripts/20_null_evoked.py`; script 13 `--null`, `--null-nowave`)

A network whose coupling never changes, plus each trial's real evoked wave, fitted exactly as the recordings:

```math
\begin{aligned}
\tilde x_n(t) &= y_n(t) + m_n(t) \cr 
y_n(t+1) &= \sum_k \hat A_k y_n(t-k+1) + e_n(t), \qquad e \sim \mathcal{N}(0, \hat\Sigma) \text{ independent}, \qquad \text{2,000 burn-in samples dropped, seed 0}
\end{aligned}
```

$\hat A_k$, $\hat\Sigma$: the GDAR fit (§4.3) to all trials with the evoked response removed (§3, kernels on all trials). $m_n = X_n - X_{n,\text{removed}}$,
trial $n$'s fitted wave with its own go, touch and direction. Each simulated trial is mean-centred per channel (§1.1). A second set,
$y$ alone (`--null-nowave`), checks that no wave gives no gain. Since the null data have no state change, a TP-GDAR gain over GDAR on
them comes from the wave. Result (RESULTS.md, 2026-11-23): this holds with evoked left in ($y$ alone: rank 3 −0.0058). With evoked
removed the null gains +0.0207 at rank 3 with or without the wave, so there the removal step itself leaves a gain; not explained.
The cause was the 9 ms steps of the subtracted wave: with 3 ms kernels the gain is −0.0058 (0.0002) at rank 3 (2026-12-21, §3,
"The 3 ms checks"). The other results here, and both nulls' data, are from 9 ms bins until the reruns.

**Status:** approved by Aditya 2026-11-23, "Approve" (gate block "add scripts/20_null_evoked.py, which builds the null data you
approved as (b)").

## 9. Convex form and vertices (`sym_tp.py: polytope_vertices`)

Control needs convex weights (§12.1). The fitted $W$ is turned into vertices $\Theta_v$ and weights $\lambda_{gv} \ge 0$, $\sum_v \lambda_{gv} = 1$.

### 9.1 Sum-to-one projection

```math
\begin{aligned}
a &= \arg\min \lVert W a - \mathbf{1} \rVert, \qquad e = \mathbf{1} - W a, \qquad \epsilon_{\text{aff}} = \max_g \lvert e_g \rvert \cr 
W_a &= W + e a^\top / (a^\top a) \qquad \text{(then } W_a a = \mathbf{1} \text{ exactly)}
\end{aligned}
```

When $\epsilon_{\text{aff}} \ne 0$ (`affine_err` in the code) this changes the family: the vertices describe $W_a \Phi$, not the scored $W \Phi$. The projection depends on the gauge
(§6.4): $W \mapsto W M$, $\Phi \mapsto M^{-1} \Phi$ leaves $W_a \Phi$ unchanged when $M$ is a multiple of an orthogonal matrix, and changes it otherwise, including
under the column rescaling of §6.4. Checked on random $W$, $\Phi$ ($P = 16$, $r = 3$): change 1e-14 for orthogonal and $2 \times$ orthogonal $M$,
1.6 for a diagonal rescaling (a scratch check, not in the repo).

### 9.2 Coordinates

$Y = W_a L$ with $L L^\top = \Phi \bar H \Phi^\top$ ($+10^{-12} I$) and $\bar H$ the quadratic form of the pooled statistics with $\hat\Sigma$, divided by the number of targets.
Euclidean distance between rows of $Y$ is the distance between operators in the pooled data metric, per sample.

### 9.3 Vertices

- **Rank 2:** the row farthest from the centroid, then the row farthest from it. The projected bins lie on a line, so these two
  bins contain all others.
- **Rank 3:** the centred rows are projected onto their top two principal directions. Every triple of convex-hull edge lines is
  intersected; among the bounded triangles (outward normals positively spanning the plane) the smallest area is kept
  (`_enclosing_triangle`). Its corners are generally not bins. $\varphi_v = (Y_v L^{-1}) \Phi$.
- **Rank $\ge 4$:** successive projection onto bins, which need not contain the trajectory (`outside` reports the miss).

### 9.4 Weights

$\lambda_g$ = nonnegative least squares of $[Y_v^\top; 10^3 \cdot \mathbf{1}^\top] \lambda \approx [y_g; 10^3]$, then divided by its sum (`tp.py: _barycentric`). Exact for
points inside the polytope; for points outside, the reported miss depends on the scale of $Y$ (review M4).

**Differs:**
- Log L-2026-11-05-f, the script 18 docstring and `RESULTS.md` (single-trial section) call the rank 3 triangle the "smallest
  enclosing triangle". It is the smallest triangle with all three sides on hull edges, which can be much larger: on a near-square
  hull it puts a corner at (0, −5) (review M2).
- `MODEL.md` §4 described `tp.convex_hull` (tight, spa, box). The IOS work uses `polytope_vertices` instead.
- The vertex model scores below the fit it comes from (`RESULTS.md`, review checks 2026-11-05).

**Status:** not yet approved (written 2026-11-04, before the gate).

### 9.5 Vertex form, fitted directly (`sym_tp.py: fit_sym_tp_vertex, simplex_qp`)

Added 2026-11-21. The convex form is built into the fit, so the vertices describe the model that is scored. `fit_sym_tp`
(§6) and `polytope_vertices` (§9.1 to §9.4) are unchanged.

```math
\begin{aligned}
\Theta(p_g) &= \sum_{v=1}^{V} \lambda_{gv} \Theta_v, \qquad \lambda_g \in \Delta_V = \lbrace \lambda : \lambda_v \ge 0,\ \sum_v \lambda_v = 1 \rbrace \cr 
J(\Lambda, \Phi) &= \sum_g L_g\left( \sum_v \lambda_{gv} \varphi_v \right) + \mu n \sum_v \lVert \varphi_v - \bar\varphi \rVert^2_{\bar H}
\end{aligned}
```

| symbol | meaning |
|---|---|
| $v = 1, \dots, V$ | vertices ($V = 2, 3$ in script 19) |
| $\Theta_v = \Theta(\varphi_v)$ | vertex operator, symmetric and graph-supported (§4.1) |
| $\lambda_{gv}$, $\Lambda$ | weight of vertex $v$ in bin $g$; $\Lambda = [\lambda_{gv}]$ (stored in `W`) |
| $\Phi = [\varphi_1; \dots; \varphi_V]$ | the vertices |
| $L_g$ | bin $g$'s GLS loss with $\Sigma$ fixed from the GDAR fit, as in §6.1 |
| $\bar\varphi = (1/V) \sum_v \varphi_v$ | mean vertex |
| $\bar H = \sum_g H_g / n$ | pooled data metric per sample (§9.2); $\lVert\varphi\rVert^2_{\bar H} = \varphi^\top \bar H \varphi$ |
| $n$ | number of training targets, so $\mu$ is a per-sample weight with no units |
| $\mu \ge 0$ | penalty weight |

$\sum_v \lVert\varphi_v - \bar\varphi\rVert^2_{\bar H} = (1/V) \sum_{v \lt w} \lVert\varphi_v - \varphi_w\rVert^2_{\bar H}$: the penalty is the summed squared distance between vertices, in how
differently they predict.

**Steps,** each an exact block minimiser, so $J$ never increases:

```math
\begin{aligned}
&\lambda\text{-step, each bin:} && \lambda_g = \arg\min_{\lambda \in \Delta_V} \ \lambda^\top (\Phi H_g \Phi^\top) \lambda - 2 \lambda^\top \Phi h_g \cr 
&\Phi\text{-step:} && \left( \sum_g \lambda_g \lambda_g^\top \otimes H_g + \mu n (I_V - \mathbf{1}\mathbf{1}^\top / V) \otimes \bar H \right) \mathrm{vec}\thinspace \Phi = \sum_g \lambda_g \otimes h_g
\end{aligned}
```

The $\lambda$-step is solved exactly by enumerating the faces of the simplex (`simplex_qp`): for each support $S$, the KKT system of the
problem restricted to $S$ with $\sum\lambda = 1$; infeasible solutions are dropped and the best feasible one kept ($2^V - 1$ small solves). A
new $\lambda_g$ is kept only if it lowers the bin's objective. The $\Phi$-step uses the §4.2 jitter.

**Start:** the convex form of the free rank-$`V`$ fit (§9.1 to §9.3). **Stop:** $\lvert\Delta J\rvert \le 10^{-7} \lvert J\rvert$ or $n_{\text{iter}}$ sweeps (100 in script 19).

**Properties.** $V = 1$ is GDAR. At $\mu = 0$ the vertex form spans the same models as a sum-to-one family: any simplex that contains the
fitted bins gives the same loss, so the vertices stay where the start put them. $\mu \gt 0$ breaks that tie by pulling the vertices
together as far as the data allow, which keeps every vertex near states the data visit (Aditya's "one vertex does not dominate",
read as: no vertex far outside the data). At $V = 2$ and small $\mu$ the vertices are the two end bins, as in §9.3. With finite $\mu$ the
penalty also shrinks the bins at the ends slightly toward the centre. At $\mu = 0$ the training data loss satisfies
free rank-$`V`$ fit $\le$ vertex form $\le$ convex form of the free fit (the free family contains the vertex family; the vertex form starts at
the convex form).

**$\mu$ in script 19:** chosen from $\lbrace 0, 10^{-3}, 10^{-2}, 10^{-1}, 1 \rbrace$ by held-out likelihood inside each training set (fit on 3 of the 4
training folds, validate on fold $f + 1 \bmod 5$; for evoked removed the kernels are refitted on those 3 folds). Scored as §8.

**Checks** (`tests/test_sym_tp_vertex.py`): `simplex_qp` against SLSQP ($V = 2, 3, 4$, singular $Q$ included) and a fine grid ($V = 3$);
$V = 1$ equals the GLS fit; $J$ never increases and the weights stay on the simplex; zero gradient in $\Phi$ at the end; the data-loss
ordering above; the vertex spread falls as $\mu$ rises; recovery of a known two-vertex plant.

**First results** (`RESULTS.md`, script 19 section; L-2026-11-21-c). On script 15's synthetic plants ($V = 2$), $\mu = 10^{-3}$ and $10^{-2}$
moved the vertices away from the truth: median vertex error 0.1095 to 0.2357 against 0.0048 at $\mu = 0$ (`cache/19_synthetic.log`).
The penalty measures spread in one pooled metric $\bar H$, so it can bias the vertices when bins differ widely in energy, as in those
plants; that this is the cause is not tested. On H 2021-11-12 the training folds chose $\mu = 0$ to $10^{-2}$, and the vertex form scored
between the convex form and the free fit at ranks 2 and 3 (`cache/19_run.log`).

**Status:** Approved by Aditya 2026-11-21: "Approve" (gate block: "fit TP-GDAR in vertex form, with the weights on the simplex
inside the fit and a penalty on how far apart the vertices are"). The gate missed that reply at first because of an app note in
front of it; fixed in L-2026-11-21-b.

### 9.6 Regular-simplex hull on $r + 1$ vertices (`sym_tp.py: regular_hull`)

Added 2026-11-22. The free rank-$`r`$ fit of §6 stays the fitted and scored model. It is written exactly as a convex
combination of $r + 1$ vertices, with no sum-to-one projection (§9.1) and no NNLS (§9.4). Used in scripts 13, 14 and 18 from
that date; §9.1 to §9.4 remain in scripts 12c, 15 and 16.

**Why $r + 1$ vertices cost nothing.** Non-negative weights never restrict the model: any larger simplex also contains the bins.
Sum-to-one restricts it only when $V \le r$. In the coordinates of §9.2, centred and turned onto the bins' principal axes,

```math
y_g = W_g L, \qquad L L^\top = \Phi \bar H \Phi^\top, \qquad \tilde y_g = (y_g - \bar y) U
```

($U$: principal axes, each signed so its largest coordinate is positive)

take any $r + 1$ points $a_v \in \mathbb{R}^{r}$ whose simplex contains every $\tilde y_g$, the barycentric weights $\lambda_g \ge 0$ ($\sum_v \lambda_{gv} = 1$), and
$\varphi_v^\top = (a_v U^\top + \bar y) L^{-1} \Phi$. Then $\sum_v \lambda_{gv} \varphi_v^\top = y_g L^{-1} \Phi = W_g \Phi$ in every bin. The only choice is the simplex.

**The simplex: regular, with rotation and tightness as parameters.**

```math
\begin{aligned}
n_k &= R\thinspace \nu_k \quad (k = 1, \dots, r+1) \qquad \nu_k\text{: unit outward facet normals of a reference regular simplex, } {\textstyle\sum_k} \nu_k = 0 \cr 
m_k &= \max_g n_k^\top \tilde y_g \cr 
h^\ast &= \frac{1}{r+1} \sum_k m_k \cr 
n_k^\top c &= m_k - h^\ast \quad \text{(consistent: the normals sum to 0)} \cr 
a_v &= c - \tau r h^\ast n_v \quad \text{(vertex } v \text{ opposite facet } v\text{; centre-to-vertex} = r \times \text{centre-to-facet)} \cr 
\lambda_{gv} &= \frac{\tau h^\ast - n_v^\top (\tilde y_g - c)}{(r+1)\thinspace \tau h^\ast} = \frac{\lambda_{gv}\big\rvert_{\tau=1}}{\tau} + \frac{1 - 1/\tau}{r+1}
\end{aligned}
```

| symbol | meaning |
|---|---|
| $R$ | rotation of $\mathbb{R}^{r}$: none at $r = 1$, one angle $\theta$ at $r = 2$ (period 120°), a rotation vector at $r = 3$ |
| $\tau \ge 1$ | tightness: 1 is the tightest simplex of that rotation; larger values inflate it about its centre $c$ |
| $h^\ast$ | centre-to-facet distance of the tight simplex, in prediction units per sample (§9.2) |
| $m_k$ | how far the bins reach in direction $n_k$ |

**Rotation rule** (`stable_regular_hull`, approved 2026-11-22, the same day): $\tau = 1$, and the smallest simplex whose vertices
are all stable. Candidates: every 0.1° at $r = 2$ (1,200), 2,000 random rotations (seed 0) at $r = 3$, plus the unconstrained
smallest rotation (a 1° grid then a bounded line search at $r = 2$; 2,000 random rotations then Nelder-Mead from the best five
at $r = 3$). They are sorted by $h^\ast$ and tried from the smallest up; the first with

```math
\max_v \rho_v \lt 1, \qquad \rho_v = \max \lvert \mathrm{eig}(A_c(\Theta_v)) \rvert \quad \text{(§11.1)}
```

is kept. If none is, the candidate with the smallest $\max_v \rho_v$ is kept and flagged as having no stable rotation. Until this
rule, the default was the unconstrained smallest rotation, which on 11-12 at rank 3 left a vertex at $\rho$ = 1.012 / 1.037. Scripts 13 and 14 also sweep every rotation (1° steps at
$r = 2$, 100 random rotations with seed 1 at $r = 3$) and $\tau \in \lbrace 1, 1.25, 1.5, 2 \rbrace$, and report $h$, each vertex's distance from the nearest
bin, its spectral radius and its largest weight.

**Properties.** The vertex model rebuilds the free fit in every bin. At $\tau = 1$ every facet touches a bin, so every vertex has a
bin with zero weight. The vertices are equidistant in the $\bar H$ metric (no vertex is privileged by the shape). The default vertices
don't depend on the gauge $W \mapsto W M$, $\Phi \mapsto M^{-1} \Phi$ (unlike §9.1). At $r = 1$ the vertices are the two end bins. Raising $\tau$ is the shrink
toward uniform weights of the deck's Transformation 2, $Z = (bI + \mathbf{1}\mathbf{1}^\top)/(V + b)$, with $b = V/(\tau - 1)$.

**In the scripts.** Rank 2 has 3 vertices and rank 3 has 4. Script 14's move-minus-rest map (§11.4) needs a rest vertex once
there are three. Script 18 solves its single-trial weights (§10) on the 4-vertex simplex by the face enumeration of §9.5,
batched. The jackknife of §8.5 is unchanged: each fold's fitted family is expressed on the full-data vertices.

**Which weights are convex.** The weights that are reported, plotted and would feed control (§12.1) are $\lambda$: every entry $\ge 0$ and
every row sums to 1, the convex-hull constraint. On the default 11-12 fit (`cache/13_vertices_H_2021-11-12_overlap1_mask.pkl`, ranks
2 and 3, evoked left in and removed) the smallest $\lambda$ is −6.0e-17 and every row sums to 1 within 6.7e-16; the "−0.00" in the logs is
that rounding. The joint fit's own weights $W$ (§5.1, §6.4) are coordinates, not convex weights: on the same fits they run from
−1.68 to +1.88 and their row sums from −1.95 to +3.62. They are never reported as vertex weights. The fold weights of §8.5 come
from NNLS with a sum-to-one row (§9.4), so they are $\ge 0$ and sum to 1 too.

**Checks:** `tests/test_regular_hull.py` (exact rebuild for $r = 1, 2, 3$ and $\tau = 1, 1.3, 2$; weights $\ge 0$ and summing to one;
equal edges; a zero-weight bin per vertex at $\tau = 1$; the $\tau$ identity; end bins at $r = 1$; the smallest rotation beats 200 random
ones; the 120° period; gauge invariance), `tests/test_script18_solver.py` (the batched solver against `simplex_qp`, $V = 3, 4$).

**Status:** Approved by Aditya 2026-11-22: "Approve" (gate block: "in scripts 13, 14 and 18, write the free rank-r joint fit
exactly with r + 1 states that form a regular simplex, with rotation and tightness as its parameters"). Not in that block and so
not approved: the rest-vertex rule of §11.4. Rotation rule approved by Aditya 2026-11-22: "Approve" (gate block: "in MATH §9.6,
pick the hull's rotation as the smallest tight simplex whose vertices are all stable; tightness stays at 1"), after he chose
"All vertices stable" as the criterion. Checks: `tests/test_stable_hull.py` (the kept rotation is the first stable one in size
order and every smaller candidate is unstable, or none is stable and the least unstable is kept; both cases occur; exact rebuild).

## 10. Single-trial weights (`scripts/18_single_trial_states.py`)

The rank 3 fold fit (§6, 25 sweeps) and its vertices (§9) are fixed. From 2026-11-22 the vertices are §9.6's four, with the
rotation rule ($\tau = 1$, the smallest simplex whose vertices are all stable; `stable_regular_hull`), so $\hat\lambda$ lives on $\Delta_4$; before, it
was the three of §9.3. Since 2026-12-01 the fold fit is the default of §2.4: $\Delta = 1$ overlapping bins with the step mask, and the
masked targets also leave the weight windows (§1.1). Fold vertices are put in the order of script 13's full-data fit with the same
settings: the permutation whose 16-bin weights correlate best. The clock weights $\lambda_{\text{bin}(t)}$ are the own bin's §9.6 weights. Then on
each trial, at each target index $t$:

```math
\hat\lambda(t) = \arg\min_{\lambda \ge 0,\ \sum_v \lambda_v = 1} \ \sum_{s \in \text{window}(t)} \left\lVert x(s+1) - \sum_v \lambda_v \Theta_v z(s) \right\rVert^2_{\hat\Sigma^{-1}}
```

$\hat\Sigma$ is the fold's GLS $\Sigma$ (§4.3), the fit's own metric. Windows of $w = 10, 20, 40$ targets (30, 60, 120 ms): **causal**, the $w$ targets
before $t$ (for prediction), or **centred** on $t$ (for timing and agreement). Solved exactly on the 4-vertex simplex by the face
enumeration of §9.5, batched over trials and times (`18: simplex_qp`, checked against `sym_tp.simplex_qp` in
`tests/test_script18_solver.py`). Before 2026-11-22 it was the 3-vertex solver: the best of the three clipped edge solutions and
the interior KKT point where it is feasible.

- **Test 3, prediction:** causal $\hat\lambda$ against the clock weights $\lambda_{\text{bin}(t)}$ of §9. Gain over GDAR, all rows with GDAR's scoring $\Sigma$
  (§8.2); the log det terms cancel, so the gain is $-\tfrac{1}{2}$ times the difference in $\Sigma^{-1}$-weighted squared error.
- **Test 2, agreement:** per trial, the correlation of centred $\hat\lambda$ (each weight less its trial mean) with the trial's own clock, and
  with a clock built from the training median go and touch.
- **Test 1, timing (evoked left in only):** template = training trials' mean $\hat\lambda$ aligned at the event over −200..+300 ms; a test
  trial's event time is the grid time minimising the mean squared distance to it (go 150..700 ms, touch 250..1135 ms, the latter on
  trials with touch $\le$ 1135 ms). Scored by Pearson $r$ with the true time, a permutation $p$ (10,000), and the median absolute error
  against guessing the training median. Movement time (estimated touch less estimated go) is scored the same way, since touch
  alone could follow go.

**Status:** approved 2026-11-05 (§13). The docstring records it.

## 11. Readouts

### 11.1 Spectral radius

$\max \lvert\mathrm{eig}(A_c)\rvert$ of the companion matrix $A_c = [\Theta;\ I_{(K-1)N}\ 0]$ (`12: rho`).

### 11.2 Model spectrum

```math
S(f) = \mathrm{tr}\left( H(f) \hat\Sigma H(f)^{\mathsf H} \right) / N, \qquad H(f) = \left( I - \sum_{k=1}^{K} A_k e^{-i 2\pi f k / f_s} \right)^{-1}
```

Frozen at one bin's operator (`12: ar_spectrum`). For the comparison with data, $S(f)$ is convolved in frequency with the normalised
$\lvert\text{FFT}\rvert^2$ of the 200 ms Hann window (circular, NFFT 512), put in dB, and averaged over the 4 bins of a phase
(`make_deck_figure_spectra.py: model_spectra`). A frozen spectrum isn't the spectrum of a changing system.

### 11.3 Data spectrum by phase

Phase limits as in §2.1, with post ending at $\min(\text{touch} + 500, 1400)$. Windows of 200 ms (Hann) every 50 ms, each wholly inside the
phase and demeaned; one-sided power $\lvert\text{FFT}\rvert^2 \cdot 2 / (\sum w^2 \cdot f_s)$, NFFT 512; mean over windows in a trial, then the trial mean per
channel and frequency, then $10 \log_{10}$, then the mean over channels. Evoked left in (`make_deck_figure_spectra.py: trial_power,
phase_db`).

### 11.4 Edge maps

A vertex's edge map is its operator summed over lags, $\sum_k A_k$. Script 14's "move-minus-rest" map is the rank 2 movement vertex's
map less the other vertex's (`14: rank2`). The movement vertex has the largest mean weight over the 4 move bins. From 2026-11-22
rank 2 has 3 vertices (§9.6), and the rest vertex is, of the other two, the one with the largest mean weight over the 4 hold bins.
That rule was a generalisation made while coding; Aditya approved it 2026-12-21, "Approve" (number 8 of
`docs/APPROVALS_PAPER_2026-12-19.md`, L-2026-12-21-a).

### 11.5 h-step VAF

From starts every 3 targets, the model is run $h$ steps ahead on its own predictions, each step with the operator of that target's
bin. $\text{VAF} = 1 - \sum \lVert x - \hat x\rVert^2 / \sum \lVert x\rVert^2$ over scored targets (`12: h_step_vaf`).

**Differs:** where a target inside the horizon has no label, the hold operator is used; those targets aren't scored but feed later
steps (review M5).

### 11.6 Split-half reliability

The correlation between $\Theta(p) - \Theta_{\text{GDAR}}$ (all entries) from two disjoint random halves of the trials, 5 repeats (script 12). With
evoked removed the kernels are fitted on all trials first, which inflates it.

**Status:** §11.3 approved 2026-11-05 and §11.4's rest vertex 2026-12-21 (§13). The rest is not yet approved.

## 12. Control (9-node synthetic example, scripts 15 to 17)

### 12.1 Companion lift

$\xi(t) = [x(t); \dots; x(t-K+1)]$, $\xi(t+1) = A_c \xi(t) + B_c u(t)$, $A_c = [\Theta_A; S]$, $S = [I_{(K-1)N}\ 0]$. Because $S$ is constant,
$A_c(p) = \sum_v \lambda_v A_c^{(v)}$ only when $\sum_v \lambda_v = 1$. That is why control uses the convex weights of §9, never raw TP weights.

### 12.2 Quadratic stability with a decay rate (`control.py: synthesize_quadratic_feedback`)

Find $Q \succeq I$ (symmetric) and $Y$ such that, at every vertex $v$,

```math
\begin{bmatrix}
\alpha Q & (A_v Q + B_c Y)^\top \cr 
A_v Q + B_c Y & \alpha Q
\end{bmatrix} \succ \text{margin} \cdot I
```

Then $F = Y Q^{-1}$, and with $P = Q^{-1}$: $(A_v + B_c F)^\top P (A_v + B_c F) \prec \alpha^2 P$ at every vertex, so one gain gives decay rate $\alpha$ for any
$p$ schedule inside the polytope. Objective: minimise $\mathrm{tr}\thinspace Q$, or (`min_gain`) minimise $t$ with $[[t I, Y], [Y^\top, I]] \succeq 0$ and $Q \preceq q_{\max} I$.

**Vertices in the 9-node example (scripts 15 and 16).** The LMI is solved on two vertices, not on §9.6's regular simplex of
$r + 1 = 3$: the rank 2 fit's vertices from `polytope_vertices` (§9.1 to 9.3). After the sum-to-one projection the bins lie on a
line, and its two end bins are the vertices. The polytope is the segment between them, and the guarantee covers the projected
family $W_a \Phi$. Found in the review of 2026-12-19 (`docs/REVIEW_2026-12-19.md`, finding 3); approved in this form 2026-12-21.

### 12.3 Checks

Worst closed-loop spectral radius over the vertices. `lmi_residual` $= \max_v \lambda_{\max}((A_v + B_c F)^\top P (A_v + B_c F) - \alpha^2 P)$ with
$\lVert P\rVert = 1$: a clearly positive value means the LMI doesn't hold, even if the solver reports `optimal_inaccurate`. The loop is always
closed on the true plant, never on the fitted model.

### 12.4 Integral action (script 17)

$z(t+1) = z(t) + r(t) - x(t)$, $u(t) = F_x \xi(t) + F_z z(t)$; the augmented system is still a polytope, so §12.2 applies.

### 12.5 Slide 10's worked example (deck only)

$S(p) = S_0 + p S_1 + p^2 S_2$, $1 \le p \le 2$.

**Status:** §12.1 to 12.3 approved by Aditya 2026-12-21, "Approve", for the 9-node example only and on its two vertices (number 9
of `docs/APPROVALS_PAPER_2026-12-19.md`, L-2026-12-21-a); the use in §16 had its own approval (2026-12-16). §12.5 approved 2026-11-05
(§13). §12.4 is not yet approved.

## 13. Approval register

Approvals came through the method gate: a decision block in chat, then Aditya's next message. Dates are local (Pacific); the
transcripts stamp UTC. Each row below gives the words. The research-log entries of the approvals from 2026-11-21 on carry the
`Math approved by Aditya` line (L-2026-11-21-c, L-2026-11-22-a, L-2026-11-22-b, L-2026-11-23-b, L-2026-11-23-c, L-2026-12-01-a,
L-2026-12-04-b, L-2026-12-10-a, L-2026-12-11-b, L-2026-12-21-a, L-2026-12-22-a, L-2026-12-22-c); the earlier ones don't.

| § | What | Status | Date | Aditya's words | Gate block (its first line) | Log |
|---|---|---|---|---|---|---|
| 1.1 | IOS Reach preprocessing: exclusions, decimation, centring (not the graph threshold) | approved | 2026-12-21 | "Approve" | the nine methods of `docs/APPROVALS_PAPER_2026-12-19.md`, number 1 ("Approve" accepts every row) | L-2026-11-02-a, L-2026-12-21-a |
| 1.1 | step mask (`--mask`, scripts 13 and 18) | approved | 2026-11-23 | "Approve" | "add scripts/20_null_evoked.py, which builds the null data you approved as (b); keep the step mask (a) and the --null options already added to scripts 13 and 18" | L-2026-11-23-c |
| 1.1 | bad-trial rule: a trial is dropped when a channel's match to its graph neighbours is more than 4 spreads below that channel's median | approved | 2026-12-22 | "Approve" | "drop a trial from every fit and score when one channel follows its graph neighbours far less closely than that channel usually does (a new exclusion in MATH §1.1)" | L-2026-12-22-b (block), L-2026-12-22-c (code) |
| 1.1, 2.4 | default fit: $\Delta = 1$ overlapping bins with the step mask, scripts 13, 14 and 18 (`--overlap 0 --no-mask` for the old fit) | approved | 2026-12-01 | "ok lets finalize the method, dont do the ppt anymore" | "make 1-bin overlapping bins plus the step mask the default fit in scripts 13, 18 and 14" | L-2026-12-01-a |
| 8.7 | null test: fixed GDAR plus each trial's real evoked wave | approved | 2026-11-23 | "Approve" | same block | L-2026-11-23-c |
| 1.2 | OS-Pulse rules | not yet approved | | | | L-2026-10-26-b |
| 2.1, 2.2 | phases, go-locked bins | not yet approved | | | | L-2026-11-02-a |
| 2.3 | 16 warped bins | approved | 2026-12-21 | "Approve" | the same page, number 2 | L-2026-11-04-a, L-2026-12-21-a |
| 2.4 | overlapping bins: weights split over a window of $\Delta$ bins, across events; scoring by the own bin | approved | 2026-11-23 | "Approve" | "fit each bin's operator on its own samples plus part of its left and right neighbours' (crossing target, go and touch), with borrowed samples' weight split; predict each sample with its own bin's operator" | L-2026-11-23-b |
| 3 | evoked kernels with $\Delta = 3$ ms, one value per sample (9 ms before); the checks first, then the reruns | approved | 2026-12-21 | "Approve" | "fit the evoked-response kernels with one value per 3 ms sample in place of one per 9 ms (MATH §3), check it first, then rerun every result that uses them" (the same page, number 3) | L-2026-12-19-c, L-2026-12-21-a |
| 4.1 to 4.3 | GDAR model and GLS estimator | approved | 2026-12-21 | "Approve" | the same page, number 4 | L-2026-11-02-a, L-2026-12-21-a |
| 4.4 | edge-wise class | not yet approved | | | | L-2026-10-26-b |
| 5 | TP-GDAR model | not yet approved | 2026-11-05 | "so for now lets stick with joint fit setup" (context, not a gate approval) | | L-2026-11-05-f |
| 6.3 | $\Phi$-step numerics: block assembly, Cholesky, CPU | approved | 2026-11-05 | "Approve" | "skip the GPU port for now, speed up the CPU fit, and apply the Σ fix you approved" | L-2026-11-05-d |
| 6 (rest) | objective, W-step, gauge, the pooled start on the recordings, stopping | approved | 2026-12-21 | "Approve" | the same page, number 5 | L-2026-11-02-a, L-2026-11-04-d, L-2026-12-21-a |
| 7 | baselines | not yet approved | | | | L-2026-11-04-l |
| 8.6 | GDAR's $\Sigma$ for every leave-one-bin-out row | approved | 2026-11-05 | "Approve" | "which Σ scores the leave-one-bin-out rows in `scripts/12_tp_vs_gdar_ios.py`" | L-2026-11-05-d |
| 8.1 to 8.3 | likelihood, 1% shrink, folds; each model's own $\Sigma$ in Table III and one shared $\Sigma$ in the model B section; the fold SE | approved | 2026-12-21 | "Approve" | the same page, number 6 | L-2026-11-02-a, L-2026-12-21-a |
| 8.4 | $K = 16$ | approved | 2026-12-21 | "Approve" | the same page, number 7 | L-2026-11-02-a, L-2026-12-21-a |
| 8.5 (rest) | script 12's trial SE and Wilcoxon test, script 13's jackknife SE | not yet approved | | | | L-2026-11-02-a |
| 9.1 to 9.3, rank 2 | two vertices, the end bins after the sum-to-one projection, for the 9-node control example only | approved | 2026-12-21 | "Approve" | the same page, number 9, in the form the review of 2026-12-19 found (finding 3) | L-2026-12-19-d, L-2026-12-21-a |
| 9.1 to 9.4 (rest) | convex form of the free fit and its vertices, other uses | not yet approved | | | | L-2026-11-04-a |
| 9.5 | vertex form fitted directly, spread penalty, $\mu$ chosen inside training folds | approved | 2026-11-21 | "Approve" | "fit TP-GDAR in vertex form, with the weights on the simplex inside the fit and a penalty on how far apart the vertices are" | L-2026-11-21-c |
| 9.6 | regular-simplex hull on $r + 1$ vertices of the free fit, rotation and tightness as parameters; used in scripts 13, 14, 18 | approved | 2026-11-22 | "Approve" | "in scripts 13, 14 and 18, write the free rank-r joint fit exactly with r + 1 states that form a regular simplex, with rotation and tightness as its parameters" | L-2026-11-22-a |
| 9.6 | rotation rule: smallest tight simplex with every vertex stable, $\tau = 1$; least unstable if none | approved | 2026-11-22 | "Approve" | "in MATH §9.6, pick the hull's rotation as the smallest tight simplex whose vertices are all stable; tightness stays at 1" | L-2026-11-22-b |
| 11.4 | move-minus-rest edge map; rest vertex of script 14 with 3 vertices (largest mean hold weight) | approved | 2026-12-21 | "Approve" | the same page, number 8 | L-2026-11-22-a, L-2026-12-21-a |
| 10 | single-trial weights and tests | approved | 2026-11-05 | "Approve" (twice) | "how to tell whether the rank 3 states can be found on a single trial"; "how to test whether the rank 3 states can be found on a single held-out trial, without the task clock" | L-2026-11-05-f |
| 11.3 | data spectrum by phase | approved | 2026-11-05 | "Approve" | "not a model-fit change, in my view: this is how to compute the per-phase spectrum for the slides, and nothing gets fitted" | L-2026-11-05-a |
| 11 (rest) | model spectrum, radius, VAF, reliability | not yet approved | | | | L-2026-11-02-a |
| 12.1 to 12.3 | companion lift, LMI, checks, for the 9-node example on its two vertices | approved | 2026-12-21 | "Approve" | the same page, number 9 | L-2026-11-04-d, k, L-2026-12-21-a |
| 12.4 | integral action | not yet approved | | | | L-2026-11-04-k |
| 12.5 | slide 10's example model | approved | 2026-11-05 | "Approve" | "what model to use for the rank 3 worked example on slide 10" | L-2026-11-05-c |
| 15.3, 15.7 | model B coded (`gdar_tp/binless.py`); synthetic checks 1, 2 and 4 (`scripts/21_binless_synthetic.py`, `tests/test_binless.py`); as coded in §15.9 | approved | 2026-12-04 | "Approve" | "code model B of MATH §15.3 and run §15.7's synthetic checks 1, 2 and 4, on simulated data only" | L-2026-12-04-b (code), L-2026-12-04-c (results) |
| 15.10 | check 3: $w$ and $\mu$ chosen on folds 2 to 4 against fold 1, only among pairs whose vertices are all stable, on synthetic sets 1, 2, 3a, 3b (`scripts/22_binless_check3.py`; picture card `docs/method-cards/L-2026-12-10-a.png`) | approved | 2026-12-10 | "Approve" | "choose model B's window w and spread penalty μ inside the training trials, only among settings whose 4 vertices are all stable, and test that choice on four synthetic sets (check 3, MATH §15.10)" | L-2026-12-07-c (write-up), L-2026-12-10-a (code), L-2026-12-10-b (results) |
| 15.11 | B on H 2021-11-12: the choice of §15.10 nested in each of 5 test folds, $w$ up to 80, $L = 3$ chosen and $L = 1$, 10 refitted, evoked left in (`scripts/23_b_recordings_size.py`, `scripts/24_binless_ios.py`) | approved | 2026-12-11 | "Approve" | "fit model B to H 2021-11-12, choosing (w, mu) inside the training folds of each of 5 test folds (MATH §15.11)" | L-2026-12-11-a (write-up), L-2026-12-11-b (code), L-2026-12-11-d (results) |
| 15.12 | the null (check 5) rewritten: script 20's fixed network plus each trial's §3 wave, one size per event fitted to the trial by least squares, run through script 24 unchanged (`scripts/25_null_scaled.py`, `scripts/24_binless_ios.py --null`; picture card `docs/method-cards/L-2026-12-14-a.png`) | approved | 2026-12-14 | "Approve" | "fit model B to a null that has a network that never changes plus each trial's evoked wave, with the wave's size set separately for each event on each trial, using script 24 unchanged (check 5 rewritten, MATH §15.12)" | L-2026-12-13-a (write-up), L-2026-12-14-a (code) |
| 15 (rest) | model A; the choices of §15.8 | proposed, not approved | 2026-12-03 | | | L-2026-12-03-b |
| 16 | brain-like simulation for the Arbor talk: wiring, five states, single pulses, the fit with $B$, a two-site controller by §12.2 (approved for this use only), tests (picture card `docs/method-cards/L-2026-12-16-e.png`) | approved | 2026-12-16 | "Approve" | "rebuild the Arbor talk's simulation as a 24-site network of 4 modules with five network states, single pulses at 4 sites during the recording, and a controller at 2 hubs designed on the recovered states (MATH §16)" | L-2026-12-16-c (write-up), L-2026-12-16-d (question 4), L-2026-12-16-e (approval) |
| 16.5 (ridge) | §16.5's per-p fit without the ridge: plain least squares (`scripts/26_brain_network.py`, `RIDGE = 0.0`; evidence in `scripts/26b_ridge_check.py`) | approved | 2026-12-16 | "Approve" | "in MATH §16.5, fit each p by plain least squares (ridge 0) in place of the ridge 1e-4 times each regressor's summed square; everything after the per-p fit stays as approved" | L-2026-12-16-f (evidence), L-2026-12-16-i (approval and code) |
| 17 | cortex-like simulation for the Arbor talk: a 10 × 10 sheet with four irregular areas, four networks with their own links, a reach-like mix at $\beta$ = 4 (picture card `docs/method-cards/L-2026-12-16-o.png`) | approved | 2026-12-16 | "Approve" | "simulate a 10 × 10 cortex-like electrode sheet with four irregular areas, whose four networks mix through a reach-like trial (MATH §17); the fit is proposed after you have seen the data" | L-2026-12-16-m, -n (proposal), L-2026-12-16-o (approval) |
| 17.6 | the fit of §17's simulation: §16.5's steps (plain least squares on $G$, HOSVD, rank at the largest drop after the first, SPA hull, pairing on the absolute correlation of the link weights) on §2.3's 16 hard warped bins, with scores over the links and of the weights (`scripts/29_cortex_fit.py`) | approved | 2026-12-17 | "Approve" | "fit TP-GDAR to script 28's simulated activity with §16.5's steps on MATH §2.3's 16 warped bins, and score the recovered networks and weights against the simulation's truth (MATH §17.6)" | L-2026-12-16-q (write-up), L-2026-12-17-a (approval) |

Gate blocks waiting for an answer: the restructure, phases 1 and 2 (2026-11-07), and the R1 to R8 bug fixes (2026-11-10), both in
`docs/REVIEW_2026-11-06.md`.

Answered on 2026-12-21, "Approve": the nine methods the paper marked not approved, on one page,
`docs/APPROVALS_PAPER_2026-12-19.md` (asked 2026-12-19). They are §1.1 (preprocessing), §2.3, §3, §4.1 to 4.3, §6, §8.1 to 8.3,
§8.4 ($K$), §11.4 and §12.1 to 12.3. Eight were approved as they are; §3 with $\Delta = 3$ ms (its block is in L-2026-12-19-c);
§12.1 to 12.3 on the two vertices the example uses (§12.2). The question Aditya answered also named that two-vertex form
(L-2026-12-21-a).

## 14. Open method questions

Each needs Aditya's decision through the gate. The current method is listed first.

1. **Which model is "the" model.** The free-weight fit $W \Phi$ is scored; the sum-to-one family $W_a \Phi$ is plotted and would feed an LMI
   (§9.1). Options: report both; fit with sum-to-one as a constraint inside the joint fit; project in a gauge-invariant way.
   *2026-11-21: Aditya approved fitting in vertex form (§9.5). Whether it replaces the free fit in the reported tables is open.*
   *2026-11-22: Aditya chose $`r + 1`$ vertices around the free fit (§9.6) for scripts 13, 14 and 18. There the scored model and the
   vertex model are now the same.*
   *2026-12-07: Aditya: "in the math md, we have m2 TP-GDAR, free form which i dont want, its only relevant to have M3. Convex
   form". The first part now states the model in convex form only (M2). The default fit still computes in the free coordinates
   (O2) and writes its operators exactly in the convex form (O3).*
2. **One $\Sigma$ rule for every table** (§8.2): own $\Sigma$ per model, or GDAR's $\Sigma$ for all.
   *2026-12-21: settled for the paper. Aditya approved each model's own $\Sigma$ in Table III and one shared $\Sigma$ in the model B
   section (§8.2, number 6 of `docs/APPROVALS_PAPER_2026-12-19.md`).*
3. **The rank 3 vertex rule** (§9.3): the hull-edge triangle; the true minimum-area enclosing triangle; or vertices chosen under
   graph constraints so that no vertex dominates, keeping the convex hull (Aditya's next ask, 2026-11-05).
   *2026-11-21: §9.5's spread penalty is the first such rule ("dominate" read as a vertex far outside the data). Bounds on each
   vertex's edge strengths remain a possible later constraint.*
   *2026-11-22: in scripts 13, 14 and 18 the vertices are now §9.6's regular simplex, with rotation and tightness as parameters
   (Aditya: "the tightness and rotation of hull will be our parameter"). Same day, Aditya chose "All vertices stable": $`\tau = 1`$ and
   the smallest rotation whose vertices are all stable (approved). Where no rotation gives that (11-11 lit trials with evoked
   removed, ranks 2 and 3: largest vertex radius 1.025 and 1.028), the least unstable is kept and flagged; what to do there is
   open. The rule can pick quite different rotations in different folds (script 18's fold-to-full vertex match fell to 0.70 in
   one fold).*
   *2026-12-01, with the default fit ($`\Delta = 1`$ and the step mask, §2.4): the same two fits have no stable rotation (least unstable
   vertex 1.027 at rank 2, 1.001 at rank 3; `cache/14_run_overlap1_mask_9ms.log`). Script 18's lowest fold-to-full vertex match is
   0.91 evoked left in and 0.98 removed, and every fold's vertices are stable (`cache/18_run_overlap1_mask.log`).*
   *2026-12-22, 08-23 and 11-11 refitted with 3 ms kernels and the bad-trial rule: all 12 fits have a stable rotation, those two
   included (`out/36_rerun_compare.log`). 11-12 had one in every fit before; it is not refitted yet.*
4. **Gauge** (§6.4): unit-RMS columns or orthonormal columns. It matters only through §9.1.
5. **$K = 16$ at the top of the CV grid** (§8.4); GDAR's held-out $\ell$ still rises at $K = 32$.
   *2026-12-21: approved as a choice, not an optimum (number 7 of the approvals page); the paper says so.*
6. **The 1% shrink of the scoring $\Sigma$** (§8.2).
   *2026-12-21: approved as part of §8.1 to 8.3 (number 6); its effect was not measured.*
7. **Starts** (§6.5): pooled only, or pooled and svd, on real data.
   *2026-12-21: pooled only on the recordings, approved with §6 (number 5).*
8. **Masking** (§1.1): the `noart` steps at target onset; the near-empty plan 1/4 bin on 11-11.
   *The step mask was approved on 2026-11-23 and became the default on 2026-12-01. Still open: plan 1/4 on 11-11 keeps 243 unlit and
   228 lit targets (1,226 and 1,266 weighted with $`\Delta = 1`$).*
9. **Review M1, M3 to M5** (ridge chosen with a test fold; `fit_windowed` averages coefficients where its docstring says it
   concatenates; the soft sum-to-one in `_barycentric`; the hold operator inside h-step VAF).
10. **Strict diffusion or edge-wise** (§4.4), open since stage 1. The IOS work uses Felix's symmetric class instead of either.
11. **The rest vertex of script 14** (§11.4): with 3 or more vertices, the vertex with the largest mean hold weight. Made while
    coding. *Approved 2026-12-21 (number 8 of the approvals page).*
12. **The gain the evoked removal leaves on the null** (§8.7): +0.0207 at rank 3 with evoked removed, with or without the wave.
    Not explained.
    *2026-12-19: suspected cause, the kernels' 9 ms bins, which make the subtracted wave move in steps (§3). The test is 3 ms bins on
    the null without a wave; it waits for Aditya's approval (L-2026-12-19-c).*
    *2026-12-21: approved and tested. With 3 ms kernels the rank 3 gain on this null is −0.0058 (0.0002), so the 9 ms steps
    made it (§3, "The 3 ms checks").*
13. **Bins or no bins, and how events enter** (§15, proposed 2026-12-03): the clock without bins (A), or weights read from the
    data with brief event kicks as inputs (B).
14. **Channel 0 on 11-12** (§1.1): used now. Its match $c$ to its 7 graph neighbours is 0.45 to 0.72 over the 320 trials (median 0.59;
    the other channels' medians are 0.92 to 0.99), and its trace has 0.33 times the size of its neighbours' mean (the others 0.91 to
    1.21). The bad-trial rule compares each channel with its own median, so it cannot find a channel like this. Dropping it means
    refitting every 11-12 result (found 2026-12-22, L-2026-12-22-b).
    *2026-12-22: proposed, not approved: the same match compared across the channels of a run, with the same cut of 4 spreads. It
    drops channel 0 on 11-12 and none of the other 81 channels of the four runs (`scripts/35_bad_channels_card.py`; block in
    L-2026-12-22-d).*
15. **The first sweep of the joint fit** (§6.3): $J$ can rise at the first sweep, which an exact $\Phi$-step would not allow. Likely
    cause, from reading `fit_sym_tp`: the jitter is $10^{-10}$ times the mean diagonal of the whole system (§4.2). At the first sweep
    the starting $\varphi_2, \dots, \varphi_r$ have unit norm in the pooled metric, so their weights are far larger than those of
    $\varphi_1$, and so are their blocks of the system. The jitter is then no longer small for $\varphi_1$. From the second sweep on
    the weight columns have unit RMS (§6.4). The fix would be to rescale them before the $\Phi$-step as well. Its effect on the gains has not
    been measured, and nothing has been changed (found 2026-12-22, L-2026-12-22-e).

## 15. Proposed: a fit without bins, with event kicks (B coded for synthetic checks)

Written 2026-12-03 at Aditya's request ("Yes, write it up"). Model B was coded on 2026-12-04 for the synthetic checks (§15.9);
nothing else here is. His questions: "why bin? we could do a single
shot system ID over whole data set with the weight constraint ?" and "we will not have input info so we wont be able to identify
what cause the dynamics to get perturbed, how to tackle it, add input through kick added by motion or phase change?". The weights
stay convex in every model below: $\lambda_v \ge 0$ and $\sum_v \lambda_v = 1$ ("its actually a convex hull constraint",
2026-12-03). Notation as in the first part (D, M, O): trial $i$, target $x_i(k+1)$, regressor $z_i(k)$, vertex operators
$\Theta_v = \Theta(\psi_v)$.

### 15.1 What the bins do now

At $\Delta = 0$ the joint fit (§6.1) is already one objective over every target of every trial:

```math
J(W, \Phi) = \sum_{i} \sum_{k} \Big\lVert x_i(k+1) - \sum_j W_{g_i(k),\thinspace j}\thinspace \Theta_j\thinspace z_i(k) \Big\rVert^2_{\Sigma^{-1}} + \text{const},
```

where $g_i(k)$ is the §2.3 bin of target $x_i(k+1)$.

The bins fix one thing: the weights are piecewise constant in warped time, one vector per bin, the same on every trial. Three
reasons led to that:

- The TP model transformation starts from a grid: "The first step samples the given functions over a hyper rectangular grid"
  (Baranyi 2004, p. 391, Method 3, step 1, eqs. 33 and 34; the PDF is in `docs/`).
- Each bin's weights rest on many targets: 4,167 to 11,586 per bin (hard counts) on the default 11-12 fit
  (`cache/13_vertices_H_2021-11-12_overlap1_mask.pkl`). The hull of §9.6 is wrapped around 16 averaged points.
- The fit and all 5 folds run from 16 Gram matrices.

Two side effects. With $\Delta = 1$ (§2.4) the fit weights each sample into its own bin and the nearer neighbour, but each sample is
scored with its own bin's operator, so the fitted objective is not the likelihood of the scored model. And the warped clock is not
causal: in the move phase $\tau = 8 + 4\thinspace (t - t^{\mathrm{go}}_i)/(t^{\mathrm{touch}}_i - t^{\mathrm{go}}_i)$, so it needs the touch
time before the touch happens.

### 15.2 Model A: the clock without bins

The operator changes linearly in warped time between bin centres:

```math
\Theta(\tau) = \sum_g a_g(\tau)\thinspace \Theta_g, \qquad
\Theta_g = \sum_j W_{gj}\thinspace \Theta_j \ \ \text{(free fit)} \ = \sum_v \lambda_{gv}\thinspace \Theta_v \ \ \text{(vertex form)}, \qquad
\lambda(\tau) = \sum_g a_g(\tau)\thinspace \lambda_g ,
```

with the vertex form of §9.6.

| symbol | meaning |
|---|---|
| $\tau$ | warped time of a target, in bins (§2.4) |
| $a_g(\tau)$ | the §2.4 weights at $\Delta = 1$. They are linear interpolation between the bin centres $g + \tfrac12$, flat on $[0, \tfrac12)$ and $[15\tfrac12, 16)$: over 160,000 values of $\tau$, `bins.overlap_weights(τ, 1, 16)` and those interpolation weights differ by at most 8.9e-16 (scratch check, 2026-12-03) |
| $\Theta_g$, $\lambda_g$ | operator and convex weights at bin centre $g$, as now |

$\lambda(\tau)$ is convex: $\lambda_v(\tau) = \sum_g a_g(\tau)\thinspace \lambda_{gv} \ge 0$ because $a_g \ge 0$ and $\lambda_{gv} \ge 0$, and
$\sum_v \lambda_v(\tau) = \sum_g a_g(\tau) = 1$. So the §9.6 hull of the 16 bin centres holds every $\tau$, and
$\Theta(\tau) = \sum_v \lambda_v(\tau)\thinspace \Theta_v$ exactly.

The fit uses the model it scores:

```math
\begin{aligned}
J_A(W, \Phi) &= \sum_{g, g'} (W_g \Phi)\thinspace H_{gg'}\thinspace (W_{g'} \Phi)^\top - 2 \sum_g (W_g \Phi)\thinspace h_g , \cr 
H_{gg'} &= R^\top \big(G_{gg'} \otimes \Sigma^{-1}\big) R, \qquad G_{gg'} = \sum_{(i,k)} a_g(\tau_{ik})\thinspace a_{g'}(\tau_{ik})\thinspace z_i(k)\thinspace z_i(k)^\top , \cr 
h_g &= R^\top \mathrm{vec}\big(\Sigma^{-1} C_g^\top\big), \qquad C_g = \sum_{(i,k)} a_g(\tau_{ik})\thinspace z_i(k)\thinspace x_i(k+1)^\top .
\end{aligned}
```

$G_{gg'}$ is zero unless $\lvert g - g' \rvert \le 1$, so the fit runs from 31 Gram matrices (16 own, 15 neighbour pairs) instead of 16.

- W-step ($\Phi$ fixed): $\sum_{g'} \big(\Phi H_{gg'} \Phi^\top\big) W_{g'}^\top = \Phi\thinspace h_g$ for every $g$, one block-tridiagonal system in
  all of $W$ ($16r$ unknowns). The bins are no longer solved one at a time, because a target near a bin edge is predicted by two
  bins.
- $\Phi$-step ($W$ fixed): block $(j, j')$ $= \sum_{g, g'} W_{gj} W_{g'j'} H_{gg'}$, right side block $j$ $= \sum_g W_{gj}\thinspace h_g$,
  solved as in §6.3.
- Both are exact block minimisers, so $J_A$ never increases. Gauge, starts and stopping as §6.4 to §6.6; $\Sigma$ as §6.1.
- Held-out targets are scored with $\Theta(\tau)$ at their own $\tau$ (§8.1).

**Limiting case:** with the one-hot weights of §2.3 every $G_{gg'}$ with $g \ne g'$ is zero and $J_A$ is §6.1's $J$.

**What A estimates:** the same schedule as now, shared by all trials, as a continuous function of warped time. It removes the
mismatch between fit and score of §2.4. It is still tied to the clock.

### 15.3 Model B: weights from the data, with event kicks

No clock. Every trial has its own weights, constant within windows, and the task events enter as brief inputs (kicks):

```math
\begin{aligned}
x_i(k+1) &= \sum_v \lambda_{i,\omega(k),v}\thinspace \Theta_v\thinspace z_i(k) + \kappa_i(k) + e_i(k), \qquad e_i(k) \sim \mathcal{N}(0, \Sigma), \cr 
\kappa_i(k) &= \sum_q \sum_{\ell=0}^{L-1} b_{q,\ell}\ \mathbb{1}\big[k = k_{iq} + \ell\big], \cr 
\lambda_{i,\omega} &\in \Delta_V = \Big\lbrace \lambda : \lambda_v \ge 0,\ \sum_v \lambda_v = 1 \Big\rbrace .
\end{aligned}
```

| symbol | meaning |
|---|---|
| $i$, $k$ | trial; sample index (the target is $`x_i(k+1)`$) |
| $\omega(k)$ | the window holding target $x_i(k+1)$: consecutive blocks of $w$ targets within a trial |
| $V = r + 1$ | vertices; each $\Theta_v = \Theta(\psi_v)$ symmetric and graph-supported (§4.1), $K = 16$ |
| $\lambda_{i,\omega}$ | convex weights of window $\omega$ on trial $i$ |
| $q$ | an event. On IOS the phase changes: target onset, go and touch, which start phases $q = 1, 2, 3$ of D6. Motion onset where a movement trace exists |
| $k_{iq}$ | sample index of event $q$ on trial $i$. The kick at $k$ drives $x(k+1)$, the input timing of §0 |
| $L$ | kick length, in samples |
| $b_{q,\ell} \in \mathbb{R}^{N}$ | kick of event $q$, $\ell$ samples after it, in µV, the same on every trial |
| $\mu \ge 0$ | spread penalty on the vertices, as §9.5 |
| $n_{\mathrm{tr}}$ | number of training targets, so $\mu$ is per sample, as §9.5 |

```math
J_B(\Lambda, \Psi, b) = \sum_i \sum_k \Big\lVert x_i(k+1) - \kappa_i(k) - \sum_v \lambda_{i,\omega(k),v}\thinspace \Theta_v\thinspace z_i(k) \Big\rVert^2_{\Sigma^{-1}}
+ \mu\thinspace n_{\mathrm{tr}} \sum_v \lVert \psi_v - \bar\psi \rVert^2_{\bar H} ,
```

with $\Lambda$ all the window weights, $\Psi = [\psi_1; \dots; \psi_V]$ the vertices and $\bar\psi$ their mean.

A kick enters the target $x(k+1)$, so through the lags it reaches every later prediction: the network spreads and damps it. The
evoked kernels of §3 instead are subtracted from $x$ before the fit, regressors included, so the network never sees them.

**Steps,** each an exact block minimiser, so $J_B$ never increases:

**$\lambda$-step,** every window: the window's own loss,
$\lambda_{i,\omega} = \arg\min_{\lambda \in \Delta_V} \sum_{k \in \omega} \lVert x_i(k+1) - \kappa_i(k) - \sum_v \lambda_v \Theta_v z_i(k) \rVert^2_{\Sigma^{-1}}$,
a quadratic in $\lambda$ with a $V \times V$ matrix. Solved exactly by face enumeration (`simplex_qp`, §9.5); script 18 already
solves this, batched.

**$\Psi$-step:** §9.5's, with windows in place of bins:

```math
\Big( \sum_{i, \omega} \lambda_{i,\omega} \lambda_{i,\omega}^\top \otimes H_{i,\omega} + \mu\thinspace n_{\mathrm{tr}} \big(I_V - \tfrac{1}{V}\mathbf{1}\mathbf{1}^\top\big) \otimes \bar H \Big)
\begin{bmatrix} \psi_1 \cr \vdots \cr \psi_V \end{bmatrix} = \sum_{i, \omega} \lambda_{i,\omega} \otimes h_{i,\omega},
```

where $H_{i,\omega}$, $h_{i,\omega}$ are §4.2's forms of the window's statistics with $x(k+1) - \kappa(k)$ as the target. It needs
$V(V+1)/2$ weighted Gram sums $\sum \lambda_v \lambda_{v'} G_{i,\omega}$ (10 at $V = 4$), rebuilt every sweep from all targets.

**$b$-step:** with every channel free and one $\Sigma$ for all targets, the GLS solution is the residual averaged over trials,
$`b_{q,\ell} = \mathrm{mean}_i \big[ x_i(k+1) - \sum_v \lambda_v \Theta_v z_i(k) \big]`$ at $`k = k_{iq} + \ell`$ (masked
targets left out), wherever no two kicks overlap on a trial. Where they do (go and touch less than $L$ samples apart), the joint
least-squares solution.

**Start:** the vertices of the current fit (§9.6), weights from script 18's window solver, $b = 0$. **Stop:**
$\lvert \Delta J_B \rvert \le 10^{-7} \lvert J_B \rvert$ or $n_{\text{iter}}$ sweeps. **$\Sigma$:** fixed during the fit, from the fixed network
fitted with kicks (§4.3 with the kick columns added), as §6.1 uses GDAR's $\hat\Sigma$.

**Held-out scoring:** test trials' weights from the causal window (the $w$ targets before $k$, as §10 test 3) and the training $b$.
The kicks are causal too: a kick follows its event, so it needs only event times that have already happened. Every row is scored
with one $\Sigma$, that of the fixed network with kicks on the training folds, on the same targets:

| row | weights | events |
|---|---|---|
| GDAR | none (one operator) | none |
| fixed network + kicks | none | kicks |
| current fit (§9.6) | clock, by bin | none (or §3 removal) |
| A | clock, interpolated | none (or §3 removal) |
| two-stage (script 18 now) | causal windows, on the binned vertices | none |
| B without kicks | causal windows | none |
| B with kicks | causal windows | kicks |

The evidence for a network that changes beyond the events is B with kicks against the fixed network with the same kicks.

**Control:** the quadratic-stability LMI of §12.2 holds at every $\lambda$ in the simplex, however fast $\lambda$ changes, and its
single gain needs no $\lambda$ at all. A controller with one gain per vertex,
$u(k) = -\big(\sum_v \lambda_v(k) F_v\big)\thinspace \xi(k)$ with $\xi$ the lag state of §12.1 (Baranyi 2004, eq. 14), needs $\lambda(k)$
as it happens; B's causal weights give it with no clock and no event time that has not yet passed.

**Size on 11-12** (default sample set: 166,332 targets, $N = 22$, 4 reach directions): the rank 3 binned model has 3,495 numbers.
Windows of 10 targets add about 49,900 weights (about 16,600 windows, 3 free weights each). Kicks shared by the directions add
$22 \times L \times 3$ numbers: 66, 198 and 660 at $L = 1$, 3 and 10; per direction, 4 times as many. The data hold 3.66 million
numbers.

### 15.4 What B needs: a size rule, a window, a kick length

- **Size.** At $\mu = 0$ the weight constraint does not fix the vertices. Any simplex that contains the fitted one fits at least
  as well: every old mix is still a mix, and a window whose own best fit lies outside can now reach it. So the fit grows the
  simplex until it holds every window's own best fit, and the vertices sit at the noisiest of about 16,600 windows ($w = 10$ on
  11-12) instead of around 16 averages. The same tie exists with bins (§9.5, Properties), where §9.6's regular simplex settles it.
  Proposed: $\mu$ chosen by held-out likelihood inside each training set, as §9.5, from
  $\lbrace 0, 10^{-3}, 10^{-2}, 10^{-1}, 1 \rbrace$. On script 15's synthetic plants $\mu = 10^{-3}$ and $10^{-2}$ moved §9.5's
  vertices away from the truth, so the synthetic checks of §15.7 include the size rule. B has no stability rule for its vertices:
  their spectral radii are reported, and a constraint would be new math.
- **Window.** $w$ sets how fast the network may change. Proposed: $w \in \lbrace 10, 20, 40 \rbrace$ targets (30, 60, 120 ms),
  chosen by held-out likelihood inside each training set. In script 18, with the binned vertices fixed, 60 and 120 ms gave about
  the same gain: +0.2253 and +0.2247 evoked left in, +0.2817 and +0.2831 removed, against the clock's +0.1671 and +0.2199
  (`cache/18_run_overlap1_mask.log`).
- **Kick length.** $L$ is the assumption that separates an input from a change of the network, so it is set, not fitted. A kick
  moves the state once and the network carries it on. A change of the network changes how every later target follows from its
  past. Anything lasting longer than $L$ after an event is credited to the network. Held-out likelihood would tend to favour
  longer kicks, which can take over part of the dynamics. Proposed: report $L = 1$, 3 and 10 samples (3, 9, 30 ms), all shorter
  than the shortest window.

### 15.5 Inputs without event times

On data with no event times, kick times would have to come from the data: targets whose residual is far larger than $\Sigma$
predicts ($r(k)^\top \Sigma^{-1} r(k)$ above a $\chi^2_N$ quantile), or jumps in the estimated weights. A detected kick can be a real
fast change of the network, so this separates the two less well than known events do. Not proposed for IOS, where the events are
known. Listed for the general API (`docs/API_PLAN.md`).

### 15.6 Three ways to treat the evoked response

| | what is modelled | what the network sees |
|---|---|---|
| evoked left in (now) | nothing; the changing operator can take it up | the whole wave |
| evoked removed (§3, now) | free kernels per event and reach direction, one value per 3 ms sample (9 ms bins before 2026-12-21) over windows up to 2 s, fitted and subtracted before the fit | none of the fitted wave |
| kicks (proposed) | $b_{q,\ell}$ for $L$ samples after each event, inside the model | the kick, which it spreads and damps |

On the §8.7 null (fixed network plus each trial's wave, $\Delta = 1$, masked) the clock fit gains +0.0214 at rank 3, against
+0.2242 on the recordings. Window weights could also follow trial-to-trial changes in the wave, which that null does not contain.
Which of the three describes the recordings better is testable: fixed network with §3 removal against fixed network with kicks, on
the same held-out targets.

### 15.7 Checks before any real-data run

1. Synthetic: a fixed network driven by known kicks, no change of state. B with kicks gains nothing over the fixed network with
   kicks, and its weights stay near constant. B without kicks shows how much it takes up.
2. Synthetic: a planted two-vertex network that switches once per trial, at a different time on each trial, no kicks. B recovers
   each trial's switch time and the operators the trials visit (the family; the vertices are one choice of coordinates, §9.6),
   and its fitted kicks stay near 0.
3. Both together, with the size rule and the window chosen inside training sets.
4. Numerics: the $b$-step's closed form against brute-force least squares; the $\lambda$-step against `sym_tp.simplex_qp`; $J_A$
   and $J_B$ never increase; A equals §6 with one-hot weights; $V = 1$ with kicks equals the fixed network with kicks.
5. Null at the recordings' scale: the fixed network fitted with kicks, driven by Gaussian noise with its $\Sigma$, plus the fitted
   kicks, each trial's scaled by the factor that best fits that trial's own residual (least squares), so the null keeps the real
   trial-to-trial changes in kick size. Any gain of B with kicks on it is taken up input. (Rewritten in §15.12, proposed
   2026-12-13 and approved 2026-12-14: on 11-12 the kicks came out near 0, so the null now takes the evoked wave from §3's kernels.)

Limiting cases: $V = 1$ is GDAR plus kicks; $L = 0$ is B without kicks; $w$ equal to a whole trial gives one weight vector per
trial. Units: $b$ in µV like $x$; $\lambda$ and $\mu$ have none.

### 15.8 Decisions for Aditya

1. A: run next to the current fit and choose on the held-out numbers.
2. B's window: $w$ by held-out likelihood inside training sets, from $\lbrace 10, 20, 40 \rbrace$.
3. B's size rule: $\mu$ by held-out likelihood inside training sets, as §9.5.
4. Kick length: report $L = 1$, 3 and 10.
5. Events: target, go and touch; kicks shared by the 4 reach directions first, per direction as a check (the §3 kernels are per
   direction).
6. Order: the synthetic checks first, then A and B on 11-12 with script 18's folds, then the null.

The current fit (§9.6 on the 16 warped bins, $\Delta = 1$ with the step mask) stays the default until Aditya decides.

**Status:** proposed 2026-12-03. Model B (§15.3) approved 2026-12-04 for coding and for checks 1, 2 and 4 on simulated data
(§13, "Approve"). Model A, B on the recordings, check 3, the null and the choices above are not approved. Checks 1, 2 and 4
ran on 2026-12-04; results in §15.9. Check 3, with a stability rule for B's vertices, proposed 2026-12-07 in §15.10 and
approved 2026-12-10 ("Approve"); it settles items 2 and 3 on synthetic data only. It ran on 2026-12-10; results in §15.10.

### 15.9 Model B as coded (2026-12-04)

`gdar_tp/binless.py`: `fit_binless` (B), `fit_fixed` (the fixed network with kicks, and GDAR when there are no kicks),
`causal_weights` (held-out weights). Tests in `tests/test_binless.py`; synthetic checks in `scripts/21_binless_synthetic.py`.
Choices made while coding that §15.3 does not fix, for Aditya to check:

- **Event sample.** $k_{iq}$ is the first sample at or after the event. On the 3 ms grid (−500, −497, … ms) target onset falls
  between the −2 and +1 ms samples, so $k_{iq}$ is the +1 ms sample and the first target-onset kick enters the +4 ms target.
- **Windows.** Blocks of $w$ kept targets within a trial; the remainder (fewer than $w$) joins the trial's last block, so a
  window holds $w$ to $2w - 1$ targets.
- **Targets.** The default sample set (every target with a §2.3 bin), as §15.3 sized it. With the step mask the masked targets
  are left out of every sum.
- **$\Sigma$.** The fit uses the stage-1 $\Sigma$ of the fixed network with kicks (the $\Sigma$ that `fit_gls_pooled` returns, as the
  TP fits use GDAR's). Held-out rows are scored with the stage-2 residual covariance of the same fit, shrunk 1% toward its
  diagonal as §8.
- **The fixed network with kicks** profiles the kicks out: for a given $\Theta$ the best $b$ is the least-squares one, so
  $\Theta$ is fitted by §4.3's two stages on the statistics projected off the kick indicators $E$,
  $G_{zz} - Z^\top E\thinspace(E^\top E)^{+} E^\top Z$, and the same for $G_{zy}$ and $S_{yy}$. This is the joint minimiser over
  $(\phi, b)$ in both stages (Frisch, Waugh and Lovell's projection).
- **$\Psi$-step jitter.** The system is solved as $(A + \epsilon d I)\thinspace\psi = h + \epsilon d\thinspace\psi_{\text{old}}$, with
  $\epsilon = 10^{-10}$ and $d$ the mean diagonal of $A$. Where $A$ is well conditioned this moves $\psi$ by about $\epsilon$;
  directions the data leave undetermined stay where they were, so $J_B$ cannot rise through the jitter. (`fit_sym_tp_vertex`
  pulls such directions toward 0.)
- **$\lambda$-step guard.** A window keeps its old weights when the new ones are not better, as in `fit_sym_tp_vertex`.
- **Held-out windows** may use targets before −400 ms (any target with all its lags), as script 18 does. A window needs all
  $w$ targets before $k$ to exist.
- **The step mask and the target-onset kick.** The mask drops the targets from −2 to 61 ms. Kick $\ell$ after target onset
  enters the target at $4 + 3\ell$ ms, so for $L \le 20$ every target-onset kick falls inside the mask on the recordings and stays
  at 0 (checked 2026-12-04 with `step_mask` and `event_samples`). Those targets are not fitted at all, so this changes nothing
  else.
- **Computation.** Each Gram sum $\sum_t \lambda_{tv}\lambda_{tu}\thinspace z_t z_t^\top$ is formed as $(\sqrt{c}\thinspace z)^\top(\sqrt{c}\thinspace z)$
  with $c = \lambda_{v}\lambda_{u} \ge 0$, over the targets where $c > 0$. One sweep on 255 training trials (143,576 targets)
  takes about 4 s on 3 threads.

**Synthetic checks** (script 21, settings in its docstring): two sets of 320 trials × 667 samples on the 11-12 event times, each
trial mean-centred after 2,000 burn-in samples. Check 1: script 20's fixed network plus kicks ($L = 3$, $b_{q,\ell}$ drawn once
from $`\mathcal{N}(0, 4\Sigma)`$). Check 2: the default fit's hold 2/4 and move 2/4 operators, one switch per trial at a sample drawn
uniformly from −200 to 1000 ms, no kicks. Fold 0 of script 18's folds held out (65 trials). B is fitted for every
$w \in \lbrace 10, 20, 40 \rbrace$ and $\mu \in \lbrace 0, 10^{-3}, 10^{-2}, 10^{-1}, 1 \rbrace$ and all are reported; choosing them
inside training sets is check 3. Kick lengths: $L = 3$ and $L = 0$ on check 1, $L = 3$ on check 2. $L = 1$ and 10 were not run.

**Results** (2026-12-04, L-2026-12-04-c). Numbers from `cache/21_run.log`. The comparison of B with its start and the totals
over all fits come from `--summary` (`cache/21_summary.log`), and the figure `figures/21_binless_synthetic.png` from `--plot`.
Held-out gains are in nats per sample over GDAR, on the same 34,301 test targets within each check, with the SE over the 65 test
trials.

- **Check 1, B with kicks.** The truth gains +0.5238 (0.0058) and the fixed network with kicks +0.5203 (0.0058). B with kicks
  scores below the fixed network with kicks at every $w$ and $\mu$, by 0.1167 (0.0013) at $w = 10$, $\mu = 0$ and by
  0.0012 (0.0002) at $w = 40$, $\mu = 1$. The loss decreases as $w$ or $\mu$ increases. On the training windows, B's operators
  lie 0.23 to 0.27 nats per sample from the truth at $w = 10$, $\mu = 0$, and 0.0068 to 0.0099 at $\mu = 1$. The expected
  outcome (a gain of about 0, $\lambda$ near constant) holds only at $\mu = 1$, where B is 0.0012 to 0.0031 below. At small
  $\mu$ the weights move from window to window although the network does not change, which is consistent with the weights
  fitting noise.
- **Check 1, B without kicks.** It gains −0.1245 (0.0029) to +0.0041 (0.0007) over GDAR, against +0.5203 for the fixed
  network with kicks. On the training windows, the windows holding a kick have operators further from the truth than the
  other windows: 1.354 against 0.211 nats per sample at $w = 10$, $\mu = 0$, and 0.301 against 0.065 at $w = 40$, $\mu = 0$
  (with kicks fitted, 0.230 against 0.267 and 0.087 against 0.099). B without kicks puts part of each kick into the operator
  of the window that holds it, and this gives nothing on held-out trials, where the weights cannot know when a kick comes.
- **Kicks.** In check 1 the error of the fitted kicks, as a squared $\Sigma^{-1}$ norm summed over the 9 kicks, is 0.67 to
  0.71, against 0.78 from noise alone ($\sum_c N / n_c$ over the kick columns, $n_c$ the targets in column $c$). The true kicks
  measure 682.33. In check 2, which has no kicks, the fitted kicks measure 0.74 to 0.77, against the same 0.78.
- **Check 2, held out.** The truth gains +0.2045 (0.0045), and the §9.6 start with causal weights +0.1347, +0.1535 and
  +0.1555 at $w = 10$, 20 and 40. B is best at $\mu = 0.1$ for every $w$ (+0.1425, +0.1575, +0.1628), and there it is above
  the start with the same $w$ by 0.0078 (0.0016), 0.0040 (0.0014) and 0.0073 (0.0007). At $\mu \le 0.01$ B is below its
  start, by 0.0031 (0.0009) at $w = 40$, $\mu = 0.01$ up to 0.0723 (0.0020) at $w = 10$, $\mu = 0$. At $\mu = 1$ it is below by
  0.043 to 0.068. The fixed network with kicks gains −0.0006 (0.0002).
- **Check 2, the switch.** A step fitted to each training trial's window weights lands a median 9, 15 and 33 ms from the true
  switch at $w = 10$, 20 and 40, within $w$ samples in 97 to 100% of trials, at every $\mu$. On test trials the causal weights
  lag the switch by a median 15 to 21 ms ($w = 10$), 30 to 42 ms ($w = 20$) and 69 to 84 ms ($w = 40$). Every median error is
  positive, as weights from the $w$ targets before each target should give.
- **Check 2, the two operators.** At $\mu \le 0.01$ both true operators lie within 0.0090 to 0.0116 nats per sample of the
  fitted simplex; they are 1.0756 apart. At $\mu = 0.1$ the move 2/4 operator lies 0.031 to 0.053 outside it, and at
  $\mu = 1$ 0.262 to 0.266 (hold 2/4: 0.073 to 0.078). The window operators' mean distance from the segment between the two
  true operators is 0.070 to 0.180 at $\mu = 0$, 0.012 to 0.038 at $\mu = 0.1$ and 0.018 at $\mu = 1$.
- **Check 2, the levels of the weights** (added 2026-12-19, `scripts/30_check2_levels.py`, `out/30_check2_levels.log`; read from
  the saved fits, nothing refitted). Position is 0 at the true hold 2/4 operator and 1 at the true move 2/4 operator. At $w = 40$
  the median position of the training windows before and after the switch is 0.012 and 1.002 at $\mu = 0$, 0.029 and 0.995 at
  $\mu = 0.01$, 0.045 and 0.870 at $\mu = 0.1$, and 0.245 and 0.524 at $\mu = 1$. So the spread penalty sets the levels: it moves
  the vertices toward each other, and a convex mix cannot pass the outer two. At $\mu = 0.1$ the four vertices lie at 0.045,
  0.444, 0.446 and 0.870, and every training window lies between 0.045 and 0.870. Of the 247 windows that hold the switch, 53
  have all their weight on the middle two vertices, and the median over trials stays at 0.444 to 0.446 from −6 to +21 ms.
  Fig. 2a of the paper draws this fit. Not explained: the move side stops further from its operator (0.130) than the hold side
  (0.045).
- **Check 4, numerics.** In all 45 fits $J_B$ fell at every block step (largest relative change −5.2e-13), and the
  $\Psi$-step's quadratic form matched $J_B$ from the data to a relative 2.2e-11. 16 fits stopped at the 200-sweep cap (9 of
  30 in check 1, 7 of 15 in check 2), with a last relative change per sweep of 1.0e-7 to 4.6e-7 against the 1e-7 tolerance.
  Their scores are for the fit at the cap.
- **Stability.** In 11 fits a vertex has spectral radius at least 1, all at $\mu = 0$ or $10^{-3}$ (largest 1.221, check 2,
  $w = 10$, $\mu = 0$). The true operators have 0.9271 (check 1) and 0.9660 and 0.9652 (check 2). At $\mu \ge 0.01$ every
  vertex is below 1 (largest 0.989). B has no stability rule (§9.6's stable hull is not part of §15.3), and the window
  operators' radii were not computed.
- **Time.** 13,131 s for the 45 fits in 4 processes of 4 threads; one fit took 29 to 2,206 s.

**What the checks say.** On data with a known truth, B does what §15.3 asks of it. $J_B$ falls at every step, the kicks come
back to the noise level, the switch is found within a window, and at $\mu \le 0.01$ both operators are recovered. On held-out
trials, B beats its §9.6 start (check 2) and comes within 0.0031 of the fixed network (check 1) only when $\mu$ is large
enough, and the best $\mu$ differs between the two truths (0.1 in check 2, 1 in check 1). So $w$ and $\mu$ have to be chosen
inside the training trials (check 3) before B is fitted to the recordings. Without kicks, the weights take up part of each
kick in the window that holds it and gain nothing held out. Weights that do not see when an input comes cannot stand in for it.

### 15.10 Check 3, with a stability rule for B's vertices (proposed 2026-12-07, approved 2026-12-10)

Written 2026-12-07 at Aditya's request ("Yes, write it up", to writing up check 3 with the stability question). Approved by
Aditya 2026-12-10, "Approve", after the gate block and before any code. Coded in `scripts/22_binless_check3.py`
(L-2026-12-10-a); the picture card is `docs/method-cards/L-2026-12-10-a.png`.

**What it decides.** §15.3 leaves two settings of B open: the window $w$, which sets how fast the network may change, and the
spread penalty $\mu$, which sets how far apart the vertices may sit. §15.4 proposed to choose both by held-out likelihood inside
each training set, and §15.9 found that the best $\mu$ differs between truths (0.1 when the network switches, 1 when it never
changes). Check 3 runs that choice on synthetic data whose truth is known, before any recording is fitted.

**Data.** Four synthetic sets, each of 320 trials on the 11-12 event times, simulated as in §15.9 (script 21's `simulate`, with
2,000 burn-in samples and each trial mean-centred).

| set | network | kicks | seed |
|---|---|---|---|
| 1 | §15.9's check 1, one operator that never changes | $L = 3$ samples after target, go and touch | 1 (§15.9's data) |
| 2 | §15.9's check 2, hold 2/4, then move 2/4 from a sample drawn uniformly from −200 to 1000 ms | none | 2 (§15.9's data) |
| 3a | as set 2 | as set 1, with $`b_{q,\ell} \sim \mathcal{N}(0, 4\Sigma)`$ and set 2's $\Sigma$ | 3 |
| 3b | as set 2, but the switch is at each trial's go sample | as set 3a | 4 |

In set 3b the change of network and the go kick first reach the same target, $`x_i(k^{\mathrm{go}}_i + 1)`$. It is the case
closest to what the recordings may contain, a change of network that starts with an input.

**The choice, inside the training trials.** Fold 0 of script 18's folds stays held out (65 trials), as in §15.9. Of the other
four, fold 1 (65 trials) validates and folds 2 to 4 (64, 64 and 62 trials, 106,871 targets) fit. This is the split §9.5 uses in
script 19 (validate on fold $f + 1 \bmod 5$). Every pair of the grid

```math
(w, \mu) \in \mathcal{G} = \lbrace 10, 20, 40 \rbrace \times \lbrace 0,\ 10^{-3},\ 10^{-2},\ 10^{-1},\ 1 \rbrace
```

is fitted on folds 2 to 4 as in §15.9, with every input from folds 2 to 4 alone: B with kicks of the true length $L = 3$, its
start (the §9.6 vertices of the binned rank 3 fit), the fit's metric $\hat\Sigma$ (stage 1 of the fixed network with kicks) and the
scoring covariance $`\Sigma_{\mathrm s}`$ (stage 2 of the same fit, shrunk 1% toward its diagonal). Each pair is scored on fold 1
with causal weights,

```math
\begin{aligned}
\ell_{\mathrm{val}}(w, \mu) &= \frac{1}{\lvert \mathcal{V} \rvert} \sum_{(i,k) \in \mathcal{V}} \log \mathcal{N}\Big( x_i(k+1) - \hat\kappa_i(k) - \sum_v \hat\lambda^{\mathrm c}_{ikv}\thinspace \Theta(\hat\psi_v)\thinspace z_i(k);\ 0,\ \Sigma_{\mathrm s} \Big), \cr 
\hat\lambda^{\mathrm c}_{ik} &= \arg\min_{\lambda \in \Delta_V} \sum_{k'=k-w}^{k-1} \Big\lVert x_i(k'+1) - \hat\kappa_i(k') - \sum_v \lambda_v\thinspace \Theta(\hat\psi_v)\thinspace z_i(k') \Big\rVert^2_{\hat\Sigma^{-1}} .
\end{aligned}
```

| symbol | meaning |
|---|---|
| $\mathcal{V}$ | fold 1's targets that have a bin and at least 40 targets before them (34,170, the same for every pair and every set) |
| $`\hat\psi_v`$, $`\hat\kappa_i(k)`$ | the vertices, and the kicks of §15.3 with the fitted $b$, from folds 2 to 4 |
| $`\hat\lambda^{\mathrm c}_{ik}`$ | causal weights, from the $w$ targets before $k$ only (§15.3) |
| $\hat\Sigma$, $`\Sigma_{\mathrm s}`$ | the fit's metric and the scoring covariance, both from folds 2 to 4 |

**The rule.** Among the pairs whose vertices are all stable, the one with the best validation score is chosen,

```math
(\hat w, \hat\mu) = \arg\max_{(w, \mu) \in \mathcal{G}_{\mathrm s}} \ell_{\mathrm{val}}(w, \mu), \qquad
\mathcal{G}_{\mathrm s} = \Big\lbrace (w, \mu) \in \mathcal{G} : \max_v \rho\big(\Theta(\hat\psi_v)\big) \lt 1 \Big\rbrace ,
```

with $\rho$ the spectral radius of a vertex's companion matrix (§11.1), for the vertices fitted on folds 2 to 4. If no pair
qualifies, the pair with the smallest $`\max_v \rho`$ is chosen and flagged, as §9.6 does for its rotations. B is then refitted at
$(\hat w, \hat\mu)$ on all four training folds (143,576 targets) and scored on fold 0 as in §15.9. The refit's vertex radii are
reported, not filtered again.

**Fits.** Sets 1 and 2 need their 15 fits on folds 2 to 4. Their refit on folds 1 to 4 is one of §15.9's 45 fits, so it is read,
not rerun. Sets 3a and 3b need 15 fits on folds 2 to 4 each and then, on folds 1 to 4, B with kicks at $(\hat w, \hat\mu)$, B
without kicks ($L = 0$) at the same pair, and §15.9's other rows (truth, GDAR, the fixed network with kicks, the start). That makes
60 fits on folds 2 to 4 and 4 on folds 1 to 4. Unchanged from §15.9: B's fit as coded, $V = 4$, the 200-sweep cap and the
$10^{-7}$ tolerance.

**Reported, per set.**
- $`\ell_{\mathrm{val}}`$ and the largest vertex radius for all 15 pairs, and the chosen pair.
- On fold 0, the gain over GDAR of the chosen B, the fixed network with kicks, the start with the same $w$ and the truth. For
  sets 1 and 2, also the chosen pair against the best of §15.9's 15 in hindsight.
- The switch read off the weights (sets 2, 3a, 3b) and the kick error against the noise floor (sets 1, 3a, 3b), as in §15.9.
- On the chosen fit, the share of training windows whose operator $`\sum_v \lambda_{i\omega v}\thinspace \Theta(\hat\psi_v)`$ has
  spectral radius 1 or more. §15.9 did not compute it.

**Expected.** Sets 1 and 2 choose $\mu = 1$ and $\mu = 0.1$, the best $\mu$ in hindsight in §15.9 (both at $w = 40$). On sets 3a
and 3b, B with kicks beats the fixed network with kicks and its start, finds the switch within a window and fits kicks near the
true ones, and B without kicks scores below B with kicks. If B separates the switch from the go kick in set 3b, the kick length
does there what §15.4 asks of it.

**Stability.** In §15.9 a vertex had spectral radius 1 or more in 11 of the 45 fits, all at $\mu \le 10^{-3}$ (largest 1.221). At
$\mu \ge 0.01$ the largest was 0.989. The rule takes the criterion Aditya chose for §9.6's rotations ("All vertices stable",
2026-11-22) and applies it to the choice of $(w, \mu)$, not inside the fit. The fit and its exact block steps are unchanged, and a
pair whose vertices are not all stable cannot be chosen. The rule checks the vertices only. A convex mix of stable vertices can
still have spectral radius above 1, so the window operators' radii are reported.

**Sweep cap.** The 16 fits of §15.9 that stopped at the 200-sweep cap all had kicks ($L = 3$). Five were at $\mu = 0$, and 3, 3, 4
and 1 at the larger values; 9 were at $w = 10$. Over their last 50 sweeps $`J_B`$ fell by $8.3 \times 10^{-5}$ to
$2.8 \times 10^{-4}$ nats per training target (the fall of $`J_B`$ divided by twice the number of training targets). These are
changes of the training loss. They are smaller than the held-out differences the choice has to resolve, such as +0.0073 (0.0007)
at $\mu = 0.1$ against −0.0031 (0.0009) at $\mu = 0.01$, both over the start, in check 2 at $w = 40$. So the cap stays at 200.

**Compute.** Estimated from §15.9's fit times, scaled by the number of training targets, the 64 fits need 66,953 s of fit time,
about 4.6 h on 4 processes of 4 threads.

**Alternatives.**
1. No choice, all 15 pairs reported (§15.9, now). On the recordings this leaves $w$ and $\mu$ to be picked on the test trials.
2. Four inner splits, each of folds 1 to 4 validating once, scores summed. A steadier choice, at four times the inner fits.
3. The one-standard-error rule, which takes the largest $\mu$, then the largest $w$, within one SE of the best
   $`\ell_{\mathrm{val}}`$. It favours fewer changes of network. §9.5 does not use it.
4. The fixed network with kicks as one more candidate ($\mu \to \infty$). The choice would then decide whether the network
   changes, which is the comparison the recordings are for (B with kicks against the fixed network with kicks, §15.3). Kept
   apart.
5. Stability without this rule. Radii reported only (now). Or a smallest $\mu$ (drop $\mu \lt 0.01$), which fits both sets of
   §15.9 but rests on two synthetic truths and is not a statement about stability. Or a constraint inside the Ψ-step, which is
   new math. The set of stable operators is not convex, so the Ψ-step would lose its closed form.
6. Set 3b dropped, which saves 15 fits on folds 2 to 4 and 2 refits. But 3b is the only set where a change of network and an
   input start together.
7. A larger sweep cap, which buys more fit time for training-loss changes of order $10^{-4}$ nats per target.

**As coded (2026-12-10).** `scripts/22_binless_check3.py` reuses script 21's simulation, `fit_binless`, causal weights
and diagnostics; `gdar_tp/binless.py` is unchanged. Choices made while coding that the text above does not fix:

- **Sets 1 and 2, outer refit.** Rerun at the chosen pair, not read. Script 21 saved each fit's scores but not its vertices,
  which the window radii need. The rerun is the same fit from the same inputs, and its fold 0 score is compared with script 21's
  saved one. This makes 66 fits, not 64.
- **Inputs of the inner split.** Script 21's `prepare` and `start_vertices`, run on folds 2 to 4. Run on folds 1 to 4, the same
  code reproduces script 21's saved inputs and fold 0 rows exactly (quick run, 60 trials, 2026-12-10).
- **Draws in sets 3a and 3b.** `default_rng(3)` and `default_rng(4)`: the kicks first, then the switch samples (3a only), then the
  simulation's noise.
- **Reported $`\ell_{\mathrm{val}}`$.** Less the inner GDAR's score on the same targets, which is the same for every pair, so
  the choice does not change.
- **Window radii.** Exact eigenvalues of each training window's companion matrix (§11.1), for the chosen B with kicks.
- **Outputs** go to `out/`, not `cache/` (research-hub `rules/hub-research.md`, 2026-12-10).

**Results** (2026-12-10, L-2026-12-10-b). Numbers from `out/22_check3.log`. It holds the run, then the summary redone from the
saved fits with `--summary`, which adds five report-only lines (listed in the script's docstring). The figure is
`out/22_check3.png`. $`\ell_{\mathrm{val}}`$ is given in nats per sample over the inner GDAR on fold 1's 34,170 targets, with the
SE over its 65 trials. Fold 0 gains are over GDAR on 34,301 targets, with the SE over the 65 test trials. A difference between
two rows is paired over the same trials.

| set | chosen $(w, \mu)$ | fold 1: chosen less the next best stable pair | fold 0: truth | fixed + kicks | start, same $w$ | B with kicks | B less fixed + kicks | truth less B |
|---|---|---|---|---|---|---|---|---|
| 1 | 40, 1 | +0.0010 (0.0004), against (20, 1) | +0.5238 (0.0058) | +0.5203 (0.0058) | −0.0237 (0.0016) | +0.5191 (0.0058) | −0.0012 (0.0002) | +0.0048 (0.0004) |
| 2 | 40, 0.1 | +0.0056 (0.0008), against (20, 0.1) | +0.2045 (0.0045) | −0.0006 (0.0002) | +0.1555 (0.0040) | +0.1628 (0.0038) | +0.1634 (0.0037) | +0.0416 (0.0015) |
| 3a | 20, 0.1 | +0.0023 (0.0010), against (40, 0.1) | +0.9002 (0.0082) | +0.6779 (0.0068) | +0.1734 (0.0041) | +0.8541 (0.0077) | +0.1762 (0.0034) | +0.0461 (0.0013) |
| 3b | 40, 0.1 | +0.0040 (0.0010), against (20, 0.1) | +0.8515 (0.0073) | +0.6392 (0.0070) | +0.1593 (0.0040) | +0.8064 (0.0072) | +0.1672 (0.0030) | +0.0451 (0.0012) |

- **The choice.** Sets 1 and 2 chose $(40, 1)$ and $(40, 0.1)$, as expected. These are the pairs that were best on fold 0 in
  hindsight in §15.9. The refits at those pairs give script 21's fold 0 scores exactly (difference 0). Set 3a chose
  $(20, 0.1)$ and set 3b $(40, 0.1)$. Every chosen pair has $\mu \ge 0.1$. For sets 3a and 3b no other pair was refitted, so
  whether the choice was the best in hindsight there is not known.
- **The grid's edge.** The chosen $w$ is the grid's largest (40) in sets 1, 2 and 3b, and set 1's $\mu$ is also the largest (1).
  At the chosen $\mu$, $`\ell_{\mathrm{val}}`$ increases from $w = 10$ to 20 to 40 in those three sets (set 1, $\mu = 1$:
  +0.5127, +0.5137, +0.5147; set 2, $\mu = 0.1$: +0.1491, +0.1618, +0.1674; set 3b, $\mu = 0.1$: +0.7860, +0.8026, +0.8066). In
  set 3a it is largest at $w = 20$ (+0.8364, +0.8502, +0.8479). Sets 1, 2 and 3b might have chosen a larger $w$ (and set 1 a
  larger $\mu$) had the grid offered one.
- **The stability rule.** 16 of the 60 inner fits have a vertex with spectral radius 1 or more, all at $\mu \le 10^{-3}$ (largest
  1.214, set 3b, $w = 20$, $\mu = 0$). In every set the best pair of all 15 has all vertices stable, so the rule changed no
  choice. Check 3 therefore does not show what the rule does when an unstable pair scores best. On the four refits the vertex
  radii are 0.925 to 0.968 and no training window's operator has radius 1 or more: 0 of 3,488 windows in sets 1, 2 and 3b, 0 of
  7,076 in set 3a. The largest window radius is 0.927 in set 1 and 0.966 to 0.968 in the others (true operators 0.9271, and
  0.9660 and 0.9652).
- **Sets 3a and 3b against the expectations.** B with kicks beats the fixed network with kicks (table) and its start, by
  +0.6806 (0.0081) and +0.6471 (0.0072). B without kicks at the same pair gains +0.1886 (0.0033) and +0.1714 (0.0032) over GDAR,
  below B with kicks by 0.6655 (0.0076) and 0.6350 (0.0069). A step fitted to the training windows' weights lands within $w$
  samples of the true switch in 100% of trials (median 15 ms at $w = 20$ in set 3a, 33 ms at $w = 40$ in set 3b). On test trials
  the causal weights lag the switch by a median 39 and 72 ms (set 2: 33 and 78 ms).
- **Kicks, and the go kick in set 3b.** The kick error is a squared $\Sigma^{-1}$ norm summed over the 9 kicks, against
  0.78 from noise alone (0.26 per event). It is 0.67 in set 1, 0.74 in set 2 (no true kicks) and 0.86 in set 3a, with no event
  above 0.30. In set 3b it is 4.04, and 3.29 of it is the go kick's (target 0.37, touch 0.38). The go kick's true size in the same
  norm is 293.87. So where the switch and the go kick first reach the same target, B recovers the go kick to within a small part
  of its size but not to the noise level. This is consistent with B putting part of the switch's first effect into the go
  kick. Which way the error points was not measured.
- **Truth less B.** B with kicks is 0.0048 (0.0004) below the truth in set 1 and 0.0416 to 0.0461 below it in the three sets
  that switch. Where that gap comes from was not measured. The causal weights' lag at the switch is one candidate.
- **Numerics.** As in §15.9: $`J_B`$ fell at every block step in all 66 fits (largest relative change −6.2e-13), and the
  quadratic-form gap was at most 3.1e-11. 30 fits stopped at the 200-sweep cap (last relative change 1.1e-7 to 5.4e-7). Over
  their last 50 sweeps $`J_B`$ fell by $7.8 \times 10^{-5}$ to $7.0 \times 10^{-4}$ nats per training target, against
  $8.3 \times 10^{-5}$ to $2.8 \times 10^{-4}$ for §15.9's 16. The four chosen inner fits and the six refits stopped before the
  cap (19 to 164 sweeps). Of the four next best stable pairs, only set 2's $(20, 0.1)$ stopped at the cap. Fit time was 75,147 s
  over the 66 fits (the estimate was 66,953 s for 64), and 19,775 s from start to end on 4 processes of 4 threads.

**What check 3 says.** On four synthetic truths, the choice made inside the training trials picked, for sets 1 and 2, the pair
that was best on the test trials in hindsight. On the two sets with both a switch and kicks, the B it chose beats the fixed
network with kicks by 0.176 and 0.167 nats per sample on test trials and is 0.046 and 0.045 below the truth. The stability rule never bound,
since unstable vertices came only with $\mu \le 10^{-3}$, and those pairs scored lower anyway. Two points are open before B is
fitted to the recordings. The grid's largest $w$ was chosen in three of the four sets. And when a switch starts with an event,
the fitted kick of that event takes up part of the switch (set 3b). Widening the grid would change approved math and goes
through the gate.

**Status:** approved 2026-12-10 ("Approve"); ran 2026-12-10. B on the recordings, model A and the null (check 5) stay
unapproved.

### 15.11 Model B on H 2021-11-12, with the choice nested in every test fold (proposed and approved 2026-12-11)

Written 2026-12-11 at Aditya's request ("Write the block", to writing the gate block for B on 11-12 with the $w$ grid question
inside it). Before writing, four questions; his answers, all the same day: all five test folds, with the choice nested in each;
the choice made at $L = 3$, then $L = 1$ and $L = 10$ refitted at the chosen pair; $w = 80$ added to the grid; evoked response
left in, with the kicks modelling it. Approved by Aditya 2026-12-11, "Approve", after the gate block and before any code (his
first "Approve" did not open the gate, whose check did not read the block's "Proposed" line; the block was posted again,
unchanged, and approved again). Coded in `scripts/23_b_recordings_size.py` (counts) and `scripts/24_binless_ios.py` (the run),
L-2026-12-11-b.

**What it decides.** Whether B with kicks predicts held-out recordings better than the fixed network with the same kicks. That
is §15.3's test of a network that changes beyond the events. It also places B next to the current fit's clock and script 18's
two-stage weights, on the same targets.

**Data.** H 2021-11-12, the 320 trials without stimulation: 22 channels (B14 dropped), `noart`, decimated to 3 ms, each trial
mean-centred (script 12's `load`). Evoked response left in. $K = 16$, the graph and basis of §4.1, $V = 4$. Targets: the default
sample set (a §2.3 bin) less the step mask (§1.1), 166,332 targets (RESULTS.md, 2026-12-01).

**Events and kicks.** Target onset, go and touch, $`k_{iq}`$ the first sample at or after the event (§15.9). One set of kicks for
the four reach directions. Under the step mask every target-onset kick with $L \le 20$ falls on masked targets (§15.9), so it has no
data and stays 0. In effect the kicks are those of go and touch.

**The split.** Script 18's five folds. For test fold $f$, the validation fold is $v = f + 1 \bmod 5$ and the other three fit, as
§9.5 and check 3 (which was this split for $f = 0$). Every input of a fit comes from its own training folds: the start (the §9.6
vertices of the binned rank 3 default fit, $\Delta = 1$ with the mask), $\hat\Sigma$ (stage 1 of the fixed network with kicks) and
$`\Sigma_{\mathrm s}`$ (stage 2 of the same fit, shrunk 1% toward its diagonal).

**The choice, in each test fold.** As §15.10, on the grid

```math
(w, \mu) \in \mathcal{G} = \lbrace 10, 20, 40, 80 \rbrace \times \lbrace 0,\ 10^{-3},\ 10^{-2},\ 10^{-1},\ 1 \rbrace ,
```

B with kicks of length $L = 3$ fitted on the three fit folds and scored on fold $v$ with causal weights ($`\ell_{\mathrm{val}}`$ of
§15.10). Chosen: the best $`\ell_{\mathrm{val}}`$ among the pairs whose 4 vertices all have spectral radius below 1; if none, the
least unstable, flagged. The chosen pair $`(\hat w_f, \hat\mu_f)`$ may differ between test folds; each is reported.

**The scored targets.** A target is scored, in validation and in test, when it has a bin, is not masked, has at least 80 targets
before it, and has an unmasked target among the 10 before it. This is script 18's rule (test 3) with 80 in place of 40, so that
every pair and every row is scored on the same targets. Script 18 scored 153,212 targets with 40
(`cache/18_run_overlap1_mask.log`). With 80, every trial loses its 40 earliest scored targets, all in hold, and the clock and
two-stage rows are recomputed on the smaller set. The count is measured before the run (below).

**Refit and test.** On the four folds other than $f$, at $`(\hat w_f, \hat\mu_f)`$: B with kicks at $L = 3$, B without kicks, and
B with kicks at $L = 1$ and $L = 10$. Each fit's $\hat\Sigma$ comes from the fixed network with kicks of the same $L$ (GDAR's for B
without kicks), as §15.3. Every row is scored on fold $f$ with the one $`\Sigma_{\mathrm s}`$ of the fixed network with kicks at
$L = 3$, so the rows differ only in their predictions. Rows:

| row | operator | weights | kicks |
|---|---|---|---|
| GDAR | one | none | none |
| fixed + kicks, $L = 1, 3, 10$ | one | none | fitted with it |
| clock | §9.6 vertices of the start | own bin's (script 18's clock row) | none |
| two-stage, $w = 10, 20, 40, 80$ | §9.6 vertices of the start | causal (script 18's rows) | none |
| B without kicks | B's vertices | causal, $`\hat w_f`$ | none |
| B with kicks, $L = 1, 3, 10$ | B's vertices | causal, $`\hat w_f`$ | B's |

**Statistics.** A row's gain is its log-likelihood less GDAR's, averaged over all scored test targets of the five folds (each
trial is tested once). Its SE is over the 320 trials, and a difference between two rows is paired over the same trials. Per-fold
gains and per-phase gains (as script 18) are listed too.

**Comparisons.** Primary: B with kicks less the fixed network with kicks, both at $L = 3$. Secondary: B with kicks less the
two-stage row at the same $w$ (does fitting the vertices on every target beat the binned vertices?) and less the clock; B with kicks
less B without kicks; $L = 1$ and 10 against $L = 3$.

**Also reported.** Per test fold: the 20-pair inner table with the largest vertex radius, and the chosen pair. On each refit: vertex
radii and the share of training windows whose operator has radius 1 or more (§15.10); the fitted kicks' size in the
$\Sigma^{-1}$ norm against what noise alone gives (there is no truth here); the weights averaged across trials aligned at go and at
touch.

**How to read it.** A gain of B with kicks over the fixed network with kicks fits a network that changes beyond the events. It is
not yet evidence for one: the weights could also be following trial-to-trial changes in the size of the evoked response. The null
of §15.7 (check 5) is built to tell these apart, and it is not part of this proposal. Check 3's set 3b also showed that a change
that starts at an event is partly taken up by that event's kick (MATH §15.10, Results).

**Fits and time.** 100 fits for the choice (5 test folds × 20 pairs) and 20 refits (5 × 4). For scale: check 3 ran 66 fits on
106,871 (choice) and 143,576 (refit) synthetic targets in 19,775 s on 4 processes of 4 threads. Before the run, a script counts the
scored targets per fold and estimates the fit time from check 3's per-target fit times. If the estimate is above 24 h on this PC, it
stops there and the estimate goes to Aditya first.

**Unchanged.** B's fit as coded (`gdar_tp/binless.py`), the 200-sweep cap and the $10^{-7}$ tolerance, the stability rule of
§15.10.

**Alternatives.**
1. Test fold 0 only, as check 3: about a fifth of the fits, 65 test trials, not on script 18's folds.
2. A separate choice at each of $L = 1$, 3 and 10: three times the inner fits.
3. The grid $\lbrace 10, 20, 40 \rbrace$ as approved for check 3: keeps script 18's 153,212 targets, but a choice of 40 is then the
   grid's edge, as in three of check 3's four sets.
4. Evoked removed by §3's kernels: the kernels refitted in every split, twice the fits.
5. Kicks per reach direction (four times the kick columns): later, as a check.
6. $\mu$ above 1: not needed, since the fixed network with kicks is the limit $\mu \to \infty$ and is a row.
7. Every row scored with GDAR's $\Sigma$, as script 18: §15.3 chose the fixed network with kicks' $\Sigma$, which is fitted with
   the kicks the B rows use.
8. The null (check 5) first.

**Counts and time** (`scripts/23_b_recordings_size.py`, `out/23_size.log`, 2026-12-11). Trials per fold 65, 65, 64, 64, 62. The
choice fits use 98,511 to 100,905 targets on 190 to 194 trials, the refits 132,356 to 134,115 on 255 to 258. With 80 targets
before, 140,412 test targets are scored over the five folds, against 153,212 with 40. The 153,212 matches script 18's count, which
checks the rule. All 12,800 targets lost are in hold (29,760 down to 16,960); the first scorable target moves from −281 ms to
−161 ms. Kick columns: no training target carries a target-onset kick at any $L$; each go kick is carried by all 320 trials, each
touch kick by 275 to 284. Estimated fit time 152,330 to 180,240 s, 11.1 to 13.2 h at check 3's ratio of fit time to wall-clock
time, under the 24 h stop.

**As coded (2026-12-11).** `scripts/24_binless_ios.py` reuses `gdar_tp/binless.py` unchanged and script 22's fold-subset
inputs. Choices made while coding that the text above does not fix:

- **Causal windows** use the unmasked targets among the $w$ before, including targets before −400 ms that have all their lags, as
  script 18 (§15.9, held-out windows). Script 22 used every target, since its synthetic sets had no mask.
- **Two-stage rows**: the causal weights on the start vertices use GDAR's $\hat\Sigma$, as script 21's start rows; script 18 used
  the binned fit's own GLS $\Sigma$.
- **Clock row**: the start's §9.6 bin weights by each target's own §2.3 bin, as script 18.
- **Window radii** on the $L = 3$ refit only, not every refit (about 0.17 s per window, and $L = 1$, 10 and B without kicks have as
  many windows).
- **Kick sizes**: the squared $\hat\Sigma^{-1}$ norm of each event's kicks, with $\hat\Sigma$ the fit's own, against
  $\sum_c N / n_c$ over that event's columns.
- **Outputs** go to `out/` (research-hub `rules/hub-research.md`).

**Results** (2026-12-11, L-2026-12-11-d). Numbers from `out/24_ios.log`; figure `out/24_ios.png`. $`\ell_{\mathrm{val}}`$ is in
nats per sample over the inner GDAR on the validation fold, with the SE over its trials. Test gains are over GDAR, pooled over
the five test folds: 140,412 targets of 320 trials, SE over trials, differences paired. None of the 140,412 targets was dropped
for a NaN row.

| test fold | chosen $(w, \mu)$ | $`\ell_{\mathrm{val}}`$ of the chosen pair | chosen less the next best stable pair (validation) | B with kicks, $L = 3$ (test) | two-stage, chosen $w$ (test) | B less fixed + kicks, $L = 3$ | B less two-stage, chosen $w$ |
|---|---|---|---|---|---|---|---|
| 0 | 40, 0.01 | +0.2913 (0.0536) | +0.0019 (0.0020), against (20, 0.01) | +0.2680 | +0.1972 | +0.2685 | +0.0708 |
| 1 | 20, 0.01 | +0.2651 (0.0212) | +0.0025 (0.0026), against (40, 0.01) | +0.2984 | +0.2261 | +0.2991 | +0.0724 |
| 2 | 40, 0.01 | +0.2954 (0.0402) | +0.0232 (0.0029), against (20, 0.1) | +0.2698 | +0.2130 | +0.2704 | +0.0569 |
| 3 | 40, 0.01 | +0.3008 (0.0333) | +0.0235 (0.0048), against (20, 0.1) | +0.3073 | +0.2508 | +0.3075 | +0.0565 |
| 4 | 40, 0.01 | +0.2696 (0.0222) | +0.0248 (0.0031), against (80, 0.01) | +0.3036 | +0.2470 | +0.3038 | +0.0566 |
| pooled | | | | +0.2893 (0.0168) | +0.2265 (0.0107) | +0.2897 (0.0168) | +0.0628 (0.0070) |

Other rows, pooled gain over GDAR: clock +0.1669 (0.0101); two-stage at $w = 10$, 20, 40, 80: +0.2071 (0.0108), +0.2272 (0.0108),
+0.2261 (0.0105), +0.2025 (0.0095); fixed + kicks at $L = 1$, 3, 10: −0.0001 (0.0000), −0.0004 (0.0001), −0.0013 (0.0002);
B without kicks +0.2897 (0.0168); B with kicks at $L = 1$ +0.2896 (0.0168) and at $L = 10$ +0.2885 (0.0168).

- **Primary comparison.** B with kicks less the fixed network with kicks, both at $L = 3$: +0.2897 (0.0168) nats per sample,
  positive in all five test folds (+0.2685 to +0.3075). B less the clock: +0.1224 (0.0229).
- **B against the two-stage row.** At the chosen $w$, B with kicks beats the start's binned vertices with causal weights by
  +0.0628 (0.0070), in all five folds (+0.0565 to +0.0724). The vertices fitted on every target predict better than the binned
  ones, with the same kind of weights.
- **The choice.** $\mu = 0.01$ in all five test folds; $w = 40$ in four and $w = 20$ in fold 1. No chosen pair is at the
  grid's largest $w$ or $\mu$. In folds 0 and 1 the chosen pair is within its SE of the next best stable pair, the same $\mu$ with
  the other of $w = 20$ and 40. $`\ell_{\mathrm{val}}`$ falls from $\mu = 0.1$ to 1 in every fold and at every $w$ (+0.0799 to
  +0.1175 at $\mu = 1$).
- **The stability rule.** 48 of the 100 choice fits have a vertex with spectral radius 1 or more, all at $\mu \le 0.01$ (largest
  3.568, fold 2, $w = 20$, $\mu = 0$); at $\mu = 0.1$ and 1 every vertex is stable. The rule changed the choice in folds 3 and 4: the
  best of all 20 pairs was $(20, 0.01)$, with $`\ell_{\mathrm{val}}`$ +0.3050 and +0.2732 and largest vertex radius 1.004 and 1.007.
  The rule moved both to $(40, 0.01)$. This is the first time the rule bound (check 3: never). On the five $L = 3$ refits the vertex
  radii are 0.965 to 0.994, and no training window's operator has radius 1 or more (0 of 3,163 to 6,497 windows per fold; largest
  0.983 to 0.994).
- **Kicks.** They add nothing on held-out trials. B with kicks less B without kicks: −0.0004 (0.0001); $L = 1$ less $L = 3$:
  +0.0003 (0.0001); $L = 10$ less $L = 3$: −0.0008 (0.0001); the fixed network with kicks is below GDAR at every $L$. The fitted
  kicks' sizes, in the squared $\hat\Sigma^{-1}$ norm summed over an event's kicks, are close to what noise alone gives: at $L = 3$,
  go 0.24 to 0.32 against 0.26 and touch 0.26 to 0.31 against 0.29; at $L = 10$, go 0.75 to 0.95 against 0.85 to 0.86 and touch
  1.05 to 1.27 against 0.96 to 0.99. The refits at $L = 0$, 1, 3 and 10 at one pair stopped after the same number of sweeps (fold 2:
  105 or 106) and have the same vertex radii to three decimals.
- **By phase**, gain over GDAR (hold, plan, move, post): B with kicks +0.236, +0.195, +0.368, +0.310; two-stage at the chosen $w$
  +0.187, +0.103, +0.308, +0.264; clock +0.161, +0.067, +0.213, +0.207. B's gain over the fixed network is largest in move.
- **Weights on the test trials** (figure, bottom two rows, B with kicks at $L = 3$). In every fold, the mean weight before go is
  spread over the vertices, with none dominant. After go one vertex's weight increases and stays the largest until touch, and after touch
  a second vertex's weight increases. Which vertex number plays each part differs between folds, since each fit labels its
  vertices independently. These are means over trials; single trials were not looked at.
- **Numerics.** $`J_B`$ fell at every block step in all 120 fits (largest relative change −1.5e-14), and the quadratic-form gap
  was at most 3.4e-11. 15 fits stopped at the 200-sweep cap (last relative change 1.2e-7 to 3.4e-6). All 15 are choice fits with
  $\mu \le 0.001$ and a vertex of radius above 1, so the rule excluded every one of them. The 20 refits stopped after 68 to 106
  sweeps. Fit time 103,773 s over the 120 fits, below the estimate of 152,330 to 180,240 s, and 26,819 s from start to end.

**What B on 11-12 says.** With $w$ and $\mu$ chosen inside the training folds, B with kicks predicts held-out trials of
H 2021-11-12 better than the fixed network with kicks by 0.29 nats per sample, in every test fold. It beats the binned vertices
with the same causal weights by 0.063. The kicks at go and touch take up nothing: their sizes are close to the noise level, and they
lower the held-out score slightly. So whatever is locked to the events here is carried by the weights and the vertices, not by
additive kicks. As "How to read it" says, this gain is not yet evidence of a network that changes: the weights could be following
trial-to-trial changes in the evoked response. The null of §15.7 (check 5) is built to tell these apart, and it is not approved.

**Status:** approved 2026-12-11 ("Approve"); ran 2026-12-11. Model A and the null (check 5) stay unapproved.

### 15.12 The null at the recordings' scale (check 5), with the evoked wave in place of the kicks (proposed 2026-12-13, approved 2026-12-14)

Written 2026-12-13 at Aditya's request ("Write the block", to writing the gate block for the null, check 5). Before writing, four
questions; his answers, the same day, each the default: the fixed network plus each trial's evoked wave with its size refitted on
every trial, not check 5 as §15.7 wrote it; one size per event (target onset, go, touch), fitted by least squares to the trial's own
data; $(w, \mu)$ chosen inside every test fold as on the recordings; one draw, seed 0. Approved by Aditya 2026-12-14, "Approve",
after the gate block and before any code. Coded in `scripts/25_null_scaled.py` (the null data and readout 5) and the `--null`
option of `scripts/24_binless_ios.py` (the run, readouts 1, 2 and 4), L-2026-12-14-a. The text below is the approved proposal,
unchanged; "As coded" at the end adds what the code does and what script 25 found, and "Results" what the run found
(L-2026-12-14-f).

**Why check 5 changed.** §15.7 built the null from the fixed network with kicks plus its fitted kicks, each trial's kicks scaled to
that trial. On 11-12 the fitted kicks came out close to the size noise alone gives, and B with kicks scored the same as B without
(−0.0004 (0.0001), §15.11). A null built from those kicks would hold almost no evoked response, so it could not show whether B's
weights follow the evoked response. This proposal takes the evoked response from §3's kernels, as §8.7's null does, and adds the
trial-to-trial changes in its size that §8.7's null lacks (§15.6).

**What it decides.** On 11-12, B with kicks ($L = 3$) scored +0.2897 (0.0168) nats per sample above the fixed network with kicks
($L = 3$), pooled over the five test folds (§15.11, `out/24_ios.log`). The null asks how much of that B gets from data that have a
fixed network and an additive evoked wave whose size changes from trial to trial, and nothing else.

**The null data.** For each of the 320 recorded trials $n$, with its own go and touch times and reach direction, and $k = 0, \dots, T - 1$:

```math
\begin{aligned}
\tilde x_n(k) &= y_n(k) + \sum_{q} \alpha_{n,q}\, m_{n,q}(k), \qquad q \in \lbrace \text{target onset}, \text{go}, \text{touch} \rbrace \cr 
y_n(k+1) &= \sum_{j=0}^{K-1} \hat A_j\, y_n(k-j) + e_n(k), \qquad e_n(k) \sim \mathcal{N}(0, \hat\Sigma) \text{ independent}, \qquad \text{2,000 burn-in samples dropped, seed 0} \cr 
m_{n,q} &= Z_{n,q}\, \hat\beta_q
\end{aligned}
```

and each $\tilde x_n$ is then mean-centred per channel, as the recordings are (D2).

- $\hat A_j$, $\hat\Sigma$: the GDAR fit (§4.3) to all 320 trials with the evoked response removed (§3, kernels fitted on all trials),
  $K = 16$. This is script 20's fixed network, unchanged (spectral radius 0.9271, `cache/20_run.log`). With the same seed and the
  same code, $y_n$ is script 20's draw.
- $Z_{n,q}$: the rows of trial $n$ and the columns of event $q$ in §3's design. $\hat\beta_q$: the rows of §3's $\hat\beta$ for those
  columns, fitted on all trials. So $m_{n,q}$ is the part of trial $n$'s fitted wave that belongs to event $q$, in µV, and
  $\sum_q m_{n,q} = m_n$ of §8.7.
- $\alpha_{n,q}$, no unit: the size of event $q$'s wave on trial $n$, fitted to the recorded trial $x_n$ (centred, D2) by least
  squares:

```math
\alpha_n = \arg\min_{\alpha \in \mathbb{R}^3} \sum_{k \in S} \Big\lVert x_n(k) - \sum_q \alpha_q\, \bar m_{n,q}(k) \Big\rVert^2 = \left(M_n^\top M_n\right)^{-1} M_n^\top \operatorname{vec}(x_n)
```

  $\bar m_{n,q}$ is $m_{n,q}$ less its own mean over the trial, per channel, since $x_n$ is centred. $S$ is the samples whose time
  lies outside −3..15 and 897..915 ms, the step windows of §1.1. $M_n$ stacks the three $\bar m_{n,q}$ over $S$ and the 22 channels
  as three columns, and $\operatorname{vec}(x_n)$ stacks $x_n$ the same way. A wave with no sample inside the segment (a touch whose
  window starts after +1500 ms) is left out of $M_n$ and keeps $\alpha = 1$; it adds nothing either way. $\alpha$ is not constrained,
  so a negative value flips that event's wave on that trial; the run counts them. $\alpha_{n,q} = 1$ for every trial and event is
  §8.7's null.

**What the null holds and what it doesn't.**

- The network never changes. Every null trial comes from the same linear system, driven by Gaussian noise of one covariance. What B
  gains on $\tilde x$ comes from the wave, from the changes in its size, or from chance.
- The wave keeps each trial's go and touch times, reach direction, and the three sizes that fit the recorded trial best. The ongoing
  activity in $x_n$ is large next to the wave (901.52 against 52.65 µV² per sample and channel, `cache/20_run.log`), so the fitted
  sizes carry estimation noise, which adds to their spread. The null then has more trial-to-trial change in size than the recordings'
  wave, and B can gain more on it. The run measures this noise by refitting $\alpha$ on the null trials, where the planted values are
  known.
- The null's variance is below the recordings': in script 20's draw, 773.48 µV² per sample and channel with the wave, against 955.22
  for the recordings (`cache/20_run.log`). The same wave on smaller noise also lets B gain more on the null. The proposal does not
  rescale the noise.
- Not in the null: trial-to-trial changes in the wave's timing or shape, sizes that differ between channels, noise whose covariance
  changes within a trial, and slow drift over the session. A gain on the recordings beyond the null's could come from any of these,
  or from a network that changes. This test can't tell them apart.

**The run.** `scripts/24_binless_ios.py` as approved in §15.11 and run on 2026-12-11, with $\tilde x$ in place of the recordings: the
same five folds, events, kick samples, step mask, scored targets, grid, choice rule, refits, rows, scoring $\Sigma_s$ and SEs. Every
input of a fit is fitted to the null data on its own training folds, as on the recordings. 100 fits for the choice and 20 refits;
the recordings' run took 26,819 s on 4 processes of 4 threads (`out/24_ios.log`). The 24 h stop rule of §15.11 stays.

**Readouts.**

1. Primary: $G_{\text{null}}$, the pooled gain of B with kicks ($L = 3$) less the fixed network with kicks ($L = 3$) on the null,
   with its SE over the 320 test trials, paired. Next to it $G_{\text{rec}}$ = +0.2897 (0.0168), and the difference
   $G_{\text{rec}} - G_{\text{null}}$ with SE $\sqrt{\text{SE}_{\text{rec}}^2 + \text{SE}_{\text{null}}^2}$. This treats the two runs as
   independent: the null's noise is drawn apart from the recordings, though its wave and sizes come from them.
2. Every row of §15.11 on the null, pooled, per fold and per phase, next to the recordings'.
3. B's weights on the null's test trials, aligned at go and at touch, next to the recordings'. On the recordings one vertex takes over
   after go and a second rises after touch (§15.11).
4. The choice on the null: the chosen $(w, \mu)$ per test fold, the vertex radii, and the folds where the stability rule binds.
5. Checks on the null data: variance per sample and channel against the recordings; $\alpha_{n,q}$ per event (mean, SD, quartiles,
   number below 0); $\alpha$ refitted on the null trials against the planted values (correlation and SD of the difference); $y$
   against script 20's draw, and $\tilde x$ with every $\alpha = 1$ against script 20's `X_wave` (largest differences, both should
   be 0); the per-event waves summed against §8.7's $m_n$; the closed form of $\alpha$ against `numpy.linalg.lstsq` on 10 trials.

**How to read it.**

- $G_{\text{null}}$ close to $G_{\text{rec}}$, the difference within about 2 SE: B's gain on 11-12 is about what a fixed network with
  this evoked wave gives, and this test leaves no evidence for a network that changes.
- $G_{\text{null}}$ well below $G_{\text{rec}}$: the recordings hold something this null lacks. A network that changes is one
  candidate, and the items under "Not in the null" are others.
- In between: the part of $G_{\text{rec}}$ the null leaves, with its SE.

Earlier evidence, not part of this test: on §8.7's null, which has no size changes, the binned clock fit (rank 3) gained +0.0214
against +0.2242 on the recordings (§15.6).

**Limiting cases.** $\alpha \equiv 1$: §8.7's null. $\alpha \equiv 0$: script 20's $y$ alone, where B should gain about 0 (check 1
showed this on synthetic data, §15.9). Units: $y$, $m$, $\tilde x$ in µV; $\alpha$ none.

**Code, after approval.** A new `scripts/25_null_scaled.py` builds the null data and runs the checks of readout 5 (`out/25_null.npz`,
`out/25_null.log`). `scripts/24_binless_ios.py` gets a `--null` option that reads `out/25_null.npz` in place of the recordings and
writes its outputs with `_null` in their names; its summary adds readout 1 against `out/24_ios.pkl`. A quick run (`--quick --null`)
comes first.

**Decisions for Aditya.**

1. The four answered before writing (the null's form, one size per event by least squares, the choice nested, one draw). Settled for
   this write-up, not approved.
2. Reading: "close" means a difference within about 2 SE. Proposed here.
3. The noise is not rescaled to the recordings' variance, and $\alpha$ is fitted by ordinary least squares, not with the samples
   whitened by the fixed network. Both choices give the null more room for B to gain. Proposed here.

**As coded (2026-12-14, L-2026-12-14-a).** `scripts/25_null_scaled.py` splits §3's design by event (columns 888, 488 and 444 for
target onset, go and touch, checked against the design's width), fits $\hat\beta$ with `remove_evoked`'s lines, refits script 20's
fixed network and draws $y$ with script 20's `simulate`, seed 0. $S$ is 655 of the 667 samples. Its checks (`out/25_null.log`):

- $y$ centred against script 20's `X_nowave`: largest difference 0; $\tilde x$ with every $\alpha = 1$ against `X_wave`:
  2.8e-14 µV; $\hat\phi$ and $\hat\Sigma$ against script 20's: 0. The per-event waves summed against §8.7's $m_n$: 2.3e-14 µV
  (largest $\lvert m_n \rvert$ 79.8 µV). Closed form of $\alpha$ against `numpy.linalg.lstsq` on trials 0 to 9: largest relative
  difference 4.1e-15.
- $\alpha$ per event (no unit): target onset fitted on 320 of 320 trials, mean 1.013, SD 0.564, 12 below 0; go 320 of 320, mean
  1.013, SD 0.996, 46 below 0; touch 317 of 320 (3 have no touch sample in the segment and keep 1), mean 1.017, SD 0.909, 40
  below 0.
- $\alpha$ refitted on the null trials against the planted values: correlation 0.848, 0.714, 0.685 and SD of the difference 0.362,
  0.946, 0.922 (target onset, go, touch). For go and touch the estimation noise in $\alpha$ is about as large as the spread of the
  fitted $\alpha$ across recorded trials (SD 0.996 and 0.909), so most of the null's trial-to-trial change in those two sizes is
  estimation noise. This is the effect "What the null holds" expected, and it makes the null harder for the recordings to beat.
- Variance per sample and channel: recordings 955.22 µV², null $\tilde x$ 797.61, $y$ alone 720.36, the scaled wave
  $\sum_q \alpha_q \bar m_q$ 76.33, the wave with every $\alpha = 1$ 52.65.

Script 24 with `--null` reads `out/25_null.npz` in place of the recordings and writes `out/24_ios_null*`; nothing else in its fits
or scoring changes (the recordings' summary, redone from `out/24_ios.pkl` after the change, matches the run's log line for line).
Its summary adds readout 1 and readout 2 (every row and difference pooled, per test fold and per phase, null next to recordings)
against `out/24_ios.pkl`, and the chosen $(w, \mu)$ next to the recordings'. Readout 3 is its figure, `out/24_ios_null.png`, laid
out as `out/24_ios.png`. The quick run (`--quick --null`, 60 trials, 3 sweeps, 132 s) ran end to end with no scored target lost
to a NaN row; its numbers are not results.

**Results** (2026-12-14, L-2026-12-14-f). Numbers from `out/24_ios_null.log` (the null) next to `out/24_ios.log` (the
recordings); figure `out/24_ios_null.png`. Readout 3's numbers come from `scripts/make_deck_figures_b.py`
(`figures/deck/b_numbers.json`), which reads both runs through script 24's functions and fits nothing. The run stopped once, out
of memory, after 108 of its 120 fits, and was resumed from the saved fits with the same settings (L-2026-12-14-e). Gains are over
GDAR fitted to the same data, pooled over the five test folds: 140,412 targets of 320 trials, SE over trials, differences paired.
None of the targets was dropped for a NaN row.

Readout 1, B with kicks less the fixed network with kicks, both at $L = 3$, nats per sample:

| | pooled (SE) | per test fold 0 to 4 |
|---|---|---|
| null, $G_{\text{null}}$ | +0.0861 (0.0067) | +0.0762 +0.0729 +0.1095 +0.0987 +0.0733 |
| recordings, $G_{\text{rec}}$ | +0.2897 (0.0168) | +0.2685 +0.2991 +0.2704 +0.3075 +0.3038 |
| $G_{\text{rec}} - G_{\text{null}}$ | +0.2037 (0.0181), 11.26 SE | |

Readout 2, the other rows, gain over GDAR (or the difference named), null then recordings:

| row | null | recordings |
|---|---|---|
| clock | +0.0296 (0.0032) | +0.1669 (0.0101) |
| two-stage, chosen $w$ | +0.0612 (0.0036) | +0.2265 (0.0107) |
| fixed + kicks, $L = 3$ | +0.0001 (0.0001) | −0.0004 (0.0001) |
| B without kicks | +0.0861 (0.0067) | +0.2897 (0.0168) |
| B with kicks, $L = 3$ | +0.0862 (0.0067) | +0.2893 (0.0168) |
| B with kicks less two-stage, chosen $w$ | +0.0249 (0.0033) | +0.0628 (0.0070) |
| B with kicks less clock | +0.0565 (0.0048) | +0.1224 (0.0229) |
| B with kicks less B without kicks | +0.0001 (0.0001) | −0.0004 (0.0001) |

- **Readout 1.** $G_{\text{null}}$ is above 0 and far below $G_{\text{rec}}$: the difference is +0.2037 (0.0181), 11.26 SE, and
  the smallest per-fold gain on the recordings (+0.2685) is above the largest on the null (+0.1095). By "How to read it" this is the
  in-between case: data with one fixed network and an evoked wave whose size changes from trial to trial give B a gain, and the null
  leaves +0.2037 (0.0181) of the recordings' gain unexplained. Two choices in the null give B more room to gain on it, not less
  (decision 3): its sizes $\alpha$ carry estimation noise that adds to their spread, and its variance is below the recordings'. The
  SE of the difference treats the two runs as independent.
- **Readout 2.** The clock, two-stage and B rows gain less on the null than on the recordings, and their order is the same: clock,
  then two-stage, then B. The fixed network with kicks gains about nothing on either run (at $L = 3$, null +0.0001 (0.0001),
  recordings −0.0004 (0.0001)), so it is the one row that is not lower on the null (corrected L-2026-12-15-a; the paper session
  found it, L-2026-12-14-h). The kicks add nothing to B on the null either (+0.0001 (0.0001)), though the null holds the evoked wave at every event. Their fitted
  sizes at $L = 3$ are above what noise alone gives (go 0.62 to 0.78 against 0.26, touch 0.44 to 0.54 against 0.29), unlike on the
  recordings. The wave is added to the output and lasts hundreds of ms, and a kick of $L = 3$ samples covers 9 ms after the event;
  this may be why the kicks take up so little of it. By phase (hold, plan, move, post), B with kicks less the fixed network with
  kicks: null +0.0953, +0.0643, +0.0799, +0.1069; recordings +0.2362, +0.1950, +0.3687, +0.3103. On the recordings the gain is
  largest in move; on the null it is largest in post and hold.
- **Readout 3, weights on the test trials.** The same role rule as the deck figure (approved 2026-12-14): in each test fold the
  vertex with the largest mean weight from 0 to 300 ms after go, and of the other three the one with the largest mean weight from
  250 to 450 ms after touch.
  - Recordings: the first holds a mean 0.64 to 0.69 of the weight from 0 to 300 ms after go (0.47 to 0.57 at go, highest 0.71 to
    0.77 at +186 to +246 ms). The second goes from 0.17 to 0.20 at touch to a mean 0.48 to 0.54 from 250 to 450 ms after touch.
  - Null: the first holds a mean 0.31 to 0.36 from 0 to 300 ms after go (0.23 to 0.38 at go). In fold 0 it rises from 0.23 at go
    to 0.45 at +189 ms. In folds 1 to 4 its window mean is below its value at go, and its highest mean weight is at the start of the
    window, 0.67 to 0.73 at −579 to −450 ms from go, not after go. The second goes from 0.31 to 0.38 at
    touch to a mean 0.32 to 0.44 from 250 to 450 ms after touch.
  - The rule picks the largest of four curves in the window it is then measured in, so these window means are biased upward on both
    runs; four equal weights would be 0.25 each. The rule is the same for both runs.
  - Left of about −300 ms from go the means cover the first few hundred ms of each trial: target onset is a median 400 ms before go
    (5th to 95th percentile −567 to −270 ms over the 320 test trials), and a trial's causal weights start at its $w$-th target. Fewer
    trials enter there (at least 22 at −600 ms in null folds 1 to 4, at least 42 on the recordings). On the null one vertex holds most
    of the weight in that stretch. This was not looked into.
  - As in §15.11: means over trials, single trials not looked at; the folds share training trials; vertex numbers differ between fits.
- **Readout 4, the choice.** Null: $(w, \mu) = (40, 0.1)$ in test fold 0 and $(80, 0.01)$ in folds 1 to 4. Recordings: $(40, 0.01)$
  in folds 0, 2, 3, 4 and $(20, 0.01)$ in fold 1. On the null four folds chose the grid's largest $w$, and at the chosen $\mu$ the
  validation score increases with $w$ in each of them (fold 1: +0.0418, +0.0815, +0.1001, +0.1076 at $w$ = 10, 20, 40, 80), so a $w$
  beyond the grid might score higher. The chosen pair is within its SE of the next best stable pair in folds 0 and 3 (+0.0003
  (0.0025), +0.0007 (0.0017)). The stability rule never bound on the null: in every fold the best of all 20 pairs was stable (on the
  recordings it bound in folds 3 and 4). 26 of the 100 choice fits have a vertex of radius 1 or more, all at $\mu \in \lbrace 0,
  0.001 \rbrace$ (recordings: 48, at $\mu \le 0.01$). The $L = 3$ refits' vertex radii are 0.927 to 0.942 (the fixed network's is
  0.9271; recordings' refits 0.965 to 0.994), and no training window has radius 1 or more.
- **Numerics.** $J_B$ fell at every block step in all 120 fits (largest relative change −8.9e-13), quadratic-form gap at most
  2.4e-12. 23 fits stopped at the 200-sweep cap (last relative change 1.1e-7 to 4.2e-7), all choice fits, none of them chosen: the
  five chosen pairs' choice fits stopped after 44 to 119 sweeps, the 20 refits after 60 to 105. Fit time 107,536 s over the 120 fits.

**What the null says.** On H 2021-11-12, B gains +0.29 nats per sample over the fixed network on the recordings and +0.09 on a
null made of one fixed network and each trial's evoked wave at its own fitted size. The recordings exceed the null by +0.204
(0.018), in every test fold. So a fixed network plus an evoked wave whose size changes from trial to trial gives part of B's gain,
not most of it. On the recordings one vertex's weight increases after go to about two thirds in every fold. On the null no vertex
takes most of the weight after go; in one fold of five the picked vertex's weight increases after go, to 0.45. A
network that changes is one explanation of the rest. Changes in the wave's timing or shape between trials, sizes that differ
between channels, noise whose covariance changes within a trial, and slow drift are others, and this test can't tell them apart.

**Status:** approved 2026-12-14 ("Approve"); coded; ran 2026-12-14 (resumed once). Model A stays unapproved.

## 16. A brain-like simulation for the Arbor talk (approved 2026-12-16)

Asked through Hub control for the Arbor job talk (Fri 2026-12-18). Aditya's words to the Arbor session on 2026-12-16, relayed by
Hub control: "make the simulation more brain looking"; "by that i mean make the candidate vertices network like"; "add flavor to
the stim as well and make the control simulation also more intribuing instead of all site stimulation". Simulation only: no
recorded data (Azadeh asked that no unpublished data be shown). Picture card: `scripts/card_26_brain_network.py`, which draws this
section's definitions and nothing else (`out/card_26_brain_network.png`, committed as `docs/method-cards/L-2026-12-16-e.png`).
Approved 2026-12-16 (L-2026-12-16-e). The scripts are
`scripts/26_brain_network.py` (simulation, fit, pairing) and `scripts/27_brain_control.py` (controller and tests).

### 16.1 What runs now

- **Script 08 (slide 23 now).** An 8 × 8 array with 8-neighbour links (420 links). Five grid operators: isotropic, rightward,
  upward, focal, synchrony, each scaled to spectral radius 0.8. They are mixed by hat weights on 5 knots. At each of 21 values of p
  there is one segment of 6000 samples, driven by noise of s.d. 0.1, with no input. The fit is per-p least squares on the array
  graph (`fit_grid`, absolute ridge $10^{-4}$), then HOSVD, rank from the largest gap, and an SPA hull with that many vertices.
  Pairing is by |corr| on the support, self-weights included. Re-run 2026-12-16: rank 5, mean |corr| 0.998 (L-2026-12-16-a).
- **Scripts 15 and 16 (in no talk yet).** A 3 × 3 grid, K = 2, symmetric TP-GDAR of rank 2. Script 15 has an input at every
  site; script 16 has 1 to 5 input sites. One fixed gain from §12.2's LMI (not yet approved) is compared with LQR gains. The loop
  is closed on the true plant.

### 16.2 The wiring $G$

There are $N = 24$ sites in 4 modules of 6. Module $m$ has a hub and five ring sites. The site index is $6(m-1) + k$, and the
hub is $k = 0$. $G$ is the set of ordered pairs $(i, j)$, read "$j$ drives $i$", whose weight $a_{ij}$ may be nonzero. Every
pair below is in $G$ in both directions.
- In each module, the hub and each of its 5 ring sites, and each ring site and its 2 ring neighbours: 20 links per module.
- Every pair of hubs: 12 links.
- Between neighbouring modules (1 and 2, 2 and 3, 3 and 4, 4 and 1), the two ring sites that face each other: 8 links.

That makes 100 links, plus the 24 self-weights $a_{ii}$. The fit is told $G$, as it is told the array graph now.

### 16.3 The five states

Each state starts as one weight per class of link (table), giving $\tilde A_v$. It is then scaled to its spectral radius
$\rho_v$: $A_v = (\rho_v / \rho(\tilde A_v))\thinspace \tilde A_v$. Weights are into a site from the site named second, so
"ring to hub" is $a_{h,r}$.

| State $v$ | self | ring to hub | hub to ring | ring to ring | hub to hub | facing ring sites | $\rho_v$ |
|---|---|---|---|---|---|---|---|
| 1 Segregated | 0.5 | 0.1 | 0.1 | 0.1 | 0 | 0 | 0.9 |
| 2 Feedforward | 0.5 | 0.05 | 0.05 | 0.05 | 0 | 0.4 one way: 1 to 2, 2 to 3, 3 to 4 | 0.9 |
| 3 Focal | 0.5 | 0.2 in module 1, 0.03 in the others | as ring to hub | as ring to hub | 0.03 | 0 | 1.03 |
| 4 Hubs | 0.4 | 0.15 | 0.15 | 0.02 | 0.25 | 0 | 0.9 |
| 5 Global | 0.45 | $0.45 / d_i$ on every link of $G$ into site $i$ | | | | | 1.03 |

For Global, $\tilde A_5 = 0.45\thinspace I + 0.45\thinspace D^{-1} A_G$, as script 08's synchrony. Here $A_G$ is the 0/1 matrix
of $G$'s links and $D$ its row sums $d_i$.

The states are mixed as in script 08:

```math
A(p) = \sum_{v=1}^{5} w_v(p)\thinspace A_v,
```

with $w_v$ the hat weights on knots $0, 0.25, 0.5, 0.75, 1$, in the table's order. Each state is the only one active at its knot,
so the five are the true vertices. Focal and Global have $\rho_v \gt 1$: on their own, activity in them grows without bound. This
gives the controller something to stop. Script 15's "two unstable" case used the same pair of radii, 0.90 and 1.03.

### 16.4 The recording: noise and single pulses

```math
x(t+1) = A(p)\thinspace x(t) + B\thinspace u(t) + e(t), \qquad e(t) \sim \mathcal{N}(0, \sigma^2 I), \quad \sigma = 0.1 .
```

- $B$ has one unit column per stimulated site, 4 sites. They are the hubs of modules 1 and 3 (sites 0 and 12) and one ring site
  in each of modules 2 and 4 that has no link outside its module (sites 7 and 20, the first such site by index).
- $u_m(t) \in \lbrace 0, 1 \rbrace$ is a single pulse, independent across sites and samples, with $\Pr[u_m(t) = 1] = 0.05$:
  one pulse every 20 samples per site on average.
- 21 values of p from 0 to 1. At each, 30 trials of 200 samples start from $x(0) = 0$. Seeds are fixed in the script.

The trials are short and start from rest, as in script 15, because a long segment in Focal or Global grows without bound.

### 16.5 The fit

Per p and per row $i$, let $z(t) = [x(t); u(t)]$ and let $c_i$ be the columns that $G$ allows for row $i$, plus the 4 inputs
(`tpgdar.row_columns`). Then

```math
\hat\theta_i(p) = \arg\min_\theta \sum_{n=1}^{30} \sum_{t} \left( x_{n,i}(t+1) - \theta^\top z_{n,c_i}(t) \right)^2
= \Big( \sum_{n,t} z_{n,c_i}(t)\thinspace z_{n,c_i}(t)^\top \Big)^{-1} \sum_{n,t} z_{n,c_i}(t)\thinspace x_{n,i}(t+1),
```

plain least squares, with $t$ over the 199 transitions of each trial. This is the edge-wise class of §4.4, summed over trials
so that no sum crosses a trial boundary (`tpgdar.trial_stats`, `fit_per_condition` with `ridge = 0`, to which `tpgdar._ridge`
adds only $10^{-300}$). $\hat A(p)$ and $\hat B(p)$ are its two blocks.

**Changed 2026-12-16** (Aditya: "Approve", L-2026-12-16-i). The version approved first added
$\sum_{c \in c_i} \lambda_c \theta_c^2$ with $\lambda_c = 10^{-4} \sum_{n,t} z_{n,c}(t)^2$. In Focal and Global the recording
grows, a regressor's summed square reaches 3.39e7 (p = 0.5) and 1.03e7 (p = 1), and that ridge put weights up to 3.39e3 and
1.03e3 on the coefficients, against smallest Gram eigenvalues of 58.7 and 59.7. Focal and Global then came back with relative
errors 0.265 and 0.511; with no ridge, 0.028 and 0.025 (`scripts/26b_ridge_check.py`, L-2026-12-16-f). Over all 21 values of
p the smallest eigenvalue of the full Gram matrix is 56.6 or more, so the plain fit is well posed.

Then, as in script 08:
1. HOSVD of the $21 \times 24 \times 24$ tensor of $\hat A(p)$.
2. The rank $\hat r$ is the largest drop in the singular values after the first (`gap_rank`).
3. The HOSVD is truncated to $\hat r$, and an SPA hull with $\hat r$ vertices gives $\hat A_1, \dots, \hat A_{\hat r}$, with
   weights on the simplex.

$\hat B = \frac{1}{21} \sum_p \hat B(p)$, since $B$ does not depend on p here.

**Pairing and scores.** Each recovered vertex is paired with a true state by the best one-to-one assignment on |corr| of the
off-diagonal weights on $G$. The self-weights are left out, so the pairing reads the links. Script 08 includes them, and there
the wrong pairs score 0.768 to 0.949 (L-2026-12-16-a). Each pair also gets its relative error
$\lVert \hat A_v - A_v \rVert_F / \lVert A_v \rVert_F$, with the |corr| of the wrong pairs as the reference.

**Differs from script 08:** trials, the input term, no ridge (script 08's `fit_grid` has an absolute ridge of $10^{-4}$), and
pairing without the self-weights.

### 16.6 The controller: record 24 sites, stimulate 2

The stimulated sites are $S = \lbrace 0, 12 \rbrace$, the hubs of modules 1 and 3. All 24 sites are recorded, and
$u_S(t) = F\thinspace x(t)$. $F$ comes from §12.2 on the fitted vertices, with $\hat B_S$ ($\hat B$'s two columns for $S$).
Since K = 1, the companion lift of §12.1 is the identity. Find $Q \succeq I$ and $Y$ with

```math
\begin{bmatrix} \alpha Q & (\hat A_v Q + \hat B_S Y)^\top \cr \hat A_v Q + \hat B_S Y & \alpha Q \end{bmatrix} \succ 0, \qquad v = 1, \dots, \hat r,
```

minimising $\mathrm{tr}\thinspace Q$; then $F = Y Q^{-1}$. With $P = Q^{-1}$, every vertex then has
$(\hat A_v + \hat B_S F)^\top P (\hat A_v + \hat B_S F) \prec \alpha^2 P$. So with no noise and any $p(t)$ inside the hull,
$x(t)^\top P x(t) \le \alpha^{2t}\thinspace x(0)^\top P x(0)$. The controller never sees p.
- $\alpha$ is the smallest of 0.9, 0.95, 0.98 and 0.995 at which the LMI holds on the fit. It holds when the solver returns a
  solution and `lmi_residual` is at most $10^{-6}$ (script 16's rule).
- If none holds, stop and report; no other controller is put in its place.
- §12.2 is approved for this use only, with §16 (L-2026-12-16-e).

### 16.7 Tests, on the true network only

1. $\rho(A(p) + B_S F)$ against $\rho(A(p))$ at 41 values of p.
2. **Drift.** $p(t) = t / 2000$ for $t = 0, \dots, 2000$, with $e(t)$ as in §16.4. One noise draw is shared by every run, and
   there are no pulses. Readouts: rms $x$ per module over windows of 50 samples, and rms $u$ per stimulated site, open and closed
   loop. Open loop grows without bound in the runaway stretches, so it is drawn on a log scale.
3. **Where to stimulate.** The same design with $S$ = the two ring sites, 7 and 20.
4. **A rival blind to p.** One operator is fitted to the 21 conditions pooled (`fit_pooled`). LQR with $Q = I$, $R = 1$ on it
   gives a gain at $S$, as script 16's "pooled".

**Checks.**
- Each state's radius after scaling is $\rho_v$. The card prints 0.900 and 1.030.
- $\hat r = 5$; the recovered radii are near 0.9 and 1.03; $\hat B$ is near the unit columns, with the off-site entries near 0.
- The hull's containment warning.
- The LMI residual, and the closed loop's radius below 1 at every p on the true network.
- Limiting case: with $F = 0$, test 1's closed-loop curve equals the open-loop curve.
- Units: none (a.u.), one sample per step.

### 16.8 Figures (`sls.use("talk")`, 163 × 112 mm)

- **Slide 23:** the true and recovered states as network drawings, 2 rows of 5. Line width is the weight, on one scale for all
  ten. Each recovered state has its relative error under it.
- **A control slide right after slide 23** (Aditya in the Arbor session, 2026-12-16: "Yes, add a slide"; L-2026-12-16-d): the
  network with the two stimulated sites; $\rho$ against p, open and closed loop; the drift run, with activity per module and the
  stimulation. Same box and layout as slide 23. It uses the recovery figure's network and stimulated sites.
- Both figures leave about the bottom 25 mm free for a one-line caption.

### 16.9 Alternatives

- **Keep script 08 and scripts 15 and 16 as they are.** This is what Aditya asked to change.
- **Keep the 8 × 8 array, split into 4 areas with long links.** It keeps the array, but a network drawing of 64 sites is crowded
  at talk size.
- **A nonlinear Wilson–Cowan network as the plant**, as CLAUDE.md's control loop is. It is closer to cortex, but the fit is then
  only approximate, and it would not be ready by Thursday.
- **All five states stable, with control for a faster decay.** The controller would have nothing to stop.
- **A cost on activity outside module 1** ($H_\infty$ or $H_2$). This is new math beyond §12.2.
- **Pulses at every site in turn**, so that $\hat B$ covers all 24 sites and the model picks the two. It is more to explain on one
  slide.

**Status:** approved 2026-12-16 ("Approve", L-2026-12-16-e), with the four defaults: 24 sites in 4 modules; the five states,
Focal and Global running away; single pulses at 4 sites during the recording, plus the controller's stimulation at 2 hubs;
control on its own slide after slide 23. Proposed in L-2026-12-16-c.

**First results, with the ridge, 2026-12-16** (`scripts/26_brain_network.py`, `scripts/26b_ridge_check.py`,
`scripts/27_brain_control.py`; L-2026-12-16-f, L-2026-12-16-g). With the first version of §16.5 (ridge $10^{-4}$ times each
regressor's summed square), $\hat r = 5$ and each recovered vertex pairs with the state at its own knot (|corr| 0.926 to 0.998). The relative errors are 0.037, 0.018, 0.265, 0.056 and 0.511. In Focal and Global the recording
grows, the summed squares of the regressors reach about $10^7$, and the ridge outweighs the data. With no ridge the five errors
are 0.015 to 0.038 (script 26b). The two-hub design holds at $\alpha = 0.9$, and on the true network the closed loop's radius is
0.563 to 0.938, below 1 at every p. At the two ring sites no $\alpha$ holds. The rival blind to p (test 4) also keeps every p
below 1 (0.506 to 0.939), with a gain about twice the size. Feedforward's radius is 0.89998, not 0.9: its eigenvalues repeat, and
numpy's radius of the whole matrix, which the scaling divides by, is off by $2 \times 10^{-5}$. These results are from the
first fit, with the ridge. Aditya approved plain least squares for §16.5 on 2026-12-16 (L-2026-12-16-i), and scripts 26 and
27 were rerun with it.

**Results with plain least squares, 2026-12-16** (scripts 26 and 27 at 620bd70; L-2026-12-16-j). These replace the first
results. $\hat r = 5$ (sv5/sv1 0.0467, sv6/sv1 0.0126), and the SPA vertices sit at the five knots. Each recovered vertex
pairs with the state at its own knot, with |corr| 0.9874 to 0.9987 and relative errors 0.0266, 0.0152, 0.0280, 0.0381 and
0.0249 (Segregated to Global). Their radii are 0.9028, 0.9119, 1.0310, 0.9039 and 1.0298. The 20 wrong pairs have |corr| 0.034
to 0.644 and relative errors 0.223 to 1.359. The largest $|\hat B - B|$ is 0.0028. The hull containment warning still fires
(max distance outside 0.0307, spread 1.19). The two-hub design does not hold at $\alpha = 0.9$ and holds at $\alpha = 0.95$
($|F|$ 0.708). On the true network its closed loop's radius is 0.5339 to 0.9379, below 1 at every p, and in the drift the
largest window rms per module is 0.153 to 0.185. At the two ring sites no $\alpha$ holds. The rival blind to p (test 4) has
$|F|$ 7.229, and its closed loop on the true network has radius 0.5259 to 1.1041, above 1 at p = 0.9 to 1.

## 17. A cortex-like sheet whose four networks follow a reach trial (approved 2026-12-16)

Asked by Aditya on 2026-12-16. After §16's figures (L-2026-12-16-l): "give me a 10 by 10 electrode map such that 4 networks
exist and drive dynamics, with smooth mixing and we fit tpgdar to it, point it is to identify a convext vertiex betwork
structure that explains what is happening", then "i want it look like the ios reach where we can detect phases while all
networks do thier own things, they can even have differnet edges but mix together the overall network should look like a cortex
lets simulate first then procedd". On the first version of this section (L-2026-12-16-m): "more random looking than columns"
and "also this is only for the job talk purposes so not too complicated". For the Arbor talk (Fri 2026-12-18), simulation only.
§17.1 to §17.5 are the simulation. Its fit (§17.6) was proposed after Aditya had seen the simulated data (L-2026-12-16-q)
and approved on 2026-12-17 (L-2026-12-17-a). Picture card:
`scripts/card_28_cortex_phases.py` (`out/card_28_cortex_phases.png`). It draws the networks with their relative weights (the
table of §17.2), since their scale $\lambda_v$ is what the method gate holds until approval. Proposed in L-2026-12-16-m and
revised in L-2026-12-16-n. Approved 2026-12-16 (L-2026-12-16-o), with the card committed as
`docs/method-cards/L-2026-12-16-o.png`.

### 17.1 The sheet $G$

There are $N = 100$ electrodes on a 10 × 10 grid with unit spacing. Electrode $i = 10r + c$ sits at column $c$ and row $r$,
both 0 to 9. Four areas, PM, M1, S1 and PPC, each grow from one seed electrode, at $(c, r)$ = (1, 8), (4, 6), (5, 3) and (8, 1).
In each round, in a random order, every area takes one free electrode chosen at random among those next to it (left, right, up
or down), until every electrode belongs to an area (`default_rng(1)`). The borders come out irregular. The seed electrodes and
the growth seed were picked by eye for a map that keeps the areas in front-to-back order: PM touches only M1, and PPC touches S1
and, at one corner, M1. The areas have 25, 26, 25 and 24 electrodes. The border between M1 and S1 is drawn thick as the central
sulcus. It changes no weight.
- **Local links.** Each pair of electrodes at distance 1 or $\sqrt{2}$ (the 8 neighbours) is linked, with factor
  $`f_{ij} = 1/d_{ij}`$, where $`d_{ij}`$ is their distance. A link's class is its area when both electrodes are in one area (PM
  61 links, M1 61, S1 62, PPC 52), or else the border it crosses (PM–M1 37, M1–S1 25, S1–PPC 37, M1–PPC 7). That makes 342
  local links.
- **The bundle.** 8 long links join the 8 PM electrodes nearest PM's centre to the 8 PPC electrodes nearest PPC's centre, paired
  in order of row and then column, with $f_{ij} = 1$.

$`L_c`$ is the symmetric 100 × 100 matrix with $`f_{ij}`$ at $(i, j)$ and $(j, i)$ for every link of class $c$, and 0 elsewhere.
$G$ is the 350 links in both directions plus the 100 self-weights. The fit will be told $G$, as it is told the array graph now.
The card script prints these counts.

### 17.2 The four networks

```math
A_v = 0.5\thinspace I + \lambda_v M_v, \qquad M_v = \sum_c r_{v,c}\thinspace L_c, \qquad \lambda_v = \frac{0.95 - 0.5}{\lambda_{\max}(M_v)}
```

The relative weights $r_{v,c}$:

| Network | PM | M1 | S1 | PPC | PM–M1 | M1–S1 | S1–PPC | M1–PPC | bundle |
|---|---|---|---|---|---|---|---|---|---|
| Rest | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| Plan | 1 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 2 |
| Move | 0.5 | 1 | 0 | 0 | 1 | 0 | 0 | 0 | 0 |
| Feedback | 0 | 0.5 | 1 | 0.5 | 0 | 1 | 0.5 | 0 | 0 |

$`M_v`$ is symmetric with nonnegative entries, so its eigenvalues lie in $`[-\lambda_{\max}(M_v), \lambda_{\max}(M_v)]`$
(Perron–Frobenius). The eigenvalues of $`A_v`$ are $`0.5 + \lambda_v \mu`$ for the eigenvalues $\mu$ of $`M_v`$, so they lie in
$[0.05, 0.95]$ and $\rho(A_v) = 0.95$ for every network. Every network has self-weight 0.5, so the four differ only in their
links. Rest links the whole sheet. Plan joins PM and PPC through the bundle. Move links PM to M1. Feedback links M1, S1 and PPC
across the sulcus. All four are undirected, as in the symmetric class of the IOS Reach fits (§5.1).

### 17.3 The trial and the mix

Time $t$ is in ms from target onset, from −500 to +1498 in steps of 3 ms: 667 samples, at the sample interval of IOS Reach after
decimation (§1.1). On trial $n$, go comes at $`t^{\mathrm{go}}_n \sim U(400, 700)`$ ms and touch at
$`t^{\mathrm{touch}}_n = t^{\mathrm{go}}_n + U(250, 450)`$ ms. These ranges are chosen, not taken from the recordings. With the
logistic step $`s(t; t_0) = 1/(1 + e^{-(t - t_0)/\tau})`$ and $\tau = 30$ ms, each network has a drive that is 1 in its phase
and 0 outside:

```math
\begin{aligned}
d_{\mathrm{Plan}}(t) &= s(t; 0) - s(t; t^{\mathrm{go}}), &
d_{\mathrm{Move}}(t) &= s(t; t^{\mathrm{go}}) - s(t; t^{\mathrm{touch}}), \cr
d_{\mathrm{Feedback}}(t) &= s(t; t^{\mathrm{touch}}) - s(t; t^{\mathrm{touch}} + 500), &
d_{\mathrm{Rest}}(t) &= 1 - d_{\mathrm{Plan}}(t) - d_{\mathrm{Move}}(t) - d_{\mathrm{Feedback}}(t).
\end{aligned}
```

The phases are §2.1's: hold before target, plan from target to go, move from go to touch, and post for 500 ms after touch. Rest
also returns after post. The weights are

```math
w_v(t) = \frac{\exp\left(\beta\thinspace d_v(t)\right)}{\sum_u \exp\left(\beta\thinspace d_u(t)\right)}, \qquad \beta = 4
```

They are positive and sum to 1 at every sample. In its phase a network gets $e^4 / (e^4 + 3) = 0.948$ of the weight and each
other network 0.017. The event times differ from trial to trial, so each trial's mix has its own timing. At the middle of each
phase, over 320 trials drawn by the card script, the phase's network's share is at least 0.939 (in move, the shortest phase)
and on average 0.945 to 0.948.

### 17.4 The activity

```math
x_n(t+1) = \left(\sum_{v=1}^{4} w_{n,v}(t)\thinspace A_v\right) x_n(t) + e_n(t), \qquad e_n(t) \sim \mathcal{N}(0, I_{100})
```

The noise is independent across samples and trials, and $x$ is in arbitrary units. Each trial starts from $x = 0$, runs 2,000
samples with the weights fixed at its first sample's, then runs its 667 samples. There are 320 trials (script 21's count). Trial
$n$ draws its events and noise from `default_rng([28, n])`. $A(t)$ is symmetric and a convex mix of four matrices of norm 0.95,
so $`\lVert A(t) \rVert_2 \le 0.95`$ at every sample, whatever the weights do: the activity cannot grow.

### 17.5 What script 28 shows and saves

`scripts/28_cortex_sim.py`, written after approval. It saves $x$, $w$, the event times, the $A_v$ and $G$ in
`out/28_cortex_sim.npz`, and it draws, in the lab style:
1. the four networks on the sheet, with their weights after scaling;
2. the true weights averaged in §2.3's 16 warped bins (4 equal fractions of each phase on each trial), mean over trials, with
   three single trials' weights;
3. one trial's activity, by area.

### 17.6 The fit and its scores (approved 2026-12-17)

Proposed in L-2026-12-16-q after Aditya had seen §17.5's figures, and approved on 2026-12-17 ("Approve", L-2026-12-17-a). The
steps are §16.5's (picture card `docs/method-cards/L-2026-12-16-e.png`), here on the 16 warped bins of §2.3. The fit is given
the activity, each trial's target, go and touch times, and $G$. Nothing else from the simulation goes into it. Code:
`scripts/29_cortex_fit.py`.

**Bins.** §2.3's 16 warped bins: hold, plan, move and post, each cut into 4 equal fractions at each trial's own target, go and
touch, with nothing after 1400 ms. They are hard bins, with no overlap (§2.4). A transition $x_n(t) \to x_n(t+1)$ belongs to the
bin of its target $x_n(t+1)$, as in the IOS fits. Below, $(n, t) \in g$ means that the target of trial $n$'s transition from
$t$ is in bin $g$.

**One model per bin.** For bin $g$ and electrode $i$, let $c_i = \lbrace j : G_{ij} = 1 \rbrace$: electrode $i$, its neighbours
on the sheet and its bundle partner if it has one. Plain least squares, pooled over the 320 trials:

```math
\hat\theta_{g,i} = \Big( \sum_{(n,t) \in g} x_{n,c_i}(t)\thinspace x_{n,c_i}(t)^\top \Big)^{-1} \sum_{(n,t) \in g} x_{n,c_i}(t)\thinspace x_{n,i}(t+1)
```

Row $i$ of $\hat A_g$ is $\hat\theta_{g,i}$ on the columns $c_i$ and 0 elsewhere. There are no inputs, and no centering, since
the simulated activity has mean 0 (`bins.weighted_bin_stats` with one-hot weights, then `tpgdar.fit_per_condition` with
`ridge = 0`).

**Rank and hull.** Let $s_1 \ge s_2 \ge \dots$ be the singular values of the $16 \times 10^4$ matrix whose rows are the
$\hat A_g$: the HOSVD of the $16 \times 100 \times 100$ tensor along its bin mode. The rank is the largest drop after the first
(script 08's `gap_rank`):

```math
\hat r = \arg\min_{2 \le k \le 9} \frac{s_{k+1}}{s_k}
```

$\tilde A_g$ is the tensor rebuilt from its first $\hat r$ components. The SPA hull (`tp.convex_hull` with method `spa`, in the
PCA coordinates that keep 0.9999 of the variance) picks $\hat r$ bins $g_1, \dots, g_{\hat r}$. The first is the bin farthest
from the mean, and each next one is the bin farthest from the affine span of those already picked. Their models are the vertex
networks, $\hat A^{(k)} = \tilde A_{g_k}$. Each bin gets weights $\hat w_{g,k} \ge 0$ that sum to 1 (nonnegative least squares
in the same coordinates), so that $\tilde A_g \approx \sum_k \hat w_{g,k}\thinspace \hat A^{(k)}$.

**Network scores.** Let $L = \lbrace (i, j) : G_{ij} = 1,\ i \ne j \rbrace$, the links of $G$ with each counted in both
directions. For true network $v$ and vertex $k$:

```math
\rho_{vk} = \Bigl\lvert \mathrm{corr}_{(i,j) \in L}\bigl( (A_v)_{ij},\ \hat A^{(k)}_{ij} \bigr) \Bigr\rvert, \qquad
\varepsilon_{vk} = \frac{\lVert \hat A^{(k)}_L - (A_v)_L \rVert_F}{\lVert (A_v)_L \rVert_F}
```

$\rho$ is the absolute Pearson correlation of the weights on the links, and $\varepsilon$ the relative error over the links. The
pairing $\pi$ is the one-to-one assignment of vertices to networks that maximises $\sum_v \rho_{v \pi(v)}$ (script 08's
`_match`). Reported: $\rho_{v \pi(v)}$ and $\varepsilon_{v \pi(v)}$ for each network, with the wrong pairs ($k \ne \pi(v)$) as
the reference. The self-weights are left out of both: the four networks share 0.5 on the diagonal, which would make up most of
$\lVert A_v \rVert_F$.

**Weight scores.** The true mean weight of bin $g$ is the weight that drove each of its transitions, averaged over them:

```math
\bar w_{g,v} = \frac{1}{\lvert g \rvert} \sum_{(n,t) \in g} w_{n,v}(t)
```

where $\lvert g \rvert$ is the number of transitions in bin $g$. For each network $v$ the scores are the correlation over the 16
bins between $\hat w_{g,\pi(v)}$ and $\bar w_{g,v}$, and $\max_g \lvert \hat w_{g,\pi(v)} - \bar w_{g,v} \rvert$. This mean pools
the transitions, as the fit does. Script 28's weights figure (§17.5) averages each trial's bin mean over trials instead.

**Talk figure.** The true networks above the recovered ones, with $\rho$ under each, and the recovered and true weights over the
16 bins.

**What to expect.** A vertex is the purest bin the data have: in the middle bins of each phase, 0.941 to 0.948 of the weight is
one network (script 28's log, L-2026-12-16-p). So each recovered network should be close to one true network but not equal to
it, and the recovered weights are stretched: a vertex bin gets 1 where the truth is about 0.95.

**Results** (`out/29_cortex_fit.log`, L-2026-12-17-b). The singular values drop most from the 4th to the 5th (ratio
0.2164; every other ratio after the first is 0.7496 or more), so $\hat r = 4$. The SPA hull's vertices are the bins hold
1/4, plan 2/4, move 2/4 and post 3/4, one in each phase, where the leading network has 0.941 to 0.948 of the true weight.
Each vertex pairs with the network of its phase: $\rho$ = 0.9525 (Rest), 0.9938 (Plan), 0.9872 (Move) and 0.9874
(Feedback), with relative errors over the links of 0.0734, 0.1005, 0.1271 and 0.1069. The 12 wrong pairs have $\rho$ from
0.167 to 0.460 and relative errors from 0.605 to 1.230; the true networks against each other have $\rho$ from 0.193 to
0.460. The recovered weights correlate with the true bin means at 0.9996 (Rest) and 0.9999 (the other three) over the 16
bins. The largest differences, 0.0521 to 0.0596, are at the vertex bins and next to them, as expected from the stretch.

### 17.7 Alternatives

- §16's modules, with five states mixed along a known p. Aditya: "seems a bit off from what i want".
- Script 08's grid operators: flows and fields, not networks.
- Areas as column bands, as in the first version of this section. Aditya: "more random looking than columns".
- Whole-matrix scaling, as on the card's first draft. The self-weights then differ (0.410 to 0.685 there), which the network
  drawings do not show.
- $\beta = 2$, where each network keeps 0.096 of the weight outside its phase, with a slow drift of its own on each trial, as in
  the first version of this section. It is closer to "all networks do their own things", but a convex fit then finds blends of
  the networks, and it adds a second random process. Dropped for the talk ("not too complicated").
- Directed networks (outside the symmetric class of the IOS fits); two lags, so that the activity oscillates; evoked kicks at
  target, go and touch, as in IOS Reach (left out so that the phases come from the networks alone); event times from the
  recordings (unpublished data).

For the fit (§17.6), from L-2026-12-16-q:
- script 13's symmetric fit with a regular-simplex hull (the analysis on the recordings); its rotation is free, so its corners
  need not land on the networks;
- overlapping bins ($\Delta = 1$, the IOS default since 2026-12-01), which blend neighbouring bins and move the corners further
  from pure networks;
- model B (§15), which learns corners and weights together without bins, and is more to explain on a slide;
- a minimum-volume or other hull rule to undo the stretch, a new rule that is not needed when each phase is near-pure;
- a fit given the true weights, which uses the answer;
- §16.5's relative error over the whole matrix, which would mostly measure the shared self-weights;
- bins in real time, where each bin would mix phases, since the events move from trial to trial.

**Status:** approved 2026-12-16, "Approve" (L-2026-12-16-o). Proposed in L-2026-12-16-m and revised in L-2026-12-16-n.
The fit (§17.6): approved 2026-12-17, "Approve" (L-2026-12-17-a), proposed in L-2026-12-16-q.
