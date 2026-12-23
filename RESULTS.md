# GDAR-TP — results summary (for the explainer deck)

All numbers below are reproduced by the scripts in `scripts/`. Figures land in
`figures/`; rendered LaTeX equation PNGs are in `figures/eq/`. Run any script with
`.venv\Scripts\python scripts/<name>.py`.

## One-paragraph story

Cortex has **one anatomy** but its dynamics change with state. GDAR fits a
graph-constrained autoregressive model on that fixed anatomy; **GDAR-TP** lets the
model's coefficients vary with a measured state `p` and uses a tensor-product
(HOSVD) decomposition to express that variation as a few **vertex graphs** blended
by convex weights `w_v(p)`. Crucially this is **one graph, state-modulated gains** —
not many anatomies. We show (a) TP beats a state-blind GDAR and pins the number of
state modes, (b) on a realistic 8-neighbour array we **recover 5 planted graphs at
0.998**, (c) a latent-population variant recovers a hidden slow inhibitory
population only when its timescale is separable, and (d) the whole thing runs on
the **real OS-Pulse ECoG** with stim frequency as the state variable.

## Equations (figures/eq/)

| file | meaning |
|---|---|
| `gdar.png` | GDAR model: `x(t+1)=Σ_k A_k x(t−k)+B u(t)+e(t)` |
| `support.png` | graph support + strict diffusion `A_k=a_k I−b_k L` |
| `tp_param.png` | parametric TP: `A_k(p)=Σ_j w_j(p) A_k^(j)`, convex weights |
| `hosvd.png` | HOSVD of the coefficient tensor |
| `polytope.png` | convex/polytopic form `A(p)=Σ_v λ_v(p) A_v` |
| `eig.png` | diffusion form ⇒ fixed graph modes, moving eigenvalues λ_i(p) |
| `product.png` | structural TP: product graph `G_space ⊗ G_pop` |
| `latent.png` | latent LDS: `x(t+1)=A x(t)+w`, `y=C x+v` |
| `dale.png` | Dale sign constraint |
| `lmi.png` | LMI state-feedback synthesis |
| `recover.png` | recovery question: `Â(p)=Σ λ_v Â_v ↔ true graphs?` |

## Stage 1 — GDAR beats plain VAR on flow recovery  (`01_synthetic_gdar.py`)
Linear graph-diffusion process, 6×6 grid, K=2.
| model | flow-corr | #params |
|---|---|---|
| GDAR edge-wise | **0.99** | 312 |
| GDAR diffusion | **1.00** | 4 |
| unconstrained VAR | 0.90 | 2592 |

Residuals white (Ljung-Box median Q=16 < χ²₀.₉₅(20)=31.4). One-step NRMSE ≈0.86
(the process is noise-driven, so it is intrinsically hard to predict — the point
here is *structure* recovery, not prediction). Figs: `01_coupling_recovery.png`.

## Stage 2 — TP finds a clean rank-2 parameter dependence  (`02_synthetic_tp.py`)
Wilson–Cowan network, coupling varies with `p` (g0=3.0), 5×5 grid.
- HOSVD singular values (norm): `[1, 0.117, 0.009, ...]` → **rank 2**.
- Vertex-reconstruction error vs #modes: rank1 0.117 → **rank2 0.017** (7× drop) → plateau (noise floor). Elbow at 2 = true mode count.
- Convex hull: **2 vertices**, affine dim 1.
- Held-out `p`: TP-interp NRMSE ≈ oracle (mean gap **+0.0002**).
Figs: `02_tp_spectrum_weights.png`, `02_vertex_mode_maps.png`.

## Diagnostic — does TP buy anything over plain GDAR?  (`06_tp_diagnostic.py`)
Held-out-`p` one-step NRMSE (fresh WC segments):
| model | mean NRMSE |
|---|---|
| pooled GDAR (state-blind null) | 0.1913 |
| per-condition (nearest) | 0.1817 |
| **TP low-rank interp** | **0.1815** |
| oracle | 0.1812 |

TP beats the pooled null by **+0.0098** and sits only **+0.0002** above the oracle
— recovers essentially all achievable gain. Effect concentrated at schedule
extremes (p=0.9: pooled 0.418 vs TP 0.381). **Rank stable at 2** across all 5
independent noise realizations (sv2/sv1 = 0.116–0.118). *Honest caveat:* margins
are modest because the WC network largely synchronizes. Fig: `06_tp_diagnostic.png`.

## Headline — recover 5 planted graphs on the OS-Pulse-style array  (`08_five_graph_recovery.py`)
8×8 Utah-style array, **8-nearest-neighbour** support (420 directed edges). Five
distinct ground-truth operators on that one support — isotropic diffusion,
rightward & upward advection, a focal hotspot, a global synchrony mode — blended by
a partition-of-unity schedule so each is the sole-active operator at one knot
(making them the true convex-hull vertices; **identifiability condition = the
recording visits each regime**).
- Gap-detected rank: **5** (true 5); sv5/sv1=0.042 → sv6/sv1=0.014 (2.9× drop).
- Convex hull via **SPA** (successive-projection simplex-corner finder): **5
  vertices**, affine dim 4, reconstruct A(p) to rel. residual **6e-3**.
- Recovered-vs-true operator match (best assignment): isotropic 0.998, rightward
  1.000, upward 1.000, focal 0.995, synchrony 0.997 → **mean |corr| = 0.998**.
Figs: `08_recovery_spectrum.png`, `08_recovery_maps.png` (true vs recovered maps).

## Latent populations / cell types — regime of validity  (`07_latent_ei.py`)
The WC plant is secretly `space ⊗ {E,I}`; we observe only E and fit a 2-population
latent LDS (E-slot clamped to data, hidden I-slot free, Dale + graph constrained,
EM). Sweeping the inhibitory timescale `tau_i` (tau_e = 8 ms):
| tau_i | latent 1-step pred | recover-I \|corr\| | E-as-proxy \|corr\| | gain |
|---|---|---|---|---|
| 8 | 0.298 | 0.369 | 0.499 | **−0.131** |
| 25 | 0.090 | 0.560 | 0.709 | −0.149 |
| 60 | 0.077 | 0.532 | 0.492 | **+0.040** |

*Re-run on 2026-10-26 with the exact constrained M-step (`latent.constrained_m_step`); the earlier
project-after-least-squares M-step gave 0.371 / 0.613 / 0.560 and gains −0.128 / −0.096 / +0.068.
The conclusions stand, with a smaller slow-I benefit.*

Two honest findings: (1) **no free lunch for prediction** — the latent lag-1 model
ties single-population GDAR everywhere (hidden pop adds no predictive power for E);
(2) **recovery works only with timescale separation** — the hidden slot beats
E-as-proxy for the true inhibitory trace only when I is slow (`tau_i ≫ tau_e`).
EM log-likelihood is monotone. Fig: `07_latent_ei.png`.

## Control (in silico)  (`05_control_insilico.py`)
Single LMI state-feedback gain quadratically stabilizes the 2-vertex polytope
(closed-loop ρ ≈ 0.75); on the nonlinear WC plant with noise, loop delay and
actuator limits it cuts activity fluctuation **~23%**, degrading gracefully with
delay. Fig: `05_closed_loop.png`.

## Real data — OS-Pulse ECoG  (`09_ospulse_real.py`)  — SUPERSEDED (invalid window)

> **2026-10-26: this section is not a valid test.** Script 09 fits on 1.5–5.5 s. The
> response locked to the stimulation frequency shows that stimulation lasts only
> 1.0–2.0 s (40 Hz: 12–17× baseline at 1.0–2.0 s, about 1× from 2.0 s on), so about
> 87 % of the window is post-stimulation. The script also z-scores each condition
> separately, which rescales A per condition, and concatenates trials. See
> `docs/MODEL.md` §5. The real-data result is **§ Stacked TP-GDAR** below. The text is
> kept for the record.
Monkey Jalapeno, 96-ch uECoG (session 091114_M1), stim frequency (10–150 Hz, 9
conditions) as the scheduling variable; **78 good channels** (18 SNR-bad dropped);
**8-NN support** from electrode positions (362 edges); fs 339 Hz (decim 3), K=2;
**induced activity** (per-condition trial-mean removed) to drop the phase-locked
stim artifact.

What TP-GDAR finds on real data:
- **Coupling respects anatomy:** |coupling| vs −distance corr = **+0.33** — nearby
  channels couple more, as the array geometry predicts. The GDAR fit is capturing
  real spatial structure.
- **But the frequency dependence is NOT strongly low-rank.** HOSVD spectrum:
  `[1, 0.110, 0.094, 0.075, 0.072, 0.064, ...]` — a gradual decay with **no clean
  gap** (contrast the synthetic 2.9× gap at rank 5). The gap heuristic returns 3,
  but that is weak.
- **TP does not beat the state-blind model.** Leave-one-frequency-out held-out
  1-step NRMSE: pooled **0.1615** vs TP-interp **0.1629** (TP loses by −0.0013).

**Read this honestly:** the pipeline runs end-to-end on real 96-ch data and the
spatial structure is sensible, but on *this* session, with induced activity and
stim frequency as the knob, the effective connectivity does **not** reorganize in
a strongly low-rank, predictive way — so TP earns nothing over a frequency-blind
GDAR. This is exactly the diagnostic behaving as designed (it tells you when TP is
unnecessary). Contrast with the synthetic 5-graph case where TP wins decisively.
Next things to try before concluding: a different scheduling variable (stim
amplitude, per-band power, a low-dim latent), the **phase-locked evoked** component
instead of induced, or conditioning on stim-site — and the lab's reproducibility-
based artifact handling. Figs: `09_ospulse_overview.png`, `09_ospulse_vertices.png`.

## Real data — TP on the INPUT operator B(p) (10_ospulse_tp_input.py) — 2026-10-12

> **2026-10-26: numbers superseded.** The ridge used here (1e-6 × each Gram diagonal
> entry) is about four decades too strong for these lag Grams (condition number ~5e10).
> In a ridge scan, held-out ℓ rises by +84 nats/sample as the ridge drops toward 1e-10.
> All Δℓ below were computed on an over-shrunk A, and the TP models were two-stage. The
> window, input and Gram construction here are correct, and script 11 reuses them. See
> **§ Stacked TP-GDAR** for the valid comparison.

Session 091114 M1, 78 good ch, 8-NN graph (362 edges), fs 1017.25 Hz (the export is
already ÷3; script 09 wrongly decimated again). Data are bandpassed from 0.1 to 150 Hz
and scaled ×1e6. Only the stim window (1–2 s) is used.

Model: x_t = Σ_{k≤5} A_k x_{t−k} + Σ_{q≤5} b_q(p) u_{t−q}.
- A is shared and graph-supported.
- u is the fixed pulse train (`make_pulse_train(align='exact')`), 1000 µs pulses, conditions 1–9 (10–150 Hz).
- Training uses trials 0–39 and testing uses trials 40–59.
- The metric is the held-out one-step Gaussian log-likelihood per sample. Each model uses its own Σ, taken from its own training residuals. Results are reported as Δℓ vs B = 0.

**HOSVD of the B tensor (9 freq × 78 ch × 5 lags) over frequency:**
- s/s₀ = [1, 0.281, 0.130, 0.100, 0.068, 0.056, 0.036, 0.031, 0.030].
- Rank 1 holds 89.6 % of the energy. There is a moderate drop after r = 1 and no clean gap after that.
- The 8-frequency LOFO spectra look the same.
- w₁(f) falls monotonically from 10 to 150 Hz (‖B_f‖_F drops 2.4×). w₂ takes over at 100–150 Hz.

**(i-a) Held-out trials, Δℓ (nats/sample) vs B = 0:**

| model | mean ± SE |
|---|---|
| pooled B | 0.325 ± 0.024 |
| per-condition B | 0.466 ± 0.035 |
| TP r = 1 | 0.120 ± 0.031 |
| TP r = 2 | 0.332 ± 0.027 |
| TP r = 3 | 0.436 ± 0.034 |

- TP r = 1 is wrecked by 150 Hz (−0.95).
- TP needs r = 3 to approach the per-condition model.
- The one-step NRMSE is 0.0034 for every model, so it cannot tell them apart; that metric is dominated by power below 2 Hz.

**(i-b) Leave-one-frequency-out. TP does NOT beat pooled.**

Mean Δℓ vs B = 0:

| model | all 9 freqs | interior 20–100 Hz |
|---|---|---|
| pooled B | **0.366** | **0.499** |
| TP r = 1 | −0.150 | 0.200 |
| TP r = 2 | 0.169 | 0.381 |
| TP r = 3 | 0.171 | 0.420 |
| full-rank interpolation | 0.130 | 0.390 |
| nearest-frequency B | 0.150 | 0.415 |
| oracle (own B) | 0.827 | 0.726 |

- Paired TP − pooled: r = 1 −0.516 ± 0.064, r = 2 −0.197 ± 0.026, r = 3 −0.196 ± 0.033.
- TP wins only 2 of 9 held-out frequencies, at 10 and 20 Hz (for example 0.21 vs 0.09 at 10 Hz).
- 150 Hz is extrapolation, and every interpolating model fails there: TP r = 2 scores −1.34, while the oracle scores +2.22.

**(ii) p = pre-stim power, per trial.** The power is the log band power in the 0.50–0.95 s window, averaged over channels.

Δℓ vs per-frequency B, beta / theta:

| model | beta | theta |
|---|---|---|
| B(f, tertile) | −0.055 ± 0.011 | −0.097 ± 0.015 |
| B_f + p̃·D, shared | +0.005 ± 0.005 | −0.015 ± 0.004 |
| B_f + p̃·D_f | −0.007 | −0.059 |
| TP rank-1 over the power mode | −0.035 | −0.034 |
| A per tertile | −5.9 ± 1.3 | −0.03 ± 0.62 |
| A + p̃A₁ | −0.02 ± 0.08 | −0.09 ± 0.12 |

- The power-mode singular values are [1, 0.14, 0.09] for beta and [1, 0.13, 0.11] for theta.
- Pre-stim state adds nothing to predicting the stim response. This is a null result.

**Read:**
- Moving TP from A to B is the right place: B carries real, frequency-ordered structure with a leading monotone gain mode.
- But under LOFO a single pooled B beats interpolating B(p). The extra frequency-specific components (w₂, w₃) are not smooth in f, and they are dominated by 100–150 Hz.

**Caveat:** the large Δℓ at 70–150 Hz (per-condition 0.48 / 1.53 / 0.69) contradicts sysID's ≈0 above 40 Hz. With 5 input lags and dense pulse trains, B can absorb residual stim artifact, so treat the high-frequency gains as suspect until the artifact is handled.

Figures: `figures/10_ospulse_tp_input.png/.pdf`, `figures/10_ospulse_prestim_state.png/.pdf`. The cache is in `cache/` (git-ignored, 0.97 GB of Gram matrices).

## Stacked TP-GDAR: two-stage vs joint fit  (`11_tp_joint.py`) — 2026-10-26

Model and learning: `docs/MODEL.md`. One stacked operator
Θ(p) = [A_1..A_K | B_1..B_Q] per condition, with TP ranks (r_A, r_B) along p. Two
learners are compared:
- two-stage: per-condition fits, then an unweighted SVD over p;
- joint: alternating least squares on the data loss, which is a Gram-weighted
  low-rank fit with the ridge on the grid-point operators.

Every score is held-out one-step Gaussian log-likelihood per sample, each model with
its own Σ from its training residuals, reported as Δℓ against a pooled (p-blind) model.

**A. Synthetic linear, true rank 2, uneven conditions.** 4×4 grid, K = 2, one input,
7 conditions with data length ×0.3/×2.3 and input power ×0.2/×2, 5 seeds.
- Relative operator error against the truth: per-condition 0.109, two-stage 0.068,
  **joint 0.036**.
- Leave-one-condition-out, interior p: two-stage +3.78, **joint +3.98**, oracle +4.06.
  Joint closes about 70 % of the gap between two-stage and the oracle.

**B. Wilson–Cowan 5×5, g0 = 3.0, A only, held-out p on fresh segments.**

| | r = 1 | r = 2 | r = 3 |
|---|---|---|---|
| two-stage | **−7.85** | +0.745 | +0.744 |
| joint | +0.16 | +0.751 | +0.747 |

Nearest grid point scores +0.72 and the oracle +0.81. Rank 2 is recovered. With equal
data per condition the two learners tie, as the theory predicts. At rank 1 the
unweighted SVD fails badly: the synchronised network makes one regressor direction
dominate G, and a small coefficient error along it is expensive.

**C. Real OS-Pulse 091114 M1.** 78 channels, 8-NN graph, K = 5, Q = 5, 0.1–150 Hz,
**stimulation window 1–2 s**, p = stimulation frequency (9 conditions, 10–150 Hz).
- **Ridge** chosen by validation inside the training trials (fit 0–29, score 30–39):
  1e-5 −2.7, 1e-6 44.6, 1e-8 108.1, **1e-10 114.4** (saturated).
- Test trials 40–59 were used only for the final scores.

| model | held-out trials | LOFO all 9 | LOFO interior 20–100 Hz |
|---|---|---|---|
| B = 0 (no light) | −0.53 | | |
| pooled [A\|B] | 0 | 0 | 0 |
| per-condition | −1.08 | (oracle −0.85) | (oracle −1.60) |
| nearest frequency | | −6.74 | −2.47 |
| two-stage A1B1 … A3B3 | −45 … −7.5 | −38 … −13 | −34 … −6.9 |
| **joint A1B1** | +0.45 | +0.34 | +0.37 (6/7 wins) |
| **joint A1B2** | +0.46 | +0.35 | **+0.37 (7/7 wins)** |
| joint A1B3 | **+0.52** | +0.26 | +0.33 |
| joint A2B1 | +0.38 | −4.73 | −0.68 |
| joint A2B2 | +0.34 | −4.72 | −0.75 |
| joint A3B3 | −0.11 | −5.91 | −1.26 |

**Read:**
- **The light is a real input:** +0.53 nats/sample over B = 0.
- **TP does beat a frequency-blind model, in the right place.** The winning form is a
  shared A with B(f) of rank 1–2 (a frequency-dependent gain on one input kernel), and
  it generalises to *unseen* frequencies: all 7 interior frequencies improve at A1B2.
  This reverses the script 10 conclusion, which came from the over-strong ridge plus
  the two-stage learner.
- **No support for A varying with frequency.** A2/A3 help some conditions in-sample
  but lose under leave-one-frequency-out, which agrees with sysID's finding that A is
  stimulation-invariant.
- **Two-stage HOSVD fails on real data at every rank** (−7 to −45 nats). This is the
  practical case for the joint learner: decomposing per-condition estimates without
  their Gram weighting spends rank on poorly determined coefficients.
- **Per-condition fits overfit** (395 parameters per row, about 40 trials per condition).
  Joint TP sits between pooled and per-condition, which is where a regularised model
  should be.
- **Caveats:**
  - 150 Hz is extrapolation and every interpolating model loses there;
  - the A2 models' leave-one-frequency-out scores are dominated by 70 Hz and 150 Hz;
  - this is one session and one site.

## Caveats to state plainly
- Vertex systems are a **representation, not unique** in general; the robust
  readouts are the graph, the **rank**, the weight trajectory, and (diffusion form)
  the fixed spatial modes. Recovery of specific vertices needs the identifiability
  condition (schedule visits each regime).
- On real data the stim artifact is only partially handled here (induced-activity
  subtraction); a publication analysis needs the lab's reproducibility-based
  artifact treatment. Units/scaling of the ECoG to be confirmed with the owner.

## TP-GDAR vs Felix's GDAR, no input, IOS Reach  (`12_tp_vs_gdar_ios.py`, `12b_tp_vs_gdar_robust.py`) — 2026-11-02

Hydrogen 2021-11-12, a day with no stim: 320 reach trials, 22 channels, 333 Hz, 50 graph
edges. Felix's positions (`32ch_mmad`, identical to `priming`'s Hydrogen grid) and Felix's
1.5-unit threshold. The baseline is Felix's model and estimator (symmetric, graph-supported,
GLS), reimplemented on trial-wise Grams in `gdar_tp/sym_tp.py`; on one trial it matches
`CVARModel.fit_gdar` to a relative difference of 1e-11. TP-GDAR here stays in the same
symmetric class. Held-out trials, 5-fold, K = 16 (48 ms) chosen by CV of the baseline only.
Gain = held-out one-step log-likelihood over GDAR, nats/sample (over 22 channels).

| p = task phase (hold/plan/move/post) | evoked left in (Felix) | evoked removed |
|---|---|---|
| rank 1 | +0.087 ± 0.013 | +0.113 ± 0.016 |
| rank 2 | +0.138 ± 0.009 | +0.218 ± 0.013 |
| rank 3 | +0.167 ± 0.009 | +0.259 ± 0.013 |
| separate fit per phase (rank 4) | +0.180 ± 0.010 | +0.297 ± 0.012 |

| p = 12 bins of 100 ms around go | evoked left in | evoked removed |
|---|---|---|
| rank 3 (3,483 params) | +0.137 | +0.168 |
| rank 4 (4,640) | +0.127 | +0.178 |
| 12 separate fits (13,824) | +0.098 | +0.173 |
| leave-one-bin-out: rank 3, weights interpolated | +0.122 | +0.110 |
| leave-one-bin-out: separate fit on the neighbouring bin | +0.044 | +0.004 |
| leave-one-bin-out: separate fit on that bin (seen, for reference) | +0.077 | +0.121 |
| sensitivity: neighbouring-bin fit with the Sigma of its own bin | +0.089 | +0.082 |

Leave-one-bin-out rows all use GDAR's Sigma from the same training data, so only the operators differ.

**Corrected 2026-11-05 (L-2026-11-05-d).** These rows first read +0.151 / +0.144 for rank 3 and -0.019 / -0.080 for the
neighbouring bin. Each row then took Sigma from its own operator's residuals over all kept bins. For one bin's operator
that Sigma is about 4 % too large (median trace ratio 1.04), which penalised those rows alone, so "the neighbouring-bin
fit is worse than GDAR" was an artefact. The sensitivity row gives that fit a noise model GDAR and TP don't get: by bin it is
at or below zero before go (+0.013, -0.032, -0.075 / -0.084, -0.133, -0.004) and reaches +0.229 / +0.269 after go.

Trial-level Wilcoxon p < 1e-36 for every TP row of the fitted grids (not across sessions).

**What TP adds:**
- A single GDAR misses real task dependence. The gain is not the evoked response entering
  through A: it grows when evoked kernels are removed.
- Rank 2 takes about 75 % of the per-phase gain with half the parameters.
- It predicts task times it never saw (interior bins). Rank 3 gains +0.122 / +0.110 over GDAR, and a separate fit on the
  neighbouring bin +0.044 / +0.004, so that fit is about level with GDAR. Rank 3 leads it by +0.079 ± 0.007 / +0.105 ± 0.008
  (trial SEM). It also matches a fit on the bin itself, which has only that 100 ms bin to learn from. On 12 bins rank 3-4 equals
  or beats 12 separate fits at a quarter to a third of the parameters. This is an advantage over both GDAR and separate fits,
  smaller than first reported.
- The operators give a readable effect: the rank-2 model spectrum near 15 Hz is about +3.7 dB
  in hold and about -4 dB in move and post, relative to GDAR, the pattern expected of beta
  desynchronisation (read from the model, not yet checked against the data spectrum).

**How big, and how robust:**
- Small in absolute terms: 0.138 nats/sample is 0.006 per channel, SSE down 1.9 %. Raising K
  from 5 to 32 gives GDAR +8.3 nats/sample. Forecasts: VAF 18 ms ahead 0.18 to 0.21; 3 ms
  ahead no real change (0.974 to 0.975).
- Holds at K up to 32 (+0.13 evoked left in, +0.25 removed) and with one noise covariance
  per phase, so it is not only a power difference.
- Hold carries a large share: dropping it gives +0.077 / +0.071. Trimming it to -300..-20 ms
  gives +0.122 / +0.173. Plan barely gains at rank 2.
- Spectral radius barely moves with phase with evoked left in (0.964 to 0.965). With evoked
  removed, hold is slower (0.95 vs 0.93).
- Split-half reliability of Θ(p) minus GDAR at rank 2: 0.83 with evoked left in. The 0.99 with
  evoked removed is inflated, since those kernels were fitted on all trials before splitting.

**Edge-wise TP-GDAR (`tpgdar.fit_joint`, not symmetric, row-wise OLS).** Against its own pooled
fit it gains +0.099 / +0.087 / +0.045 (ranks 1-3, evoked left in). Against Felix's GLS fit the
whole family loses on full-covariance likelihood (pooled -0.51) while winning on SSE (+1.9 %)
and diagonal-covariance likelihood (+0.21). OLS ignores noise correlations, which is what
this score weights, so the comparison mostly separates OLS from GLS. Results above use the symmetric fit.

**Limits:** one session, one monkey. K is at the edge of the grid (GDAR likelihood still rises
at 32). The channel-to-position map assumes Noah's channel numbers follow the `32ch_mmad` order
(not confirmed with Noah). Felix fits per trial or segment; here the baseline is pooled over the
day, since a fixed day-wide operator is what TP is compared with.

Figures: `figures/12_tp_vs_gdar_prediction.png`, `figures/12_tp_vs_gdar_operators.png`.

## Vertex graphs and weights across the trial  (`13_tp_vertices_ios.py`) — 2026-11-04

Same day and model as above (H 2021-11-12, K = 16, symmetric TP-GDAR). Each trial is warped
onto p = trial phase: hold, plan, move, post, 4 bins of each phase's own duration. Convex form
Θ(p) = Σ_v λ_v(p) Θ_v, distances in the pooled data metric. Rank 2 vertices are the two
extreme bins. Rank 3 vertices are the corners of the smallest triangle on hull edges that
contains the trajectory, so they need not be visited by the data.

| held-out gain over GDAR, nats/sample | evoked left in | evoked removed |
|---|---|---|
| rank 2 | +0.190 ± 0.009 | +0.248 ± 0.012 |
| rank 3 | +0.222 ± 0.009 | +0.323 ± 0.013 |
| 16 separate fits | +0.211 | +0.392 |

(± is SE over 5 folds. Not comparable with the 4-phase table above: this grid and sample set differ.)

- **Rank 2 reads as a switch.** One vertex holds through hold and early plan, and the other takes
  over during late plan, before the go cue, and stays through move and early post. After touch
  the weights go back: fully with evoked left in, about half way with evoked removed.
- **Vertices differ near 15 Hz.** Rank-2 model spectrum about +3 dB / -5 dB re GDAR at the two
  vertices (evoked left in). Model only, not yet checked against the data spectrum.
- **Weights are tight:** median jackknife SE 0.016 to 0.027, though the 5 training splits overlap.
- **Stability:** vertex spectral radii 0.964, 0.965 with evoked left in; 0.947 (hold), 0.929
  (move) with evoked removed. Single vertices only; no common Lyapunov test was run.

**Limits:** vertices are one choice of coordinates for the fitted family; only the family is
unique. Edge maps sum over lags and hide lag structure. Evoked-left-in rank-3 vertex 2 is 1.01
of the trajectory spread from any bin, so its strong coupling is an extrapolation. With evoked
removed, plan 1/4 is an abrupt outlier at target onset (it becomes a rank-3 vertex); the step check
at the end of this file accounts for most of it. One session; channel map not confirmed with Noah.

Figures: `figures/13_vertices_{felix,induced}_r{2,3}.png`.

## Does the switch repeat? Other IOS Reach days  (`14_tp_vertices_days.py`) — 2026-11-04

Script 13's fit (K = 16, warped trial phase, 16 bins, 5-fold over trials) on two more Hydrogen days.
Lit and unlit trials of the stim day are fitted separately. On that day a sample is dropped if it or
any of its K lags falls in the light artefact windows (-20..60 and 860..960 ms re target), on both
trial types. Each cell: evoked left in / evoked removed. 11-11 was chosen over 11-16 because it shares
20 channels with 11-12 (11-16 only 14).

| day | trials, channels | rank 2 | rank 3 | 16 separate fits | move-minus-rest edges, r with 11-12 |
|---|---|---|---|---|---|
| 11-12 no stim (reference) | 320, 22 | +0.190 / +0.248 | +0.222 / +0.323 | +0.211 / +0.392 | |
| 08-23 no stim | 404, 16 | +0.221 / +0.266 | +0.254 / +0.317 | +0.278 / +0.384 | 0.15 / 0.47 (16 edges) |
| 11-11 no light | 303, 22 | +0.193 / +0.277 | +0.234 / +0.335 | +0.210 / +0.389 | 0.12 / 0.15 (40 edges) |
| 11-11 light | 307, 22 | +0.242 / +0.400 | +0.287 / +0.496 | +0.292 / +0.610 | 0.21 / 0.13 (40 edges) |

- **The gain and the timing repeat.** Rank 2 gains are similar on every day, and the weight time
  courses overlap closely, especially with evoked left in.
- **The edge maps mostly do not repeat.** Move-minus-rest edge correlation with 11-12 is low (0.12 to
  0.21 with evoked left in); only 08-23 with evoked removed reaches 0.47, on 16 shared edges.
- **Lit trials differ with evoked removed:** the weights jump at plan 1/4, at light onset. There is no
  input term here, so lit vertices can absorb the light; they are not intrinsic dynamics.

**Limits:** one monkey. Weights are 0 to 1 by the choice of extreme bins, so the overlap in range is
partly by construction; the timing is the part that is informative. Some 11-11 rank-3 extrapolated
corners have spectral radius above 1 (1.002, 1.026). Channel map not confirmed with Noah.

Figures: `figures/14_days_comparison.png`, `figures/14_vertices_{08-23_no_stim,11-11_no_light,11-11_light}_{felix,induced}_r2.png`.

## Worked control example: 9 nodes, an input at each node  (`15_nine_node_control.py`) — 2026-11-04

Synthetic, known truth. 3 x 3 grid (12 edges), K = 2, symmetric operators plus one input gain per node
(51 numbers per operator; `symmetric_basis(..., node_inputs=True)`), Theta(p) = (1-p) Theta_0 + p Theta_1.
Learned from 30 trials of 200 samples at each of 7 values of p, random input at every node. 20 plants per
case. One unstable: spectral radius 0.90 at p = 0, 1.03 at p = 1. Two unstable: 1.03 at both, added after
seeing the first case as a stress test. Instability is by design, so this says nothing about cortex.

| median over 20 plants | one unstable | two unstable |
|---|---|---|
| operator error: pooled / rank 1 / rank 2 / rank 3 | 0.177 / 0.169 / 0.004 / 0.005 | 0.305 / 0.281 / 0.004 / 0.005 |
| gain at unseen p over pooled, rank 2 (positive in 20/20) | +1.883 | +4.258 |
| input gains: worst error / spread between vertices | 0.003 / 0.010 | 0.003 / 0.010 |
| LMI feasible on the fitted vertices | 20/20 | 20/20 |
| fitted certificate holds on the true plant: alpha = 0.9 / alpha = 1 | 20/20, 0/20 | 20/20, 0/20 |

| closed loop on the true plant, median | stable at all p | worst true rho | rms x | rms input |
|---|---|---|---|---|
| one unstable: open loop | 0/20 | 1.030 | 9.76 | 0 |
| pooled LQR, R = 1 | 20/20 | 0.534 | 0.311 | 0.126 |
| polytopic, alpha = 0.9, min trace | 20/20 | 0.501 | 0.307 | 0.171 |
| two unstable: open loop | 0/20 | 1.030 | 14.2 | 0 |
| pooled LQR, R = 1 | 20/20 | 0.567 | 0.314 | 0.169 |
| polytopic, alpha = 0.9, min trace | 20/20 | 0.506 | 0.308 | 0.184 |

- **Learning works.** Rank 2 reaches the truth; a single model cannot, and rank 3 adds nothing.
- **Pooled LQR also stabilises every plant, at every setting tried, in both cases.** With an input at every
  node the gain can nearly cancel the mean operator, so this example does not need a polytopic controller
  for stability. The pooled model's own spectral radius is above 1 in all 40 plants, so it sees the
  instability.
- **Effort.** With the LMI set to minimise the gain, the same worst-case rho takes less input: 15 to 35 %
  less with two unstable ends; with one, even down to rho = 0.8 and 10 to 17 % less below that. Comparing
  rms x per unit of input, the two are about even. The polytopic worst rho lands on the design alpha.
- **Margin matters.** At alpha = 1 the solution sits on the LMI boundary and the fitted certificate never
  survives on the true plant. At alpha = 0.9 it always does.
- **The certificate comes from the fitted vertices, not from the LMI.** Testing the pooled LQR gain (R = 1) on
  the fitted vertices the same way, then on the true plant at rate 1: certified at rate 0.9 in 20/20 and 19/20,
  and at 0.8 in 20/20 and 19/20 (one unstable, two unstable). A rate-0.6 certificate exists on the fitted
  vertices in only 10/20 and 0/20, whereas the LMI reaches alpha = 0.6 in all 40 (`--lqr-cert`, slow).
- **So on this example** TP-GDAR's vertices are what matter. They let any fixed gain be certified across p. The
  LMI on top reaches a chosen rate directly and saves some input for it; it does not stabilise anything LQR can't.

**A learner bug this exposed.** With two unstable ends, the data at those ends hold about 10^4 times the
energy of the rest. `fit_sym_tp` from its original (pooled) start stalled at rank-2 error 0.21 even though the
truth is rank 2, and the certificate then held in only 2 of 20 plants. A strict stopping rule did not fully cure
it: 2 of 6 plants tested stayed worse than the truth's own objective. Added `starts=("pooled", "svd")`: the
unweighted SVD of the per-condition fits as a second start, lowest objective wins. Error 0.004 on 20/20.
**The real-data numbers don't change:** on H 2021-11-12 (16 bins, K = 16, rank 2 and 3, evoked in and removed)
a strict stop and the svd start move the held-out gain by at most 0.0001. Scripts 12 to 14 keep the default
start. The other days were not re-checked.

**Limits:** designed plants, linear, full state, no delay or actuator limits, one input per node. Real
stimulation has few sites and a nonlinear plant. The closed-loop traces use a slow schedule of p; arbitrarily
fast p is covered by the certificate only, not simulated.

Figures: `figures/15_nine_node_learning.png`, `figures/15_nine_node_control.png`. Log: `cache/15_run.log`.

## Few inputs on the 9-node example  (`16_nine_node_few_inputs.py`) — 2026-11-04

The 20 plants per case and the data amounts of script 15, with inputs only at some nodes, by a rule fixed before
any result: M = 1 [4], M = 2 [0, 8], M = 3 [0, 4, 8], M = 5 [0, 2, 4, 6, 8], M = 9 all. Script 15's M = 9 worst rho
reproduces to 3 decimals. The loop is closed on the true plant only. Every gain is fixed and does not know p.

**Do few inputs separate the controllers? Yes, but only with two unstable ends and at most 3 inputs, and by
less than the first look suggested.** On 11 of those 60 plants the LMI stabilises and no LQR gain tried does. With
one unstable end, or with 5 or more inputs, stability does not separate them.

| plants of 20 stable at all p, M = 1 / 2 / 3 / 5 / 9 | one unstable | two unstable |
|---|---|---|
| polytopic LMI | 20 / 20 / 20 / 20 / 20 | 20 / 20 / 20 / 20 / 20 |
| its certificate, on the true plant at rate 1 | 19 / 20 / 20 / 20 / 20 | 17 / 18 / 19 / 20 / 20 |
| LQR family, one gain picked on the fit | 20 / 20 / 20 / 20 / 20 | 16 / 14 / 19 / 20 / 20 |
| its certificate, same test | 16 / 18 / 18 / 20 / 20 | 12 / 9 / 18 / 20 / 20 |
| any gain in the family, with the truth to pick | 20 / 20 / 20 / 20 / 20 | 16 / 14 / 19 / 20 / 20 |
| any gain from the p-blind fits only, with the truth to pick | 20 / 20 / 20 / 20 / 20 | 12 / 12 / 18 / 20 / 20 |
| LQR on mean vertex, R = 1 | 14 / 9 / 17 / 20 / 20 | 9 / 4 / 16 / 20 / 20 |
| LQR on pooled fit with trials normalised, R = 1 | 14 / 12 / 18 / 20 / 20 | 10 / 7 / 17 / 20 / 20 |
| LQR on pooled fit, R = 1 | 19 / 20 / 20 / 20 / 20 | 0 / 1 / 6 / 17 / 20 |
| open loop | 0 at every M | 0 at every M |

The LQR family is every fit (pooled, normalised, mean vertex, each vertex) by R from 0.001 to 10^4 by a prescribed
decay of 1, 0.95, 0.9 or 0.8: up to 160 gains per plant. The gain with the lowest spectral radius across the
fitted model is used, so it needs the TP-GDAR fit but not the LMI, and the truth only scores it. Polytopic design:
alpha = 0.9 as in script 15, or else the next looser alpha where the LMI holds on the fit.

| median: worst true rho, rms x, rms input | M = 1 | M = 2 | M = 3 | M = 5 | M = 9 |
|---|---|---|---|---|---|
| one unstable: polytopic | 0.877, 0.400, 0.359 | 0.880, 0.477, 0.398 | 0.829, 0.357, 0.234 | 0.654, 0.330, 0.202 | 0.501, 0.307, 0.171 |
| LQR on pooled fit, R = 1 | 0.903, 0.385, 0.304 | 0.930, 0.429, 0.281 | 0.860, 0.357, 0.170 | 0.724, 0.332, 0.152 | 0.534, 0.311, 0.126 |
| LQR family, picked on the fit | 0.809, 0.499, 0.797 | 0.882, 0.643, 0.882 | 0.716, 0.394, 0.367 | 0.617, 0.331, 0.225 | 0.420, 0.308, 0.150 |
| two unstable: polytopic | 0.882, 0.501, 0.465 | 0.883, 0.622, 0.791 | 0.848, 0.374, 0.266 | 0.698, 0.337, 0.224 | 0.506, 0.308, 0.184 |
| LQR on pooled fit, R = 1 | 82.1, diverged in 20 | 1.67, diverged in 18 | 1.15, diverged in 12 | 0.814, 0.386, 0.281, diverged in 3 | 0.567, 0.314, 0.169 |
| LQR family, picked on the fit | 0.897, 0.727, 0.778 | 0.942, 1.14, 1.04 | 0.764, 0.421, 0.355 | 0.635, 0.342, 0.251 | 0.416, 0.309, 0.162 |

Open loop: worst rho 1.030 and median rms x 9.76 (one unstable), 13.86 (two unstable). Rms values are over the runs
that didn't diverge. Rank-2 operator error is 0.019 at M = 1 down to 0.004 at M = 9, about the same in both cases.

| plants of 20 where the LMI holds on the fit, alpha = 0.6 / 0.8 / 0.9 / 0.95 / 0.98 / 0.995 / 1 | one unstable | two unstable |
|---|---|---|
| M = 1 | 0 / 10 / 18 / 19 / 19 / 20 / 20 | 0 / 6 / 13 / 16 / 17 / 20 / 20 |
| M = 2 | 0 / 13 / 20 / 20 / 20 / 20 / 20 | 0 / 6 / 14 / 20 / 20 / 20 / 20 |
| M = 3 | 10 / 19 / 20 / 20 / 20 / 20 / 20 | 3 / 19 / 20 / 20 / 20 / 20 / 20 |
| M = 5 | 20 at every alpha | 19 / 20 / 20 / 20 / 20 / 20 / 20 |
| M = 9 | 20 at every alpha | 20 at every alpha |

- **The rho in the hundreds is mostly an artefact of the energy-weighted pooled fit.** With two unstable ends the
  pooled lag operator is 0.66 to 0.68 off the truth (0.34 to 0.39 when trials are normalised), and it has a spurious
  unstable mode that the inputs hardly reach: reach 0.030 at M = 1 against 0.38 to 0.44 on the truth. LQR answers
  with a huge gain (median norm 35,000 at M = 1) that wrecks the true plant. The input gains are not the problem:
  they are recovered well. Normalising trials removes the hundreds (norm 0.68, worst rho 0.994 at M = 1).
- **What remains is a real limit of a p-blind fit, though a smaller one.** The normalised fit reaches 10 and 7 of 20
  at M = 1, 2, and even with the truth to pick from its gains and the pooled ones, 12 and 12. LQR on the mean vertex
  is no better at R = 1, so the TP-GDAR fit alone does not rescue it.
- **With one unstable end, pooled LQR is fine.** The energy weighting lands the pooled fit on the unstable end, the
  one that needs controlling (reach 0.38 on both). Where it is stable (19 plants at M = 1, all 20 otherwise) it
  regulates about as well as the LMI on less input, at every M.
- **TP-GDAR's fit gets more plants by checking gains without touching the plant:** 16, 14, 19 of 20 at M = 1, 2, 3.
  All 11 failures showed rho >= 1 on the fit, and picking on the fit lost nothing against picking with the truth.
- **The LMI gets the rest, not always comfortably.** Of the 11 plants only it stabilises, the certificate holds on
  the true plant in 6. Worst rho is 0.861 to 0.994. One plant (seed 8) is stable at M = 2 and 3 with rms x 6.9 and 6.5,
  above its open-loop 4.8, with rms input near 10. Stable is not the same as well regulated.
- **Why tighter alpha looked worse on M = 1, seed 0:** alpha = 0.98, 0.95, 0.9 aren't solutions. The solver says
  `optimal_inaccurate`, the LMI residual on the fit is +0.018 to +0.48, and rho on the fit is already 1.02 to 1.12.
  Quadratic stability with one gain at that rate isn't available there. An LMI now counts as solved only if it holds
  when checked on the fit (`lmi_residual`). By that test the first look's "feasible everywhere" was wrong (M = 1, two
  unstable, alpha = 0.9: the solver answers on 20, the LMI holds on 13). Script 15's rate-0.6 claim at M = 9 survives:
  20/20 in both cases, certificate 20/20, worst true rho at most 0.534 and 0.544.
- **Effort has no consistent winner.** On plants where both reach a worst rho target (0.98 to 0.8), least input over
  settings differs by up to about 40 % either way. With one unstable end the family usually needs less above 0.8; with
  two and M <= 3 the LMI usually does. The family picks from 160 gains with the truth and the LMI from 7 alphas, so
  this favours LQR. This also revises script 15: its 15 to 35 % saving at M = 9 with two unstable ends was against
  pooled LQR over R. Against the family it is at most 14 %, and about zero at rho targets 0.98 and 0.95.
- **Reach of a fast rate:** at M = 2 the LMI reaches rho <= 0.8 on more plants (13 vs 3, 5 vs 2). Elsewhere it is
  close, and at M = 1 with one unstable end the family reaches it more often (10 vs 7). At M = 9 the family goes lower
  than the alpha = 0.9 LMI (0.42 vs 0.50), so a prescribed-decay LQR can also be fast.

**Limits:** synthetic designed plants, instability by design, so this says nothing about cortex. Linear, full state,
no delay or actuator limits. One fixed placement rule, not optimised and not varied. The two-unstable case is a stress
test, added in script 15 after seeing the first case. Slow schedule of p in the simulations. "No LQR gain" means none in
this grid with Q = I; no direct search over F was tried, so this does not prove that only an LMI can do it. The family's
pick minimises rho, not input, which is why its rms input runs higher. 20 plants per cell. Panel C's plant was fixed
before results, and there the family works too.

Figure: `figures/16_few_inputs.png`. Log: `cache/16_run.log`.

## Consensus on the 9-node example  (`17_consensus_demo.py`) — 2026-11-04

Same plants as script 15 (20 per case), with the input at every node. Integral action per node,
`z(t+1) = z(t) + r(t) - x(t)`, `u = F_x xi + F_z z`; the augmented system is still a polytope, so the same LMI
applies (alpha = 0.95). Target steps over 1000 samples; loop closed on the true plant. Exact consensus needs an
input at every node: M inputs can hold only M nodes.

| case | controller | stable at all p | worst rho | rms error | spread | rms input |
|---|---|---|---|---|---|---|
| one unstable end | none | 0/20 | 1.030 | 20.7 | | |
| | pooled LQR | 20/20 | 0.916 | 0.325 | 0.304 | 1.977 |
| | polytopic | 20/20 | 0.815 | 0.337 | 0.318 | 2.006 |
| two unstable ends | none | 0/20 | 1.030 | 24.5 | | |
| | pooled LQR | 20/20 | 0.926 | 0.333 | 0.311 | 1.935 |
| | polytopic | 20/20 | 0.817 | 0.338 | 0.319 | 1.972 |

LMI feasible and certificate held on the true plant in 20/20 for both cases. Error and spread are medians over
held windows, set by the noise: both gains reach the target about equally. The polytopic gain has the better
worst rho; it doesn't track better here. Movie: `figures/17_consensus.mp4` (git-ignored; `--movie`, then `--mp4`).

## Step in `noart` at target onset: what it changes  (`12c_step_check.py`) — 2026-11-04

`lfp noart` has steps that raw `lfp` doesn't. Median sample-to-sample change at 0->1 ms after target on:

| day | at 0->1 ms | typical | also at (ms) |
|---|---|---|---|
| 11-12 | 23.5 uV | 2.5 | 10->11, 900->901, 910->911 |
| 08-23 | 29.0 uV | 3.4 | 10->11, 900->901, 910->911 |

Neither day has stimulation, so the light can't be the direct cause. Where in the cleaning it comes from isn't known.

Masking on 11-12, 5-fold: targets whose sample or K lags touch -3 to 15 ms or 897 to 915 ms are dropped, 44 of 667
points on the time axis. Plan 1/4 drops to 4,167 samples, against about 10,800 in other bins.

| evoked | | rank 2 gain | rank 3 gain | rank 2 gain in plan 1/4 | rank-3 weights at plan 1/4 |
|---|---|---|---|---|---|
| left in | as reported | +0.190 | +0.222 | +0.014 | 0.5, 0.4, 0.1 |
| left in | masked | +0.196 | +0.225 | +0.110 | 0.6, 0.4, 0.0 |
| removed | as reported | +0.248 | +0.323 | +0.105 | 0.0, 1.0, 0.0 |
| removed | masked | +0.259 | +0.320 | +0.225 | 0.66, 0.0, 0.34 |

**Found:** the day-level gains hold. The rank-3 evoked-removed vertex that sat on plan 1/4 is mostly this step: masked,
that bin is no longer a vertex. Vertex labels aren't comparable between fits, so compare the pattern, not the columns.

**Limits:** 11-12 only. Scripts 12 and 13, and script 14 on 08-23, still run unmasked, and their vertex maps weren't
refit with the mask. A zero-phase decimation filter may spread a step past the mask, so some may remain.

## HOSVD vs the joint fit on IOS Reach  (`12d_hosvd_vs_joint.py`) — 2026-11-04

H 2021-11-12, 16 warped bins, K = 16, 5-fold, same score as scripts 12 and 13. Every low-rank step starts from the
same per-bin GLS fits. With one parameter mode, HOSVD is one SVD, so it is the exact best fit in the Frobenius metric.
"Metric SVD" is the same SVD in the pooled data metric, a closed form. The steps at target onset aren't masked.

Held-out gain over GDAR, nats/sample:

| rank | evoked left in: HOSVD | metric SVD | joint | evoked removed: HOSVD | metric SVD | joint |
|---|---|---|---|---|---|---|
| 1 | -0.094 | +0.084 | +0.107 | -3.234 | +0.081 | +0.133 |
| 2 | +0.016 | +0.180 | +0.190 | +0.003 | +0.211 | +0.248 |
| 3 | +0.123 | +0.212 | +0.222 | +0.239 | +0.304 | +0.323 |
| 16 separate fits | +0.211 | | | +0.392 | | |

**Found:**
- HOSVD loses badly at low rank even with about 10,800 samples per bin. At rank 2 it keeps almost none of the gain.
- The metric does most of the work. Metric SVD reaches 94 to 95 % of the joint gain at ranks 2 and 3 (85 % at rank 2,
  evoked removed); the alternating solves add 0.01 to 0.04 at those ranks.
- The joint fit has the lowest training loss in every row, as its objective requires. HOSVD sits 0.17 to 0.21 nats/sample above
  it at rank 2, about the same as its held-out shortfall.
- The weights differ too. Rank 2, cosine of the largest principal angle between the HOSVD and joint weight spans: 0.50
  evoked left in, 0.89 removed. So HOSVD gives a different time course across the trial, not only a worse score.
- No rank can be read off the singular values, as Baranyi does from exact zeros. Frobenius, evoked left in:
  1, 0.018, 0.011, 0.010, 0.008, ...; evoked removed: 1, 0.111, 0.067, 0.053, 0.043, ...

**Separate fits:** with this much data they don't overfit. They match rank 3 with evoked left in, and beat it by 0.07 with
evoked removed, at 18,432 numbers against about 3,500.

**Limits:** one day. The per-bin fits use a fixed Sigma, so this compares the low-rank step alone, not the older row-wise
two-stage learner of script 11.

## Spectrum by trial phase, data and model  (`make_deck_figure_spectra.py`) — 2026-11-05

No-stim days, `noart` at 333 Hz, evoked left in. 200 ms Hann windows every 50 ms, each wholly inside the phase and demeaned; per
channel the trial-mean power, then dB, then the mean over channels. Resolution about 10 Hz. Change from hold in dB:

| band (Hz) | 11-12 plan | move | post | 08-23 plan | move | post |
|---|---|---|---|---|---|---|
| theta 4-8 | +0.36 | -6.09 | -4.76 | +0.25 | -4.69 | -3.48 |
| alpha 8-13 | -0.75 | -7.93 | -4.99 | -1.50 | -8.23 | -5.47 |
| beta 13-30 | -1.04 | -5.52 | -1.21 | -1.94 | -7.11 | -3.25 |
| gamma 30-60 | -0.22 | +0.64 | +0.81 | -0.36 | +0.41 | +1.38 |
| high gamma 65-115 | +0.95 | +1.24 | +1.26 | +0.94 | +1.82 | +1.56 |

11-12 is 320 trials, 22 channels; 08-23 is 404 trials, 16 channels. Bootstrap 95% over trials is about +-0.3 to 0.5 dB (11-12, move:
beta -5.84 to -5.23). 23 trials on 11-12 have a move under 200 ms and add nothing to move; 18 add nothing to post.

**Check against the rank-2 fit** (11-12, evoked left in, from cache/13, nothing refit): AR spectrum frozen at each of the 16 bins, averaged in dB
within a phase, with the same 200 ms window applied in frequency. Data and model are each relative to the mean of their four phases:

| phase | r, 3-100 Hz | beta 13-30 data | model | high gamma 65-115 data | model |
|---|---|---|---|---|---|
| hold | +0.96 | +1.94 | +1.62 | -0.86 | -0.61 |
| plan | +0.81 | +0.90 | +0.51 | +0.09 | -0.15 |
| move | +0.97 | -3.57 | -1.79 | +0.38 | +0.59 |
| post | +0.88 | +0.73 | -0.34 | +0.40 | +0.18 |

**Same check with the rank 3 fit** (2026-11-05, now in `spectra_model.json` and on the slide; `cache/spectra_run.log`):

| phase | r, 3-100 Hz | beta 13-30 data | model | high gamma 65-115 data | model |
|---|---|---|---|---|---|
| hold | +0.98 | +1.94 | +1.57 | -0.86 | -0.68 |
| plan | +0.92 | +0.90 | +0.47 | +0.09 | -0.14 |
| move | +0.98 | -3.57 | -1.92 | +0.38 | +0.56 |
| post | +0.88 | +0.73 | -0.12 | +0.40 | +0.26 |

**Found:** the task's low-frequency drop in movement is in the data on both days, and the fit reproduces its shape but only about half its size in
move, with the wrong sign for beta in post. High gamma agrees within 0.25 dB. A frozen spectrum isn't the true spectrum of a changing system, and the
model has no evoked input, so this is a check, not a test. **Limits:** the model check is one day; the target-onset step isn't masked, though raw `lfp`
differs by under 0.7 dB from 3 to 100 Hz; the dip near 60 Hz is the notch filter (EMBC 2025 lists 60, 120 and 180 Hz; about -9 dB in both `lfp` and `noart`).

## Checks from the code review of the IOS Reach fits — 2026-11-05

H 2021-11-12 unless noted, K = 16, 16 warped bins. Measured with throwaway scripts, which aren't in the repo. No method changed; each
of these still needs a decision. Each cell: evoked left in / evoked removed.

**The vertex model scores below the fit it comes from.** Gains in this file are for the fit with free weights. `polytope_vertices`
first projects the weights onto sum-to-one, which changes the family when `affine_err` isn't zero (0.017 to 0.037 here).

| held-out gain over GDAR | free weights (reported) | sum-to-one (what the vertices describe) |
|---|---|---|
| rank 2 | +0.190 / +0.248 | +0.142 / +0.224 |
| rank 3 | +0.222 / +0.323 | +0.214 / +0.313 |

The projection also depends on the column scaling of W, not on the data metric. Vertex maps and weights are therefore not exact
coordinates of the scored model. Any LMI built on these vertices inherits the lower gain.

**Noise doesn't explain why edge maps fail to repeat, but channel identity might.** Correlation of edges summed over lags:

| | r |
|---|---|
| move-minus-rest, disjoint random halves of 11-12 (4 splits, 50 edges) | 0.72 to 0.90 / 0.85 to 0.93 |
| move-minus-rest, 11-12 vs 08-23 (16 edges) | 0.15 / 0.47 |
| move-minus-rest, 11-12 vs 11-11 no light, light (40 edges) | 0.12, 0.21 / 0.15, 0.13 |
| pooled GDAR, 11-12 vs 08-23 (16 edges) | 0.66 / 0.72 |
| pooled GDAR, 11-12 vs 11-11 no light, light (40 edges) | 0.37, 0.35 / 0.26, 0.18 |

The static map repeats poorly with the next day and better with a day three months earlier. So low cross-day r can't yet be read as
the switch's edges differing: a channel identity or graph composition difference would give the same numbers. That's a lead, not a
result. It needs the channel map from Noah. The stim day may also differ for other reasons.

**The step is not what makes 08-23 agree.** With the steps masked on both days, 08-23 vs 11-12 goes from 0.47 to 0.44 (evoked removed)
and 0.15 to 0.09 (left in). 11-12 masked against its unmasked self is r = 0.99.

## Can the states be found on single trials? (`18_single_trial_states.py`) — 2026-11-05

H 2021-11-12, the joint rank 3 fit at K = 16 on 16 warped bins (script 13's fold fit), vertices on the smallest enclosing triangle,
5 folds over trials. On each held-out trial and at each time, the three weights are fitted to that trial's own data over a short
window, constrained to the triangle (each >= 0, sum 1), using the fit's Sigma. No go or touch times and no bin labels are used.
Approved by Aditya. Cells: evoked left in / evoked removed.

**Weights read off the data predict better than the clock's.** One-step held-out gain over GDAR, all rows scored with GDAR's Sigma
on the same 167,932 samples (from 120 ms into hold onward), fold SE in brackets:

| weights | gain (nats/sample) | hold | plan | move | post |
|---|---|---|---|---|---|
| clock: bins from the trial's own go and touch | +0.156 (0.008) / +0.207 (0.009) | +0.165 / +0.458 | +0.047 / +0.102 | +0.200 / +0.183 | +0.205 / +0.168 |
| fitted to the previous 30 ms | +0.171 (0.008) / +0.235 (0.008) | +0.157 / +0.448 | +0.016 / +0.118 | +0.264 / +0.260 | +0.231 / +0.184 |
| fitted to the previous 60 ms | +0.193 (0.007) / +0.239 (0.007) | +0.180 / +0.467 | +0.052 / +0.088 | +0.277 / +0.274 | +0.249 / +0.202 |
| fitted to the previous 120 ms | +0.195 (0.007) / +0.229 (0.007) | +0.186 / +0.476 | +0.058 / +0.045 | +0.278 / +0.273 | +0.246 / +0.199 |

The weights use only samples before the one they predict. Most of the extra gain is in move. The clock row is lower than the
+0.214 / +0.313 of the sum-to-one model in the review checks above because every row here uses GDAR's Sigma, not its own.

**But the states they find are locked to the target, not to the go cue.**
- Go time, read off each trial's weights by matching the training trials' go-aligned mean: r = +0.01 to +0.04 with the true go time
  (permutation p 0.21 to 0.41). The median error is 81 to 89 ms, no better than guessing the training median (79 ms).
- Touch: r = +0.29, +0.32, +0.43 for 30, 60, 120 ms windows (p 0.0001, 298 trials with touch by 1135 ms). The median error is 61 to
  79 ms against 68 for the median guess. Movement time (touch less go) isn't recovered: r = -0.07 to +0.02.
- Split by go time into thirds (mean go 302, 401, 517 ms), the move vertex comes on 150 to 400 ms after the target and reaches about
  0.8 at the same time in all three (figure, panel D). The clock weights put that rise just before go only because the bins are
  warped to go.
- Per-trial correlation with the clock's weights is 0.73 / 0.77 (30 ms) to 0.86 / 0.86 (120 ms). A clock built from the median go and
  touch, which knows nothing about the trial, does nearly as well: 0.72 to 0.85 / 0.77 to 0.87. Evoked left in, the trial's own clock
  is higher on 54 to 56% of trials (Wilcoxon p 2e-4 to 6e-4). Evoked removed, it isn't (46 to 47%).

**The triangle is tight for single trials.** On 47 to 58% of samples one weight sits at 0 (on an edge), and on 1 to 8% two do (at a
corner), more often with shorter windows. Single-trial data often wants to leave the triangle fitted to bin averages.

**Caveats.**
- The weights adapt within each trial. Part of their gain may come from any trial-by-trial adjustment, not from task states. A control
  (for example, one past-window gain on GDAR's prediction) would separate the two. It isn't run, and it needs approval.
- Evoked left in, the target-locked rise may be the target's evoked response. Evoked removed, the timing test wasn't run: its kernels
  are placed at each trial's own go and touch, so the timing would leak in.
- One day, one monkey, rank 3 only.

## Vertex form fitted directly (`19_vertex_form_ios.py`), 2026-11-21

Method: MATH §9.5, approved by Aditya 2026-11-21. The weights sit on the simplex inside the fit, so the vertices describe the
model that is scored, and a penalty μ n Σ_v ‖φ_v − φ̄‖²_H̄ pulls the vertices together. Each vertex fit starts from the convex
form of the free fit of the same fold. μ is chosen from {0, 0.001, 0.01, 0.1, 1} inside each training set (fit on 3 of the 4
training folds, validate on the fourth). H 2021-11-12, 16 warped bins, K = 16, 5 folds, scored as script 13 (each model its
own Sigma). Cells: evoked left in / evoked removed. Source: `cache/19_run.log`.

**Held-out gain over GDAR,** nats/sample, fold SE in brackets:

| fit | rank 2 | rank 3 |
|---|---|---|
| free weights | +0.1898 (0.0086) / +0.2475 (0.0121) | +0.2222 (0.0090) / +0.3233 (0.0127) |
| convex form of the free fit | +0.1416 (0.0055) / +0.2239 (0.0114) | +0.2144 (0.0087) / +0.3130 (0.0126) |
| vertex form, μ = 0 | +0.1745 (0.0077) / +0.2435 (0.0123) | +0.2214 (0.0093) / +0.3185 (0.0130) |
| vertex form, μ = 0.001 | +0.1745 (0.0077) / +0.2436 (0.0122) | +0.2217 (0.0092) / +0.3188 (0.0129) |
| vertex form, μ = 0.01 | +0.1740 (0.0071) / +0.2435 (0.0116) | +0.2201 (0.0087) / +0.3179 (0.0121) |
| vertex form, μ = 0.1 | +0.1595 (0.0045) / +0.2268 (0.0084) | +0.1898 (0.0053) / +0.2816 (0.0085) |
| vertex form, μ = 1 | +0.0750 (0.0006) / +0.1057 (0.0024) | +0.0811 (0.0010) / +0.1178 (0.0025) |
| vertex form, μ chosen in training | +0.1746 (0.0074) / +0.2439 (0.0119) | +0.2213 (0.0091) / +0.3188 (0.0127) |

- In all four columns the vertex form with μ chosen in training scored between the convex form and the free fit.
- μ chosen by fold: rank 2, 0, 0.01, 0.01, 0.01, 0 (both variants); rank 3, 0.001, 0.01, 0.01, 0.01, 0.001 (evoked left in) and
  0.001, 0.01, 0.01, 0.001, 0.001 (removed).

**Where the vertices sit.** Distance of each vertex from the nearest bin, as a fraction of the bins' spread, median / max over
folds and vertices:

| fit | rank 2 | rank 3 |
|---|---|---|
| convex form of the free fit | 0.00 / 0.00 and 0.00 / 0.00 | 0.18 / 1.19 and 0.11 / 0.48 |
| vertex form, μ = 0 | 0.04 / 0.18 and 0.00 / 0.06 | 0.24 / 1.23 and 0.20 / 0.48 |
| vertex form, μ = 0.001 | 0.02 / 0.12 and 0.00 / 0.04 | 0.25 / 0.75 and 0.13 / 0.39 |
| vertex form, μ = 0.01 | 0.00 / 0.00 and 0.00 / 0.00 | 0.14 / 0.28 and 0.01 / 0.05 |
| vertex form, μ = 0.1 or 1 | 0.00 / 0.00 and 0.00 / 0.00 | 0.00 / 0.00 and 0.00 / 0.00 |

- Full-data rank 3 fit, evoked left in, μ = 0.01: the convex form puts its three vertices at 0.0, 1.01 and 0.16 from the
  nearest bin; the vertex form at 0.0, 0.23 and 0.14. Evoked removed, μ = 0.001: 0.12, 0.0, 0.35 against 0.11, 0.02, 0.29.
- Every vertex is stable: the largest spectral radius is 0.983 (rank 3, μ = 0, evoked removed).

**Synthetic check (script 15's plants, V = 2, 20 plants, `cache/19_synthetic.log`).** Median vertex error relative to the truth:

| fit | one unstable bin | two unstable bins |
|---|---|---|
| convex form of the free fit | 0.0048 | 0.0048 |
| vertex form, μ = 0 | 0.0048 | 0.0048 |
| vertex form, μ = 0.001 | 0.1095 | 0.1845 |
| vertex form, μ = 0.01 | 0.1284 | 0.2357 |

**Caveats.**
- On the synthetic plants the penalty moved the vertices away from the truth. The penalty measures vertex spread in one pooled
  metric, and those plants have bins of very different energy; whether that is the reason is not tested. On real data there is
  no truth to compare with, so a vertex pulled in by μ may be biased toward the data's centre.
- At rank 3 with μ = 0.01 the far vertex moves in (max 1.19 to 0.28, evoked left in) at a gain of +0.2201 against +0.2144 for
  the convex form. Whether the vertex form replaces the free fit in the reported tables is MATH §14 question 1.
- One day, ranks 2 and 3 only. Script 19 takes about 11 min.

## Regular-simplex hull on r + 1 vertices (`13`, `14`, `18`), 2026-11-22

Method: MATH §9.6, approved by Aditya 2026-11-22. The free rank-r fit stays the scored model and is written exactly on r + 1
vertices forming a regular simplex in the pooled data metric; rotation and tightness τ are its parameters. Default: τ = 1, the
rotation with the smallest simplex. Old numbers are from the 2026-11-05 runs (`cache/*_run.2026-11-05.log`), new ones from
`cache/13_run.log`, `cache/14_run.log`, `cache/18_run.log`.

**Held-out gains did not change**, because the model did not: 11-12 rank 2 +0.1898 / +0.2475, rank 3 +0.2222 / +0.3233 (evoked
left in / removed), and every script 14 gain, identical to 4 decimals. The vertex model rebuilds every bin to within 7e-15 of the
spread.

**Default vertices, H 2021-11-12.** Distance from the nearest bin (fraction of the bins' spread) and spectral radius:

| | rank 2, 3 vertices | rank 3, 4 vertices |
|---|---|---|
| distance, evoked left in | 0.28, 0.00, 1.05 | 0.11, 1.60, 0.42, 0.74 |
| distance, evoked removed | 0.28, 0.00, 1.21 | 0.00, 1.23, 0.26, 0.61 |
| spectral radius, evoked left in | 0.965, 0.964, 0.968 | 0.968, **1.012**, 0.966, 0.965 |
| spectral radius, evoked removed | 0.936, 0.945, 0.965 | 0.964, **1.037**, 0.943, 0.941 |
| before (2 / 3 vertices), distance | 0.00, 0.00 and 0.00, 0.00 | 0.00, 1.01, 0.16 and 0.12, 0.00, 0.35 |

- Rank 3, evoked left in: vertex 1 carries hold (0.95 at hold 1/4), vertex 3 move (0.73 to 0.77 in move 2/4 to 4/4), vertex 4
  late post (0.60 at post 3/4) and early plan (0.40 at plan 1/4). Vertex 2, the far and unstable one, has weight 0.15 or less in
  every bin.
- On the other days the default rank 3 simplex also has one vertex 1.19 to 1.77 of the spread from the nearest bin. That vertex
  is unstable on 08-23 (1.055 / 1.043) and 11-11 lit (1.029 / 1.218), not on 11-11 unlit (largest 0.976 / 0.996). At rank 2 a
  default vertex is unstable on 08-23 removed (1.073), 11-11 unlit removed (1.006) and 11-11 lit (1.098 / 1.026).

**Rotation and tightness sweep, H 2021-11-12.** Share of rotations at which every vertex is stable (rank 2: 120 rotations, 1°
apart; rank 3: 100 random rotations):

| τ | rank 2, left in | rank 2, removed | rank 3, left in | rank 3, removed |
|---|---|---|---|---|
| 1 | 38% | 33% | 7% | 7% |
| 1.25 | 25% | 22% | 0% | 0% |
| 1.5 | 17% | 13% | 0% | 0% |
| 2 | 0% | 0% | 0% | 0% |

At τ = 1 the median vertex distance over rotations is 0.78 / 0.61 at rank 2 and 1.24 / 1.10 at rank 3.

**Script 14, move-minus-rest edges** (rest vertex: of the non-move vertices, the one with the largest mean hold weight; that rule
is not yet approved): r with 11-12 = 0.132 / 0.477 (08-23), 0.119 / 0.151 (11-11 unlit), 0.215 / 0.130 (11-11 lit), against
0.15 / 0.47, 0.12 / 0.15, 0.21 / 0.13 before.

**Script 18, single-trial weights on the 4 vertices** (GDAR's Sigma for every row, 167,932 samples, fold SE in brackets):

| weights | gain, now | gain, before (3 vertices) |
|---|---|---|
| clock (own go and touch) | +0.1618 (0.0077) / +0.2150 (0.0100) | +0.1557 / +0.2069 |
| previous 30 ms | +0.1765 (0.0070) / +0.2207 (0.0075) | +0.1712 / +0.2350 |
| previous 60 ms | +0.2039 (0.0058) / +0.2400 (0.0064) | +0.1934 / +0.2391 |
| previous 120 ms | +0.2068 (0.0064) / +0.2397 (0.0070) | +0.1953 / +0.2287 |

- The clock row rose because the clock weights now rebuild the scored free fit exactly; before, they came from the projected
  W_a. Weights read off the data still beat the clock.
- Timing, evoked left in: go is still not recovered (r +0.02 to +0.04, permutation p 0.23 to 0.39); touch partly is (r +0.32,
  +0.33, +0.44 for 30, 60, 120 ms, p 0.0001); movement time is not (r −0.09 to +0.03).
- Agreement with the trial's own clock, evoked left in: median r 0.70, 0.79, 0.85 (before 0.73, 0.81, 0.86); the own clock beats
  the median-timed clock on 54 to 56% of trials, Wilcoxon p 1.9e-2 to 4.2e-3 (before 6.2e-4 to 1.8e-4). Evoked removed: 50 to 51%,
  p 0.26 to 0.49.
- Fold vertices match the full-data ones at mean r 0.99 (left in) and 0.97 to 0.99 (removed).

**Caveats.**
- The regular shape puts one vertex far out across the short direction of the bins' cloud, and that vertex is often unstable. A
  far vertex is an extrapolation of the fitted family, and its spectrum (figure 13, panel B) is not a state the data visit.
- Loosening the simplex (τ > 1) makes some vertex unstable at nearly every rotation at rank 3.
- What should pick the rotation and tightness for later use is open (MATH §14 question 3).

Figures: `figures/13_vertices_{felix,induced}_r{2,3}.png`, `figures/14_days_comparison.png`, `figures/14_vertices_*_r2.png`,
`figures/18_single_trial_states.png`.

### Rotation rule: every vertex stable (same day, later)

Rule approved by Aditya 2026-11-22 (MATH §9.6): τ = 1 and the smallest rotation whose vertices all have spectral radius below 1;
where none does, the least unstable, flagged. Held-out gains are again unchanged. Old = the smallest rotation without the rule
(the section above). Source: `cache/13_run.log`, `cache/14_run.log`, `cache/18_run.log`.

**H 2021-11-12.** Rank 2 is unchanged: the smallest rotation already had every vertex stable. Rank 3, evoked left in / removed:

| | size h | distance from nearest bin | spectral radius |
|---|---|---|---|
| without the rule, left in | 0.453 | 0.11, 1.60, 0.42, 0.74 | 0.968, 1.012, 0.966, 0.965 |
| with the rule, left in | 0.478 | 1.31, 1.14, 0.15, 0.49 | 0.969, 0.997, 0.969, 0.965 |
| without the rule, removed | 0.517 | 0.00, 1.23, 0.26, 0.61 | 0.964, 1.037, 0.943, 0.941 |
| with the rule, removed | 0.539 | 0.91, 1.01, 0.04, 0.29 | 0.947, 0.993, 0.967, 0.949 |

- Evoked left in: vertex 3 carries hold (0.92 at hold 1/4), vertex 4 move (0.72 to 0.74 in move 2/4 to 4/4). Vertices 1 and 2,
  both nearest post 3/4 and 1.31 and 1.14 of the spread away, share plan 1/4 (0.17, 0.34) and late post (0.32, 0.40 at post 3/4).
- Evoked removed: vertex 3 hold (0.97), vertex 4 move (0.78 to 0.82), vertex 1 plan 1/4 (0.41) and post, vertex 2 plan 2/4 (0.34).
- With the rule, two of the four vertices sit about one spread out, where without it one sat further out (1.60, 1.23).

**Other days.** A stable rotation was found for 14 of the 16 fits (4 runs, 2 variants, ranks 2 and 3). Not on 11-11 lit trials
with evoked removed: rank 2 keeps a vertex at 1.025 and rank 3 one at 1.028. On 11-11 lit with evoked left in, stable rotations
exist (candidates 377 and 579 in size order), which the coarser sweep had missed. On 11-11 unlit, evoked removed, rank 2 the kept
vertex has radius 1.000 to 3 decimals (below 1). Move-minus-rest edge r with 11-12 (rest rule not approved): 0.132 / 0.473,
0.119 / 0.153, 0.214 / 0.131.

**Script 18 on the stable vertices** (GDAR's Sigma, fold SE in brackets):

| weights | with the rule | without the rule |
|---|---|---|
| clock (own go and touch) | +0.1618 (0.0077) / +0.2150 (0.0100) | +0.1618 / +0.2150 |
| previous 30 ms | +0.1669 (0.0080) / +0.2212 (0.0074) | +0.1765 / +0.2207 |
| previous 60 ms | +0.1939 (0.0079) / +0.2409 (0.0070) | +0.2039 / +0.2400 |
| previous 120 ms | +0.2013 (0.0078) / +0.2413 (0.0072) | +0.2068 / +0.2397 |

- Every fold's vertices are stable (largest radius 0.980 to 0.997).
- The clock row does not change, because the clock weights rebuild the free fit whatever the vertices. The window weights do:
  evoked left in they are lower than without the rule (table) but still beat the clock.
- Fold vertices match the full-data ones less well: mean r 1.00, 1.00, 1.00, 0.70, 0.97 (left in) and 1.00, 0.94, 1.00, 0.92,
  0.94 (removed). The rule picks quite different rotations in some folds.
- Timing, evoked left in: go r −0.02 to +0.05 (p 0.17 to 0.62), touch r +0.35, +0.40, +0.44 (p 0.0001). Agreement with the
  trial's own clock: median r 0.66, 0.76, 0.83 (left in), 0.77, 0.84, 0.88 (removed).

## Evoked response: overlapping bins, step mask, null test (`13`, `18`, `20`), 2026-11-23

All three approved by Aditya 2026-11-23: overlapping bins (MATH §2.4), the step mask (§1.1) and the null test (§8.7). H 2021-11-12,
rank 3 unless stated, gains over GDAR in nats/sample on held-out trials, 5 folds. Sources: `cache/13_run*.log`, `cache/18_run*.log`,
`cache/20_run.log`, and the printout of `scripts/make_deck_figures_evoked.py`.

**Held-out gain, script 13** (rank 2 / rank 3 / a separate fit per bin):

| setup | evoked left in | evoked removed |
|---|---|---|
| no overlap (as before) | +0.1898 / +0.2222 / +0.2108 | +0.2475 / +0.3233 / +0.3918 |
| overlap 0.5 bin | +0.1892 / +0.2206 / +0.2103 | +0.2442 / +0.3188 / +0.3932 |
| overlap 1 bin | +0.1891 / +0.2205 / +0.2208 | +0.2434 / +0.3107 / +0.3929 |
| overlap 2 bins | +0.1874 / +0.2178 / +0.2324 | +0.2402 / +0.3006 / +0.3821 |
| steps masked | +0.1960 / +0.2252 / +0.1963 | +0.2586 / +0.3202 / +0.3653 |
| overlap 1, steps masked | +0.1957 / +0.2242 / +0.2186 | +0.2585 / +0.3197 / +0.3801 |

- Overlap lowers the rank 2 and 3 gains a little (rank 3 left in: +0.2222 to +0.2178 at 2 bins) and raises the separate per-bin
  fit's with evoked left in (+0.2108 to +0.2324).
- The mask removes 44 of 667 target times (−2 to 61 and 898 to 961 ms), from fitting and from scoring, so the masked rows score
  fewer samples than the others.
- Vertices, evoked left in: without overlap a vertex with ρ 0.997 carries plan 1/4 and late post. With any overlap it no
  longer does; plan 1/4 goes to the hold vertex (0.44 without overlap, 0.60 at 1 bin) and the largest vertex radius is 0.980,
  0.979, 0.975 at 0.5, 1, 2 bins. Evoked removed, the plan 1/4 vertex stays at 0.5 and 1 bin (ρ 0.991, 0.997) and goes at 2.
- With overlap 1 and the mask, evoked left in: hold vertex 0.92 at hold 1/4 (0.66 at plan 1/4), move vertex 0.71 mean over move,
  post vertex 0.53 at post 3/4, fourth vertex at most 0.17; all four stable, largest radius 0.981.

**Null test** (script 20, `cache/20_run.log`): a fixed GDAR fitted on all 320 trials with evoked removed (radius 0.927), driven by
Gaussian noise, plus each trial's fitted wave. Trial mean of the null data against the wave: r 0.972. Variance per sample and
channel: recordings 955, null 773, wave alone 53 µV².

| data | evoked left in | evoked removed |
|---|---|---|
| recordings | +0.1898 / +0.2222 / +0.2108 | +0.2475 / +0.3233 / +0.3918 |
| fixed network + wave | +0.0201 / +0.0291 / +0.0215 | +0.0205 / +0.0207 / +0.0041 |
| fixed network only | −0.0029 / −0.0058 / −0.0337 | +0.0205 / +0.0207 / +0.0041 |
| fixed network + wave, masked | +0.0155 / +0.0213 / +0.0058 | +0.0205 / +0.0204 / +0.0020 |
| same, overlap 1, masked | +0.0156 / +0.0214 / +0.0186 | +0.0206 / +0.0209 / +0.0153 |

- The wave on a fixed network gives a rank 3 gain of +0.0291 against +0.2222 on the recordings. Most of the gain is not
  reproduced by an additive wave of fixed shape and size.
- With no wave the gains are slightly negative, as expected when nothing changes and the model has extra freedom.
- Evoked removed gives the same numbers with and without the wave, as it should: the removal is linear, so it takes the wave out
  exactly. The +0.02 that remains has no state change to find, which points to the removal step itself; not checked further.
  *2026-12-19: suspected cause, not tested: the kernels' 9 ms bins, which make the subtracted wave move in steps (MATH §3, L-2026-12-19-c).
  Every evoked-removed number and the nulls in this file are provisional until that is settled.*
  *2026-12-21: confirmed. With one kernel value per 3 ms sample the fixed network alone gains −0.0058 (0.0002) at rank 3 with the
  response removed (the last section of this file).*
- The null fit still has a hold vertex (0.91 at hold 1/4) and a move vertex (0.67 mean over move, 0.73 at post 3/4), and a third
  that peaks at plan 1/4 (1.00), right after target. Its simplex is smaller: size 0.150 against 0.478. So the hold/move weight
  pattern alone does not show a changing network; the size of the gain is the better test.
- Not in the null: trial-to-trial changes in the size or shape of the evoked response.

**Single trials, script 18** (evoked left in; clock / past 30 / 60 / 120 ms; lowest fold match):

| setup | gain | lowest fold match |
|---|---|---|
| no overlap | +0.1618 / +0.1669 / +0.1939 / +0.2013 | 0.70 |
| overlap 0.5 | +0.1613 / +0.1719 / +0.2021 / +0.2078 | 0.99 |
| overlap 1 | +0.1615 / +0.1738 / +0.2034 / +0.2088 | 0.91 |
| overlap 2 | +0.1597 / +0.1753 / +0.2040 / +0.2091 | 0.96 |
| steps masked | +0.1674 / +0.2027 / +0.2237 / +0.2228 | 0.93 |
| overlap 1, steps masked | +0.1671 / +0.2044 / +0.2253 / +0.2247 | 0.91 |

- Masked rows score 153,212 samples against 167,932: targets next to a step are dropped, and a window with no unmasked sample
  isn't scored (the fix in script 18 that matches the approved mask rule; the first masked run scored those windows with zero
  weights and gave −0.37 and −0.35 at 30 and 60 ms).
- With the mask the 30 ms window gains most (+0.1669 to +0.2027) and the plan phase rises (60 ms: +0.042 to +0.114). Consistent
  with the step at target onset spoiling short windows just after it.
- Evoked removed, 60 ms: +0.2409 (no overlap), +0.2466 (overlap 1), +0.2810 (masked), +0.2817 (overlap 1, masked).
- Go is still not recoverable from the weights (r −0.02 to +0.07 in every setup); touch r +0.35 to +0.49.

Open for Aditya: the overlap window, whether the mask becomes the default, and whether to look into the +0.02 the removal step
leaves on the null. (Overlap and mask decided 2026-12-01, next section.)

## Default fit: 1-bin overlap with the step mask (`13`, `14`, `18`), 2026-12-01

Approved by Aditya 2026-12-01 (MATH §2.4 and §1.1): scripts 13, 14 and 18 now fit with Δ = 1 and the step mask unless run with
`--overlap 0 --no-mask`. Source: `cache/13_run_default.log`, `cache/14_run_overlap1_mask_9ms.log` (script 14 was rerun on 2026-12-22, see
the last section), `cache/18_run_overlap1_mask.log`, compared with `cache/13_vertices_H_2021-11-12.pkl` and `cache/14_days.pkl` (the fit before).

**H 2021-11-12.** The default results are the overlap 1, masked runs of the section above. Script 13 run with no flags gives the
same log apart from run times, the same gains and identical vertex weights. Script 18 with the default, evoked left in / removed:
clock +0.1671 / +0.2199, 30 ms +0.2044 / +0.2584, 60 ms +0.2253 / +0.2817, 120 ms +0.2247 / +0.2831; lowest fold-to-full vertex
match 0.91 / 0.98; every fold's vertices stable (largest radius 0.974 to 0.983 / 0.989 to 0.998).

**Other days (script 14).** Held-out gain over GDAR, nats/sample, before → default. Each cell: evoked left in / removed.

| day | rank 2 | rank 3 | 16 separate fits | largest vertex radius, rank 2 / rank 3 (left in; removed) |
|---|---|---|---|---|
| 11-12 no stim | +0.1898 → +0.1957 / +0.2475 → +0.2585 | +0.2222 → +0.2242 / +0.3233 → +0.3197 | +0.2108 → +0.2186 / +0.3918 → +0.3801 | 0.968, 0.997 → 0.968, 0.981; 0.965, 0.993 → 0.964, 0.985 |
| 08-23 no stim | +0.2211 → +0.2348 / +0.2662 → +0.2788 | +0.2542 → +0.2665 / +0.3167 → +0.3316 | +0.2783 → +0.2893 / +0.3837 → +0.3909 | 0.968, 0.995 → 0.969, 0.994; 0.962, 0.999 → 0.968, 0.995 |
| 11-11 no light | +0.1930 → +0.1927 / +0.2773 → +0.2773 | +0.2338 → +0.2339 / +0.3349 → +0.3349 | +0.2096 → +0.2328 / +0.3889 → +0.4012 | 0.968, 0.976 → 0.969, 0.975; 1.000, 0.996 → 1.000, 0.993 |
| 11-11 light | +0.2418 → +0.2418 / +0.4004 → +0.4003 | +0.2867 → +0.2867 / +0.4964 → +0.4963 | +0.2917 → +0.3174 / +0.6102 → +0.6258 | 0.981, 0.991 → 0.979, 1.000; 1.025, 1.028 → 1.027, 1.001 |

- Target times dropped: 44 of 667 on 08-23 (the step mask, new), 92 of 667 on 11-11 (the light artefact windows, which contain
  the step windows, so 11-11 drops nothing new). Scored samples: 11-12 180,412 → 166,332; 08-23 221,205 → 203,429; 11-11
  unchanged (samples per bin identical). On 08-23 the mask leaves plan 1/4 with 3,512 samples, against 11,872 before. Where the
  mask is new the gains are scored on different samples, so before and after are not strictly comparable.
- The rank 2 and rank 3 gains move by 0.0003 or less on 11-11, where only the overlap changed. The 16 separate fits gain more
  there (+0.2096 → +0.2328 unlit, left in). Plan 1/4 keeps 246 samples on 11-11 unlit (228 lit), and with overlap it takes
  1,233 (1,266) weighted samples, its own plus the shares it borrows from its neighbours.
- A stable rotation exists for 14 of the 16 fits, as before. The same two have none: 11-11 lit trials, evoked removed, rank 2
  (least unstable vertex 1.027, was 1.025) and rank 3 (1.001, was 1.028). Two kept vertices have radius 1.000 to 3 decimals,
  below 1: 11-11 unlit removed rank 2 (as before) and 11-11 lit left in rank 3 (new).
- Movement-vertex timing repeats across days as before (`figures/14_days_comparison_overlap1_mask.png`). With evoked removed,
  lit trials still jump at plan 1/4 (0.83), at light onset.
- Move-minus-rest edge r with 11-12 (rest rule not approved, MATH §11.4): 0.088 / 0.454 (08-23), 0.216 / 0.207 (11-11 unlit),
  0.250 / 0.162 (11-11 lit), against 0.132 / 0.473, 0.119 / 0.153, 0.214 / 0.131 before. Still low except 08-23 removed.

**Not moved to the default:** scripts 12, 12b, 12c, 12d and 19, and the figure scripts of the decks already made. Those figure
scripts read `s13.CACHE`, which now names the default cache, so redrawing them would show the default fit.

Figures: `figures/14_days_comparison_overlap1_mask.png`, `figures/14_vertices_*_r2_overlap1_mask.png`.

## Model B, check 3: w and μ chosen inside the training trials (`22_binless_check3.py`), 2026-12-10

Synthetic data only (MATH §15.10, approved 2026-12-10; checks 1, 2 and 4 are in MATH §15.9). Source: `out/22_check3.log`
(run, then `--summary`), figure `out/22_check3.png`. Four sets of 320 simulated trials on the 11-12 event times: 1, one operator
with kicks; 2, one switch per trial, no kicks; 3a, a random switch with kicks; 3b, a switch at go with kicks. Each $(w, \mu)$ of 15
fitted on folds 2 to 4 and scored on fold 1; the best pair whose vertices are all stable refitted on folds 1 to 4 and scored on
fold 0. Fold 0 gain over GDAR, nats/sample (SE over 65 test trials, 34,301 targets):

| set | chosen $(w, \mu)$ | truth | fixed + kicks | B with kicks | B less fixed + kicks | truth less B |
|---|---|---|---|---|---|---|
| 1 | 40, 1 | +0.5238 (0.0058) | +0.5203 (0.0058) | +0.5191 (0.0058) | −0.0012 (0.0002) | +0.0048 (0.0004) |
| 2 | 40, 0.1 | +0.2045 (0.0045) | −0.0006 (0.0002) | +0.1628 (0.0038) | +0.1634 (0.0037) | +0.0416 (0.0015) |
| 3a | 20, 0.1 | +0.9002 (0.0082) | +0.6779 (0.0068) | +0.8541 (0.0077) | +0.1762 (0.0034) | +0.0461 (0.0013) |
| 3b | 40, 0.1 | +0.8515 (0.0073) | +0.6392 (0.0070) | +0.8064 (0.0072) | +0.1672 (0.0030) | +0.0451 (0.0012) |

- Sets 1 and 2 chose the pairs that were best on fold 0 in hindsight (§15.9); the refits give script 21's scores exactly.
- The stability rule changed no choice: in every set the best of the 15 pairs had all vertices stable. 16 of 60 inner fits had a
  vertex radius of 1 or more, all at μ ≤ 0.001. No training window of the four refits has radius 1 or more.
- The chosen w is the grid's largest (40) in sets 1, 2 and 3b, and ℓ_val increases with w at the chosen μ there.
- Set 3b: the kick error is 4.04 against 0.78 from noise alone, 3.29 of it in the go kick (noise alone 0.26 per event). Sets 1,
  2 and 3a: 0.67, 0.74, 0.86.
- B without kicks (sets 3a, 3b) is 0.6655 (0.0076) and 0.6350 (0.0069) below B with kicks.

Full numbers and caveats: MATH §15.10, Results. Explainer: `docs/explainers/check3.md`.

## Model B on H 2021-11-12, w and μ chosen inside each test fold's training folds (`24_binless_ios.py`), 2026-12-11

Recordings (MATH §15.11, approved 2026-12-11). Source: `out/24_ios.log`, figure `out/24_ios.png`. 320 trials, evoked left in,
kicks at go and touch (target-onset kicks have no data under the step mask). For each test fold, the 20 pairs $(w, \mu)$ in
$\lbrace 10, 20, 40, 80 \rbrace \times \lbrace 0, 10^{-3}, 10^{-2}, 10^{-1}, 1 \rbrace$ fitted on three folds and scored on the
next; the best pair whose vertices are all stable refitted on the four training folds and scored on the test fold. Gain over GDAR,
nats/sample, pooled over the five test folds (140,412 targets of 320 trials, SE over trials, differences paired):

| row | gain over GDAR | per test fold |
|---|---|---|
| clock | +0.1669 (0.0101) | +0.1770 +0.1838 +0.1479 +0.1422 +0.1835 |
| two-stage, chosen w | +0.2265 (0.0107) | +0.1972 +0.2261 +0.2130 +0.2508 +0.2470 |
| fixed + kicks, L = 3 | −0.0004 (0.0001) | −0.0005 −0.0006 −0.0005 −0.0003 −0.0002 |
| B without kicks | +0.2897 (0.0168) | +0.2684 +0.2989 +0.2704 +0.3075 +0.3038 |
| B with kicks, L = 3 | +0.2893 (0.0168) | +0.2680 +0.2984 +0.2698 +0.3073 +0.3036 |
| B with kicks less fixed + kicks, L = 3 (primary) | +0.2897 (0.0168) | +0.2685 +0.2991 +0.2704 +0.3075 +0.3038 |
| B with kicks less two-stage, chosen w | +0.0628 (0.0070) | +0.0708 +0.0724 +0.0569 +0.0565 +0.0566 |

- Chosen: μ = 0.01 in all five folds; w = 40 in four, w = 20 in fold 1. None at the grid's edge.
- The stability rule changed the choice in folds 3 and 4, from (20, 0.01) (largest vertex radius 1.004 and 1.007) to (40, 0.01).
  48 of 100 choice fits have a vertex radius of 1 or more, all at μ ≤ 0.01. The refits' vertices are 0.965 to 0.994, and no
  training window has radius 1 or more.
- Kicks add nothing on held-out trials: B with kicks less B without −0.0004 (0.0001); their fitted sizes are close to the noise
  level at L = 3 and 10.
- By phase (hold, plan, move, post), B with kicks gains +0.236, +0.195, +0.368, +0.310 over GDAR.
- Test-trial weights: after go one vertex's weight increases and stays the largest until touch; after touch a second one increases.
- Not yet evidence of a changing network: the null (check 5, MATH §15.7) is needed for that and is not approved. (The null was
  rewritten as MATH §15.12, approved and run on 2026-12-14: next section.)

Full numbers and caveats: MATH §15.11, Results. Explainer: `docs/explainers/b-ios-1112.md`.

## Model B on the §15.12 null of H 2021-11-12 (`25_null_scaled.py`, `24_binless_ios.py --null`), 2026-12-14

MATH §15.12, approved 2026-12-14. Source: `out/24_ios_null.log` next to `out/24_ios.log`, figure `out/24_ios_null.png`; the
weights' numbers from `scripts/make_deck_figures_b.py`. The null: for each of the 320 trials, one fixed network (script 20's GDAR
fit, spectral radius 0.9271) driven by noise, plus that trial's evoked wave after target onset, go and touch, each event's wave
scaled by a size fitted to the recorded trial by least squares. Model B fitted to it exactly as to the recordings: same folds,
grid, choice rule, refits and scoring. Gain over GDAR, nats/sample, pooled over the five test folds (140,412 targets of 320 trials,
SE over trials, differences paired):

| row | null | recordings |
|---|---|---|
| clock | +0.0296 (0.0032) | +0.1669 (0.0101) |
| two-stage, chosen w | +0.0612 (0.0036) | +0.2265 (0.0107) |
| B with kicks, L = 3 | +0.0862 (0.0067) | +0.2893 (0.0168) |
| B with kicks less fixed + kicks, L = 3 (primary) | +0.0861 (0.0067) | +0.2897 (0.0168) |
| B with kicks less two-stage, chosen w | +0.0249 (0.0033) | +0.0628 (0.0070) |

- Primary: recordings less null +0.2037 (0.0181), 11.26 SE. Per test fold, null +0.0729 to +0.1095, recordings +0.2685 to
  +0.3075. A fixed network with an evoked wave whose size changes from trial to trial gives B part of its gain, not most of it.
- Weights: on the recordings the vertex with the most weight from 0 to 300 ms after go holds a mean 0.64 to 0.69 of it; on the null
  0.31 to 0.36 (the rule picks the largest of four curves, so both are biased upward; equal weights are 0.25). On the null no
  vertex takes most of the weight after go. In fold 0 the picked vertex rises from 0.23 at go to 0.45 at +189 ms; in folds 1 to 4
  its window mean is below its value at go.
- The clock, two-stage and B rows gain less on the null; the fixed network with kicks gains about nothing on either run (L = 3:
  null +0.0001 (0.0001), recordings −0.0004 (0.0001)).
- The choice on the null: w = 80, μ = 0.01 in four folds (the grid's largest w) and (40, 0.1) in fold 0; the stability rule never
  bound. Kicks add nothing on the null either (+0.0001 (0.0001)).
- What is left (+0.204) may come from a network that changes, or from what the null lacks: changes in the wave's timing or shape,
  channel-specific sizes, noise that changes within a trial, slow drift. This test can't tell them apart.
- The run stopped once, out of memory, after 108 of 120 fits, and was resumed from its saved fits (L-2026-12-14-e).

Full numbers and caveats: MATH §15.12, Results. Explainer: `docs/explainers/null-1112.md`.

## Evoked kernels with one value per 3 ms sample: the three checks (`13 --null-nowave`, `12b`, `32`), 2026-12-21 and 22

Aditya approved one kernel value per 3 ms sample in place of 9 ms bins (MATH §3, L-2026-12-21-a). The block set three checks
before any rerun; checks 1 and 2 have limits. The 9 ms runs are kept as `cache/*_9ms.*` and `out/*_9ms.*`.

| | evoked left in | removed, 9 ms bins | removed, 3 ms |
|---|---|---|---|
| fixed network, no wave: rank 2 / rank 3 gain (fold SE) | −0.0029 (0.0001) / −0.0058 (0.0003) | +0.0205 (0.0003) / +0.0207 (0.0004) | −0.0024 (0.0002) / −0.0058 (0.0002) |
| 11-12, GDAR's held-out log-likelihood, $K = 16$ (nats per sample) | −41.639 | −45.642 | −42.165 |
| 11-12, TP rank 2 gain, $K = 16$, four phases | +0.1379 | +0.2177 | +0.1390 |
| the same in hold / plan / move / post | +0.244 / +0.011 / +0.184 / +0.115 | +0.597 / +0.023 / +0.144 / +0.130 | +0.261 / −0.004 / +0.193 / +0.111 |

- Check 1 passed (limit: below +0.005). On a network that never changes, the removal no longer gives TP-GDAR a gain. Only the
  bin width differs between the two removed runs, so the +0.02 of 2026-11-23 came from the 9 ms steps.
- Check 2 passed (limit: within 1 of −41.639; the difference is −0.526, from script 32).
- At $K = 16$ the removed variant's TP gain is close to the left-in one, overall and in each phase. The extra hold gain of the
  9 ms removal is gone.
- At $K = 24$ and 32 the removal still differs from leaving the response in. GDAR's log-likelihood is −41.007 and −40.830
  against −39.459 and −38.652, and TP rank 2's hold gain is +0.572 and +0.856 against +0.215 and +0.224 (9 ms bins: +0.646 and
  +0.701). Not explained. The paper uses $K = 16$ only.
- Check 3 (`32_evoked_steps.py`, 2026-12-22, L-2026-12-22-a): the two waves have the same size, but GDAR (fitted with the
  response left in, $K = 16$) predicts them differently. Its one-step error on the wave alone, RMS in hold / plan / move / post:

  | | hold | plan | move | post |
  |---|---|---|---|---|
  | wave, 9 ms bins (µV) | 4.23 | 12.52 | 7.89 | 9.52 |
  | wave, 3 ms (µV) | 0.86 | 2.55 | 1.23 | 1.81 |
  | trial average of the recordings (µV) | 0.61 | 1.39 | 0.90 | 1.06 |
  | recordings (µV) | 4.84 | 5.02 | 4.55 | 4.86 |

  In plan, move and post GDAR predicts the 9 ms wave alone worse than the recordings. The 9 ms wave's extra power lies on either
  side of 111 Hz (1/9 ms). The 3 ms wave's error is above the trial average's in every phase; not explained. Both waves change
  most at +13 and +913 ms, the `noart` jumps (MATH §1.1). Figure: `out/32_evoked_steps.png`.
- 08-23 and 11-11 were refitted with 3 ms kernels on 2026-12-22 (the last section). Every other evoked-removed number in this file,
  and both nulls, still come from 9 ms bins.

Sources: `cache/13_run_nullnowave.log` and `cache/13_run_nullnowave_9ms.log` (rows 1); `cache/12b_run.log` and
`cache/12b_run_9ms.log`, the order runs (rows 2 to 4); `out/32_evoked_steps.log`, parts 1 to 5 (check 3 and the verdicts).

## Bad-trial rule: the trials it drops (`34`, the loaders of `12` and `14`), 2026-12-22

A trial is dropped from every fit and score when one channel's match to its graph neighbours is more than 4 spreads below that
channel's own median over the run (MATH §1.1, approved by Aditya 2026-12-22, L-2026-12-22-c). 08-23 and 11-11 were refitted with it
the same day (the next section). Every other number in this file on these runs is from all trials.

| run | trials | dropped (trial numbers) | lowest match on channel | left |
|---|---|---|---|---|
| 11-12 | 320 | 9 (13, 17, 23, 28, 33, 34, 38, 40, 41) | 24 in 8 trials, 21 in 1 | 311 |
| 08-23 | 404 | 1 (452) | 2 | 403 |
| 11-11, unlit | 303 | 1 (478) | 25 | 302 |
| 11-11, lit | 307 | 0 | | 307 |

- All 9 trials on 11-12 are among the 13 that the review found on channel 24 (`docs/REVIEW_2026-12-19.md`, finding 1). The rule
  keeps the other four, 26, 35, 37 and 39.
- Clean normal data would give 1.46 channel-trials below the cut in the four runs (SE 0.03, simulated), so one or two of the 11
  dropped trials may be clean.
- The loaders of scripts 12 and 14 return exactly the other 1,323 trials, with unchanged data and event times.

Source: `out/34_bad_trials.log`.

## Rerun with 3 ms evoked kernels and the bad-trial rule: 08-23 and 11-11 (`14`, `36`), 2026-12-22

Script 14 was rerun with the two changes Aditya approved: 3 ms evoked kernels (MATH §3) and the bad-trial rule (MATH §1.1). 11-12 has
not been refitted, so nothing here is compared with it. Held-out gain over GDAR, nats per sample (fold SE), old → new:

| run (trials) | evoked | rank 2 | rank 3 | 16 separate |
|---|---|---|---|---|
| 08-23 (404 → 403) | left in | +0.2348 (0.0033) → +0.2346 (0.0028) | +0.2665 (0.0023) → +0.2663 (0.0025) | +0.2893 (0.0034) → +0.2883 (0.0026) |
| | removed | +0.2788 (0.0030) → +0.2356 (0.0037) | +0.3316 (0.0038) → +0.2839 (0.0044) | +0.3909 (0.0042) → +0.3234 (0.0040) |
| 11-11 unlit (303 → 302) | left in | +0.1927 (0.0064) → +0.1916 (0.0068) | +0.2339 (0.0064) → +0.2322 (0.0075) | +0.2328 (0.0065) → +0.2323 (0.0083) |
| | removed | +0.2773 (0.0074) → +0.1935 (0.0067) | +0.3349 (0.0090) → +0.2468 (0.0079) | +0.4012 (0.0075) → +0.2803 (0.0117) |
| 11-11 lit (307) | left in | +0.2418 (0.0099), same | +0.2867 (0.0103), same | +0.3174 (0.0117), same |
| | removed | +0.4003 (0.0098) → +0.2604 (0.0116) | +0.4963 (0.0124) → +0.3219 (0.0125) | +0.6258 (0.0158) → +0.3688 (0.0150) |

- With the evoked response left in, no gain changes by more than 0.0017. On 11-11 lit no trial is dropped, and every fold and bin is
  identical, so nothing else in these fits has changed since 2026-12-01.
- With it removed, the gains are lower by 0.0431 to 0.1399 at rank 2, 0.0477 to 0.1744 at rank 3 and 0.0675 to 0.2571 for the
  separate fits. On 11-11 lit the kernels are the only change; on the other two runs one trial was also dropped. TP-GDAR still gains
  over GDAR in every fit.
- Removing the response raised the rank 3 gain by 0.0650 to 0.2096 before and raises it by 0.0146 to 0.0352 now (rank 2: 0.0440 to
  0.1585 before, 0.0010 to 0.0186 now). So most of that extra gain came with the 9 ms kernels. This agrees with checks 1 and 3 above:
  the wave they subtract moves in 9 ms steps, which one fixed network cannot predict.
- 11-11 unlit, left in: rank 3 no longer scores above the 16 separate fits (+0.0011 above before, 0.0001 below now).
- All 12 fits now have a rotation whose vertices are all stable. Before, the two lit fits with the response removed had none (least
  unstable vertex 1.027 at rank 2 and 1.001 at rank 3).
- At rank 2 with the response removed, the three vertices are now nearest a hold, a move and a post bin on all three runs, as with it
  left in. Before, one vertex on each 11-11 run was nearest a plan bin.
- Not done: the edge maps against 11-12 and the comparison figures (`14 --plot`), which wait for 11-12's refit.

Source: `out/36_rerun_compare.log`, from the fits in `cache/14_days_overlap1_mask_9ms.pkl` (old) and `cache/14_days_overlap1_mask.pkl`
(new); the runs' own logs are `cache/14_run_overlap1_mask_9ms.log` and `cache/14_run_overlap1_mask.log`.
