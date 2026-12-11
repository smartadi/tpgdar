# Check 3: model B's window and spread penalty chosen inside the training trials

Built from the repo at commit e343f39 (the fit and the choice) and the commit that adds this file (five report-only summary
lines and the write-up). Issue smartadi/research-hub#75. Log entries: L-2026-12-07-c (write-up), L-2026-12-10-a (code),
L-2026-12-10-b (results). Math: `docs/MATH.md` §15.3 (model B), §15.9 (checks 1, 2, 4), §15.10 (check 3 and its results).
Everything here is synthetic data. Nothing here says anything about the recordings yet.

## Finding

**Asked.** Aditya approved check 3 on 2026-12-10 ("Approve"), to the gate block "choose model B's window w and spread penalty μ
inside the training trials, only among settings whose 4 vertices are all stable, and test that choice on four synthetic sets".

**Found** (fold 0, gain over GDAR in nats per sample, SE over the 65 test trials):

| set | truth | chosen $(w, \mu)$ | B with kicks | B less the fixed network with kicks | truth less B |
|---|---|---|---|---|---|
| 1 | one operator, kicks | 40, 1 | +0.5191 (0.0058) | −0.0012 (0.0002) | +0.0048 (0.0004) |
| 2 | one switch per trial, no kicks | 40, 0.1 | +0.1628 (0.0038) | +0.1634 (0.0037) | +0.0416 (0.0015) |
| 3a | random switch, kicks | 20, 0.1 | +0.8541 (0.0077) | +0.1762 (0.0034) | +0.0461 (0.0013) |
| 3b | switch at go, kicks | 40, 0.1 | +0.8064 (0.0072) | +0.1672 (0.0030) | +0.0451 (0.0012) |

- Sets 1 and 2 chose the pairs that were best on the test trials in hindsight in §15.9. The refits reproduce script 21's
  scores exactly.
- The stability rule changed no choice. 16 of the 60 inner fits had a vertex with spectral radius 1 or more, all at
  $\mu \le 10^{-3}$, and in every set the best of the 15 pairs had all vertices stable. No training window of the four refits
  has an operator with radius 1 or more.
- With a switch and kicks (3a, 3b), B with kicks beats the fixed network with kicks and finds the switch within a window on every
  training trial. B without kicks is 0.6655 (0.0076) and 0.6350 (0.0069) below B with kicks.
- The chosen $w$ is the grid's largest (40) in sets 1, 2 and 3b, and the validation score increases with $w$ there.
- In set 3b, where the switch and the go kick start together, the kick error is 4.04 against 0.78 from noise alone, and 3.29 of
  it is the go kick's.

**Not verified.**
- Whether 3a's and 3b's choices were the best in hindsight: no other pair was refitted on folds 1 to 4 there.
- What the stability rule does when an unstable pair scores best: it never happened here.
- Whether a $w$ above 40 (or a $\mu$ above 1 in set 1) would have been chosen: the grid stops there.
- Where B's 0.0416 to 0.0461 gap to the truth in the switching sets comes from, and which way the set 3b go kick error points.
- Whether more sweeps would change anything. 30 of 66 fits stopped at the 200-sweep cap, set 2's runner-up among them. The
  chosen fits and the refits did not.

## Method

**1. The data.** Each set is 320 trials of 667 samples (3 ms), simulated on the event times of H 2021-11-12 (target, go,
touch), 22 channels, $K = 16$ lags, 2,000 burn-in samples, each trial mean-centred. The truth is model B itself:

```math
x_i(k+1) = \sum_v \lambda_{i,\omega(k),v}\thinspace \Theta_v\thinspace z_i(k) + \kappa_i(k) + e_i(k), \qquad e_i(k) \sim \mathcal{N}(0, \Sigma),
```

with $x_i(k)$ the 22 channels on trial $i$ at sample $k$, $z_i(k)$ the last 16 samples stacked, $\Theta_v$ an operator, $\lambda$
convex weights that select it, and $\kappa_i(k) = \sum_q \sum_{\ell<L} b_{q,\ell}\thinspace \mathbb{1}[k = k_{iq} + \ell]$ the kicks
of event $q$ for $L = 3$ samples after it. Set 1 has one operator and kicks; set 2 has two operators (hold 2/4, then move 2/4)
switching once per trial and no kicks; sets 3a and 3b have set 2's operators and kicks $b_{q,\ell} \sim \mathcal{N}(0, 4\Sigma)$,
with the switch drawn at random (3a) or at go (3b). Code: script 21's
[`simulate`](https://github.com/smartadi/tpgdar/blob/e343f39/scripts/21_binless_synthetic.py#L84), called from
[`prepare`](https://github.com/smartadi/tpgdar/blob/e343f39/scripts/22_binless_check3.py#L183).

**2. The split.** Script 18's five folds of the 320 trials. Fold 0 (65 trials) is the test set and is not touched until the
end. Inside the other four, folds 2 to 4 fit (106,871 targets) and fold 1 validates (34,170 targets). Every input of an inner fit
(start vertices, the fixed network with kicks, the fit's $\hat\Sigma$, the scoring $\Sigma_{\mathrm s}$) comes from folds 2 to 4
alone: [`FIT_FOLDS`](https://github.com/smartadi/tpgdar/blob/e343f39/scripts/22_binless_check3.py#L75),
[`start_vertices`](https://github.com/smartadi/tpgdar/blob/e343f39/scripts/22_binless_check3.py#L103),
[`fixed_inputs`](https://github.com/smartadi/tpgdar/blob/e343f39/scripts/22_binless_check3.py#L117).

**3. One fit of B per pair.** For each of the 15 pairs $(w, \mu) \in \lbrace 10, 20, 40\rbrace \times \lbrace 0, 10^{-3}, 10^{-2}, 10^{-1}, 1\rbrace$,
B with $V = 4$ vertices and $L = 3$ is fitted on folds 2 to 4 by minimising

```math
J_B = \sum_{i,k} \Big\lVert x_i(k+1) - \kappa_i(k) - \sum_v \lambda_{i,\omega(k),v}\thinspace \Theta_v\thinspace z_i(k) \Big\rVert^2_{\hat\Sigma^{-1}} + \mu\thinspace n_{\mathrm{tr}} \sum_v \lVert \psi_v - \bar\psi \rVert^2_{\bar H}.
```

$w$ is how many targets share one weight vector, so it sets how fast the network may change. $\mu$ pulls the vertices
$\psi_v$ toward their mean, so it sets how far apart they may sit. The fit takes exact block steps in $\lambda$, $\Psi$ and $b$, so
$J_B$ cannot rise; it stops when $J_B$ changes by less than $10^{-7}$ of itself, or after 200 sweeps.
Code: [`job`](https://github.com/smartadi/tpgdar/blob/e343f39/scripts/22_binless_check3.py#L265) calls
[`fit_binless`](https://github.com/smartadi/tpgdar/blob/e343f39/gdar_tp/binless.py#L349).

**4. The validation score.** Each fit is scored on fold 1 with causal weights, found from the $w$ targets before each target
only, so the score never uses what comes after:

```math
\ell_{\mathrm{val}}(w, \mu) = \frac{1}{\lvert \mathcal{V}\rvert} \sum_{(i,k) \in \mathcal{V}} \log \mathcal{N}\Big(x_i(k+1) - \hat\kappa_i(k) - \sum_v \hat\lambda^{\mathrm c}_{ikv}\thinspace \Theta(\hat\psi_v)\thinspace z_i(k);\ 0,\ \Sigma_{\mathrm s}\Big),
```

$\mathcal{V}$ being fold 1's targets with at least 40 targets before them, the same for every pair. It is reported less the
inner GDAR's score on the same targets, which shifts every pair equally. Code:
[`heldout_vertices`](https://github.com/smartadi/tpgdar/blob/e343f39/scripts/22_binless_check3.py#L140) and
[`causal_weights`](https://github.com/smartadi/tpgdar/blob/e343f39/gdar_tp/binless.py#L190).

**5. The rule.** The pair with the best $\ell_{\mathrm{val}}$ among those whose 4 vertices all have spectral radius below 1:

```math
(\hat w, \hat\mu) = \arg\max_{(w,\mu):\ \max_v \rho(\Theta(\hat\psi_v)) < 1} \ell_{\mathrm{val}}(w, \mu).
```

$\rho$ is the largest eigenvalue modulus of a vertex's companion matrix. A radius below 1 means the vertex alone does not blow
up. If no pair qualified, the least unstable would be taken and flagged (never needed here). Code:
[`choose`](https://github.com/smartadi/tpgdar/blob/e343f39/scripts/22_binless_check3.py#L380),
[`spectral_radius`](https://github.com/smartadi/tpgdar/blob/e343f39/gdar_tp/sym_tp.py#L312).

**6. The test.** B is refitted at $(\hat w, \hat\mu)$ on folds 1 to 4 and scored on fold 0 next to the truth, GDAR, the fixed
network with kicks and the start vertices, and (3a, 3b) B without kicks. Each gain is a mean over the 34,301 test targets, and
its SE is over the 65 test trials. A difference between two rows is paired over the same trials:
[`gain_rows`](https://github.com/smartadi/tpgdar/blob/e343f39/scripts/22_binless_check3.py#L350).

**7. Diagnostics on the refit** (as script 21's): the spectral radius of every training window's operator
$\sum_v \lambda_{i\omega v}\Theta(\hat\psi_v)$, since a mix of stable vertices can still be unstable; the switch read off the
weights; and the kick error $\sum_{q,\ell} (\hat b_{q,\ell} - b_{q,\ell})^\top \Sigma^{-1} (\hat b_{q,\ell} - b_{q,\ell})$ against
what noise alone gives, $\sum_c N / n_c$ ($n_c$ the targets carrying kick column $c$), in
[`job`](https://github.com/smartadi/tpgdar/blob/e343f39/scripts/22_binless_check3.py#L287). The split of that error by event,
and the other report-only lines, are `kick_by_event` and `inner_rows` in `scripts/22_binless_check3.py` at the commit that adds
this file.

## Data flow

1. Lab data, read only: the H 2021-11-12 segments (`iosreach/cache/segs/H_2021-11-12.npz`), for event times, folds and bin
   labels, through script 12's [`load`](https://github.com/smartadi/tpgdar/blob/e343f39/scripts/12_tp_vs_gdar_ios.py#L97).
   No recorded voltage enters a fit.
2. Script 21's saved synthetic data, `cache/21_binless_check{1,2}.npz`, for sets 1 and 2, and its saved fits for the
   comparison.
3. `prepare` simulates sets 3a and 3b (seeds 3 and 4) and fits each set's inputs on both splits, giving
   `out/22_check3_set{1,2,3a,3b}.npz`.
4. `job` runs the 60 inner fits and 6 refits through `gdar_tp/binless.py` (`fit_binless`, `causal_weights`), in 4 processes,
   saving each into `out/22_check3.pkl`.
5. `choose` picks the pair per set; `summarize` writes `out/22_check3.log`; `plot` writes `out/22_check3.png`.

## Decisions

From L-2026-12-10-a:
- check 3 as written in MATH §15.10 · Aditya · approved ("Approve", 2026-12-10) · approved
- sets 1 and 2: the outer refit is rerun at the chosen pair, not read, because script 21 did not save its vertices; the rerun's
  fold 0 score is compared with script 21's (66 fits, not 64) · Claude · changed from the approved write-up (same fit, two more
  runs) · done
- reported ℓ_val is shown less the inner GDAR's score on the same targets; the choice is unchanged · Claude · scope · done
- window radii: exact eigenvalues of each training window's companion matrix, chosen B with kicks only · Claude · scope · done
- draw order in sets 3a and 3b: kicks, then switch samples (3a), then noise · Claude · scope · done
- outputs to `out/` (hub-research.md, 2026-12-10), not `cache/` · Claude · scope · done
- picture card made after the gate block, since the card rule arrived between the block and the approval · Claude · scope · done

From L-2026-12-10-b:
- report-only lines added to the summary after the run, computed from the saved fits; no fit, score or choice changed · Claude ·
  scope · done
- the `--summary` rerun appends to `out/22_check3.log` below the run's own summary, so the log keeps both · Claude · scope · done
- RESULTS.md gets a short check 3 section pointing to MATH §15.10 (§15.9's checks were written up in MATH only) · Claude · scope ·
  done
- explainer as `docs/explainers/check3.md`, with code links at e343f39, where the fit and the choice are unchanged · Claude ·
  scope · done
- widen the grid (w above 40, μ above 1) before the recordings, or keep it · Aditya · a change to approved math, through the
  gate · open
- B on 11-12 with script 18's folds and this choice (§15.8 item 6) · Aditya · not approved · open

## Open threads

**State** (L-2026-12-10-b): check 3 done on synthetic data and written up. The approved choice and stability rule ran as written;
the rule never bound. Open: the grid's edge in w, and the go kick in set 3b.

**Resume:** `.venv\Scripts\python scripts/22_binless_check3.py --summary` redoes the tables and `--plot` the figure from
`out/22_check3.pkl`. `out/` is not committed, so on another PC that means the full run (no flag, about 5.5 h). Next: Aditya's
decisions on the grid and on B on the recordings, through the gate.

## Figures

`out/22_check3.png` (not committed; `--plot` redraws it). From the script's Outputs list: top row, per set, $\ell_{\mathrm{val}}$
less the inner GDAR's for the 15 pairs, pairs with an unstable vertex crossed, the chosen pair boxed; bottom row, the fold 0
gains over GDAR of the truth, the fixed network with kicks, the start at the chosen $w$, the chosen B, and script 21's best in
hindsight (sets 1, 2) or B without kicks (sets 3a, 3b).

The picture card of the method, `docs/method-cards/L-2026-12-10-a.png`, is committed.

## Self-checks

- Every number in Finding is in L-2026-12-10-b, and every one comes from `out/22_check3.log`.
- Every decision above is copied from L-2026-12-10-a or L-2026-12-10-b.
- Every link in Method and Data flow points at the named function at e343f39.
