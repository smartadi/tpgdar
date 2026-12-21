# Nine methods in the TP-GDAR paper that need your approval

2026-12-19, log L-2026-12-19-c. These are the nine methods the draft marks "method not yet approved". The code already uses all nine.

**Answered 2026-12-21: "Approve"** (L-2026-12-21-a). All nine are approved: eight as they are, number 3 with $\Delta = 3$ ms, and
number 9 on the two vertices the example uses (the review of 2026-12-19, finding 3, put that form in the question). The paper's
marks are removed, and the 3 ms checks come before any rerun.

**Eight can stay as they are. Number 3, removing the evoked response, has a problem and should change first.** Approving the eight changes no number in the paper. Changing number 3 means rerunning the "evoked removed" rows and both null tests. The main gains keep the evoked response in, so they don't use number 3. The two null tests that back them do.

| # | Method | Recommendation |
|---|---|---|
| 1 | Preprocessing of the recordings | approve |
| 2 | 16 time-warped bins | approve |
| 3 | Removing the evoked response | **change first** |
| 4 | GDAR and how it is fitted | approve |
| 5 | The joint fit of TP-GDAR | approve |
| 6 | Scoring on held-out trials | approve |
| 7 | 16 lags (48 ms) | approve |
| 8 | The rest vertex, for edge maps | approve |
| 9 | Control by LMI, on the 9-node example | approve |

"Approve" accepts every row. Or name the numbers you want to change. Any other change comes back to you as a decision block before code is written.

Used throughout: $x(k)$ is the voltage of the $N$ channels at sample $k$, in µV, one sample every 3 ms. A *gain* is how much better a model predicts held-out samples than GDAR does, in nats per sample (log-likelihood, summed over channels). Numbers in parentheses are standard errors over the 5 test folds unless stated. "11-12" is session H 2021-11-12, with 320 trials.

---

## 1. Preprocessing of the recordings

*MATH §1.1, paper IV-B*

**What the code does.** It drops channel 29 (site B14) and trials with a movement time of 3,000 ms or more. It low-pass filters and keeps every third sample, 1,000 to 333 per second (`scipy.signal.decimate`, an order 8 Chebyshev filter run forward and backward). It subtracts each channel's mean over the trial, with $T$ the number of samples in the trial:

```math
x_i(k) \leftarrow x_i(k) - \frac{1}{T}\sum_{k'=1}^{T} x_i(k')
```

Nothing is rescaled.

**In plain words.** Remove one broken channel and the very slow trials, thin out the samples, and center every trial at zero.

**Evidence.** B14 has "broadband noise and a flat high-gamma response" (yazdanlab iosreach log, 2026-10-15). The rules drop 1 of 321 trials on 11-12, 2 of 406 on 08-23 and 6 of 616 on 11-11.

**Alternatives.**
- Scale each channel by its SD. A symmetric GDAR would then no longer be symmetric, so this changes the model.
- Filter forward only. No later samples are used, but each frequency is delayed by a different amount.
- Stay at 1,000 samples per second. Looking back 48 ms would then take 48 lags.

**Weak point.** The filter also looks ahead. Of a kept sample's squared filter weight, 0.355 lies on raw samples after it. 99% of the weight lies within 15 ms either side. Both models get the same samples, so comparing them is fair. But "one step ahead" is not a forecast from the past alone, and the paper now says so.

**Recommendation: approve.**

---

## 2. 16 time-warped bins

*MATH §2.3, paper IV-D*

**What the code does.** Each trial has four phases: hold (the 400 ms before target onset), plan (target onset to go), move (go to touch) and post (touch to 500 ms later, up to 1,400 ms after target onset). Each phase is cut into four equal parts. A sample at time $t$ in phase $q = 0, 1, 2, 3$, which runs from $a_q$ to $b_q$, falls in bin $g$:

```math
g = \left\lfloor 4q + 4\thinspace \frac{t - a_q}{b_q - a_q} \right\rfloor
```

**In plain words.** "Halfway through the movement" is the same bin on a fast trial and on a slow one.

**Evidence.** On 11-12, go comes 269 to 568 ms after target onset and touch 658 to 1,214 ms after it (5th to 95th percentile). On a plain clock one bin would mix planning and moving.

**Alternatives.** Rank 3 gain on 11-12 with the evoked response left in. Each choice of bins covers different samples, so the numbers compare only roughly.
- 4 phases, one operator each: +0.167
- 12 bins of 100 ms around go: +0.137
- 16 warped bins: +0.222 (current)
- No bins at all. That is model B, which is in the paper too.

**Weak point.** The post phase is cut short on 69 of the 320 trials, where touch comes late, and 32 trials have no sample in the last bin. Four parts per phase was set by hand. I found no run with another number.

**Recommendation: approve.**

---

## 3. Removing the evoked response: change first

*MATH §3, paper IV-F*

**What the code does.** It fits the average response to target onset, go and touch, and subtracts it from every trial:

```math
X_{\mathrm{removed}} = X - Z\hat\beta, \qquad \hat\beta = (Z^\top Z + \lambda d I)^{-1} Z^\top X
```

$X$ holds the samples of all trials, one row per sample and one column per channel. $\hat\beta$ holds the responses and is fitted on the training trials. A sample at time $t$ gets a 1 in $Z$ for each event $e$ (target onset, go, touch), in the column of its reach direction and of

```math
b = \left\lfloor \frac{t - t_e - \mathrm{lo}_e}{\Delta} \right\rfloor, \qquad \Delta = 9\ \text{ms}
```

$t_e$ is the time of the event. $\mathrm{lo}_e$ is where its window starts. The windows are −500 to 1,500 ms around target onset, −300 to 800 around go and −400 to 600 around touch. $\lambda = 0.01$ is the ridge, and $d$ is the median positive diagonal entry of $Z^\top Z$.

**In plain words.** Every event has an average response with one value per 9 ms. We add up a trial's three responses and subtract them.

**The problem.** We have a sample every 3 ms, so three samples in a row get the same value and then the value jumps. The subtracted wave is a staircase. You can see it in the teal trace of [the card for the second null test](method-cards/L-2026-12-14-a.png), section 2. GDAR predicts one sample ahead, and it can't predict a jump from the samples before it. You approved masking the steps in `noart` on 2026-11-23 for the same reason. The removal puts new steps all along the trial.

**Evidence, from runs already logged on 11-12.**

| | evoked left in | evoked removed |
|---|---|---|
| GDAR's held-out log-likelihood, nats per sample (higher is better) | −41.639 | −45.642 |
| Rank 3 gain on simulated data with a fixed network and no evoked response | −0.0058 (0.0003) | +0.0207 (0.0004) |
| Rank 3 gain on the recordings, in hold | +0.165 | +0.436 |
| The same, in plan | +0.067 | +0.081 |
| The same, in move | +0.213 | +0.208 |
| The same, in post | +0.207 | +0.200 |

- Row 1: taking out a wave that repeats should not make the data harder to predict. Here it does, by about 4 nats per sample. TP-GDAR's gains in Table III are 0.2 to 0.5.
- Row 2: the simulated data hold no change and no wave. The removal alone makes TP-GDAR look better than GDAR.
- Rows 3 to 6: almost all of the extra gain after the removal is in hold. Hold comes before the target appears, so the removal should hardly matter there. (These come from the single-trial script, which scores with GDAR's covariance, so they are not Table III's numbers.)

I think the staircase causes all three. That is not tested yet.

**Proposed.** Set $\Delta = 3$ ms, one value per sample. Everything else stays. A response then has as many values as the recording has samples, so the subtracted wave has no steps inside its windows. The values per reach direction go from 455 to 1,365.

**Why this one.** With one value per sample, a response is a weighted sum of trials shifted in time, except near the ends of its window. If one fixed network made the trials, such a sum follows the same network. Subtracting it then changes the noise and not the network. A staircase does not follow the network.

**First checks, about 10 minutes to run.** If one of the first two fails, I stop and tell you before any other rerun.
1. On the simulated data with no wave, the rank 3 gain after the removal must be below +0.005. It is +0.0207 now.
2. GDAR's held-out log-likelihood after the removal must come back to within 1 of −41.639. It is −45.642 now. A small loss is expected, because the estimated wave is noisy.
3. A figure of the old and the new wave, with GDAR's one-step error on each.

The two limits, +0.005 and 1, are my choice.

**Then the reruns.** The "removed" rows on all three sessions, the single-trial numbers with the response removed, the first null test (roughly an hour together), and the second null test with model B (about 7.5 hours, what its run on the recordings took). Both null tests are affected, because their fixed network was fitted to data with the staircase and their wave is the staircase. These feed Table III, Figs. 3 to 5, Sections V-A to V-D and V-F, and the two null numbers in the abstract.

**Alternatives.**
- Keep 9 ms. Nothing to rerun, but the removed rows and both null tests rest on a wave with steps.
- Keep 9 ms values and join them with lines or a smooth curve. Fewer values, but how smooth is one more choice to defend.
- Subtract the plain average around target onset. It has no steps, but go and touch move from trial to trial, so their responses would stay in.
- Give the events to the model as inputs, as model B does. On 11-12 those inputs changed the fixed network's likelihood by −0.0004 (0.0001), so they take out almost nothing.
- Drop the removed rows and the null tests. The paper would then have no test of whether the evoked response explains the gain.

**Weak point of the proposal.** Small jumps remain where the go and touch windows begin and end. If check 1 fails, I would look there first. Three times as many values are fitted, so the estimated wave is noisier.

**Recommendation: change $\Delta$ to 3 ms, then approve.**

---

## 4. GDAR and how it is fitted

*MATH §4.1 to 4.3, paper II-B*

**What the code does.** Each sample is predicted from the 16 before it:

```math
x(k+1) = \sum_{m=1}^{16} A_m\thinspace  x(k-m+1) + e(k)
```

$A_m$ is an $N \times N$ matrix for lag $m$. It is symmetric, and it is zero between channels that are not neighbours on the graph. $e(k)$ is noise with covariance $\Sigma$. The fit takes two steps. Ordinary least squares gives a first set of $A_m$ and the covariance $\hat\Sigma$ of what it misses. The final $A_m$ minimise

```math
\sum_k e(k)^\top\thinspace  \hat\Sigma^{-1} e(k)
```

All trials of a day are fitted together (lit and unlit apart on 11-11). There is no ridge.

**In plain words.** A channel is predicted from its own past and its neighbours' past, with one weight per link that works the same both ways. The second step counts noisy channels, and channels that err together, for less.

**Evidence.** This is the model and the estimator of Felix's preprint (version 1, Eqs. 5 to 11). On one trial our fit matches Felix's code to a relative difference of 1e-11.

**Alternatives.**
- Free links that need not be symmetric, fitted by ordinary least squares. The squared error is 1.9% lower, but the held-out log-likelihood is 0.51 nats per sample worse.
- Repeat the second step until $\hat\Sigma$ settles. Not tried.
- One fit per trial, as the preprint does for its reach data. TP-GDAR needs one fixed model of the day to be compared with.

**Weak point.** I checked against version 1 of the preprint only. Version 3 has a new title, and the site refused my requests for it.

**Recommendation: approve.**

---

## 5. The joint fit of TP-GDAR

*MATH §6, paper II-D*

**What the code does.** All bins share $r$ operators, and each bin has its own mix of them:

```math
\min_{W, \Phi}\ \sum_{g} \sum_{k} a_g(k)\ e_g(k)^\top\thinspace  \hat\Sigma^{-1} e_g(k), \qquad e_g(k) = x(k+1) - \Theta(W_g \Phi)\thinspace  z(k)
```

$\Phi$ holds the $r$ shared operators, $W_g$ is the mix of bin $g$, and $\Theta(\cdot)$ puts the mixed numbers into the 16 matrices of method 4. $z(k)$ is the last 16 samples in one vector. $a_g(k)$ is the share of the sample that counts in bin $g$ (the overlapping bins you approved on 2026-11-23). $\hat\Sigma$ comes from method 4. The code finds the best $W$ for fixed $\Phi$, then the best $\Phi$ for fixed $W$, and repeats. It starts from GDAR plus the main ways in which the separate fits of the bins differ from it. It stops when the sum changes by less than one part in $10^7$, or after 40 rounds (25 in the fits used for scoring).

**In plain words.** Fit the shared networks and the mix in turn until nothing changes.

**Evidence.** On 11-12 with the evoked response left in, rank 2 / rank 3 gains:
- one fit per bin, then an SVD (the usual TP route): +0.016 / +0.123
- the same with the SVD weighted by the data: +0.180 / +0.212
- the joint fit: +0.190 / +0.222 (current)

The fits to all trials stopped after 5 to 13 rounds.

**Alternatives.** The two routes above. Fitting the vertices directly gave +0.2213 at rank 3, so it adds nothing.

**Weak point.** The problem can have more than one minimum, and the recordings are fitted from one start. A second start changed the 11-12 gains by at most 0.0001. I did not check the other days.

**Recommendation: approve.** It also settles the paper's open question on the start.

---

## 6. Scoring on held-out trials

*MATH §8.1 to 8.3, paper II-G*

**What the code does.** The trials are split into 5 folds, at random within each reach direction. A model is fitted on 4 folds and scored on the fifth by its average log-likelihood per sample:

```math
\ell = -\tfrac12 \left[ N \log 2\pi + \log\det \Sigma_s + e(k)^\top\thinspace  \Sigma_s^{-1} e(k) \right]
```

$e(k)$ is the prediction error. $\Sigma_s = 0.99\thinspace \hat S + 0.01\thinspace \mathrm{diag}(\hat S)$, where $\hat S$ is the covariance of the model's own errors on the training trials. The gain is the model's $\ell$ minus GDAR's. Its standard error is the SD of the five fold gains divided by $\sqrt5$.

**In plain words.** Fit on four fifths of the trials, predict the rest, and ask how likely the real samples were under each model.

**Alternatives.**
- One $\Sigma_s$ for all models. In the one case we have both, the rank 3 model gained +0.214 with its own and +0.156 with GDAR's (11-12, evoked left in, slightly different samples).
- Squared error. It ignores that channels err together.
- No 1% shrink. Its effect was not measured. A fold has at least 132,356 training samples for a 22 × 22 covariance.

**Weak point.** The paper uses two rules. Table III gives each model its own $\Sigma_s$, and the binned rank 3 fit gains +0.2242. The model B section uses one $\Sigma_s$ for every row and fewer samples, and the same fit reads +0.1669. The paper now explains this where the second number appears.

**Recommendation: approve**, with each model's own $\Sigma_s$ in Table III and one shared $\Sigma_s$ in the model B section.

---

## 7. 16 lags (48 ms)

*MATH §8.4, paper IV-B*

**What the code does.** Every model looks back $K = 16$ samples.

**Evidence.** 11-12, evoked response left in, four phases:

| lags $K$ | GDAR's log-likelihood | rank 2 gain |
|---|---|---|
| 5 | −46.985 | +0.1361 |
| 16 | −41.639 | +0.1379 |
| 24 | −39.459 | +0.1283 |
| 32 | −38.652 | +0.1294 |

**In plain words.** Looking back further helps both models predict. It hardly changes how much better TP-GDAR does than GDAR.

**Alternatives.** Felix's preprint uses 5 lags on its reach data. 32 lags doubles the numbers in every operator, and that check took 56 s against 11 s. Model B's run already took 26,819 s (about 7.5 hours) at 16 lags.

**Weak point.** The likelihood is still increasing at 32 lags, so 16 is a choice and not an optimum. The paper says this and now gives the numbers above.

**Recommendation: approve.**

---

## 8. The rest vertex, for edge maps

*MATH §11.4, paper V-C*

**What the code does.** The rank 2 fit has three vertices. The movement vertex has the largest mean weight over the four move bins. Of the other two, the rest vertex has the largest mean weight over the four hold bins. The edge map is the difference of their matrices, summed over lags:

```math
D = \sum_{m=1}^{16} \left( A_m^{\mathrm{move}} - A_m^{\mathrm{rest}} \right)
```

**In plain words.** Compare the network that leads during movement with the one that leads while the monkey holds still.

**Evidence.** The pick is clear in all eight rank 2 fits, evoked response left in and removed. The rest vertex has a mean hold weight of 0.78 to 0.93, and the third vertex at most 0.21.

**Alternative, not run.** The mean operator of the move bins minus the mean operator of the hold bins. It needs no vertices and no rule.

**Weak point.** The maps agree little across days. Their correlation with the 11-12 map is 0.088 on 08-23, 0.216 on 11-11 unlit and 0.250 on 11-11 lit (evoked left in).

**Recommendation: approve.**

---

## 9. Control by LMI, on the 9-node example

*MATH §12.1 to 12.3, paper VI*

**What the code does.** It stacks the lagged samples into one state $\xi(k)$, so that $\xi(k+1) = A_v\thinspace \xi(k) + B_c\thinspace u(k)$ at vertex $v$, with $u$ the input. It looks for a symmetric matrix $Q \succeq I$ and a matrix $Y$ with

```math
\begin{bmatrix} \alpha Q & (A_v Q + B_c Y)^\top \cr A_v Q + B_c Y & \alpha Q \end{bmatrix} \succ 0 \quad \text{at every vertex } v
```

Of all solutions it takes the one with the smallest trace of $Q$. The controller is $u = F\xi$ with $F = YQ^{-1}$. The inequality is checked again after solving, and the loop is tested on the true network, not on the fitted one.

**In plain words.** One fixed gain that provably shrinks the activity, measured with one fixed weighting, by the factor $\alpha$ or more at every step. It holds at every vertex, and so for every mix of them.

**Evidence.** Simulated 9-node networks, 20 per case. With an input at every node and $\alpha = 0.9$, a gain was found for 20 of 20, and the guarantee held on the true network for 20 of 20. With inputs at 1, 2, 3, 5 or 9 nodes it stabilised all 20. On some networks with 1 or 2 inputs, $\alpha = 0.9$ had no solution, and the code took the next looser rate from a fixed list (0.95, 0.98, 0.995, 1). The paper did not say this and now does.

**Alternatives.**
- One LQR gain designed on the GDAR fit. It is enough when every node has an input. With two unstable ends and inputs at 1, 2 or 3 nodes it stabilised 0, 1 and 6 of 20.
- One gain per vertex, mixed by the weights. It needs the weights in real time. Not tried.

**Weak point.** The networks are simulated and linear, every node is measured, and there is no delay. This says nothing about cortex yet.

**Recommendation: approve for the 9-node example only.** Your approval on 2026-12-16 covered the Arbor talk.

---

## Also set by hand

Ranks 2 and 3 were chosen by hand (MATH, table S). The paper reports both and does not mark this. Tell me if you want it treated as a tenth method.

## Where the numbers come from

| Method | Source |
|---|---|
| 1 | `scripts/31_approval_numbers.py` (its log, parts 1 and 2) |
| 2 | RESULTS.md, 2026-11-02 and 2026-11-23; MATH D6; script 31, part 3 |
| 3 | `cache/12b_run.log` (K = 16); `cache/13_run_nullnowave.log`; `cache/18_run_overlap1_mask.log`; `out/24_ios.log` (events as inputs); script 31, part 4; run times from the logs of scripts 13, 14, 20 and 24 |
| 4 | RESULTS.md, 2026-11-02; L-2026-11-02-a; `docs/2024.02.26.582177v1.full.pdf` (not in git) |
| 5 | `cache/12d_run.log`; RESULTS.md (script 19); L-2026-11-04-d; MATH §6.6 |
| 6 | MATH §8.2; `cache/13_run_default.log`; `out/24_ios.log`; script 31, part 5 |
| 7 | `cache/12b_run.log`; `out/24_ios.log` |
| 8 | script 31, part 6; `cache/14_run_overlap1_mask.log` |
| 9 | `cache/15_run.log`; `cache/16_run.log` |
