r"""Two-hub controller for the brain-like simulation: one fixed gain from MATH §12.2's LMI on script 26's recovered
states, tested on the true network only (MATH §16.6, §16.7).

Math approved by Aditya 2026-12-16: "Approve" (L-2026-12-16-e); §12.2 approved for this use only.
- Design (§16.6): S = {0, 12}, the hubs of modules 1 and 3; all 24 sites recorded; u_S(t) = F x(t).  Find Q >= I and
  Y with [[a Q, (A_v Q + B_S Y)^T], [A_v Q + B_S Y, a Q]] > 0 at every recovered state A_v, minimising trace(Q);
  F = Y Q^-1 (control.synthesize_quadratic_feedback with decay = a).  B_S is script 26's B_hat, its two columns for S.
  The solver is Clarabel, then SCS if Clarabel fails (control._solve's order); the log says which one answered.
  a is the smallest of 0.9, 0.95, 0.98, 0.995 at which the LMI holds on the fit: the solver returns a solution and
  lmi_residual <= 1e-6 (script 16's rule).  If none holds, the design is reported as failed and no other controller
  takes its place.
- Tests on the true network only (§16.7), with the true B's columns for S:
  1. rho(A(p) + B_S F) against rho(A(p)) at 41 values of p.
  2. Drift: p(t) = t / 2000 for t = 0..2000; x(t+1) = A(p(t)) x(t) + B_S u(t) + e(t), x(0) = 0, e ~ N(0, 0.1^2 I), one
     noise draw (np.random.default_rng(27)) shared by every run, no pulses.  rms x per module and rms u per stimulated
     site over windows of 50 samples (t = 0..1999, 40 windows), open and closed loop.
  3. Where to stimulate: the same design with S = the ring sites 7 and 20.
  4. A rival blind to p: one operator fitted to the 21 conditions pooled (tpgdar.fit_pooled on script 26's summed
     statistics, with script 26's ridge), and LQR with Q = I, R = 1 on it at S = {0, 12}: X from the discrete Riccati
     equation, F = -(R + B^T X B)^-1 B^T X A (script 15's lqr).
Checks: each design's LMI residual; the closed loop's radius below 1 at every p on the true network; with F = 0,
test 1's closed-loop curve equals the open-loop curve (asserted).  Units: none (a.u.), one sample per step.

The figure (§16.8, the control slide after slide 23; claim: "One fixed feedback rule at two hubs, designed on the
recovered states, keeps every state of the true network stable"): the network with the two stimulated hubs; rho
against p, open and closed loop; the drift run, rms activity per module without and with control (one log scale)
and the rms stimulation at each hub.  sls.use("talk"), 163 x 112 mm, the bottom 25 mm left for the caption.

Run:  .venv\Scripts\python scripts/27_brain_control.py          (minutes: each LMI solve takes 10 s or more)
      .venv\Scripts\python scripts/27_brain_control.py --plot   (redraws the figure from out/27_brain_control.npz)
Outputs:
  out/27_brain_control.log    each design's solves (alpha, every solver tried and its status, LMI residual, radius on
                              the fit, time), the chosen alpha and gain size, tests 1 to 4 (with the stimulation size of
                              each design that holds, the rival's included)
  out/27_brain_control.npz    F for each design that holds, rho against p, the drift runs' x and u and window rms
  figures/talk/brain_control.pdf, .png   the control slide
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time

import numpy as np
from scipy.linalg import solve_discrete_are

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gdar_tp import brain_net as bn  # noqa: E402
from gdar_tp.control import synthesize_quadratic_feedback  # noqa: E402
from gdar_tp.tpgdar import fit_pooled, row_columns  # noqa: E402

OUT = os.path.join(ROOT, "out")
NPZ_26 = os.path.join(OUT, "26_brain_network.npz")
NPZ = os.path.join(OUT, "27_brain_control.npz")
LOG = os.path.join(OUT, "27_brain_control.log")
FIG = os.path.join(ROOT, "figures", "talk", "brain_control")

ALPHAS = (0.9, 0.95, 0.98, 0.995)      # MATH §16.6
LMI_TOL = 1e-6
HUB_INPUTS = (0, 1)                    # columns of B for sites 0 and 12 (script 26's input order: 0, 12, 7, 20)
RING_INPUTS = (2, 3)                   # sites 7 and 20
P41 = np.linspace(0.0, 1.0, 41)
DRIFT_T, WIN, DRIFT_SEED = 2000, 50, 27

SIZE_MM = (163, 112)
MIN_FONT = 14


def load_s26():
    spec = importlib.util.spec_from_file_location("brain_network", os.path.join(ROOT, "scripts", "26_brain_network.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def solve_lmi(vertices, B_S, alpha):
    """§12.2 at one alpha, Clarabel then SCS (control._solve's order).  Returns the last solver's (solver, result,
    status), the time of all attempts, and each attempt as "SOLVER status" for the log."""
    last, tried, t_all = None, [], time.time()
    for solver in ("CLARABEL", "SCS"):
        try:
            res = synthesize_quadratic_feedback([[A] for A in vertices], B_S, decay=alpha, solver=solver)
        except Exception as exc:                      # a solver error: try the next one, as control._solve does
            last = (solver, None, f"error {type(exc).__name__}")
            tried.append(f"{solver} {last[2]}")
            continue
        last = (solver, res, res.status)
        tried.append(f"{solver} {res.status}")
        if res.status in ("optimal", "optimal_inaccurate"):
            break
    return last, time.time() - t_all, tried


def design(vertices, B_S, log, label):
    """MATH §16.6's alpha rule.  Returns (alpha, SynthesisResult) or (None, None)."""
    for a in ALPHAS:
        (solver, res, status), secs, tried = solve_lmi(vertices, B_S, a)
        holds = res is not None and res.F is not None and res.lmi_residual <= LMI_TOL
        extra = (f", LMI residual {res.lmi_residual:.3g}, worst radius on the fit {res.max_rho:.4f}, |F| {np.linalg.norm(res.F, 2):.3f}"
                 if res is not None and res.F is not None else "")
        log(f"  {label}, alpha {a}: {'; '.join(tried)}{extra}; holds: {'yes' if holds else 'no'} ({secs:.0f} s)")
        if holds:
            return a, res
    return None, None


def rho_curve(states, B_S, F):
    return np.array([bn.spectral_radius(bn.mix(states, p) + B_S @ F) for p in P41])


def drift(states, B_S, F, E):
    """Test 2: x(t+1) = A(t / 2000) x(t) + B_S u(t) + e(t), u = F x (F = 0 for the open loop)."""
    N = states[0].shape[0]
    x = np.zeros((DRIFT_T + 1, N))
    u = np.zeros((DRIFT_T + 1, B_S.shape[1]))
    for t in range(DRIFT_T):
        u[t] = F @ x[t]
        x[t + 1] = bn.mix(states, t / DRIFT_T) @ x[t] + B_S @ u[t] + E[t]
    u[DRIFT_T] = F @ x[DRIFT_T]
    return x, u


def window_rms(x, groups=None):
    """rms over windows of WIN samples (t = 0..1999), per group of columns (or per column)."""
    xw = x[:DRIFT_T].reshape(DRIFT_T // WIN, WIN, x.shape[1])
    if groups is None:
        return np.sqrt((xw ** 2).mean(axis=1))
    return np.stack([np.sqrt((xw[:, :, g] ** 2).mean(axis=(1, 2))) for g in groups], axis=1)


def lqr(A, B, r=1.0):
    X = solve_discrete_are(A, B, np.eye(A.shape[0]), r * np.eye(B.shape[1]))
    return -np.linalg.solve(r * np.eye(B.shape[1]) + B.T @ X @ B, B.T @ X @ A)


def run(log):
    s26 = load_s26()
    r26 = np.load(NPZ_26)
    names = [str(n) for n in r26["state_names"]]
    states, G, B_true, B_hat = list(r26["states"]), r26["G"], r26["B"], r26["B_hat"]
    recovered = [r26["recovered"][v] for v in r26["order"]]           # pairing order: one per true state
    N = G.shape[0]
    modules = [[bn.HUBS[m]] + bn.RING[m] for m in range(bn.N_MOD)]
    sites = [int(s) for s in r26["sites"]]
    log("=== Two-hub control of the brain-like simulation (MATH §16.6, §16.7) ===")
    log(f"script 26's fit: ridge {float(r26['ridge']):g}; recovered radii "
        + ", ".join(f"{n} {bn.spectral_radius(A):.4f}" for n, A in zip(names, recovered)))
    E = bn.NOISE_SD * np.random.default_rng(DRIFT_SEED).standard_normal((DRIFT_T, N))
    open_rho = np.array([bn.spectral_radius(bn.mix(states, p)) for p in P41])
    out = dict(p41=P41, open_rho=open_rho, alphas=np.array(ALPHAS))

    # open loop, and the limiting case of test 1
    hub_S = [sites[i] for i in HUB_INPUTS]
    B_S_true = B_true[:, list(HUB_INPUTS)]
    assert np.array_equal(rho_curve(states, B_S_true, np.zeros((2, N))), open_rho), "F = 0 must give the open loop"
    x_open, _ = drift(states, B_S_true, np.zeros((2, N)), E)
    out.update(x_open=x_open, rms_open=window_rms(x_open, modules))
    log(f"open loop (true network): radius {open_rho.min():.3f} to {open_rho.max():.3f} over 41 values of p, above 1 at "
        f"p = {P41[open_rho > 1].round(3).tolist()}; drift: largest window rms per module "
        f"{np.round(out['rms_open'].max(0), 2).tolist()}, at window ending t = "
        f"{[int((w + 1) * WIN) for w in out['rms_open'].argmax(0)]}")

    designs = {}
    for key, label, cols in (("hubs", f"hubs {hub_S}", HUB_INPUTS),
                             ("ring", f"ring sites {[sites[i] for i in RING_INPUTS]}", RING_INPUTS)):
        log(f"\ndesign at the {label} (§16.6; test 3 for the ring sites)")
        B_S_hat = B_hat[:, list(cols)]
        log(f"  B_hat at these sites: {np.round([B_hat[sites[i], i] for i in cols], 4).tolist()}")
        alpha, res = design(recovered, B_S_hat, log, label)
        if res is None:
            log(f"  no alpha in {list(ALPHAS)} holds on the fit: no controller at the {label}")
            designs[key] = None
            continue
        F = res.F
        B_S = B_true[:, list(cols)]
        closed = rho_curve(states, B_S, F)
        x_c, u_c = drift(states, B_S, F, E)
        designs[key] = dict(alpha=alpha, F=F, closed_rho=closed, x=x_c, u=u_c, rms=window_rms(x_c, modules),
                            rms_u=window_rms(u_c), lmi_residual=res.lmi_residual)
        log(f"  chosen alpha {alpha}; |F| {np.linalg.norm(F, 2):.3f}, largest |F_ij| {np.abs(F).max():.3f}")
        log(f"  test 1, true network: closed-loop radius {closed.min():.4f} to {closed.max():.4f} "
            f"(worst at p = {P41[int(np.argmax(closed))]:.3f}); below 1 at every p: {'yes' if closed.max() < 1 else 'NO'}")
        log(f"  test 2, drift: largest window rms per module {np.round(designs[key]['rms'].max(0), 3).tolist()}; "
            f"rms u per site over the run {np.round(np.sqrt((u_c[:DRIFT_T] ** 2).mean(0)), 3).tolist()}, largest window "
            f"{np.round(designs[key]['rms_u'].max(0), 3).tolist()}")

    log("\ntest 4: LQR (Q = I, R = 1) at the hubs on one operator fitted to the 21 conditions pooled")
    cols = row_columns(G, 1, len(sites))
    stats = {k: r26[k] for k in ("Gzz", "Gzy", "Syy", "n")}
    Theta = fit_pooled(stats, cols, ridge=float(r26["ridge"]))
    A_pool, B_pool_S = Theta[:, :N], Theta[:, N:][:, list(HUB_INPUTS)]
    log(f"  pooled operator: radius {bn.spectral_radius(A_pool):.4f}; B at the hubs "
        f"{np.round([B_pool_S[hub_S[0], 0], B_pool_S[hub_S[1], 1]], 4).tolist()}")
    try:
        F_lqr = lqr(A_pool, B_pool_S)
    except Exception as exc:
        F_lqr = None
        log(f"  LQR failed: {type(exc).__name__}: {exc}")
    if F_lqr is not None:
        closed = rho_curve(states, B_S_true, F_lqr)
        x_l, u_l = drift(states, B_S_true, F_lqr, E)
        designs["lqr_pooled"] = dict(F=F_lqr, closed_rho=closed, x=x_l, u=u_l, rms=window_rms(x_l, modules),
                                     rms_u=window_rms(u_l))
        log(f"  |F| {np.linalg.norm(F_lqr, 2):.3f}; on the pooled operator the closed-loop radius is "
            f"{bn.spectral_radius(A_pool + B_pool_S @ F_lqr):.4f}")
        log(f"  test 1, true network: closed-loop radius {closed.min():.4f} to {closed.max():.4f}; above 1 at "
            f"p = {P41[closed >= 1].round(3).tolist()}")
        log(f"  test 2, drift: largest window rms per module {np.round(designs['lqr_pooled']['rms'].max(0), 3).tolist()}; "
            f"rms u per site over the run {np.round(np.sqrt((u_l[:DRIFT_T] ** 2).mean(0)), 3).tolist()}, largest window "
            f"{np.round(designs['lqr_pooled']['rms_u'].max(0), 3).tolist()}")

    save = dict(out)
    for key, d in designs.items():
        if d is None:
            continue
        for k, v in d.items():
            save[f"{key}_{k}"] = v
    save["designs"] = np.array([k for k, d in designs.items() if d is not None])
    save["hub_sites"] = np.array(hub_S)
    save["ridge"] = float(r26["ridge"])
    np.savez(NPZ, **save)
    log(f"\nsaved {NPZ}")
    return designs.get("hubs") is not None


def draw_control(res, r26):
    """The control slide.  Display choices (no method choice): the wiring drawn with one line width; sites coloured by
    module as on slide 23; the stimulated hubs ringed; the stretches of the drift where the open loop's radius is
    above 1 shaded in light gray (computed on the drift's own p(t)); one log scale for both activity panels."""
    import matplotlib

    matplotlib.use("Agg")
    import steinmetzlab_style as sls

    from gdar_tp.viz import draw_network

    sls.use("talk")
    pos, G = r26["pos"], r26["G"]
    states = list(r26["states"])
    off = G & ~np.eye(len(pos), dtype=bool)
    groups = [[bn.HUBS[m]] + bn.RING[m] for m in range(bn.N_MOD)]
    colors = sls.CATEGORICAL[:bn.N_MOD]
    hubs = [int(s) for s in res["hub_sites"]]
    t_win = (np.arange(DRIFT_T // WIN) + 0.5) * WIN
    rho_t = np.array([bn.spectral_radius(bn.mix(states, t / DRIFT_T)) for t in range(DRIFT_T + 1)])
    run_mask = rho_t > 1

    def runaway_spans():
        spans, start = [], None
        for t, on in enumerate(run_mask):
            if on and start is None:
                start = t
            if not on and start is not None:
                spans.append((start, t))
                start = None
        if start is not None:
            spans.append((start, DRIFT_T))
        return spans

    from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

    W, H = SIZE_MM
    fig = sls.figure(W, H)
    c_shade = "0.88"                     # light gray, the lab's context colour; rose is module 4's colour
    c_open, c_closed = "0.45", "k"       # no control and control: the same in the radius panel and the titles
    spans = runaway_spans()

    def axes(x, y, w, h):
        return fig.add_axes([x / W, y / H, w / W, h / H])

    def shade(ax, scale):
        for s, e in spans:
            ax.axvspan(s * scale, e * scale, color=c_shade, lw=0)

    # left: the network with the two stimulated hubs ringed, the module numbers, a one-line key for the rings
    ax = axes(2, 68, 42, 42)
    draw_network(ax, off.astype(float), pos, 1.0, groups, colors, big=bn.HUBS, lw_max=0.8, node_size=26, mark=hubs,
                 arrow_min=2)
    for m in range(bn.N_MOD):
        ax.text(*(bn.CENTERS[m] * 1.52), str(m + 1), ha="center", va="center", fontsize=14, color=colors[m])
    key = axes(4, 61.5, 40, 6)
    key.scatter([0.06], [0.5], s=26 * 6.0, facecolors="none", edgecolors="k", linewidths=1.5)
    key.text(0.16, 0.5, "Stimulated hub", ha="left", va="center", fontsize=14)
    key.set_xlim(0, 1)
    key.set_ylim(0, 1)
    key.axis("off")

    # left, below: spectral radius against p on the true network, without and with control, labelled on the curves
    ax = axes(16, 33, 44, 22)
    shade(ax, 1 / DRIFT_T)
    ax.axhline(1.0, color="0.3", lw=1, ls=":")
    ax.plot(res["p41"], res["open_rho"], color=c_open, lw=2)
    ax.plot(res["p41"], res["hubs_closed_rho"], color=c_closed, lw=2)
    # the label is wider than the gap between the two shaded stretches: a white backing keeps it off them
    ax.text(1.0, 1.25, "No control", ha="right", va="top", fontsize=14, color=c_open,
            bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.text(0.03, 0.51, "Control", ha="left", va="bottom", fontsize=14, color=c_closed)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 1])
    ax.set_xlabel("p")
    ax.xaxis.set_label_coords(0.5, -0.1)            # between the two end ticks
    ax.set_ylim(0.5, 1.25)
    ax.set_yticks([0.5, 1.0])
    ax.set_title("Spectral radius", loc="left", pad=3, fontsize=14)
    sls.spines_to_ticks(ax)
    ax.spines["left"].set_bounds(0.5, 1.25)          # the open loop reaches 1.03: the axis covers it and its label

    # right: activity per module during the drift, without and with control, one log scale
    x0, w = 76, 80
    lo, hi = 0.09, 2.6
    if res["rms_open"].min() < lo or res["hubs_rms"].min() < lo or max(res["rms_open"].max(), res["hubs_rms"].max()) > hi:
        raise ValueError("the activity is outside the panels' fixed range; widen lo, hi")
    for rms, title, color, y in ((res["rms_open"], "No control", c_open, 84),
                                 (res["hubs_rms"], "Control at 2 hubs", c_closed, 59)):
        ax = axes(x0, y, w, 16)
        shade(ax, 1.0)
        for m in range(bn.N_MOD):
            ax.plot(t_win, rms[:, m], color=colors[m], lw=2)
        ax.set_yscale("log")
        ax.set_ylim(lo, hi)
        ax.yaxis.set_major_locator(FixedLocator([0.1, 1]))
        ax.yaxis.set_major_formatter(FixedFormatter(["0.1", "1"]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xlim(0, DRIFT_T)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.set_title(title, loc="left", pad=3, fontsize=14, color=color)
        if title == "No control":                   # name the shading once, beside its first stretch
            ax.text(spans[0][0] - 20, 1.3, "Unstable", ha="right", va="center", fontsize=14)
    fig.text((x0 - 13) / W, 80 / H, "Activity (a.u.)", rotation=90, ha="center", va="center", fontsize=16)

    # right, below: the stimulation at each hub, coloured by its module
    u_top = 0.1                                     # the panel's fixed range, 0 to u_top
    if res["hubs_rms_u"].max() > u_top:
        raise ValueError("the stimulation is outside the panel's fixed range; widen it")
    ax = axes(x0, 40, w, 11)
    shade(ax, 1.0)
    for i, m in enumerate((0, 2)):
        ax.plot(t_win, res["hubs_rms_u"][:, i], color=colors[m], lw=2)
    ax.set_xlim(0, DRIFT_T)
    ax.set_xticks([0, 1000, 2000])
    ax.set_xlabel("Sample", labelpad=1)
    ax.set_ylim(0, u_top)
    ax.set_yticks([0, u_top])
    ax.set_yticklabels(["0", f"{u_top:g}"])
    ax.set_title("Stimulation (a.u.)", loc="left", pad=3, fontsize=14)
    sls.spines_to_ticks(ax)
    return fig


def plot():
    import steinmetzlab_style as sls

    res = np.load(NPZ)
    r26 = np.load(NPZ_26)
    if "hubs" not in [str(d) for d in res["designs"]]:
        print("no controller at the hubs: no figure")
        return
    fig = draw_control(res, r26)
    issues = sls.check_figure(fig, min_font_pt=MIN_FONT)
    print("sls.check_figure:", "no issues" if not issues else "")
    for issue in issues:
        print("  ", issue)
    os.makedirs(os.path.dirname(FIG), exist_ok=True)
    print("saved", [str(p) for p in sls.save(fig, FIG)])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plot", action="store_true", help="only redraw the figure from out/27_brain_control.npz")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if not args.plot:
        log = load_s26().Log(LOG)
        if not run(log):
            log("STOP: no controller at the hubs (MATH §16.6); no figure")
            sys.exit(1)
    plot()


if __name__ == "__main__":
    main()
