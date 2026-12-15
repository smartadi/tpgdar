r"""The IOS deck brought up to date for the Yazdan lab meeting (2026-12-14): the 5 November deck with a new section after its
slide 26, on everything since then. Aditya asked: "update the slide deck on one drive"; then everything since 5 November, update
now and add the null result later, for the Yazdan lab meeting.

Slides 1 to 30 are the 5 November deck, copied unchanged from TP-GDAR_IOS_Reach.pptx (the build of make_ios_tp_deck.py, the
same file as OneDrive\Talks\TP-GDAR_IOS_Reach.pptx on 2026-12-14). The new section goes between its slide 26 (the spectrum) and
the control example:
  since 5 November (summary); the 16-bin clock and the stable-state results (slides of make_azadeh_explainer_deck.py, with
  "Result N:" taken off the titles); the evoked response, the noart steps and the first null test (slides of
  make_evoked_overlap_deck.py); model B in plain words, its held-out gain, its weights around go and touch, the second null test
  (MATH §15.12: its design, model B's gain on it, its weights; added after the run ended, L-2026-12-14-f) and open questions
  (new here).
Slide text is Claude's draft and every new slide's notes say so. Numbers are read from the caches, figures/deck/b_numbers.json
and out/25_null.npz, never typed.

Run:  .venv\Scripts\python scripts/make_deck_figures_b.py      (model B figures and numbers, from out/24_ios.pkl and
                                                                 out/24_ios_null.pkl)
      .venv\Scripts\python scripts/make_ios_update_deck.py
Outputs:
  TP-GDAR_IOS_Reach_2026-12-14.pptx   the updated deck, in the repo; copy it over OneDrive\Talks\TP-GDAR_IOS_Reach.pptx by hand
                                      after checking that copy was not edited online (this script never touches OneDrive)
"""

import importlib
import json
import os
import sys

import numpy as np
from pptx import Presentation
from pptx.util import Inches

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the caches pickle gdar_tp objects
from deck_latex import add_latex  # noqa: E402
from make_tp_math_deck import LEFT, MUTED, ROOT, WIDTH, Deck  # noqa: E402

az = importlib.import_module("make_azadeh_explainer_deck")
evd = importlib.import_module("make_evoked_overlap_deck")
figb = importlib.import_module("make_deck_figures_b")        # the sizes the model B figures were drawn at

BASE = os.path.join(ROOT, "TP-GDAR_IOS_Reach.pptx")
OUT = os.path.join(ROOT, "TP-GDAR_IOS_Reach_2026-12-14.pptx")
DECK = os.path.join(ROOT, "figures", "deck")
NUMBERS = os.path.join(DECK, "b_numbers.json")
NULL = os.path.join(ROOT, "out", "25_null.npz")
AFTER = 26                       # the new section follows this slide of the 5 November deck
BASE_SLIDES = 30
MM = 1 / 25.4
notes, caption = az.notes, az.caption          # every new slide's notes start with the draft mark


def base_deck():
    """A Deck whose presentation is the 5 November file, so its 30 slides stay as they are."""
    d = Deck()
    d.p = Presentation(BASE)
    assert len(d.p.slides) == BASE_SLIDES, len(d.p.slides)
    d.title_only, d.title_slide = d.p.slide_layouts[5], d.p.slide_layouts[0]
    return d


def retitle(s, title):
    s.shapes.title.text_frame.paragraphs[0].runs[0].text = title


def strip_result(s):
    run = s.shapes.title.text_frame.paragraphs[0].runs[0]
    if run.text.startswith("Result ") and ": " in run.text:
        run.text = run.text.split(": ", 1)[1]
        run.text = run.text[0].upper() + run.text[1:]


def picture(s, name, x, y, w_mm):
    """A figure at the size it was drawn (sls.figure), never scaled."""
    s.shapes.add_picture(os.path.join(DECK, name + ".png"), Inches(x), Inches(y), width=Inches(w_mm * MM))


def g(nums, key):
    return nums["gains"][key]


def num(v, nd=3):
    """A signed number with a true minus sign."""
    return f"{v:+.{nd}f}".replace("-", "−")


def fmt(x, nd=3):
    return f"{num(x['gain'], nd)} ({x['se']:.{nd}f})"


# ----------------------------------------------------------------------------------------------- since 5 November
def summary_slide(d, nums):
    rec, nul = evd.gain("", "felix", 3), evd.gain("_null", "felix", 3)
    bfix = g(nums, "B with kicks, L = 3 less fixed + kicks, L = 3")
    btwo = g(nums, "B with kicks, L = 3 less two-stage, chosen w")
    r1 = nums["readout1"]
    s = d.slide("Since 5 November")
    d.text(s, ["16 trial bins. The states must now be stable; rank 3 gives one for hold and one for move",
               "Each trial's blend can be read off 60 ms of its own data, and predicts better than the clock",
               "The evoked response: two of the three biggest peaks of the trial-mean LFP are cleaning steps in noart. "
               f"A fixed network plus the real wave gives {nul:+.3f} of the {rec:+.3f} rank 3 gain",
               f"Model B drops the clock: {bfix['gain']:+.3f} nats/sample over one network with event kicks, "
               f"{btwo['gain']:+.3f} over the 16-bin states, in all 5 test folds",
               f"On a fixed network plus each trial's wave at its own size, model B gains {num(r1['G_null'])}, against "
               f"{num(r1['G_rec'])} on the recordings"], 1.5, 4.8, size=24)
    notes(s, "Monkey H, 2021-11-12, no stimulation, 320 trials. Rank 3 gains with evoked left in, 5 folds: recordings and null "
             "data read from the caches of script 13. Model B: out/24_ios.pkl and out/24_ios_null.pkl through "
             "scripts/make_deck_figures_b.py. MATH §2.3, §9.6, §10, §3, §15.11, §15.12.")


def stable_state_slides(d, c13, c14):
    az.bins_slide(d)
    for make in (az.states_slide, az.weights_slide, az.maps_slide):
        make(d)
        strip_result(d.p.slides[-1])
    az.days_slide(d, c13, c14)
    strip_result(d.p.slides[-1])
    az.single_slides(d)
    strip_result(d.p.slides[-2])


def evoked_slides(d):
    for make in (evd.wave_slide, evd.why_slide, evd.steps_slide, evd.null_design_slide, evd.null_gain_slide,
                 evd.null_weights_slide):
        make(d)
    retitle(d.p.slides[-3], "First null test: one fixed network plus each trial's real wave")
    retitle(d.p.slides[-2], "First null test: how much of the gain the wave alone gives")
    retitle(d.p.slides[-1], "First null test: the weights the wave alone produces")


# ----------------------------------------------------------------------------------------------- model B
def model_b_slide(d, nums):
    ws = sorted({f["w"] for f in nums["folds"]})
    s = d.slide("Model B: no clock, each trial finds its own blend")
    y = az.explained(d, s, [
        ("Model B", r"x(t+1)=\sum_{v=1}^{4}\lambda_v(t)\sum_{k=1}^{16}A_{v,k}\,x(t-k+1)+\kappa(t)+\text{noise}",
         "The same four states as before. The blend λ(t) belongs to each trial: it is fitted to that trial's own data and "
         "stays constant over w samples. No bins, and no go or touch times."),
        ("Kicks", r"\kappa(t)=b_{q,\ell}\quad\text{for }\ell=0,1,2\text{ samples after event }q",
         "A brief input after target, go and touch, the same on every trial."),
    ], 1.35)
    d.text(s, ["States, blends and kicks are fitted together on the training trials",
               "w and a penalty on how far apart the states sit are chosen on validation trials inside each test fold, "
               "among settings whose four states are all stable",
               "On a held-out trial the blend at each time is read from the w samples before it, so the score uses no "
               "later data"], y + 0.1, 2.2, size=20)
    notes(s, f"MATH §15.3 (model B), §15.10 (the choice and the stability rule), §15.11 (this run), all approved. Chosen w: "
             f"{', '.join(str(f['w']) for f in nums['folds'])} samples of 3 ms in test folds 0 to 4 (grid 10, 20, 40, 80); "
             f"values used: {', '.join(str(w) for w in ws)}. Chosen penalty mu: "
             f"{', '.join(f'{f['mu']:g}' for f in nums['folds'])}. Under the step mask the target kicks have no data and stay "
             "0. The fit starts from the 16-bin rank 3 states. Kick length L = 3; L = 1 and 10 were also refitted.")


def b_gain_slide(d, nums):
    bfix = g(nums, "B with kicks, L = 3 less fixed + kicks, L = 3")
    btwo = g(nums, "B with kicks, L = 3 less two-stage, chosen w")
    kick = g(nums, "B with kicks, L = 3 less B without kicks")
    n = g(nums, "B with kicks, L = 3")["n_targets"]
    s = d.slide("Model B predicts held-out trials better than the 16-bin models")
    picture(s, "b_gain", LEFT - 0.1, 1.35, figb.GAIN_MM[0])
    x = LEFT - 0.1 + figb.GAIN_MM[0] * MM + 0.2
    d.text(s, [f"Over one network with event kicks: {fmt(bfix)} nats/sample, {num(min(bfix['per_fold']))} to "
               f"{num(max(bfix['per_fold']))} across the 5 test folds",
               f"Over the 16-bin states with a blend from data: {fmt(btwo)}, {num(min(btwo['per_fold']))} to "
               f"{num(max(btwo['per_fold']))}",
               f"The kicks add nothing: with less without, {fmt(kick, 4)}"],
           1.45, 4.6, x=x, w=13.333 - x - 0.3, size=19)
    caption(d, s, f"H 2021-11-12, held-out trials of 5 test folds (320 trials, {n:,} scored samples). Filled: pooled, "
                  "error bar SE over trials. Open: each test fold.")
    notes(s, "Gain = held-out one-step log-likelihood less that of one fixed network (GDAR), per 3 ms sample. Every row is "
             "scored with the same noise covariance, so rows differ only in their predictions. Differences are paired over "
             "the same trials. 16-bin states, clock blend: each sample uses its own bin's blend, which needs go and touch "
             "times. 16-bin states, blend from data: the same states, the blend read from the w samples before. "
             "Source: out/24_ios.log, through scripts/make_deck_figures_b.py. MATH §15.11.")


def b_weights_slide(d, nums):
    F = nums["folds"]
    ws = [f["w"] for f in F]
    w = max(set(ws), key=ws.count)                 # the w chosen in most test folds
    s = d.slide("One state takes over from go to touch, a second after touch")
    picture(s, "b_weights", (13.333 - figb.WEIGHTS_MM[0] * MM) / 2, 1.25, figb.WEIGHTS_MM[0])
    caption(d, s, "Mean weight of each of the 4 states over held-out trials, 5 test folds; dotted line, 4 equal weights. Each "
                  f"weight is read from the w samples before it ({w * figb.s24.DT:.0f} ms at w = {w}), so a change shows up "
                  "late by up to that much.", y=6.15)
    notes(s, "Colours, by a fixed rule approved by Aditya 2026-12-14: indigo is the state with the largest mean weight from go "
             "to 300 ms after go; ochre the state, of the other three, with the largest mean weight from 250 to 450 ms after "
             "touch; gray the other two. State numbers are arbitrary in each fold. Move state peak "
             f"{min(f['move_peak'] for f in F):.2f} to {max(f['move_peak'] for f in F):.2f}, at "
             f"{min(f['move_peak_ms'] for f in F):+.0f} to {max(f['move_peak_ms'] for f in F):+.0f} ms after go. The ochre state "
             "also carries weight before go, in plan. The folds have different test trials but share most of their training "
             "trials, so the five curves are not independent repeats. Means over trials; single trials not shown. Trials "
             f"behind each point: at least {min(min(f['min_trials_go'], f['min_trials_touch']) for f in F)} of 62 to 65. "
             "Source: out/24_ios.pkl through scripts/make_deck_figures_b.py.")


def null_slide(d):
    z = np.load(NULL)
    alpha, fitted, refit = z["alpha"], z["fitted"].astype(bool), z["alpha_refit"]
    s = d.slide("Second null test: each trial's wave at its own size")
    y = az.explained(d, s, [
        ("Null data", r"\tilde x_n(t)=y_n(t)+\sum_{q}\alpha_{n,q}\,m_{n,q}(t)",
         "y: one fixed network driven by noise, so no state ever changes. m: trial n's evoked wave after target, go and "
         "touch. α: the size of that wave on that trial, fitted to the recording."),
    ], 1.35)
    d.text(s, ["Model B is fitted to the null exactly as to the recordings: same trials, folds, settings and choice",
               "If B gained about as much on the null (within about 2 SE), a wave whose size changes from trial to trial "
               "could explain the gain"], y + 0.1, 1.9, size=20)
    rows = [["Wave size α", "Target", "Go", "Touch"],
            ["Trials with a fitted size"] + [f"{int(fitted[:, q].sum())}" for q in range(3)],
            ["Mean (SD) over those trials"] + [f"{alpha[fitted[:, q], q].mean():.2f} ({alpha[fitted[:, q], q].std(ddof=1):.2f})"
                                               for q in range(3)]]
    az.table(d, s, rows, y + 2.15, [4.6, 2.2, 2.2, 2.2], size=17)
    corr = [np.corrcoef(alpha[fitted[:, q], q], refit[fitted[:, q], q])[0, 1] for q in range(3)]
    notes(s, "MATH §15.12, approved by Aditya 2026-12-14. y: script 20's fixed network, fitted to all 320 trials with the "
             f"evoked response removed (spectral radius {float(z['rho']):.3f}), seed {int(z['seed'])}. m: each event's part of "
             "the §3 evoked fit. α by least squares on the recorded trial, outside the step windows; a wave with no sample in "
             "the trial keeps 1. Fitting α again on the null data recovers the planted sizes with correlation "
             f"{corr[0]:.2f}, {corr[1]:.2f}, {corr[2]:.2f} (target, go, touch), so for go and touch much of the spread is "
             "estimation noise, which gives B more to gain on the null. The null's variance is also below the recordings' "
             "(MATH §15.12, As coded), which does the same. Source: out/25_null.npz (script 25); the run is "
             "scripts/24_binless_ios.py --null.")


def null_gain_slide(d, nums):
    r1 = nums["readout1"]
    key = "B with kicks, L = 3 less fixed + kicks, L = 3"
    rec, nul = nums["gains"][key], nums["null"]["gains"][key]
    n = nums["null"]["gains"]["B with kicks, L = 3"]["n_targets"]
    s = d.slide("Model B gains much less on the null than on the recordings")
    picture(s, "b_null_gain", LEFT - 0.1, 1.35, figb.GAIN_MM[0])
    x = LEFT - 0.1 + figb.GAIN_MM[0] * MM + 0.2
    d.text(s, [f"Over one network with event kicks: null {fmt(nul)}, recordings {fmt(rec)} nats/sample",
               f"Recordings less null: {num(r1['diff'])} ({r1['se_diff']:.3f}), {r1['z']:.0f} SE; higher in every test fold",
               "The 16-bin models also gain less on the null",
               "So the wave's changing size gives part of the gain, not most of it"],
           1.45, 4.6, x=x, w=13.333 - x - 0.3, size=19)
    caption(d, s, f"H 2021-11-12, the same held-out trials, folds and scoring as on the recordings (320 trials, {n:,} scored "
                  "samples). Pooled over 5 test folds; error bar SE over trials.")
    notes(s, f"MATH §15.12 readout 1. Per test fold: null {num(min(nul['per_fold']), 4)} to {num(max(nul['per_fold']), 4)}, "
             f"recordings {num(min(rec['per_fold']), 4)} to {num(max(rec['per_fold']), 4)}. The SE of the difference is "
             "sqrt(SE_rec² + SE_null²), treating the two runs as independent (the null's noise is drawn apart from the "
             "recordings, though its wave and sizes come from them). The null gives B more to gain, not less: its sizes carry "
             "estimation noise and its variance is below the recordings'. The rest could be a network that changes, or what "
             "the null lacks: trial-to-trial changes in the wave's timing or shape, sizes that differ between channels, noise "
             "that changes within a trial, slow drift. This test can't tell them apart. One draw of the null (seed 0). "
             "Source: out/24_ios_null.log and out/24_ios.log, through scripts/make_deck_figures_b.py.")


def null_weights_slide(d, nums):
    R, N = nums["folds"], nums["null"]["folds"]
    tg = nums["target_from_go_ms"]
    late = [f for f in N if f["move_peak_ms"] < 0]
    wl = max(f["w"] for f in late)
    s = d.slide("On the null no state takes over after go")
    picture(s, "b_null_weights", (13.333 - figb.WEIGHTS_MM[0] * MM) / 2, 1.25, figb.WEIGHTS_MM[0])
    caption(d, s, "The same figure and colour rule as for the recordings, on the null's held-out trials; dotted line, 4 equal "
                  "weights. Left of about −300 ms from go the curves cover the start of each trial, around target onset, "
                  "and fewer trials.", y=6.15)
    notes(s, "Indigo: in each fold the state with the largest mean weight from go to 300 ms after go; ochre: of the other "
             "three, the largest from 250 to 450 ms after touch (the rule approved for the recordings' figure). Mean weight "
             f"of the indigo state from 0 to 300 ms after go: null {min(f['move_mean'] for f in N):.2f} to "
             f"{max(f['move_mean'] for f in N):.2f}, recordings {min(f['move_mean'] for f in R):.2f} to "
             f"{max(f['move_mean'] for f in R):.2f}. The rule picks the largest of four curves in the window it is then "
             "measured in, so both are biased upward; four equal weights are 0.25. In "
             f"{len(late)} of 5 null folds the indigo state's highest mean weight is at the start of the window "
             f"({min(f['move_peak'] for f in late):.2f} to {max(f['move_peak'] for f in late):.2f} at "
             f"{min(f['move_peak_ms'] for f in late):+.0f} to {max(f['move_peak_ms'] for f in late):+.0f} ms from go): "
             f"target onset is a median {-tg['median']:.0f} ms before go ({-tg['p95']:.0f} to {-tg['p5']:.0f} ms, 5th to "
             f"95th percentile), and a trial's weights start only w samples in ({wl * figb.s24.DT:.0f} ms at w = {wl}), "
             "so fewer trials enter "
             f"there (at least {min(f['min_trials_go'] for f in N)}). Why one state holds most of the weight there on the "
             "null was not looked into. Means over trials; the folds share training trials. Source: out/24_ios_null.pkl "
             "through scripts/make_deck_figures_b.py. MATH §15.12 readout 3.")


def open_slide(d, nums):
    r1 = nums["readout1"]
    s = d.slide("Open questions")
    d.text(s, [f"What the null leaves ({num(r1['diff'])} nats/sample): a network that changes, or changes in the wave's "
               "timing or shape, sizes that differ between channels, drift?",
               "What model B's four states look like, and whether they match the 16-bin states: not looked at yet",
               "Single trials: the weights shown are means over trials",
               "11-11 light trials: no stable set. Add the light as an input?",
               "One monkey so far, and model B and its null on one session"], 1.5, 4.5, size=24)
    notes(s, "MATH §15.11 and §15.12 list what B on 11-12 and its null do not show; docs/explainers/b-ios-1112.md and "
             "docs/explainers/null-1112.md, 'Not verified'.")


def move_section(d, n_new):
    """Put the new slides right after slide AFTER of the 5 November deck."""
    ids = d.p.slides._sldIdLst
    new = list(ids)[BASE_SLIDES:]
    assert len(new) == n_new
    for k, el in enumerate(new):
        ids.remove(el)
        ids.insert(AFTER + k, el)


def build():
    with open(NUMBERS) as fh:
        nums = json.load(fh)
    c13, c14 = az.load()
    d = base_deck()
    summary_slide(d, nums)
    stable_state_slides(d, c13, c14)
    evoked_slides(d)
    model_b_slide(d, nums)
    b_gain_slide(d, nums)
    b_weights_slide(d, nums)
    null_slide(d)
    null_gain_slide(d, nums)
    null_weights_slide(d, nums)
    open_slide(d, nums)
    n_new = len(d.p.slides) - BASE_SLIDES
    move_section(d, n_new)
    for slide in d.p.slides:        # connectors inherit a soft shadow from the default theme, which blurs thin lines
        for ref in slide._element.iter("{http://schemas.openxmlformats.org/drawingml/2006/main}effectRef"):
            ref.set("idx", "0")
    d.p.save(OUT)
    print("wrote", OUT, len(d.p.slides), "slides,", n_new, "new after slide", AFTER)


if __name__ == "__main__":
    build()
