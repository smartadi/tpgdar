r"""A trimmed talk on TP-GDAR and model B for the Yazdan lab meeting (2026-12-15): one point per slide, every figure in the
lab style (steinmetzlab_style, talk), Arial throughout.  Aditya asked: "gimme a updated clean version of the one drive ppt";
his answers: "Trimmed talk, new file (Recommended)" and "Yazdan lab meeting (Recommended)" (L-2026-12-15-b).

It does not change the 51-slide deck (TP-GDAR_IOS_Reach_2026-12-14.pptx, the OneDrive TP-GDAR_IOS_Reach.pptx).  It reads the
text and speaker notes of the slides it keeps from that file, so no number is retyped, and puts lab-style figures in place
of the old ones:
  older slides:   figures/talk/<name>.png, redrawn from figures/deck/<name>.json by scripts/make_talk_figures.py
  model B slides: the slide builders of scripts/make_ios_update_deck.py (figures of scripts/make_deck_figures_b.py)
  the null trace: figures/explainer/ex_null_trace.png (scripts/make_explainer_figures.py)
Left out on purpose (still in the 51-slide file): the setup and the papers, the TP paper's math, the joint-fit math, the
state maps and spectra, the bins and stability slides, the first null's design and weights, and the control example.
Slide text Claude drafted keeps its draft mark in the notes (hub-writing.md).

Run:  .venv\Scripts\python scripts/make_talk_figures.py
      .venv\Scripts\python scripts/make_deck_figures_b.py
      .venv\Scripts\python scripts/make_explainer_figures.py
      .venv\Scripts\python scripts/make_ios_talk_deck.py
Outputs:
  TP-GDAR_IOS_Reach_talk_2026-12-15.pptx   the talk, in the repo; copy it to OneDrive\Talks by hand (this script never
                                           touches OneDrive)
"""

import importlib
import json
import os
import sys

from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the caches pickle gdar_tp objects
from make_tp_math_deck import LEFT, MUTED, ROOT, Deck, title_slide  # noqa: E402

az = importlib.import_module("make_azadeh_explainer_deck")
upd = importlib.import_module("make_ios_update_deck")

SRC = os.path.join(ROOT, "TP-GDAR_IOS_Reach_2026-12-14.pptx")
OUT = os.path.join(ROOT, "TP-GDAR_IOS_Reach_talk_2026-12-15.pptx")
TALK = os.path.join(ROOT, "figures", "talk")
TRACE = os.path.join(ROOT, "figures", "explainer", "ex_null_trace.png")
SLIDE_W = 13.333
REDRAWN = ("Figure redrawn in the lab style from figures/deck/{0}.json by scripts/make_talk_figures.py; same numbers as the "
           "old figure.")

# (slide number in the 51-slide file, its title there, the figure, layout): checked against the file before use
KEPT = {
    "task": (2, "The task: a 4-target center-out reach", "ios_reach", "full"),
    "spectrum": (6, "Spectrum by phase: low frequencies fall in movement", "spectra_phase", "full"),
    "gdar": (15, "One GDAR fitted to this day", "gdar_fit", "full"),
    "tp": (16, "TP-GDAR: three GDARs, mixed across the trial", "tp_mix_r3", "full"),
    "tp_gain": (24, "TP beats one GDAR on held-out trials and unseen task times", "tp_vs_gdar_r3", "full"),
    "states": (30, "One state for hold, one for move", "hull_weights_r3", "full"),
    "single": (33, "The blend can be read off 60 ms of one trial", "single_trial_r3", "full"),
    "single_gain": (34, "...and predicts the next sample better than the clock", "single_trial_gain", "left"),
    "wave": (35, "The evoked response: a wave that repeats on every trial", "ev_wave", "full"),
    "steps": (37, "noart has steps at 0 and 900 ms that the raw LFP doesn't", "ev_steps", "full"),
    "null1": (39, "First null test: how much of the gain the wave alone gives", "ev_null_gain", "full"),
}
# what the error bars or bands are, added to the caption (traced to the code that made them, L-2026-12-15-e)
ERRORS = {
    "tp": "Bands: jackknife SE over the 5 training sets (script 13).",
    "states": "Bands: jackknife SE over the 5 training sets (script 13).",
    "tp_gain": "Error bars: SE over the 320 trials (script 12's _gain). Right panel: evoked left in, no error bars in its data.",
    "single_gain": "No error bars: the figure's data hold none. The notes give SE over the 5 folds, for evoked left in only.",
    "null1": "All bars: rank 3. No error bars: the figure's data hold none. The notes give SE over the 5 folds.",
}


def size_in(path):
    """Width and height in inches of a PNG saved by sls.save (its dpi is in the file), so it goes in at the drawn size."""
    im = Image.open(path)
    dx, dy = im.info["dpi"]
    return im.size[0] / dx, im.size[1] / dy


def source_text(src):
    """The title, the text boxes (other than the title) and the notes of a slide of the 51-slide file."""
    title = src.shapes.title.text_frame.text
    texts = [sh.text_frame.text for sh in src.shapes
             if sh.has_text_frame and sh != src.shapes.title and len(sh.text_frame.text.strip()) > 25]
    notes = src.notes_slide.notes_text_frame.text if src.has_notes_slide else ""
    return title, texts, notes


def sentences(text):
    """A text box's lines joined into one caption, each line ending as a sentence."""
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    return " ".join(ln if ln[-1] in ".:;!?)" else ln + "." for ln in lines)


def fit_titles(p, size=28, shift=0.1):
    """Titles up to two lines at 28 pt in a taller box, and everything else 0.1 in lower, so no title touches a figure."""
    for slide in list(p.slides)[1:]:
        title = slide.shapes.title
        # all four set: a placeholder that inherits its place from the layout gets width 0 if only top and height are set
        title.left, title.width = Inches(LEFT), Inches(SLIDE_W - 2 * LEFT)
        title.top, title.height = Inches(0.22), Inches(1.0)
        for para in title.text_frame.paragraphs:
            for r in para.runs:
                r.font.size = Pt(size)
        for sh in slide.shapes:
            if sh != title:
                sh.top = sh.top + Inches(shift)


def reuse(d, srcs, key):
    n, want, fig, layout = KEPT[key]
    title, texts, old_notes = source_text(srcs[n - 1])
    assert title == want, (n, title)
    path = os.path.join(TALK, fig + ".png")
    w, h = size_in(path)
    s = d.slide(title)
    extra = ERRORS.get(key, "")
    if layout == "full":
        y = 1.25
        s.shapes.add_picture(path, Inches((SLIDE_W - w) / 2), Inches(y), width=Inches(w))
        cap = " ".join(sentences(t) for t in texts)
        az.caption(d, s, (cap + " " + extra).strip(), y=min(y + h + 0.08, 6.6))
    else:
        x = LEFT - 0.1
        s.shapes.add_picture(path, Inches(x), Inches(1.35), width=Inches(w))
        items = [p for t in texts for p in t.split("\n") if p.strip()]
        d.text(s, items, 1.45, 4.8, x=x + w + 0.3, w=SLIDE_W - x - w - 0.6, size=19)
        if extra:
            az.caption(d, s, extra)
    s.notes_slide.notes_text_frame.text = (old_notes + "\n\n" if old_notes else "") + REDRAWN.format(fig)
    return s


def trace_slide(d):
    w, h = size_in(TRACE)
    s = d.slide("The null keeps each trial's timing and the mean evoked wave")
    s.shapes.add_picture(TRACE, Inches((SLIDE_W - w) / 2), Inches(1.25), width=Inches(w))
    az.caption(d, s, "Top: one trial and channel, recording (black) and null (gray), with that trial's target, go and touch. "
                     "Bottom: the same channel, mean of the 320 trials; dashed lines at target and the median go and touch.",
               y=min(1.25 + h + 0.08, 6.6))
    az.notes(s, "Channel: the one whose trial-mean recording has the largest range; trial: the median go time (rules fixed "
                "before plotting). The single trials differ because the null's noise is drawn apart from the recording; the "
                "means agree because the fitted sizes average about 1 (MATH §15.12, As coded). Source: "
                "scripts/make_explainer_figures.py, from script 12's load and out/25_null.npz.")


def summary_slide(d, nums):
    key = "B with kicks, L = 3 less fixed + kicks, L = 3"
    rec, nul, r1 = nums["gains"][key], nums["null"]["gains"][key], nums["readout1"]
    s = d.slide("Summary")
    d.text(s, [f"A blend of 4 networks, read from each trial's own data, predicts held-out trials {upd.fmt(rec)} "
               "nats/sample better than one fixed network with event kicks",
               f"On a fixed network plus each trial's evoked wave at its own size, the same model gains {upd.fmt(nul)}",
               f"The recordings exceed that null by {upd.num(r1['diff'])} ({r1['se_diff']:.3f}), in every test fold: the "
               "wave's changing size gives part of the gain, not most of it",
               "What is left could be a network that changes, or what the null lacks: changes in the wave's timing or "
               "shape, channel-specific sizes, drift"], 1.5, 4.8, size=24)
    az.notes(s, "Monkey H, 2021-11-12, 320 trials, 5 test folds, SE over trials. MATH §15.11 and §15.12. Source: "
                "out/24_ios.log and out/24_ios_null.log through scripts/make_deck_figures_b.py (figures/deck/b_numbers.json).")


def arial(p):
    """Arial on every run of every text box and table (hub-figures.md); equations are pictures and keep their font."""
    for slide in p.slides:
        for sh in slide.shapes:
            frames = []
            if sh.has_text_frame:
                frames.append(sh.text_frame)
            if getattr(sh, "has_table", False) and sh.has_table:
                frames += [c.text_frame for row in sh.table.rows for c in row.cells]
            for tf in frames:
                for para in tf.paragraphs:
                    for r in para.runs:
                        r.font.name = "Arial"


def build():
    with open(upd.NUMBERS) as fh:
        nums = json.load(fh)
    srcs = list(Presentation(SRC).slides)
    assert len(srcs) == 51, len(srcs)
    d = Deck()
    title_slide(d, "TP-GDAR on IOS Reach: network states and two null tests",
                "Monkey H, 2021-11-12. Yazdan lab meeting, December 2026")
    for ph in d.p.slides[-1].placeholders:
        for para in ph.text_frame.paragraphs:
            for r in para.runs:
                if ph.placeholder_format.idx != 0:
                    r.font.color.rgb = MUTED
    for key in ("task", "spectrum", "gdar", "tp", "tp_gain", "states", "single", "single_gain", "wave", "steps", "null1"):
        reuse(d, srcs, key)
    upd.model_b_slide(d, nums)
    upd.b_gain_slide(d, nums)
    upd.b_weights_slide(d, nums)
    upd.null_slide(d)
    trace_slide(d)
    upd.null_gain_slide(d, nums)
    upd.null_weights_slide(d, nums)
    summary_slide(d, nums)
    upd.open_slide(d, nums)
    arial(d.p)
    fit_titles(d.p)
    for slide in d.p.slides:        # connectors inherit a soft shadow from the default theme, which blurs thin lines
        for ref in slide._element.iter("{http://schemas.openxmlformats.org/drawingml/2006/main}effectRef"):
            ref.set("idx", "0")
    d.p.save(OUT)
    print("wrote", OUT, len(d.p.slides), "slides")


if __name__ == "__main__":
    build()
