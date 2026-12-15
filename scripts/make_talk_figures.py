r"""Talk-size redraws of twelve older deck figures in the Steinmetz lab style, from their JSON panel specs.

The older deck figures were drawn as PowerPoint shapes from figures/deck/<name>.json by scripts/deck_native.py.  This
script draws the same numbers with matplotlib and steinmetzlab_style (sls.use("talk", fontsize=18)) for the trimmed
lab-meeting deck.  Nothing is fitted, recomputed, smoothed or rescaled: every plotted value is read from the spec.  The
choices made here are display choices only: ticks that cover the drawn data, colour limits rounded up to a round number,
label positions, the lab palette, and which spec texts stay.

Colours follow the one scheme of the whole talk, shared with the approved model B figures (asked for on 2026-12-15): a
colour is the task phase a thing belongs to.  Move = indigo, hold = teal, plan = sky, post = ochre; any other state is
gray; conditions (evoked left in or removed, noart, example channels, model variants) are black and grays; raw LFP is
rose, the one colour no phase uses.
COLOURS maps each spec colour to its talk colour figure by figure, since in one spec one colour is one thing.  The
spec's dark gray event and zero lines are drawn in the lab's one reference-line style (sls.reference_line).

Run:  .venv\Scripts\python scripts/make_talk_figures.py [name ...]
      (no names: all twelve.  Reads figures/deck/<name>.json, written by make_deck_figure_ios.py, make_deck_figure_spectra.py,
      make_deck_figures_real.py, make_deck_figures_r3.py, make_deck_figures_hull.py and make_deck_figures_evoked.py.)
Outputs (in figures/talk/, git-ignored; each figure as <name>.pdf, vector, and <name>.png, on white):
  ios_reach          trial timeline (hold, target on, go cue, touch), and channels A6, B2, B9 in one trial and in the trial
                     average, aligned at the go cue, with 200 ms and 50 uV scale bars
  spectra_phase      LFP power against frequency in the hold, plan, move and post phases, and each phase's change from hold
  graph_array        the electrode positions with their neighbour edges, and the adjacency matrix A
  gdar_fit           GDAR's lag-1 matrix A_1 (off-graph entries gray), and its edge weights summed over lags on the array
  tp_mix_r3          rank 3, evoked left in: the three vertices' edge maps (summed over lags, one shared scale) and their
                     weights across the 16 bins of the trial, band = jackknife SE over 5 training splits
  tp_vs_gdar_r3      held-out gain over GDAR of rank 3 and of separate fits, on 4 phases and on 12 time bins (whiskers =
                     across-trial SEM), and on task time bins left out of the fit
  hull_weights_r3    rank 3 hull, four vertex weights across the trial, evoked left in and removed (band = jackknife SE
                     over 5 training splits)
  single_trial_r3    held-out trial 247: each vertex's weight read from 60 ms of data (solid) and the clock (dashed); and
                     vertex 4's mean weight in the early, middle and late thirds of go times, dashed at each third's mean go
  single_trial_gain  held-out gain over GDAR of the clock weights and of weights read from 30, 60 and 120 ms of past data,
                     evoked left in and removed (the spec has no error values)
  ev_wave            trial-mean LFP of three channels with the fitted evoked wave, and the RMS over channels of the trial
                     mean for noart and raw LFP (the spec's evoked-removed and null lines are left out)
  ev_steps           median absolute sample-to-sample change at 1 kHz around target onset and around 900 ms, noart against
                     raw LFP, dashed at the edges of the span of targets the mask drops
  ev_null_gain       held-out gain over GDAR of rank 3 on the recordings and on the null data, without and with the 1-bin
                     overlap and step mask (the spec has no error values)
  _contact.png       all twelve PNGs small on one sheet, for review only
The sls.check_figure issues of each figure are printed.
"""

import json
import os
import sys

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import ListedColormap, Normalize, to_hex, to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, HPacker, TextArea, VPacker  # noqa: E402
from matplotlib.ticker import NullLocator  # noqa: E402

import steinmetzlab_style as sls  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPECS = os.path.join(ROOT, "figures", "deck")
OUT = os.path.join(ROOT, "figures", "talk")

NAMES = ("ios_reach", "spectra_phase", "graph_array", "gdar_fit", "tp_mix_r3", "tp_vs_gdar_r3", "hull_weights_r3",
         "single_trial_r3", "single_trial_gain", "ev_wave", "ev_steps", "ev_null_gain")
SIZE_MM = {name: (300, 125) for name in NAMES}
SIZE_MM["single_trial_gain"] = (150, 120)

TALK_PT = 18          # axis labels and titles; tick labels follow at 18 * 14/16 = 15.75 pt
LABEL_PT = 16         # text on the data
MIN_FONT = 14         # the smallest text allowed, as in scripts/make_deck_figures_b.py
LINE_GAP = 1.2        # stacked labels: one line every 1.2 font sizes

INDIGO, OCHRE = sls.PAIR
TEAL, SKY = sls.PALETTE["teal"], sls.PALETTE["sky"]
GRAY = sls.GRAY
INK = "0.15"          # marks that encode no category (electrodes, adjacency, scale bars, schematic ticks)
OFF_GRAPH = "0.88"    # matrix entries and edge casings that are not on the graph

# The talk's scheme.  Task phases and the states that belong to them:
MOVE, HOLD, PLAN, POST = INDIGO, TEAL, SKY, OCHRE
OTHER = "0.5"                         # a state that is neither the move nor the hold state, alone in its panel
OTHER_DARK, OTHER_LIGHT = "0.3", "0.58"   # two such states in one panel
# Conditions:
LEFT_IN, REMOVED = "black", "0.58"    # evoked left in, evoked removed
RAW = sls.PALETTE["rose"]             # raw LFP (noart is black); rose so that sky means only the plan phase


def tint(color, shade):
    """The colour blended with white, as the source scripts make lighter shades: shade * colour + (1 - shade) * white."""
    return to_hex(np.array(to_rgb(color)) * shade + (1 - shade))


def readable(color):
    """The colour for text that names a line: the line's own colour, darkened (times 0.7) if its relative luminance is
    above 0.35, so that light lines (sky, light gray) still get text with about 3:1 contrast on white."""
    rgb = np.array(to_rgb(color))
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return to_hex(rgb * 0.7) if lin @ np.array([0.2126, 0.7152, 0.0722]) > 0.35 else color


BLUE, ORANGE, GREEN, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
SPEC_GRAY, SPEC_BLACK = "#8a8f98", "#0b0b0b"
# Spec colour -> talk colour, figure by figure (in one spec, one colour is one thing).  An unknown colour stops the script.
COLOURS = {
    "ios_reach": {BLUE: "black", ORANGE: "black", SPEC_GRAY: GRAY, SPEC_BLACK: "black"},   # single trial, trial average
    "spectra_phase": {SPEC_GRAY: HOLD, BLUE: PLAN, ORANGE: MOVE, GREEN: POST},
    "graph_array": {},
    "gdar_fit": {},
    "tp_mix_r3": {BLUE: HOLD, ORANGE: OTHER, GREEN: MOVE},                    # vertex 1 hold, vertex 3 move
    "tp_vs_gdar_r3": {BLUE: LEFT_IN, ORANGE: REMOVED, GREEN: "0.35", SPEC_GRAY: GRAY},   # c: TP rank 3, that bin, neighbour
    "hull_weights_r3": {BLUE: OTHER_DARK, ORANGE: OTHER_LIGHT, GREEN: HOLD, PURPLE: MOVE},   # vertex 3 hold, 4 move
    "single_trial_r3": {BLUE: OTHER_DARK, ORANGE: OTHER_LIGHT, GREEN: HOLD, PURPLE: MOVE,
                        "#998de4": tint(MOVE, 0.7), "#c8c2f1": tint(MOVE, 0.45)},   # middle and early go thirds
    "single_trial_gain": {BLUE: LEFT_IN, ORANGE: REMOVED},
    "ev_wave": {BLUE: "black", ORANGE: "0.3", GREEN: "0.58", SPEC_BLACK: "black", SPEC_GRAY: RAW},   # channels 5, 3, 2
    "ev_steps": {BLUE: "black", SPEC_GRAY: RAW, ORANGE: "0.5"},             # noart, raw LFP, dropped-span edges
    "ev_null_gain": {BLUE: LEFT_IN, ORANGE: REMOVED},
}
REFERENCE_SPEC = {"#52514e", "#555555"}      # the spec's event and zero lines: drawn as sls reference lines
_drawing = [None]                            # the figure being drawn, set by main(), so lab() reads its row of COLOURS


def lab(color):
    table = COLOURS[_drawing[0]]
    c = color.lower()
    if c not in table:
        raise KeyError(f"{_drawing[0]}: spec colour {c} has no talk colour; add it to COLOURS")
    return table[c]


def load(name):
    with open(os.path.join(SPECS, name + ".json"), encoding="utf-8") as fh:
        return json.load(fh)


def arr(values):
    """Spec list as floats, null as NaN (a gap in the line)."""
    return np.array([np.nan if v is None else v for v in values], float)


def cap(text):
    """Sentence case: the first letter upper case, the rest as the spec wrote it."""
    return text[:1].upper() + text[1:]


# ------------------------------------------------------------------------------------------------ axes


def tick_text(t):
    s = f"{t:g}"
    return "0" if s in ("-0", "0") else s.replace("-", "−")


def nice_ticks(lo, hi, most=6):
    """Evenly spaced round ticks whose ends cover [lo, hi]: the least unused range (in 5% steps), then the fewest ticks."""
    best = None
    for k in range(-4, 5):
        for m in (1, 2, 2.5, 5):
            step = m * 10.0 ** k
            t0 = np.floor(lo / step + 1e-9) * step
            t1 = np.ceil(hi / step - 1e-9) * step
            n = int(round((t1 - t0) / step)) + 1
            if not 3 <= n <= most:
                continue
            key = (round(20 * ((t1 - t0) - (hi - lo)) / (t1 - t0)), n)
            if best is None or key < best[0]:
                best = (key, [float(np.round(t0 + i * step, 10)) for i in range(n)])
    return best[1]


def set_axis(ax, which, ticks, labels=None, pad=0.02, log=False, trim=True):
    """Ticks, limits a little past the end ticks (so end markers stay whole), and the axis line from end tick to end tick."""
    if log:
        a, b = np.log10(ticks[0]), np.log10(ticks[-1])
        lim = (10 ** (a - pad * (b - a)), 10 ** (b + pad * (b - a)))
    else:
        span = ticks[-1] - ticks[0]
        lim = (ticks[0] - pad * span, ticks[-1] + pad * span)
    labels = [tick_text(t) for t in ticks] if labels is None else labels
    if which == "x":
        ax.set_xticks(ticks, labels)
        ax.set_xlim(lim)
        ax.xaxis.set_minor_locator(NullLocator())
    else:
        ax.set_yticks(ticks, labels)
        ax.set_ylim(lim)
        ax.yaxis.set_minor_locator(NullLocator())
    if trim:
        sls.spines_to_ticks(ax, ("bottom",) if which == "x" else ("left",))


def apart(ax, pt=8):
    """Move the two axis lines apart at the corner, so the first tick labels of x and y don't collide (as figures b)."""
    for side in ("left", "bottom"):
        ax.spines[side].set_position(("outward", pt))


def phase_axis(ax, groups, pad=0.02):
    """Bins 0..n-1 in named groups: ticks at the group edges, the names centred between them, the inner edges dashed."""
    sizes = [int(k) for _, k in groups]
    edges = np.concatenate([[0], np.cumsum(sizes)]) - 0.5
    centres = (edges[:-1] + edges[1:]) / 2
    ax.set_xticks(edges, [""] * len(edges))
    ax.set_xticks(centres, [cap(g) for g, _ in groups], minor=True)
    ax.tick_params(axis="x", which="minor", length=0)
    span = edges[-1] - edges[0]
    ax.set_xlim(edges[0] - pad * span, edges[-1] + pad * span)
    sls.spines_to_ticks(ax, ("bottom",))
    return edges


def weight_axis(ax, bands):
    """Weights lie in 0..1, but their +-SE bands spill past 0 and 1.  The axis line covers the bands (rounded out to 0.05)
    instead of stopping at the 0 and 1 ticks, so no band hangs past the end of the axis (a spine preference left on
    purpose)."""
    lo = np.floor(min(bands) / 0.05 - 1e-9) * 0.05
    hi = np.ceil(max(bands) / 0.05 + 1e-9) * 0.05
    ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.spines["left"].set_bounds(lo, hi)
    return lo, hi


def stack(ax, items, x, y, ha="left", coords="data", fontsize=LABEL_PT):
    """Labels in their lines' colours (readable()) in a column, the first with its top at (x, y), the rest below."""
    for i, (text, color) in enumerate(items):
        ax.annotate(text, xy=(x, y), xycoords=coords, xytext=(0, -i * LINE_GAP * fontsize), textcoords="offset points",
                    ha=ha, va="top", fontsize=fontsize, color=readable(color), annotation_clip=False)


def line_sample(color, ls="-", lw=2.0, width=24, height=10):
    box = DrawingArea(width, height, 0, 0)
    box.add_artist(Line2D([0, width], [height / 2, height / 2], color=color, ls=ls, lw=lw))
    return box


def key_row(pieces, sep=6):
    """One row of a key: strings (text, colour) and line samples, packed left to right."""
    kids = [TextArea(p[0], textprops=dict(color=readable(p[1]), fontsize=LABEL_PT)) if isinstance(p, tuple) else p
            for p in pieces]
    return HPacker(children=kids, align="center", pad=0, sep=sep)


def key_above(ax, rows, x=1.0, loc="lower right"):
    """Rows of a key above the axes, right-aligned to its right edge."""
    box = VPacker(children=rows, align="right", pad=0, sep=4)
    anchored = AnchoredOffsetbox(loc=loc, child=box, pad=0, borderpad=0, frameon=False, bbox_to_anchor=(x, 1.02),
                                 bbox_transform=ax.transAxes)
    ax.add_artist(anchored)


def cell(fig, gs, panel, **kw):
    r, c, rs, cs = panel["cell"]
    return fig.add_subplot(gs[r:r + rs, c:c + cs], **kw)


def round_up(v):
    """The smallest 1, 2, 2.5 or 5 times a power of ten at or above v: a round colour limit that clips nothing new."""
    k = np.floor(np.log10(v))
    for m in (1, 2, 2.5, 5, 10):
        if m * 10 ** k >= v * (1 - 1e-12):
            return float(m * 10 ** k)


def end_labels(half, over_lo=False, over_hi=False):
    lo, hi = tick_text(-half), tick_text(half)
    return ("≤" + lo if over_lo else lo, "≥" + hi if over_hi else hi)


# ------------------------------------------------------------------------------------------------ pieces


def network(ax, panel, norm=None, node_size=40, node_fill="white", node_edge=INK, edge_color=GRAY, edge_lw=2.0):
    """Electrodes at their spec positions and the graph's edges, coloured by edge value when the spec gives values.

    Edge width is 1 + 5 |value| / vmax pt, the spec's own rule (deck_native._network).  Each coloured edge sits on a light
    gray casing 1.5 pt wider, so an edge near 0 (white on the diverging map) still shows where the graph has an edge.
    """
    pos = np.array(panel["pos"], float)
    segs = pos[np.array(panel["edges"], int)]
    vals = panel.get("edge_values")
    lc = None
    if vals is None:
        ax.add_collection(LineCollection(segs, colors=edge_color, linewidths=edge_lw, zorder=1))
    else:
        v = np.array(vals, float)
        widths = 1.0 + 5.0 * np.abs(v) / panel["vmax"]
        ax.add_collection(LineCollection(segs, colors=OFF_GRAPH, linewidths=widths + 1.5, capstyle="round", zorder=1))
        lc = LineCollection(segs, cmap=sls.cmap_diverging(), norm=norm, linewidths=widths, capstyle="round", zorder=2)
        lc.set_array(v)
        ax.add_collection(lc)
    ax.scatter(pos[:, 0], pos[:, 1], s=node_size, c=node_fill, edgecolors=node_edge, linewidths=1.0, zorder=3)
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.margins(0.06)
    ax.axis("off")
    return lc


def matrix(ax, panel, half=None):
    """The spec's 22 x 22 matrix, rows and columns in electrode order.  Exact zeros are off-graph entries (gray)."""
    m = np.array(panel["values"], float)
    if panel.get("binary"):
        im = ax.imshow(m, cmap=ListedColormap([OFF_GRAPH, INK]), vmin=0, vmax=1, interpolation="nearest")
    else:
        cmap = sls.cmap_diverging()
        cmap.set_bad(OFF_GRAPH)
        im = ax.imshow(np.ma.masked_equal(m, 0.0), cmap=cmap, vmin=-half, vmax=half, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel("Electrode")
    ax.set_ylabel("Electrode")
    return im


def weight_lines(ax, series, band=True, ms=5):
    """Weight per bin with its +-err band (jackknife SE in the specs); returns the band ends."""
    ends = []
    for s in series:
        y, e = arr(s["y"]), arr(s["err"])
        x = np.arange(len(y))
        c = lab(s["color"])
        if band:
            ax.fill_between(x, y - e, y + e, color=c, alpha=0.2, lw=0, zorder=1)
        ax.plot(x, y, "-o", color=c, lw=s.get("width", 2.4), ms=ms, zorder=2, clip_on=False)
        ends += [np.nanmin(y - e), np.nanmax(y + e)]
    return ends


def event_lines(ax, xs):
    for x in xs:
        sls.reference_line(ax, x=x)


def wrap(text, longest=12):
    """Break a long category name into two lines at the space nearest its middle (the later one on a tie)."""
    if len(text) <= longest or " " not in text:
        return text
    spaces = [i for i, ch in enumerate(text) if ch == " "]
    i = min(spaces, key=lambda s: (abs(s - len(text) / 2), -s))
    return text[:i] + "\n" + text[i + 1:]


def bars(ax, panel, width=0.38):
    """Two series side by side in each category, on a categorical axis (string categories), the x axis line at 0."""
    cats = [wrap(cap(c)) for c in panel["categories"]]
    series = panel["series"]
    for k, s in enumerate(series):
        ax.bar(cats, s["values"], width=-width if k == 0 else width, align="edge", color=lab(s["color"]), lw=0)
    ax.spines["bottom"].set_position(("data", 0))
    ax.tick_params(axis="x", length=0)
    return cats


# ------------------------------------------------------------------------------------------------ figures


def draw_ios_reach(spec):
    """Polish only.  Timeline as a schematic; the trace panels get scale bars (200 ms and the spec's 50 uV) in place of the
    x axis, since the events are marked on the traces."""
    fig = sls.figure(*SIZE_MM["ios_reach"])
    gs = fig.add_gridspec(2, 2, width_ratios=spec["col_widths"], height_ratios=spec["row_heights"])
    tl, one, avg = spec["panels"]

    ax = cell(fig, gs, tl)
    for s in tl["series"]:
        ax.plot(s["x"], s["y"], color=lab(s["color"]), lw=s["width"], ls="--" if s["line"] == "dash" else "-",
                solid_capstyle="butt", zorder=1)
    ev = sorted({x for s in tl["series"] for x in s["x"]})
    ax.plot(ev, [0] * len(ev), ls="none", marker="|", ms=22, mew=2.5, color=INK, zorder=2)
    for t in tl["texts"]:
        ax.text(t["x"], t["y"], cap(t["text"]), ha="center", va="bottom" if t["y"] > 0 else "top", fontsize=LABEL_PT,
                color=INK)
    ax.set_xlim(tl["xlim"])
    ax.set_ylim(tl["ylim"])
    ax.axis("off")
    ax.set_title(cap(tl["title"]), loc="left", pad=LINE_GAP * LABEL_PT + 4)   # level with the trace panel titles

    axes = [cell(fig, gs, one), cell(fig, gs, avg)]
    for ax, p in zip(axes, (one, avg)):
        bar = None
        for s in p["series"]:
            if s["name"].endswith("scale"):
                bar = s
            elif s["line"] == "dash":         # target on, go cue, touch
                ax.plot(s["x"], s["y"], zorder=0.5, **sls.REFERENCE_STYLE)
            else:
                ax.plot(s["x"], s["y"], color=lab(s["color"]), lw=s["width"], zorder=2)
        line_top = max(s["y"][1] for s in p["series"] if s["line"] == "dash")
        for t in p["texts"]:
            if t["text"].endswith("V"):       # the spec's "50 uV": drawn with the scale bar below
                continue
            if t["y"] > line_top:             # an event name: just above its line, clear of the traces
                ax.annotate(cap(t["text"]), xy=(t["x"], line_top), xytext=(0, 2), textcoords="offset points",
                            ha="center", va="bottom", fontsize=LABEL_PT, color=INK, annotation_clip=False)
            else:                             # a channel name, where the spec puts it
                ax.text(t["x"], t["y"], t["text"], ha="center", va="center", fontsize=LABEL_PT, color=INK)
        x0, (y0, y1) = bar["x"][0], bar["y"]
        ax.plot([x0, x0], [y0, y1], color="black", lw=2, solid_capstyle="butt", clip_on=False)
        ax.plot([x0 - 200, x0], [y0, y0], color="black", lw=2, solid_capstyle="butt", clip_on=False)
        ax.annotate(f"{y1 - y0:g} µV", xy=(x0, (y0 + y1) / 2), xytext=(sls.SCALEBAR_GAP_PT + 1, 0),
                    textcoords="offset points", ha="left", va="center", fontsize=LABEL_PT, annotation_clip=False)
        ax.annotate("200 ms", xy=(x0 - 100, y0), xytext=(0, -sls.SCALEBAR_GAP_PT - 1), textcoords="offset points",
                    ha="center", va="top", fontsize=LABEL_PT, annotation_clip=False)
        ax.set_xlim(p["xlim"])
        ax.set_ylim(p["ylim"])
        ax.axis("off")
        ax.set_title(cap(p["title"]), loc="left", pad=LINE_GAP * LABEL_PT + 4)   # above the event names
    return fig


def draw_spectra_phase(spec):
    """Polish only.  Titles dropped (the y labels say the same); the legend becomes coloured phase names in the first panel."""
    fig = sls.figure(*SIZE_MM["spectra_phase"])
    gs = fig.add_gridspec(*spec["grid"])
    axes = []
    for p in spec["panels"]:
        ax = cell(fig, gs, p)
        axes.append(ax)
        ax.set_xscale("log")
        for s in p["series"]:
            ax.plot(s["x"], s["y"], color=lab(s["color"]), lw=s["width"], zorder=2)
        y = np.concatenate([arr(s["y"]) for s in p["series"]])
        set_axis(ax, "x", [3, 10, 30, 100], log=True)
        set_axis(ax, "y", nice_ticks(np.nanmin(y), np.nanmax(y)))
        for h in p.get("hlines") or []:
            sls.reference_line(ax, y=h["y"])
        apart(ax)
        ax.set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("Power (dB)")
    axes[1].set_ylabel("Change from hold (dB)")
    names = [(cap(s["name"]), lab(s["color"])) for s in spec["panels"][0]["series"]]
    stack(axes[0], names, 1.0, 1.0, ha="right", coords="axes fraction")
    return fig


def draw_graph_array(spec):
    """Polish only.  Electrodes and adjacency drawn in ink: the spec's blue encoded nothing (every node value is 1)."""
    fig = sls.figure(*SIZE_MM["graph_array"])
    gs = fig.add_gridspec(*spec["grid"], width_ratios=spec["col_widths"])
    net, adj = spec["panels"]
    ax = cell(fig, gs, net)
    network(ax, net, node_size=150, node_fill=INK, node_edge="white", edge_color=GRAY, edge_lw=2.0)
    ax.set_title(cap(net["title"]), loc="left")
    ax = cell(fig, gs, adj)
    matrix(ax, adj)
    ax.set_title(adj["title"], loc="left")
    return fig


def draw_gdar_a1(spec):
    """Polish only.  Each panel keeps its own colour scale (the two ranges differ about 10-fold, as the spec says), now with
    numbers on the bars.  Colour limits are the spec's vmax rounded up: 0.218 to 0.25 and 0.0183 to 0.02.  As in the spec,
    the diagonal of A_1 is far past the top of the scale."""
    fig = sls.figure(*SIZE_MM["gdar_fit"])
    gs = fig.add_gridspec(*spec["grid"], width_ratios=spec["col_widths"])
    mat, net = spec["panels"]
    m = np.array(mat["values"], float)
    half = round_up(mat["vmax"])
    ax = cell(fig, gs, mat)
    im = matrix(ax, mat, half)
    ax.set_title("$A_1$", loc="left")
    sls.colorbar(im, ax, label="Weight", end_labels=end_labels(half, m.min() < -half, m.max() > half), shrink=0.6)
    ax = cell(fig, gs, net)
    v = np.array(net["edge_values"], float)
    half_e = round_up(net["vmax"])
    lc = network(ax, net, norm=Normalize(-half_e, half_e), node_size=60)
    ax.set_title(cap(net["title"]), loc="left")
    sls.colorbar(lc, ax, label="Edge weight", end_labels=end_labels(half_e, v.min() < -half_e, v.max() > half_e),
                 shrink=0.6)
    return fig


# Each state's role next to its number, so slides with different vertex sets can be told apart (critique, 2026-12-15):
# the role is where the weight is largest (tp_mix_r3: vertex 1 at hold, 3 at move; the hull: vertex 3 at hold, 4 at move).
MIX_ROLE = {"Vertex 1": " (hold)", "Vertex 3": " (move)"}
HULL_ROLE = {"Vertex 3": " (hold)", "Vertex 4": " (move)"}


def draw_tp_mix_r3(spec):
    """Polish only.  Map titles coloured as their weight lines (in place of the coloured rule); one shared colour scale
    (the spec's vmax 0.0496 rounded up to 0.05) and one colorbar for the three maps; the "Weights" title becomes the y
    label.  The vertex labels sit where the spec puts them."""
    fig = sls.figure(*SIZE_MM["tp_mix_r3"])
    gs = fig.add_gridspec(*spec["grid"], width_ratios=spec["col_widths"])
    nets, w = spec["panels"][:3], spec["panels"][3]
    half = round_up(nets[0]["vmax"])
    norm = Normalize(-half, half)
    colours = {s["name"]: lab(s["color"]) for s in w["series"]}
    maps = []
    for p in nets:
        ax = cell(fig, gs, p)
        lc = network(ax, p, norm=norm, node_size=28)
        ax.set_title(p["title"] + MIX_ROLE.get(p["title"], ""), loc="left", color=readable(colours[p["title"]]))
        maps.append(ax)
    vals = np.concatenate([np.array(p["edge_values"], float) for p in nets])
    cb = sls.colorbar(lc, maps, label="Edge weight", shrink=0.5,
                      end_labels=end_labels(half, vals.min() < -half, vals.max() > half))
    cb.ax.yaxis.set_label_position("left")   # on the map side, so it does not sit beside the weight axis label
    ax = cell(fig, gs, w)
    ends = weight_lines(ax, w["series"])
    edges = phase_axis(ax, w["cat_groups"])
    lo, hi = weight_axis(ax, ends)
    ax.set_ylim(lo - 0.01, w["ylim"][1])
    for e in edges[1:-1]:
        sls.reference_line(ax, x=e)
    moved = {"Vertex 2": (1.4, 0.44)}   # the spec's (1.8, 0.6) lands on vertex 1's line at this size
    for t in w["texts"]:
        x, y = moved.get(t["text"], (t["x"], t["y"]))
        ax.text(x, y, t["text"], ha="center", va="center", fontsize=LABEL_PT, color=readable(lab(t["color"])))
    ax.set_ylabel("Weight")
    return fig


# Panel c is evoked left in only (make_deck_figures_r3.py reads R["felix"]): its grays are model variants, not "evoked
# removed", so they are also dashed and dotted (critique, 2026-12-15).
VARIANT_LS = {"fit on that bin": "--", "fit on neighbour": ":"}


def draw_tp_vs_gdar_r3(spec):
    """Polish only.  One y scale for the three panels, with ticks to 0.4 so the top whisker (0.309) stays on the axis; a zero
    line (gain of GDAR itself) in every panel; panel c's key moved to its empty top right and aligned there."""
    fig = sls.figure(*SIZE_MM["tp_vs_gdar_r3"])
    gs = fig.add_gridspec(*spec["grid"])
    a, b, c = spec["panels"]
    yt = [-0.1, 0.0, 0.1, 0.2, 0.3, 0.4]
    axes = []
    colours = {}
    for k, p in enumerate((a, b)):
        ax = cell(fig, gs, p, **({} if k == 0 else {"sharey": axes[0]}))
        axes.append(ax)
        cats = [c_ if c_ == "GDAR" else cap(c_) for c_ in p["categories"]]
        for s in p["series"][::-1]:             # evoked left in (black) drawn last, on top at the shared GDAR point
            colours[s["name"]] = lab(s["color"])
            ax.errorbar(cats, s["y"], yerr=s["err"], fmt="-o", color=lab(s["color"]), lw=s["width"], ms=9,
                        elinewidth=2, capsize=6, zorder=3, clip_on=False)
        ax.margins(x=0.15)
        ax.set_title(p["title"], loc="left")
    ax = cell(fig, gs, c, sharey=axes[0])
    axes.append(ax)
    key = []
    for s in c["series"]:
        if lab_or_ref(s["color"]) is None:      # the go line
            continue
        ax.plot(s["x"], s["y"], marker="o", ls=VARIANT_LS.get(s["name"], "-"), color=lab(s["color"]), lw=s["width"],
                ms=7, zorder=3, clip_on=False)
        key.append(s)
    x = np.concatenate([arr(s["x"]) for s in key])
    set_axis(ax, "x", nice_ticks(x.min(), x.max()))
    ax.set_xlabel("Time from go (ms)")
    ax.set_title(c["title"], loc="left")
    for k, ax in enumerate(axes):
        set_axis(ax, "y", yt)
        sls.reference_line(ax, y=0)
        if k:
            ax.tick_params(labelleft=False)
    sls.reference_line(axes[2], x=0)
    apart(axes[2])
    axes[0].set_ylabel(cap(a["ylabel"]))
    for t in a["texts"]:
        axes[0].text(t["x"], t["y"], cap(t["text"]), ha="center", va="center", fontsize=LABEL_PT,
                     color=readable(colours[t["text"]]))
    order = sorted(key, key=lambda s: -np.nanmean(arr(s["y"])))      # top to bottom as the lines run
    stack(axes[2], [(cap(s["name"]) if s["name"] != "TP rank 3" else s["name"], lab(s["color"])) for s in order],
          1.0, 1.0, ha="right", coords="axes fraction")
    return fig


def lab_or_ref(color):
    """None for the spec's event and zero lines, else the lab colour."""
    return None if color.lower() in REFERENCE_SPEC else lab(color)


def draw_hull_weights_r3(spec):
    """Polish only.  The legend becomes the vertex names in their colours, stacked in the empty top right of the first
    panel; one y scale for both panels."""
    fig = sls.figure(*SIZE_MM["hull_weights_r3"])
    gs = fig.add_gridspec(*spec["grid"])
    axes = []
    ends = []
    for k, p in enumerate(spec["panels"]):
        ax = cell(fig, gs, p, **({} if k == 0 else {"sharey": axes[0]}))
        axes.append(ax)
        ends += weight_lines(ax, p["series"])
        ax.set_title(p["title"], loc="left")
    for k, (ax, p) in enumerate(zip(axes, spec["panels"])):
        edges = phase_axis(ax, p["cat_groups"])
        lo, hi = weight_axis(ax, ends)
        ax.set_ylim(lo - 0.01, hi + 0.01)
        for e in edges[1:-1]:                   # after the axis line is set, so the lines stop at its ends
            sls.reference_line(ax, x=e)
        if k:
            ax.tick_params(labelleft=False)
    axes[0].set_ylabel("Weight")
    stack(axes[0], [(s["name"] + HULL_ROLE.get(s["name"], ""), lab(s["color"])) for s in spec["panels"][0]["series"]],
          1.0, 1.0, ha="right", coords="axes fraction")
    return fig


def draw_single_trial_r3(spec):
    """Polish only.  The explaining title becomes "Trial 247" with a key above the panel (vertex colours; solid = read from
    60 ms of data, dashed = the clock); the right panel's legend becomes a key in its empty top right.  Both panels share
    the time ticks; the spec's x range (-400 to 1400 ms) widens to the ticks (-500 to 1500), which shows the solid lines
    to their last point at 1471 ms."""
    fig = sls.figure(*SIZE_MM["single_trial_r3"])
    gs = fig.add_gridspec(*spec["grid"], width_ratios=spec["col_widths"])
    one, by_go = spec["panels"]
    xt = nice_ticks(*one["xlim"])

    ax = cell(fig, gs, one)
    vertex = []
    for s in one["series"]:
        if lab_or_ref(s["color"]) is None:
            continue
        ax.plot(s["x"], arr(s["y"]), color=lab(s["color"]), lw=s["width"], ls="--" if s["line"] == "dash" else "-",
                zorder=2)
        if s["name"]:
            vertex.append((s["name"], lab(s["color"])))
    set_axis(ax, "x", xt)
    set_axis(ax, "y", [0, 0.5, 1], ["0", "0.5", "1"])
    ax.set_ylim(top=one["ylim"][1])
    event_lines(ax, [t["x"] for t in one["texts"]])
    for t in one["texts"]:
        ax.text(t["x"], t["y"], cap(t["text"]), ha="center", va="center", fontsize=LABEL_PT, color=INK)
    apart(ax)
    ax.set_xlabel("Time from target on (ms)")
    ax.set_ylabel(cap(one["ylabel"]))
    ax.set_title("Trial 247", loc="left")
    key_above(ax, [key_row([("Vertex", INK)] + [(name.split()[-1] + HULL_ROLE.get(name, ""), c) for name, c in vertex],
                           sep=8),
                   key_row([line_sample(INK), ("Past 60 ms of data", INK), line_sample(INK, "--"), ("Clock", INK)])])

    ax = cell(fig, gs, by_go)
    handles = [Line2D([], [], color=MOVE, lw=1.2, ls="--", label="Mean go time")]
    for s in by_go["series"]:
        c = lab(s["color"])
        if s["name"]:
            h, = ax.plot(s["x"], arr(s["y"]), color=c, lw=s["width"], zorder=2, label=cap(s["name"]))
            handles.append(h)
        else:                                   # the third's mean go time
            ax.plot(s["x"], s["y"], color=c, lw=s["width"], ls="--", zorder=1)
    set_axis(ax, "x", xt)
    set_axis(ax, "y", [0, 0.4, 0.8])
    apart(ax)
    ax.legend(handles=handles, loc="upper left", fontsize=LABEL_PT, handlelength=1.4, borderaxespad=0)   # the empty corner
    ax.set_xlabel("Time from target on (ms)")
    ax.set_ylabel("Mean weight")
    ax.set_title("Vertex 4 (move), by go time", loc="left", color=MOVE)
    return fig


def draw_single_trial_gain(spec):
    """Polish only.  Values printed on the bars dropped; the legend becomes the two names in their colours.  The spec has
    no error values (its source has them: gain_se in make_deck_figures_hull.py), so the bars carry none."""
    fig = sls.figure(*SIZE_MM["single_trial_gain"])
    p = spec["panels"][0]
    ax = fig.add_subplot(1, 1, 1)
    bars(ax, p)
    set_axis(ax, "y", nice_ticks(0.0, max(p["vlim"][1], max(max(s["values"]) for s in p["series"]))), pad=0.0)
    ax.set_ylabel(cap(p["ylabel"]))
    stack(ax, [(s["name"], lab(s["color"])) for s in p["series"]], 0.02, 1.0, ha="left", coords="axes fraction")
    return fig


def draw_ev_wave(spec):
    """The explaining titles become y labels; the three unlabelled event lines are named as their source script names
    them (make_deck_figures_evoked.py: target, median go, median touch); keys: channel names in their colours and
    solid / dashed.  The right panel keeps only noart and raw LFP, the slide's point (asked for on 2026-12-15): the
    spec's "evoked removed" and "null" RMS lines are not drawn, and its y ticks cover the two lines kept."""
    fig = sls.figure(*SIZE_MM["ev_wave"])
    gs = fig.add_gridspec(*spec["grid"])
    left, right = spec["panels"]
    events = ("Target", "Median go", "Median touch")
    not_drawn = {"evoked removed", "null"}
    xt = nice_ticks(*left["xlim"])
    axes = []
    for p in (left, right):
        ax = cell(fig, gs, p)
        axes.append(ax)
        ev = []
        kept = []
        for s in p["series"]:
            if p is right and s["name"] in not_drawn:
                continue
            if lab_or_ref(s["color"]) is None:
                ev.append(s["x"][0])
                continue
            kept.append(s)
            ax.plot(s["x"], arr(s["y"]), color=lab(s["color"]), lw=s["width"], ls="--" if s["line"] == "dash" else "-",
                    zorder=2, label=s["name"])
        y = np.concatenate([arr(s["y"]) for s in kept])
        set_axis(ax, "x", xt)
        set_axis(ax, "y", nice_ticks(np.nanmin(y), np.nanmax(y)))
        event_lines(ax, ev)
        apart(ax)
        ax.set_xlabel("Time from target on (ms)")
        p["_events"] = ev
    ax = axes[0]
    top = ax.get_yticks()[-1]
    for k, (x, name) in enumerate(zip(left["_events"], events)):     # median go one line higher: the names are wider
        ax.annotate(name, xy=(x, top), xytext=(0, 2 + (k == 1) * LINE_GAP * LABEL_PT), textcoords="offset points",
                    ha="center", va="bottom", fontsize=LABEL_PT, color=INK, annotation_clip=False)   # than their gaps
    ax.set_ylabel("Trial-mean LFP (µV)")
    chans = [(cap(s["name"]), lab(s["color"])) for s in left["series"] if s["name"]]
    stack(ax, chans, 1.0, 1.0, ha="right", coords="axes fraction")
    key_inside = VPacker(children=[key_row([line_sample(INK), ("Trial mean", INK)]),
                                   key_row([line_sample(INK, "--"), ("Fitted wave", INK)])], align="left", pad=0, sep=4)
    ax.add_artist(AnchoredOffsetbox(loc="lower right", child=key_inside, pad=0, borderpad=0, frameon=False,
                                    bbox_to_anchor=(1.0, 0.0), bbox_transform=ax.transAxes))   # the empty corner
    ax = axes[1]
    ax.set_ylabel("RMS over channels (µV)")
    handles, names = ax.get_legend_handles_labels()
    names = [n if n in ("noart",) else cap(n) for n in names]
    leg = ax.legend(handles, names, loc="upper right", fontsize=LABEL_PT, handlelength=1.6, borderaxespad=0,
                    frameon=True, facecolor="white", edgecolor="none", framealpha=1)   # white, unboxed: hides the
    leg.set_zorder(5)                                                                  # touch line behind the text
    return fig


def draw_ev_steps(spec):
    """Polish only.  One y scale for both windows; the legend becomes the two names in their colours; "raw lfp" is written
    "raw LFP" as in ev_wave.  The "targets dropped" labels stay between their dashed lines."""
    fig = sls.figure(*SIZE_MM["ev_steps"])
    gs = fig.add_gridspec(*spec["grid"])
    axes = []
    top = max(max(arr(s["y"])) for p in spec["panels"] for s in p["series"] if s["name"])
    yt = nice_ticks(0.0, top)
    for k, p in enumerate(spec["panels"]):
        ax = cell(fig, gs, p, **({} if k == 0 else {"sharey": axes[0]}))
        axes.append(ax)
        for s in p["series"]:
            c = lab(s["color"])
            if s["name"]:
                ax.plot(s["x"], arr(s["y"]), color=c, lw=s["width"], zorder=2)
            else:                           # an edge of the dropped span
                ax.plot(s["x"], s["y"], color=c, lw=s["width"], ls="--", zorder=1)
        set_axis(ax, "x", nice_ticks(*p["xlim"]))
        for t in p["texts"]:            # "targets" are scored samples (44 of 667 per trial, MATH table), not reach targets
            text = "Samples not scored" if t["text"] == "targets dropped" else cap(t["text"])
            ax.text(t["x"], t["y"], text, ha="center", va="bottom", fontsize=LABEL_PT, color=INK)
        ax.set_xlabel("Time from target on (ms)")
        ax.set_title(p["title"], loc="left")
    for k, ax in enumerate(axes):
        set_axis(ax, "y", yt)
        apart(ax)
        if k:
            ax.tick_params(labelleft=False)
    axes[0].set_ylabel("Median |change| (µV/ms)")     # the spec's "per ms (µV)": a change per 1 ms sample is in µV/ms
    names = [("Raw LFP" if s["name"] == "raw lfp" else s["name"].replace(" (used)", ""), lab(s["color"]))
             for s in spec["panels"][0]["series"] if s["name"]]          # the same names as in ev_wave
    stack(axes[0], names, 0.98, 0.72, ha="right", coords="axes fraction")
    return fig


def draw_ev_null_gain(spec):
    """Polish only.  Values printed on the bars dropped; the legend becomes the two names in their colours; one y scale for
    both panels.  A bar at -0.006 dips below the x axis line at 0, so the y axis line starts at -0.01, below its 0 tick
    (a spine preference left on purpose; a tick at -0.1 would leave a fifth of the height empty)."""
    fig = sls.figure(*SIZE_MM["ev_null_gain"])
    gs = fig.add_gridspec(*spec["grid"], width_ratios=spec["col_widths"])
    vals = [v for p in spec["panels"] for s in p["series"] for v in s["values"]]
    yt = nice_ticks(0.0, max(vals))
    axes = []
    for k, p in enumerate(spec["panels"]):
        ax = cell(fig, gs, p, **({} if k == 0 else {"sharey": axes[0]}))
        axes.append(ax)
        bars(ax, p)
        ax.set_title(p["title"], loc="left")
    for k, ax in enumerate(axes):
        set_axis(ax, "y", yt, pad=0.0, trim=False)
        lo = min(0.0, np.floor(min(vals) / 0.01) * 0.01)
        ax.set_ylim(lo - 0.002, yt[-1])
        ax.spines["left"].set_bounds(lo, yt[-1])
        if k:
            ax.tick_params(labelleft=False)
    axes[0].set_ylabel(cap(spec["panels"][0]["ylabel"]))
    stack(axes[0], [(cap(s["name"].replace("rank 3, ", "")), lab(s["color"])) for s in spec["panels"][0]["series"]],
          0.98, 1.0, ha="right", coords="axes fraction")      # every bar is rank 3; the caption says so
    return fig


DRAW = {"ios_reach": draw_ios_reach, "spectra_phase": draw_spectra_phase, "graph_array": draw_graph_array,
        "gdar_fit": draw_gdar_a1, "tp_mix_r3": draw_tp_mix_r3, "tp_vs_gdar_r3": draw_tp_vs_gdar_r3,
        "hull_weights_r3": draw_hull_weights_r3, "single_trial_r3": draw_single_trial_r3,
        "single_trial_gain": draw_single_trial_gain, "ev_wave": draw_ev_wave, "ev_steps": draw_ev_steps,
        "ev_null_gain": draw_ev_null_gain}


def contact_sheet(names):
    """All PNGs small on one sheet, for review only (not a lab figure)."""
    cols = 3
    rows = int(np.ceil(len(names) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(cols * 6.0, rows * 2.9), layout="constrained")
    for ax in np.ravel(axs):
        ax.axis("off")
    for ax, name in zip(np.ravel(axs), names):
        ax.imshow(plt.imread(os.path.join(OUT, name + ".png")))
        ax.set_title(name, fontsize=10, loc="left")
    path = os.path.join(OUT, "_contact.png")
    fig.savefig(path, dpi=110, facecolor="white")
    plt.close(fig)
    print("saved", path)


def main():
    names = sys.argv[1:] or list(NAMES)
    unknown = [n for n in names if n not in DRAW]
    if unknown:
        raise SystemExit(f"unknown figure(s) {unknown}; choose from {list(NAMES)}")
    os.makedirs(OUT, exist_ok=True)
    sls.use("talk", fontsize=TALK_PT)
    for name in names:
        _drawing[0] = name
        fig = DRAW[name](load(name))
        issues = sls.check_figure(fig, min_font_pt=MIN_FONT)
        for issue in issues:
            print(f"check {name}:", issue)
        if not issues:
            print(f"check {name}: no issues")
        print("saved", [str(p) for p in sls.save(fig, os.path.join(OUT, name))])
        plt.close(fig)
    contact_sheet([n for n in NAMES if os.path.exists(os.path.join(OUT, n + ".png"))])


if __name__ == "__main__":
    main()
