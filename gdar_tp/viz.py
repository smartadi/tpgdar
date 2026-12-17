"""Plotting helpers (matplotlib, Agg-friendly)."""

from __future__ import annotations

import numpy as np


def _ax(ax):
    if ax is None:
        import matplotlib.pyplot as plt
        _, ax = plt.subplots()
    return ax


def plot_array_map(values, rows, cols, ax=None, title=None, cmap="viridis"):
    """Heat-map a per-channel scalar onto the array grid layout."""
    ax = _ax(ax)
    img = np.asarray(values, dtype=float).reshape(rows, cols)
    im = ax.imshow(img, cmap=cmap)
    ax.set_title(title or "")
    ax.set_xticks([]); ax.set_yticks([])
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return ax


def plot_singular_spectrum(singular_values, ax=None, title="HOSVD spectrum"):
    ax = _ax(ax)
    s = np.asarray(singular_values, dtype=float)
    ax.semilogy(np.arange(1, len(s) + 1), s / s[0], "o-")
    ax.set_xlabel("component"); ax.set_ylabel("normalized singular value")
    ax.set_title(title); ax.grid(True, alpha=0.3)
    return ax


def plot_weight_functions(p_grid, weights, ax=None, title="weight functions"):
    """weights: (P, r) or (P, V) weighting/convex functions over the schedule."""
    ax = _ax(ax)
    weights = np.asarray(weights)
    for j in range(weights.shape[1]):
        ax.plot(p_grid, weights[:, j], "-o", ms=3, label=f"w{j}")
    ax.set_xlabel("scheduling p"); ax.set_ylabel("weight")
    ax.set_title(title); ax.legend(fontsize=7); ax.grid(True, alpha=0.3)
    return ax


def plot_coupling(C, ax=None, title="coupling", cmap="magma"):
    ax = _ax(ax)
    im = ax.imshow(np.asarray(C), cmap=cmap)
    ax.set_title(title); ax.set_xlabel("from j"); ax.set_ylabel("to i")
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return ax


def plot_traces(traces_dict, ax=None, title="", xlabel="step", ylabel="value"):
    ax = _ax(ax)
    for label, y in traces_dict.items():
        ax.plot(y, label=label, lw=1.2)
    ax.set_title(title); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    return ax


def draw_network(ax, A, pos, wmax, groups, colors, big=(), lw_max=3.0, node_size=20.0, big_scale=2.2,
                 edge_color="0.3", arrow_min=0.2, one_way_ratio=0.15, mark=(), mark_color="k", lim=1.62):
    """Network drawing of a weight matrix (A[i, j]: weight from site j onto site i).

    Display rules (no method choice):
      - a line between sites i and j, width ``lw_max * max(a_ij, a_ji) / wmax``, one scale for every panel that shares
        ``wmax``; a pair whose weights are both at or below 0 is not drawn, and negative weights are not drawn;
      - an arrow in place of the line when the link is strong (``max >= arrow_min * wmax``) and one-way (the weaker
        direction below ``one_way_ratio`` of the stronger), pointing from the stronger direction's source;
      - sites as dots coloured by group (``groups[g]`` lists the sites of group g), sites in ``big`` drawn larger,
        sites in ``mark`` ringed.  The self-weights (the diagonal) are not drawn.
    """
    from matplotlib.patches import FancyArrowPatch

    n = A.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            a_ij, a_ji = A[i, j], A[j, i]
            strong = max(a_ij, a_ji)
            if strong <= 0:
                continue
            lw = lw_max * strong / wmax
            weak = min(a_ij, a_ji)
            if strong >= arrow_min * wmax and weak < one_way_ratio * strong:
                src, dst = (j, i) if a_ij >= a_ji else (i, j)
                ax.add_patch(FancyArrowPatch(pos[src], pos[dst], arrowstyle="-|>", mutation_scale=6 + 2.5 * lw,
                                             lw=lw, color=edge_color, shrinkA=3, shrinkB=3, zorder=1))
            else:
                ax.plot(*pos[[i, j]].T, color=edge_color, lw=lw, solid_capstyle="round", zorder=1)
    for g, idx in enumerate(groups):
        sizes = [node_size * (big_scale if i in big else 1.0) for i in idx]
        ax.scatter(*pos[idx].T, s=sizes, c=colors[g], zorder=3, linewidths=0)
    for i in mark:
        ax.scatter(*pos[i], s=node_size * 6.0, facecolors="none", edgecolors=mark_color, linewidths=1.5, zorder=4)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.axis("off")
