"""Bad trials: drop a trial when one channel follows its graph neighbours far less closely than it usually does.

MATH §1.1, approved by Aditya 2026-12-22.  For trial n and channel i, dx_ni(t) is the channel's change from one sample to the
next and dbar_ni(t) the mean change of its neighbours in the GDAR graph:

    c_ni = sum_t dx_ni(t) dbar_ni(t) / sqrt(sum_t dx_ni(t)^2  sum_t dbar_ni(t)^2)
    r_ni = (atanh c_ni - m_i) / s_i,    m_i = median over the run's trials of atanh c_ni,
                                        s_i = 1.4826 x median over the run's trials of |atanh c_ni - m_i|

Trial n is dropped if min_i r_ni < -4.  The sums leave out every change that touches a sample inside the given windows (the noart
steps, and the light artefact on the stimulation day).  No model's gain enters.  The cut is the smallest whole number k with
N Phi(-k) < 1 for the N = 26,924 channel-trials of the paper's four runs (scripts/34_bad_trials_card.py), and stays at 4 for them.
"""

from __future__ import annotations

import numpy as np

CUT = 4.0              # in spreads s_i below the channel's own median m_i
MAD_TO_SD = 1.4826     # makes the median absolute deviation equal the SD for normal data


def used_changes(t, windows):
    """(T - 1,) bool: the changes x(t+1) - x(t) whose two samples both lie outside every window [a, b), in the units of ``t``."""
    inside = np.zeros(len(t), bool)
    for a, b in windows:
        inside |= (t >= a) & (t < b)
    return ~(inside[:-1] | inside[1:])


def neighbour_match(X, A, used=None):
    """c, shape (trials, N), for X of shape (trials, T, N) and the graph A (N, N) bool, summed over the changes where ``used`` is
    True (all by default).  NaN for a channel with no neighbour."""
    A = np.asarray(A, bool)
    dX = np.diff(X, axis=1)
    if used is not None:
        dX = dX[:, used]
    c = np.full((X.shape[0], X.shape[2]), np.nan)
    for i in np.flatnonzero(A.any(1)):
        dx, dbar = dX[:, :, i], dX[:, :, A[i]].mean(2)
        c[:, i] = (dx * dbar).sum(1) / np.sqrt((dx * dx).sum(1) * (dbar * dbar).sum(1))
    return c


def robust_z(v):
    """((v - m) / s, m, s) per column of ``v``: m the median over the rows, s = 1.4826 x the median absolute deviation from m."""
    m = np.median(v, 0)
    s = MAD_TO_SD * np.median(np.abs(v - m), 0)
    return (v - m) / s, m, s


def bad_trials(X, A, t, windows, cut=CUT):
    """The trials the rule drops, (trials,) bool, and r, (trials, N), NaN for a channel with no neighbour, which is not tested.

    X (trials, T, N) holds all trials of one run, t (T,) their time axis and A the GDAR graph.  A tested channel whose r is not
    finite in some trial (flat, NaN, or equal to its neighbours' mean) has no defined match, so that raises instead of passing.
    """
    tested = np.asarray(A, bool).any(1)
    r = np.full((X.shape[0], X.shape[2]), np.nan)
    r[:, tested] = robust_z(np.arctanh(neighbour_match(X, A, used_changes(t, windows))[:, tested]))[0]
    if not np.isfinite(r[:, tested]).all():
        raise ValueError("the match of a channel to its neighbours is undefined in some trial; the rule does not cover this case")
    return r[:, tested].min(1, initial=np.inf) < -cut, r
