"""The bad-trial rule (gdar_tp/bad_trials.py, MATH §1.1) and its call in the loaders of scripts 12 and 14.  Synthetic data only."""

import importlib
import math
import os
import pickle
import sys

import numpy as np
import pytest

from gdar_tp.bad_trials import CUT, bad_trials, neighbour_match, used_changes

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
s12 = importlib.import_module("12_tp_vs_gdar_ios")
s14 = importlib.import_module("14_tp_vertices_days")

T_MS = (np.arange(2000) - 500)[::3].astype(float)      # the recordings' time axis: 667 samples, 3 ms apart


def _positions(rows, cols):
    return np.array([(i, j) for i in range(rows) for j in range(cols)], float)


def _graph(pos):
    """Neighbours within 1.5 position units, as the loaders build the GDAR graph."""
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    return (d <= 1.5) & (d > 0)


def _noise(n, T, N, seed=0):
    """Clean trials: each change per sample has a part shared by all channels (SD 5 uV) and one of its own (SD 2.5 uV)."""
    rng = np.random.default_rng(seed)
    return np.cumsum(5 * rng.standard_normal((n, T, 1)) + 2.5 * rng.standard_normal((n, T, N)), axis=1)


# ------------------------------------------------------------------------------ the rule
def test_a_channel_equal_to_its_neighbours_mean_gives_c_of_one():
    A = _graph(_positions(3, 3))
    X = _noise(4, 200, 9)
    X[:, :, 4] = X[:, :, A[4]].mean(2)
    c = neighbour_match(X, A)
    assert np.allclose(c[:, 4], 1.0)
    assert (np.delete(c, 4, 1) < 0.999).all()


def test_a_100_uv_square_deflection_on_one_channel_drops_that_trial_and_no_other():
    A = _graph(_positions(4, 5))
    X = _noise(100, 667, 20)
    X[37, 300:330, 8] += 100.0
    drop, r = bad_trials(X, A, T_MS, s12.STEPS)
    assert np.flatnonzero(drop).tolist() == [37]
    assert np.argmin(r[37]) == 8


def test_clean_noise_drops_nothing():
    drop, r = bad_trials(_noise(100, 667, 20), _graph(_positions(4, 5)), T_MS, s12.STEPS)
    assert not drop.any() and np.isfinite(r).all()


def test_the_rule_equals_its_equations_written_as_loops():
    A = _graph(_positions(2, 3))
    X = _noise(12, 120, 6, seed=3)
    t, windows = np.arange(120) * 3.0, ((30.0, 45.0), (200.0, 215.0))
    n, T, N = X.shape
    z = np.zeros((n, N))
    for a in range(n):
        for i in range(N):
            nb = [j for j in range(N) if A[i, j]]
            sxy = sxx = syy = 0.0
            for k in range(T - 1):
                if any(lo <= t[m] < hi for m in (k, k + 1) for lo, hi in windows):
                    continue
                dx = X[a, k + 1, i] - X[a, k, i]
                dbar = sum(X[a, k + 1, j] - X[a, k, j] for j in nb) / len(nb)
                sxy, sxx, syy = sxy + dx * dbar, sxx + dx * dx, syy + dbar * dbar
            z[a, i] = math.atanh(sxy / math.sqrt(sxx * syy))
    ref = np.zeros((n, N))
    for i in range(N):
        m = float(np.median(z[:, i]))
        s = 1.4826 * float(np.median([abs(v - m) for v in z[:, i]]))
        ref[:, i] = (z[:, i] - m) / s
    for cut in (CUT, 1.0):
        drop, r = bad_trials(X, A, t, windows, cut=cut)
        assert np.allclose(r, ref)
        assert np.array_equal(drop, np.array([min(row) < -cut for row in ref]))
    assert drop.any() and not drop.all()                # at a cut of 1 the comparison is not empty


def test_changes_that_touch_a_left_out_window_do_not_count():
    A = _graph(_positions(4, 5))
    X = _noise(100, 667, 20)
    inside = np.flatnonzero((T_MS >= -3) & (T_MS < 15))
    X[37, inside[1:-1], 8] += 100.0                      # both edges lie between samples of the first step window
    assert not bad_trials(X, A, T_MS, s12.STEPS)[0].any()
    assert np.flatnonzero(bad_trials(X, A, T_MS, ())[0]).tolist() == [37]


def test_the_changes_left_on_the_recordings_time_axis():
    """The counts of the approved block: 652 of 666 with the noart steps out, 604 with the light artefact out as well."""
    assert len(T_MS) == 667
    assert used_changes(T_MS, ()).sum() == 666
    assert used_changes(T_MS, s12.STEPS).sum() == 652
    assert used_changes(T_MS, s12.STEPS + s14.ART).sum() == 604


def test_a_channel_without_neighbours_is_not_tested():
    """Adding a channel with no neighbour, with a deflection on it, changes nothing for the others."""
    A = _graph(_positions(4, 5))
    X = _noise(100, 667, 20)
    alone = _noise(100, 667, 1, seed=1)
    alone[37, 300:330] += 100.0
    drop, r = bad_trials(np.concatenate([X, alone], 2), np.pad(A, (0, 1)), T_MS, s12.STEPS)
    ref_drop, ref_r = bad_trials(X, A, T_MS, s12.STEPS)
    assert np.isnan(r[:, 20]).all()
    assert np.array_equal(r[:, :20], ref_r) and np.array_equal(drop, ref_drop)
    assert not bad_trials(X, np.zeros_like(A), T_MS, s12.STEPS)[0].any()        # no channel can be tested at all


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_an_undefined_match_raises():
    X = _noise(10, 667, 20)
    X[3, :, 8] = 0.0                                     # a flat channel has no correlation with its neighbours
    with pytest.raises(ValueError, match="undefined"):
        bad_trials(X, _graph(_positions(4, 5)), T_MS, s12.STEPS)


# ------------------------------------------------------------------------------ the loaders
@pytest.fixture
def session(tmp_path, monkeypatch):
    """Writes a session file as the loaders read them: 9 good channels on a 3 x 3 grid and channel 29, 1 kHz, 81 trials of which
    the one numbered 105 has a movement time of 3,500 ms.  ``write(date, stimmed, bad)`` puts a 100 uV square on channel 4 in the
    trials ``bad = {trial number: (from, to) in ms}``."""
    pos = {i: tuple(p) for i, p in enumerate(_positions(3, 3))} | {29: (9.0, 9.0)}
    with open(tmp_path / "pos.pkl", "wb") as fh:
        pickle.dump(pos, fh)
    monkeypatch.setattr(s12, "SEGS", str(tmp_path / "H_2021-11-12.npz"))
    monkeypatch.setattr(s12, "POS", str(tmp_path / "pos.pkl"))

    def write(date, stimmed, bad):
        n = 81
        num = 101 + np.arange(n)
        x = _noise(n, 2000, 10, seed=1)
        ms = np.arange(2000) - 500
        for k, (a, b) in bad.items():
            x[k - 101, (ms >= a) & (ms < b), 4] += 100.0
        move = 400 + np.arange(n)
        move[num == 105] = 3500
        np.savez(tmp_path / f"H_{date}.npz", noart=x.transpose(2, 1, 0).astype("float32"), channels=np.r_[np.arange(9), 29],
                 trial_num=num, stimmed=stimmed(n), plan_ms=600 + np.arange(n), move_ms=move, angle=45 * (np.arange(n) % 8))
        return num
    return write


def _no_light(n):
    return np.zeros(n, int)


def _dropped(got, full, num, windows):
    """The trial numbers a loader drops: ``got`` must be ``full`` without the trials the rule finds with ``windows``, in every
    per-trial array, and the same in the other arrays.  In runs this short a clean trial can cross the cut by chance, so the
    expected trials come from the rule itself and the tests below look only at the trials with a deflection."""
    bad, _ = bad_trials(full["X"], full["A"], full["t"], windows)
    assert len(num) == len(full["X"]) and len(got["X"]) == (~bad).sum()
    for k in full:
        assert np.array_equal(got[k], full[k][~bad] if k in s12.PER_TRIAL else full[k]), k
    return num[bad]


def test_script_12_loader_drops_the_bad_trial_from_every_array(session):
    num = session("2021-11-12", _no_light, {140: (300, 400), 151: (0, 10)})
    num = num[num != 105]                                # the movement-time exclusion comes first
    full = s12.load(drop_bad=False)
    assert len(full["X"]) == 80 and np.array_equal(full["go"], 600.0 + num - 101)
    dropped = _dropped(s12.load(), full, num, s12.STEPS)
    assert 140 in dropped and 151 not in dropped         # from 0 to 10 ms: both edges in the first step window


def test_script_14_loader_leaves_out_the_light_artefact_on_the_stim_day_only(session):
    """A deflection from 18 to 38 ms lies inside the light artefact window [-20, 60) and outside the step window [-3, 15)."""
    bad = {140: (300, 400), 150: (18, 38), 151: (18, 38)}
    num = session("2021-08-23", _no_light, bad)
    num = num[num != 105]
    dropped = _dropped(s14.load("2021-08-23", None), s14.load("2021-08-23", None, drop_bad=False), num, s12.STEPS)
    assert {140, 150, 151} <= set(dropped)

    session("2021-11-11", lambda n: np.arange(n) % 2, bad)       # the odd numbers are unlit, the even ones lit
    windows = s12.STEPS + s14.ART
    unlit, lit = num[num % 2 == 1], num[num % 2 == 0]
    dropped = _dropped(s14.load("2021-11-11", 0), s14.load("2021-11-11", 0, drop_bad=False), unlit, windows)
    assert 151 not in dropped
    dropped = _dropped(s14.load("2021-11-11", 1), s14.load("2021-11-11", 1, drop_bad=False), lit, windows)
    assert 140 in dropped and 150 not in dropped
