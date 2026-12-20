"""A check from the 2026-12-19 code and methods review (docs/REVIEW_2026-12-19.md)."""

import numpy as np

from gdar_tp.sym_tp import fit_sym_tp, symmetric_basis
from gdar_tp.tpgdar import stack_stats, trial_stats


def test_fit_sym_tp_is_finite_when_the_rank_exceeds_the_data():
    """sym_tp: the gauge step divides by the norm of each weight column.  Three conditions with the same data need one
    operator; the rank 2 fit must still return finite weights (checked in the review: it does)."""
    A = ~np.eye(3, dtype=bool)
    R = symmetric_basis(A, 1)
    X = np.random.default_rng(1).standard_normal((200, 3))
    st = stack_stats([[trial_stats(X, K=1)] for _ in range(3)])
    m = fit_sym_tp(st, R, np.eye(3), 2, np.arange(3.0), starts=("pooled", "svd"))
    assert np.isfinite(m.W).all() and np.isfinite(m.phi).all()
