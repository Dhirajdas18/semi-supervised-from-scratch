import warnings

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.semi_supervised import LabelPropagation as SkLP

from ss import data, graph
from ss.propagation import LabelPropagation, closed_form

X, Y = data.load()


def partial(seed):
    p = np.full(len(Y), -1)
    idx = data.draw(seed)
    p[idx] = Y[idx]
    return p


def check_against(ours, theirs, seed, ties):
    if ours.stop_margin_ <= 1e-9:  # stop rule within float noise of tol: may stop 1 apart
        ties.append((seed, ours.stop_margin_))
        return
    assert ours.n_iter_ == theirs.n_iter_
    assert (ours.transduction_ == theirs.transduction_).all()
    assert np.abs(ours.label_distributions_ - theirs.label_distributions_).max() < 1e-9
    assert (ours.classes_ == theirs.classes_).all()


@pytest.mark.parametrize("kernel", ["rbf", "knn"])
def test_matches_sklearn(kernel):
    ties = []
    for seed in range(5):
        p = partial(seed)
        ours = LabelPropagation(kernel=kernel).fit(X, p)
        sk_kernel = "rbf" if kernel == "rbf" else (lambda A, B: graph.knn(A, 7))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            theirs = SkLP(kernel=sk_kernel).fit(X, p)
        check_against(ours, theirs, seed, ties)
    print(f"{kernel}: stop-rule ties skipped: {ties}")
    assert len(ties) < 5


def test_closed_form_is_the_fixed_point():
    p = partial(0)
    # tol 1e-11: the L1 change over 17,970 numbers bottoms out near 1e-13 from rounding alone
    lp = LabelPropagation(kernel="rbf", gamma=0.25, tol=1e-11, max_iter=20_000).fit(X, p)
    assert lp.converged_
    F = closed_form(graph.transition(graph.rbf(X, 0.25)), p)
    assert np.abs(F - lp.label_distributions_).max() < 1e-8


def test_unreachable_rows_zero_and_counted():
    # two far-apart pairs; with k=2 each picture listens to itself and its partner only
    Xs = np.array([[0.0], [1.0], [10.0], [11.0]])
    y = np.array([3, -1, -1, -1])
    lp = LabelPropagation(kernel="knn", n_neighbors=2).fit(Xs, y)
    assert lp.unreachable_.tolist() == [False, False, True, True]
    assert (lp.label_distributions_[2:] == 0).all()
    assert lp.transduction_.tolist() == [3, 3, 3, 3]  # all-zero rows fall to classes_[0]
    F = closed_form(graph.transition(graph.knn(Xs, 2)), y)
    assert (F[2:] == 0).all() and np.allclose(F[:2], 1)


def test_missing_class():
    p = partial(0)
    p[p == 1] = -1
    lp = LabelPropagation(kernel="knn").fit(X, p)
    assert lp.classes_.tolist() == [0, 2, 3, 4, 5, 6, 7, 8, 9]
    assert (lp.transduction_ != 1).all()


def test_not_converged_flag():
    lp = LabelPropagation(kernel="knn", max_iter=3).fit(X, partial(0))
    assert lp.n_iter_ == 3 and not lp.converged_ and len(lp.diffs_) == 3
    # the default knn run on this draw also hits the 1,000-round limit without raising
    lp = LabelPropagation(kernel="knn", keep_history=True).fit(X, partial(0))
    assert lp.n_iter_ == 1000 and not lp.converged_ and len(lp.history_) == 1000


def test_history_and_diffs():
    lp = LabelPropagation(kernel="rbf", keep_history=True).fit(X, partial(1))  # settles at 440
    assert lp.converged_ and len(lp.history_) == lp.n_iter_
    assert (lp.history_[-1] == lp.transduction_).all()
    assert lp.diffs_[0] == 50 and lp.diffs_[-1] < 1e-3 <= min(lp.diffs_[:-1])
    assert len(lp.diffs_) == lp.n_iter_ + 1  # the check that stopped it is the last one


@pytest.mark.parametrize("kw", [dict(kernel="poly"), dict(gamma=-1), dict(n_neighbors=0),
                                dict(max_iter=0), dict(tol=-1)])
def test_bad_settings(kw):
    with pytest.raises(ValueError):
        LabelPropagation(**kw)


def test_closed_form_refuses_ill_conditioned():
    # RBF gamma 20: T is almost the identity, so I - T_UU is singular to float64 (cond ~1e33)
    # and the solve returns huge, negative "beliefs". Refuse rather than return noise.
    with pytest.raises(ValueError, match="ill-conditioned"):
        closed_form(graph.transition(graph.rbf(X, 20)), partial(4))
