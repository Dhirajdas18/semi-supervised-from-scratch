import warnings

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.semi_supervised import LabelSpreading as SkLS

from ss import data, graph
from ss.propagation import _one_hot
from ss.spreading import LabelSpreading, closed_form

X, Y = data.load()


def partial(seed):
    p = np.full(len(Y), -1)
    idx = data.draw(seed)
    p[idx] = Y[idx]
    return p


@pytest.mark.parametrize("kernel", ["rbf", "knn"])
def test_matches_sklearn(kernel):
    ties = []
    for seed in range(5):
        p = partial(seed)
        ours = LabelSpreading(kernel=kernel).fit(X, p)
        sk_kernel = "rbf" if kernel == "rbf" else (lambda A, B: graph.knn(A, 7))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            theirs = SkLS(kernel=sk_kernel).fit(X, p)
        if ours.stop_margin_ <= 1e-9:  # stop rule within float noise of tol: may stop 1 apart
            ties.append((seed, ours.stop_margin_))
            continue
        assert ours.n_iter_ == theirs.n_iter_
        assert (ours.classes_ == theirs.classes_).all()
        assert (ours.transduction_ == theirs.transduction_).all()
        assert np.abs(ours.label_distributions_ - theirs.label_distributions_).max() < 1e-9
    print(f"{kernel}: stop-rule ties skipped: {ties}")
    assert len(ties) < 5


def test_closed_form_is_the_fixed_point():
    p = partial(0)
    ls = LabelSpreading(kernel="knn", tol=1e-12, max_iter=200).fit(X, p)
    assert ls.converged_
    S = graph.normalised(graph.knn(X, 7))
    F = closed_form(S, p, 0.2)
    assert (F.argmax(axis=1) == ls.label_distributions_.argmax(axis=1)).all()
    # compare raw beliefs: rows with tiny total belief (far from every label) magnify a 1e-13
    # absolute error into ~1e-6 once divided by their sum
    _, Y = _one_hot(p)
    mass = (0.8 * np.linalg.solve(np.eye(len(Y)) - 0.2 * S, Y)).sum(axis=1, keepdims=True)
    assert np.abs((F - ls.label_distributions_) * mass).max() < 1e-12


def test_missing_class():
    p = partial(0)
    p[p == 1] = -1
    ls = LabelSpreading(kernel="knn").fit(X, p)
    assert ls.classes_.tolist() == [0, 2, 3, 4, 5, 6, 7, 8, 9]
    assert (ls.transduction_ != 1).all()


def test_not_converged_flag():
    ls = LabelSpreading(kernel="knn", max_iter=2).fit(X, partial(0))
    assert ls.n_iter_ == 2 and not ls.converged_ and len(ls.diffs_) == 2


def test_history_and_diffs():
    ls = LabelSpreading(kernel="knn", keep_history=True).fit(X, partial(0))
    assert ls.converged_ and len(ls.history_) == ls.n_iter_ == len(ls.diffs_) - 1
    assert (ls.history_[-1] == ls.transduction_).all()
    assert ls.diffs_[0] == 50 and ls.diffs_[-1] < 1e-3


def test_overruled_counted_not_scored():
    # node 0 says digit 0; its three neighbours say digit 1 and listen mostly to each other
    W = np.ones((4, 4))
    y = np.array([0, 1, 1, 1])
    ls = LabelSpreading(alpha=0.99, tol=1e-12, max_iter=10_000).fit_graph(graph.normalised(W), y)
    assert ls.transduction_.tolist() == [1, 1, 1, 1]
    assert ls.overruled_ == 1
    # hard-clamped propagation would never do this; soft clamping at alpha 0.2 does not either
    ls = LabelSpreading(alpha=0.2).fit_graph(graph.normalised(W), y)
    assert ls.overruled_ == 0


def test_unreachable_rows_zero():
    Xs = np.array([[0.0], [1.0], [10.0], [11.0]])
    ls = LabelSpreading(kernel="knn", n_neighbors=2).fit(Xs, np.array([3, -1, -1, -1]))
    assert ls.unreachable_.tolist() == [False, False, True, True]
    assert (ls.label_distributions_[2:] == 0).all()


@pytest.mark.parametrize("kw", [dict(kernel="poly"), dict(gamma=-1), dict(n_neighbors=0),
                                dict(alpha=0), dict(alpha=1), dict(max_iter=0), dict(tol=-1)])
def test_bad_settings(kw):
    with pytest.raises(ValueError):
        LabelSpreading(**kw)
