import warnings

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from ss import data
from ss.softmax import Softmax, loss

X_ALL, Y_ALL = data.load()


def _sk(X, y, alpha):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # convergence warnings at tol=1e-12; the diffs below decide
        # newton-cholesky reaches the minimum to ~1e-14; lbfgs stops ~1e-6 short of it.
        return LogisticRegression(
            alpha=alpha, solver="newton-cholesky", tol=1e-12, max_iter=10_000
        ).fit(X, y)


def _compare(X, y, alpha):
    ours, sk = Softmax(alpha=alpha).fit(X, y), _sk(X, y, alpha)
    assert (ours.classes_ == sk.classes_).all()
    assert np.abs(ours.coef_ - sk.coef_).max() < 1e-9
    sk_b = sk.intercept_ - sk.intercept_.mean()  # intercepts are only defined up to a common shift
    assert abs(ours.intercept_.sum()) < 1e-9
    assert np.abs(ours.intercept_ - sk_b).max() < 1e-9
    assert np.abs(ours.predict_proba(X_ALL) - sk.predict_proba(X_ALL)).max() < 1e-10
    assert (ours.predict(X_ALL) == sk.predict(X_ALL)).mean() == 1.0


@pytest.mark.parametrize("alpha", [0.1, 1.0, 10.0])
@pytest.mark.parametrize("seed", range(5))
def test_matches_sklearn(seed, alpha):
    idx = data.draw(seed)
    _compare(X_ALL[idx], Y_ALL[idx], alpha)


@pytest.mark.parametrize("alpha", [0.1, 1.0, 10.0])
def test_matches_sklearn_all_labels(alpha):
    _compare(X_ALL, Y_ALL, alpha)


def test_missing_class_matches_sklearn():
    idx = data.draw(0)
    idx = idx[Y_ALL[idx] != 3]
    m = Softmax().fit(X_ALL[idx], Y_ALL[idx])
    assert 3 not in m.classes_ and m.predict_proba(X_ALL).shape == (1797, 9)
    _compare(X_ALL[idx], Y_ALL[idx], 1.0)


def test_predict_returns_original_labels():
    y = np.array([3, 7, 9])[np.arange(30) % 3]
    X = np.random.default_rng(0).normal(size=(30, 4)) + y[:, None]
    m = Softmax().fit(X, y)
    assert list(m.classes_) == [3, 7, 9]
    assert set(m.predict(X)) <= {3, 7, 9}


def test_wrong_column_count_raises():
    m = Softmax().fit(X_ALL[:50], Y_ALL[:50])
    with pytest.raises(ValueError):
        m.predict(X_ALL[:5, :10])


def test_gd_loss_decreases_and_approaches_newton():
    idx = data.draw(0)
    X, y = X_ALL[idx], Y_ALL[idx]
    best = Softmax().fit(X, y)
    gd = Softmax(solver="gd", lr=0.5, max_iter=2000, tol=0).fit(X, y)
    h = np.array(gd.history_)
    assert (np.diff(h) <= 1e-12).all()
    Yh = (y[:, None] == best.classes_).astype(float)
    floor = loss(best.coef_, best.intercept_, X, Yh, 1.0)
    assert best.history_[-1] == pytest.approx(floor)
    assert (h[-1] - floor) / floor < 1e-3


def test_draw_deterministic_and_unique():
    a, b = data.draw(7), data.draw(7)
    assert (a == b).all() and len(np.unique(a)) == 50 and (np.diff(a) > 0).all()
    assert not (data.draw(7) == data.draw(8)).all()


def test_newton_survives_near_separable_fold():
    # seed 6, first CV fold, alpha 0.01: the Hessian is so ill-conditioned that LAPACK's SVD
    # (np.linalg.lstsq) failed to converge here.
    idx = data.draw(6)
    test = np.array_split(np.random.default_rng(0).permutation(50), 5)[0]
    train = idx[np.setdiff1d(np.arange(50), test)]
    m = Softmax(alpha=0.01).fit(X_ALL[train], Y_ALL[train])
    assert m.n_iter_ < m.max_iter
    _compare(X_ALL[train], Y_ALL[train], 0.01)


@pytest.mark.parametrize("alpha", [0.0, -1.0])
def test_alpha_must_be_positive(alpha):
    # alpha = 0 leaves the Hessian singular (adding one vector to every class's weights changes
    # nothing), so Newton cannot run.
    with pytest.raises(ValueError, match="alpha"):
        Softmax(alpha=alpha)


def test_warns_when_newton_hits_max_iter():
    idx = data.draw(0)
    with pytest.warns(RuntimeWarning, match="max_iter"):
        Softmax(max_iter=2).fit(X_ALL[idx], Y_ALL[idx])


def test_one_dimensional_x_gets_its_own_message():
    m = Softmax().fit(X_ALL[:50], Y_ALL[:50])
    with pytest.raises(ValueError, match="2-D"):
        m.predict(X_ALL[0])
