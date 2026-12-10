import warnings

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.semi_supervised import SelfTrainingClassifier

from ss import data
from ss.selftrain import SelfTraining
from ss.softmax import Softmax

X_ALL, Y_ALL = data.load()
TIE = 1e-9  # our probabilities equal scikit-learn's to ~1e-11; closer than this to the cut = a tie


def _partial(seed, y=Y_ALL):
    yp = np.full(len(y), -1)
    idx = data.draw(seed)
    yp[idx] = y[idx]
    return yp


def _sk(yp, **kw):
    lr = LogisticRegression(alpha=1.0, solver="newton-cholesky", tol=1e-12, max_iter=10_000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SelfTrainingClassifier(lr, **kw).fit(X_ALL, yp)


CASES = [dict(criterion="threshold", threshold=t) for t in (0.75, 0.9)] + [
    dict(criterion="k_best", k_best=k) for k in (10, 50)
]


@pytest.mark.parametrize("max_iter", [10, None])
@pytest.mark.parametrize("kw", CASES, ids=lambda kw: f"{kw['criterion']}-{list(kw.values())[1]}")
@pytest.mark.parametrize("seed", range(5))
def test_matches_sklearn(seed, kw, max_iter):
    yp = _partial(seed)
    ours = SelfTraining(max_iter=max_iter, **kw).fit(X_ALL, yp)
    sk = _sk(yp, max_iter=max_iter, **kw)
    ties = [r for r, m in enumerate(ours.margins_, 1) if m < TIE]
    if ties:  # agree on everything labelled before the first tied round; nothing more is claimed
        before = (ours.labeled_iter_ < ties[0]) & (ours.labeled_iter_ >= 0)
        assert (before == ((sk.labeled_iter_ < ties[0]) & (sk.labeled_iter_ >= 0))).all()
        assert (ours.transduction_[before] == sk.transduction_[before]).all()
        return
    assert (ours.labeled_iter_ == sk.labeled_iter_).all()
    assert (ours.transduction_ == sk.transduction_).all()
    assert ours.n_iter_ == sk.n_iter_
    assert ours.termination_condition_ == sk.termination_condition_
    assert np.abs(ours.predict_proba(X_ALL) - sk.predict_proba(X_ALL)).max() < 1e-9


def test_all_labelled_input():
    st = SelfTraining().fit(X_ALL[:200], Y_ALL[:200])
    plain = Softmax(alpha=1.0).fit(X_ALL[:200], Y_ALL[:200])
    assert st.n_iter_ == 0 and st.termination_condition_ == "all_labeled"
    assert np.array_equal(st.predict_proba(X_ALL), plain.predict_proba(X_ALL))


def test_k_best_larger_than_pool():
    yp = Y_ALL[:120].copy()
    yp[100:] = -1  # 20 unlabelled, k_best 50
    st = SelfTraining(criterion="k_best", k_best=50).fit(X_ALL[:120], yp)
    assert st.n_iter_ == 1 and st.termination_condition_ == "all_labeled"
    assert (st.labeled_iter_[100:] == 1).all()


def test_threshold_never_met_equals_floor():
    yp = _partial(0)
    st = SelfTraining(threshold=0.999999).fit(X_ALL, yp)
    lab = yp != -1
    plain = Softmax(alpha=1.0).fit(X_ALL[lab], yp[lab])
    assert st.n_iter_ == 1 and st.termination_condition_ == "no_change"
    assert (st.transduction_ == yp).all()
    assert np.array_equal(st.predict_proba(X_ALL), plain.predict_proba(X_ALL))


def test_hidden_labels_never_used():
    scrambled = Y_ALL.copy()
    hidden = _partial(0) == -1
    scrambled[hidden] = np.random.default_rng(1).permutation(scrambled[hidden])
    a = SelfTraining().fit(X_ALL, _partial(0))
    b = SelfTraining().fit(X_ALL, _partial(0, scrambled))
    assert (a.transduction_ == b.transduction_).all()
    assert np.array_equal(a.predict_proba(X_ALL), b.predict_proba(X_ALL))


def test_input_not_modified():
    yp = _partial(0)
    before = yp.copy()
    SelfTraining().fit(X_ALL, yp)
    assert (yp == before).all()


@pytest.mark.parametrize("kw", [dict(criterion="best"), dict(threshold=1.0), dict(threshold=-0.1)])
def test_bad_settings_raise(kw):
    with pytest.raises(ValueError):
        SelfTraining(**kw)
