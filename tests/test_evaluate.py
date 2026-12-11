import numpy as np

from ss import data, evaluate

X, Y = data.load()


def test_floor_uses_only_the_50():
    idx = data.draw(4)
    rest = np.setdiff1d(np.arange(len(Y)), idx)
    y2 = Y.copy()
    y2[rest] = np.random.default_rng(0).permutation(y2[rest])
    a, b = evaluate.floor(4, X=X, y=Y), evaluate.floor(4, X=X, y=y2)
    assert (a["model"].coef_ == b["model"].coef_).all()
    assert a["acc"] != b["acc"]  # only the score uses the hidden labels
    assert 0 <= a["missing_classes"] <= 9


def test_ceiling_folds_stratified_and_disjoint():
    folds = evaluate.stratified_folds(Y, 5, seed=0)
    allidx = np.concatenate(folds)
    assert len(allidx) == len(Y) and len(np.unique(allidx)) == len(Y)
    for f in folds:
        counts = np.bincount(Y[f], minlength=10)
        assert (np.abs(counts - np.bincount(Y, minlength=10) / 5) <= 1).all()


def test_ceiling_runs():
    c = evaluate.ceiling()
    assert len(c["fold_accs"]) == 5 and c["mean"] == np.mean(c["fold_accs"]) > 0.9


def test_cv_alpha_never_sees_unlabelled():
    idx = data.draw(0)
    a = evaluate.cv_alpha(X[idx], Y[idx], evaluate.ALPHAS)
    assert a in evaluate.ALPHAS
    # same 50 rows give the same pick no matter what the other 1,747 labels are
    assert a == evaluate.cv_alpha(X[idx].copy(), Y[idx].copy(), evaluate.ALPHAS)


def test_alpha_grid_fixed_in_advance():
    # The grid was stated before any result was seen; widening it after looking at the hidden
    # labels' best value would let those labels shape a setting.
    assert evaluate.ALPHAS == [0.01, 0.1, 1.0, 10.0, 100.0]


def test_self_training_scores_only():
    idx = data.draw(4)
    rest = np.setdiff1d(np.arange(len(Y)), idx)
    y2 = Y.copy()
    y2[rest] = np.random.default_rng(0).permutation(y2[rest])
    a = evaluate.self_training(4, X=X, y=Y)
    b = evaluate.self_training(4, X=X, y=y2)
    assert (a["model"].transduction_ == b["model"].transduction_).all()
    assert a["acc"] != b["acc"]  # only the score uses the hidden labels
    assert a["floor_acc"] == evaluate.floor(4, X=X, y=Y)["acc"]
    st = a["model"]
    assert a["n_iter"] == st.n_iter_ and a["termination"] == st.termination_condition_
    assert len(a["pseudo_acc_by_iter"]) == st.n_iter_
    assert sum(n for n, _ in a["pseudo_acc_by_iter"]) == (st.labeled_iter_ > 0).sum()
    wrong = ((st.labeled_iter_ > 0) & (st.transduction_ != Y)).sum()
    assert sum(w for _, w in a["pseudo_acc_by_iter"]) == wrong


def test_propagation_scores_only():
    idx = data.draw(4)
    rest = np.setdiff1d(np.arange(len(Y)), idx)
    y2 = Y.copy()
    y2[rest] = np.random.default_rng(0).permutation(y2[rest])
    a = evaluate.propagation(4, X=X, y=Y)
    b = evaluate.propagation(4, X=X, y=y2)
    assert (a["model"].transduction_ == b["model"].transduction_).all()
    assert a["acc"] != b["acc"] and a["closed_acc"] != b["closed_acc"]
    assert a["floor_acc"] == evaluate.floor(4, X=X, y=Y)["acc"]
    lp = a["model"]
    assert a["acc"] == (lp.transduction_[rest] == Y[rest]).mean()
    assert a["n_iter"] == lp.n_iter_ and a["converged"] == lp.converged_
    assert a["unreachable"] == lp.unreachable_.sum()
    assert 0.5 < a["closed_acc"] <= 1


def test_propagation_closed_acc_none_when_unsolvable():
    r = evaluate.propagation(4, "rbf", X=X, y=Y)
    assert r["closed_acc"] is None and 0.5 < r["acc"] <= 1


def test_spreading_scores_only():
    idx = data.draw(4)
    rest = np.setdiff1d(np.arange(len(Y)), idx)
    y2 = Y.copy()
    y2[rest] = np.random.default_rng(0).permutation(y2[rest])
    a = evaluate.spreading(4, X=X, y=Y)
    b = evaluate.spreading(4, X=X, y=y2)
    assert (a["model"].transduction_ == b["model"].transduction_).all()
    assert a["acc"] != b["acc"] and a["closed_acc"] != b["closed_acc"]
    assert a["floor_acc"] == evaluate.floor(4, X=X, y=Y)["acc"]
    ls = a["model"]
    assert a["acc"] == (ls.transduction_[rest] == Y[rest]).mean()  # the 1,747 only
    assert a["n_iter"] == ls.n_iter_ and a["converged"] == ls.converged_
    assert a["overruled"] == ls.overruled_ and a["unreachable"] == ls.unreachable_.sum()
    # hidden pictures no belief reached by the time the rounds stopped: they default to classes_[0]
    zero = ls.label_distributions_.sum(axis=1) == 0
    assert a["zero_rows"] == zero[rest].sum() >= ls.unreachable_[rest].sum()
    assert 0.5 < a["closed_acc"] <= 1


def test_methods_see_only_given_labels():
    from ss import graph

    lab = data.draw(5, n=30)
    T = graph.transition(graph.rbf(X, 20.0))
    S = graph.normalised(graph.rbf(X, 20.0))
    y2 = np.random.default_rng(1).permutation(Y)
    y2[lab] = Y[lab]
    a, b = evaluate.methods(lab, X, Y, T, S), evaluate.methods(lab, X, y2, T, S)
    assert set(a) == {"softmax", "self_training", "propagation", "spreading"}
    for m in a:
        assert len(a[m]) == len(Y) and (a[m] == b[m]).all(), m


def test_equal_labels():
    ns = [10, 20, 30, 50]
    assert evaluate.equal_labels(ns, [0.5, 0.6, 0.7, 0.8], 0.7) == 30  # grid hit
    assert evaluate.equal_labels(ns, [0.5, 0.6, 0.7, 0.8], 0.75) == 40  # halfway 30..50
    assert evaluate.equal_labels(ns, [0.5, 0.9, 0.7, 0.95], 0.8) == 17.5  # first crossing
    assert evaluate.equal_labels(ns, [0.5, 0.6, 0.7, 0.8], 0.81) is None  # never reached
    assert evaluate.equal_labels(ns, [0.5, 0.6, 0.7, 0.8], 0.4) == 10  # already at the start
