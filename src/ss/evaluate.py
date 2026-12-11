"""Floor (50 labels), ceiling (all labels) and choosing alpha from the labelled pictures only.

The hidden labels of the 1,747 unlabelled pictures are used for one thing: the score.
"""

import numpy as np

from ss import data, graph
from ss.propagation import LabelPropagation, closed_form
from ss.selftrain import SelfTraining
from ss.softmax import Softmax
from ss.spreading import LabelSpreading
from ss.spreading import closed_form as spread_closed_form

ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0]  # fixed in advance; never widened after seeing results


def floor(seed: int, alpha: float = 1.0, X=None, y=None) -> dict:
    """Fit on the seed's 50 labelled pictures; accuracy on the other 1,747."""
    if X is None:
        X, y = data.load()
    idx = data.draw(seed, n_total=len(y))
    rest = np.setdiff1d(np.arange(len(y)), idx)
    model = Softmax(alpha=alpha).fit(X[idx], y[idx])
    return {
        "acc": float((model.predict(X[rest]) == y[rest]).mean()),
        "missing_classes": int(10 - len(model.classes_)),
        "model": model,
    }


def self_training(seed: int, criterion: str = "threshold", X=None, y=None, **kw) -> dict:
    """Self-train from the seed's 50 labels; score the final model and each round's pseudo-labels.

    The fit sees -1 for every hidden label; the hidden labels are read only after it, to score.
    """
    if X is None:
        X, y = data.load()
    idx = data.draw(seed, n_total=len(y))
    rest = np.setdiff1d(np.arange(len(y)), idx)
    partial = np.full(len(y), -1)
    partial[idx] = y[idx]
    st = SelfTraining(criterion=criterion, **kw).fit(X, partial)
    wrong = st.transduction_ != y
    return {
        "acc": float((st.predict(X[rest]) == y[rest]).mean()),
        "pseudo_acc_by_iter": [
            (int((st.labeled_iter_ == r).sum()), int(((st.labeled_iter_ == r) & wrong).sum()))
            for r in range(1, st.n_iter_ + 1)
        ],
        "n_iter": st.n_iter_,
        "termination": st.termination_condition_,
        "floor_acc": floor(seed, X=X, y=y)["acc"],
        "model": st,
    }


def propagation(seed: int, kernel: str = "knn", X=None, y=None, **kw) -> dict:
    """Spread the seed's 50 labels along the graph; score the iteration and the closed form.

    The fit sees -1 for every hidden label; the hidden labels are read only after it, to score.
    """
    if X is None:
        X, y = data.load()
    idx = data.draw(seed, n_total=len(y))
    rest = np.setdiff1d(np.arange(len(y)), idx)
    partial = np.full(len(y), -1)
    partial[idx] = y[idx]
    lp = LabelPropagation(kernel=kernel, **kw)
    W = graph.rbf(X, lp.gamma) if kernel == "rbf" else graph.knn(X, lp.n_neighbors)
    T = graph.transition(W)
    lp.fit_graph(T, partial)
    # unreachable rows are all zero, so argmax gives classes_[0], as in the iteration
    try:
        closed = lp.classes_[closed_form(T, partial).argmax(axis=1)]
        closed_acc = float((closed[rest] == y[rest]).mean())
    except ValueError:  # ill-conditioned: no trustworthy closed-form answer
        closed_acc = None
    return {
        "acc": float((lp.transduction_[rest] == y[rest]).mean()),
        "closed_acc": closed_acc,
        "n_iter": lp.n_iter_,
        "converged": lp.converged_,
        "unreachable": int(lp.unreachable_.sum()),
        "floor_acc": floor(seed, X=X, y=y)["acc"],
        "model": lp,
    }


def spreading(seed: int, kernel: str = "knn", X=None, y=None, **kw) -> dict:
    """Label spreading from the seed's 50 labels; score the iteration and the closed form.

    The fit sees -1 for every hidden label; the hidden labels are read only after it, to score
    the 1,747 (given labels it overruled are counted, never scored).
    """
    if X is None:
        X, y = data.load()
    idx = data.draw(seed, n_total=len(y))
    rest = np.setdiff1d(np.arange(len(y)), idx)
    partial = np.full(len(y), -1)
    partial[idx] = y[idx]
    ls = LabelSpreading(kernel=kernel, **kw)
    W = graph.rbf(X, ls.gamma) if kernel == "rbf" else graph.knn(X, ls.n_neighbors)
    S = graph.normalised(W)
    ls.fit_graph(S, partial)
    try:
        closed = ls.classes_[spread_closed_form(S, partial, ls.alpha).argmax(axis=1)]
        closed_acc = float((closed[rest] == y[rest]).mean())
    except ValueError:  # ill-conditioned: no trustworthy closed-form answer
        closed_acc = None
    return {
        "acc": float((ls.transduction_[rest] == y[rest]).mean()),
        "closed_acc": closed_acc,
        "n_iter": ls.n_iter_,
        "converged": ls.converged_,
        "overruled": ls.overruled_,
        # hidden pictures no belief had reached when the rounds stopped (closest label too many
        # links away, or no path at all): an all-zero row, so they get classes_[0] by default
        "zero_rows": int((ls.label_distributions_[rest].sum(axis=1) == 0).sum()),
        "unreachable": int(ls.unreachable_.sum()),
        "floor_acc": floor(seed, X=X, y=y)["acc"],
        "model": ls,
    }


def stratified_folds(y, folds: int, seed: int = 0) -> list[np.ndarray]:
    """Each class's rows are shuffled and dealt round-robin, so every fold keeps the class mix."""
    rng = np.random.default_rng(seed)
    fold_of = np.empty(len(y), dtype=int)
    for c in np.unique(y):
        rows = rng.permutation(np.flatnonzero(y == c))
        fold_of[rows] = np.arange(len(rows)) % folds
    return [np.flatnonzero(fold_of == f) for f in range(folds)]


def ceiling(alpha: float = 1.0, folds: int = 5, seed: int = 0) -> dict:
    """Stratified k-fold accuracy with every label known (training-row scores would flatter)."""
    X, y = data.load()
    accs = []
    for test in stratified_folds(y, folds, seed):
        train = np.setdiff1d(np.arange(len(y)), test)
        accs.append(float((Softmax(alpha=alpha).fit(X[train], y[train]).predict(X[test]) == y[test])
                          .mean()))
    return {"mean": float(np.mean(accs)), "fold_accs": accs}


def cv_alpha(X, y, alphas, folds: int = 5, seed: int = 0) -> float:
    """Plain shuffled k-fold on the labelled rows only; ties go to the larger (simpler) alpha."""
    parts = np.array_split(np.random.default_rng(seed).permutation(len(y)), folds)
    scores = []
    for a in alphas:
        hits = 0
        for test in parts:
            train = np.setdiff1d(np.arange(len(y)), test)
            hits += (Softmax(alpha=a).fit(X[train], y[train]).predict(X[test]) == y[test]).sum()
        scores.append(hits)
    best = max(scores)
    return max(a for a, s in zip(alphas, scores, strict=True) if s == best)


def methods(lab, X, y, T, S) -> dict:
    """Every method's guess for every picture, fitted from y[lab] only (all other labels -1).

    Fixed defaults, none picked from scores: softmax alpha 1, self-training threshold 0.75,
    propagation on T and spreading on S (scikit-learn's RBF gamma 20 graphs), alpha 0.2.
    """
    lab = np.asarray(lab)
    partial = np.full(len(y), -1)
    partial[lab] = np.asarray(y)[lab]
    return {
        "softmax": Softmax(alpha=1.0).fit(X[lab], partial[lab]).predict(X),
        "self_training": SelfTraining().fit(X, partial).predict(X),
        "propagation": LabelPropagation().fit_graph(T, partial).transduction_,
        "spreading": LabelSpreading().fit_graph(S, partial).transduction_,
    }


def equal_labels(ns, accs, target):
    """Labels at which the curve (ns, accs) first reaches target, linear between points;
    None if it never does. Already there at ns[0] returns ns[0] (the true crossing may be lower)."""
    for i, (n, a) in enumerate(zip(ns, accs, strict=True)):
        if a >= target:
            if i == 0:
                return n
            n0, a0 = ns[i - 1], accs[i - 1]
            return n0 + (n - n0) * (target - a0) / (a - a0)
    return None
