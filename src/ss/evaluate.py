"""Floor (50 labels), ceiling (all labels) and choosing alpha from the labelled pictures only.

The hidden labels of the 1,747 unlabelled pictures are used for one thing: the score.
"""

import numpy as np

from ss import data
from ss.softmax import Softmax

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
