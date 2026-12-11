"""Label spreading with soft clamping, with scikit-learn's LabelSpreading rules.

Same graphs as label propagation, normalised on both sides (S = D^-1/2 W D^-1/2). Each step
F <- alpha S F + (1 - alpha) Y: every picture keeps a share alpha of what flows in and gets
1 - alpha of its given label back. Labelled pictures are not reset, so a given label can be
overruled when its neighbours all disagree. The answer it heads for: (1 - alpha)(I - alpha S)^-1 Y.
"""

import numpy as np

from ss import graph
from ss.propagation import _normalise, _one_hot


class LabelSpreading:
    """kernel="rbf" or "knn" as in LabelPropagation; alpha in (0, 1). Unlabelled pictures carry
    y = -1. Defaults are scikit-learn's: alpha 0.2, at most 30 rounds."""

    def __init__(self, kernel="rbf", gamma=20.0, n_neighbors=7, alpha=0.2, max_iter=30,
                 tol=1e-3, keep_history=False):
        if kernel not in ("rbf", "knn"):
            raise ValueError(f"unknown kernel {kernel!r}")
        if gamma < 0:
            raise ValueError(f"gamma must be >= 0, got {gamma}")
        if n_neighbors < 1:
            raise ValueError(f"n_neighbors must be >= 1, got {n_neighbors}")
        if not 0 < alpha < 1:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {max_iter}")
        if tol < 0:
            raise ValueError(f"tol must be >= 0, got {tol}")
        self.kernel, self.gamma, self.n_neighbors, self.alpha = kernel, gamma, n_neighbors, alpha
        self.max_iter, self.tol, self.keep_history = max_iter, tol, keep_history

    def fit(self, X, y):
        W = graph.rbf(X, self.gamma) if self.kernel == "rbf" else graph.knn(X, self.n_neighbors)
        return self.fit_graph(graph.normalised(W), y)

    def fit_graph(self, S, y):
        y = np.asarray(y)
        labelled = y != -1
        self.classes_, F = _one_hot(y)
        y_static = (1 - self.alpha) * F
        self.unreachable_ = graph.unreachable(S, labelled)
        prev = np.zeros_like(F)
        self.diffs_, self.history_ = [], []
        self.converged_ = False
        for _ in range(self.max_iter):
            diff = float(np.abs(F - prev).sum())
            self.diffs_.append(diff)
            if diff < self.tol:
                self.converged_ = True
                break
            prev = F
            F = self.alpha * (S @ F) + y_static
            if self.keep_history:
                self.history_.append(self.classes_[F.argmax(axis=1)])
        self.n_iter_ = len(self.diffs_) - 1 if self.converged_ else self.max_iter
        self.stop_margin_ = float(np.min(np.abs(np.array(self.diffs_) - self.tol)))
        self.label_distributions_ = _normalise(F)
        self.transduction_ = self.classes_[self.label_distributions_.argmax(axis=1)]
        # given labels the neighbours talked it out of (soft clamping); never part of the score
        self.overruled_ = int((self.transduction_[labelled] != y[labelled]).sum())
        return self


def closed_form(S, y, alpha):
    """F* = (1 - alpha)(I - alpha S)^-1 Y, rows normalised: the iteration's limit."""
    _, Y = _one_hot(y)
    F = (1 - alpha) * np.linalg.solve(np.eye(len(Y)) - alpha * S, Y)
    # true beliefs are >= 0; anything else is rounding blown up by a nearly singular system
    if (F < -1e-9).any():
        raise ValueError("closed form is ill-conditioned here: I - alpha S is singular to float64")
    return _normalise(F)
