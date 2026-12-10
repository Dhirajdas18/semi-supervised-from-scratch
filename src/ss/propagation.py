"""Label propagation with hard clamping, with scikit-learn's LabelPropagation rules.

Every picture holds a row of 10 numbers (how much it believes each digit). Each step:
F <- T F (each picture takes the weighted average of the pictures it listens to), each row is
divided by its sum, and the labelled pictures are reset to their true one-hot rows. Repeat until
the rows barely move. The answer it heads for can also be solved in one go (closed_form).
"""

import numpy as np

from ss import graph


def _normalise(F):
    s = F.sum(axis=1, keepdims=True)
    s[s == 0] = 1
    return F / s


def _one_hot(y):
    y = np.asarray(y)
    classes = np.unique(y[y != -1])
    F = (y[:, None] == classes[None, :]).astype(float)
    return classes, F


class LabelPropagation:
    """kernel="rbf" (every pair joined, weight exp(-gamma d^2)) or "knn" (n_neighbors nearest,
    self included). Unlabelled pictures carry y = -1."""

    def __init__(self, kernel="rbf", gamma=20.0, n_neighbors=7, max_iter=1000, tol=1e-3,
                 keep_history=False):
        if kernel not in ("rbf", "knn"):
            raise ValueError(f"unknown kernel {kernel!r}")
        if gamma < 0:
            raise ValueError(f"gamma must be >= 0, got {gamma}")
        if n_neighbors < 1:
            raise ValueError(f"n_neighbors must be >= 1, got {n_neighbors}")
        if max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {max_iter}")
        if tol < 0:
            raise ValueError(f"tol must be >= 0, got {tol}")
        self.kernel, self.gamma, self.n_neighbors = kernel, gamma, n_neighbors
        self.max_iter, self.tol, self.keep_history = max_iter, tol, keep_history

    def fit(self, X, y):
        W = graph.rbf(X, self.gamma) if self.kernel == "rbf" else graph.knn(X, self.n_neighbors)
        return self.fit_graph(graph.transition(W), y)

    def fit_graph(self, T, y):
        y = np.asarray(y)
        unlabelled = (y == -1)[:, None]
        self.classes_, F = _one_hot(y)
        y_static = F.copy()  # unlabelled rows are already 0
        self.unreachable_ = graph.unreachable(T, ~unlabelled[:, 0])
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
            F = np.where(unlabelled, _normalise(T @ F), y_static)
            if self.keep_history:
                self.history_.append(self.classes_[F.argmax(axis=1)])
        # steps taken: the check before each step, plus the one that stopped it
        self.n_iter_ = len(self.diffs_) - 1 if self.converged_ else self.max_iter
        # how close the stop rule came to tol; within float noise, scikit-learn may stop 1 apart
        self.stop_margin_ = float(np.min(np.abs(np.array(self.diffs_) - self.tol)))
        self.label_distributions_ = _normalise(F)
        self.transduction_ = self.classes_[self.label_distributions_.argmax(axis=1)]
        return self


def closed_form(T, y):
    """The answer the iteration heads for, solved directly:
    F_U = (I - T_UU)^-1 T_UL Y_L on the unlabelled pictures that can reach a label; zero rows
    for the rest (no label ever reaches them, so the iteration leaves them at zero too).
    It equals the iteration's limit when reachable rows put no weight on unreachable ones
    (always true for the RBF graph); then every reachable row already sums to 1.
    """
    y = np.asarray(y)
    _, Y = _one_hot(y)
    L = y != -1
    U = ~L & ~graph.unreachable(T, L)
    F = np.zeros_like(Y)
    F[L] = Y[L]
    A = np.eye(U.sum()) - T[np.ix_(U, U)]
    F[U] = np.linalg.solve(A, T[np.ix_(U, L)] @ Y[L])
    # true beliefs are >= 0 and each row sums to at most 1; anything else is rounding blown up
    # by a nearly singular I - T_UU (e.g. RBF with a large gamma, where T is almost I)
    if (F[U] < -1e-9).any() or (F[U].sum(axis=1) > 1 + 1e-6).any():
        raise ValueError("closed form is ill-conditioned here: I - T_UU is singular to float64")
    return _normalise(F)
