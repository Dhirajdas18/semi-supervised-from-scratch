"""Graphs over the pictures, with scikit-learn's LabelPropagation rules.

W[i, j] says how much picture i listens to picture j. T = W with each row divided by its sum,
so a step F <- T F makes every picture's label guess the weighted average of the pictures it
listens to.
"""

import numpy as np


def sq_dists(X):
    """Squared distances ||x_i - x_j||^2, diagonal 0. Exact on the digits: every pixel is a
    multiple of 1/16, so all the sums and products below are exact in float64."""
    X = np.asarray(X, float)
    n2 = (X**2).sum(axis=1)
    d = n2[:, None] + n2[None, :] - 2 * X @ X.T
    np.maximum(d, 0, out=d)
    np.fill_diagonal(d, 0)
    return d


def rbf(X, gamma):
    """W_ij = exp(-gamma ||x_i - x_j||^2); W_ii = 1."""
    return np.exp(-gamma * sq_dists(X))


def knn(X, k):
    """0/1 matrix: row i has a 1 at each of its k nearest pictures, itself included (first).
    Ties are broken by picture index (stable sort); scikit-learn's search breaks them its own way.
    """
    d = sq_dists(X)
    np.fill_diagonal(d, -1)  # self first, even if a duplicate picture sits at distance 0
    nbrs = np.argsort(d, axis=1, kind="stable")[:, :k]
    W = np.zeros_like(d)
    np.put_along_axis(W, nbrs, 1.0, axis=1)
    return W


def transition(W):
    """Row-normalise: T = W / W.sum(axis=1)."""
    return W / W.sum(axis=1, keepdims=True)


def unreachable(T, labelled):
    """True for pictures with no directed path to a labelled picture (i -> j where T[i, j] > 0).
    No label can ever flow to them."""
    reach = np.asarray(labelled, bool).copy()
    while True:
        new = reach | (T[:, reach] > 0).any(axis=1)
        if (new == reach).all():
            return ~reach
        reach = new


def normalised(W):
    """S = D^-1/2 W0 D^-1/2, scikit-learn's LabelSpreading graph: W0 is W without self-links and
    D holds W0's column sums (how many pictures list each one, SciPy's normed Laplacian); a zero
    sum becomes 1 so a picture nobody lists stays finite."""
    W0 = np.array(W, float)
    np.fill_diagonal(W0, 0)
    d = W0.sum(axis=0)
    d[d == 0] = 1
    s = 1 / np.sqrt(d)
    return s[:, None] * W0 * s[None, :]
