"""Multi-class logistic (softmax) regression, built from scratch with NumPy.

Objective (the same one scikit-learn's LogisticRegression minimises):
    loss(W, b) = -sum_i log p(true class of i) + alpha/2 * ||W||^2   (intercepts b unpenalised)
with p = softmax(X W^T + b). W has one row per class, b one entry per class.
"""

import numpy as np


def softmax(Z: np.ndarray) -> np.ndarray:
    """Row-wise softmax; subtracting each row's max keeps exp() from overflowing."""
    E = np.exp(Z - Z.max(axis=1, keepdims=True))
    return E / E.sum(axis=1, keepdims=True)


def _log_softmax(Z: np.ndarray) -> np.ndarray:
    Z = Z - Z.max(axis=1, keepdims=True)
    return Z - np.log(np.exp(Z).sum(axis=1, keepdims=True))


def loss(W: np.ndarray, b: np.ndarray, X: np.ndarray, Y: np.ndarray, alpha: float) -> float:
    """Summed log loss plus the L2 penalty. Y is one-hot, shape (n, K)."""
    return float(-(Y * _log_softmax(X @ W.T + b)).sum() + 0.5 * alpha * (W * W).sum())


def gradient(W, b, X, Y, alpha):
    """(dloss/dW, dloss/db): residuals P - Y pushed back through the inputs, plus alpha W."""
    R = softmax(X @ W.T + b) - Y
    return R.T @ X + alpha * W, R.sum(axis=0)


def hessian(W, b, X, alpha):
    """Second derivatives over the flattened parameters [W_k | b_k] for k = 0..K-1.

    Block (k, l) = sum_i (p_ik [k == l] - p_ik p_il) xa_i xa_i^T, xa_i = [x_i, 1];
    alpha is added on the W diagonal only (the intercepts are not penalised).
    """
    P = softmax(X @ W.T + b)
    n, d = X.shape
    k = W.shape[0]
    Xa = np.hstack([X, np.ones((n, 1))])
    A = (P[:, :, None] * Xa[:, None, :]).reshape(n, k * (d + 1))
    H = -(A.T @ A)
    for c in range(k):
        s = slice(c * (d + 1), (c + 1) * (d + 1))
        H[s, s] += (Xa * P[:, c : c + 1]).T @ Xa
    penalty = np.tile(np.r_[np.full(d, alpha), 0.0], k)
    H[np.diag_indices_from(H)] += penalty
    return H
