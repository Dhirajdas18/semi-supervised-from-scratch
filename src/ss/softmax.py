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


class Softmax:
    """Softmax regression fitted to the exact minimum of `loss` (Newton) or by gradient descent.

    solver="newton": step = least-squares solution of H step = -g. H is singular only along a
    common shift of all intercepts (it changes no probability); the minimum-norm step never moves
    that way, so starting from b = 0 the intercepts stay centred (sum zero).
    solver="gd": plain gradient descent on the mean loss with step `lr` (for the convergence
    chart; slow on purpose).
    """

    def __init__(self, alpha=1.0, solver="newton", tol=1e-10, max_iter=100, lr=0.5):
        if solver not in ("newton", "gd"):
            raise ValueError(f"unknown solver {solver!r}")
        self.alpha, self.solver, self.tol, self.max_iter, self.lr = alpha, solver, tol, max_iter, lr

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y)
        self.classes_ = np.unique(y)  # fit only the classes present, as scikit-learn does
        Y = (y[:, None] == self.classes_).astype(float)
        k, d = len(self.classes_), X.shape[1]
        W, b = np.zeros((k, d)), np.zeros(k)
        f = loss(W, b, X, Y, self.alpha)
        self.history_ = []
        self.n_iter_ = 0
        for _ in range(self.max_iter):
            gW, gb = gradient(W, b, X, Y, self.alpha)
            if max(np.abs(gW).max(), np.abs(gb).max()) < self.tol:
                break
            if self.solver == "gd":
                W, b = W - self.lr / len(y) * gW, b - self.lr / len(y) * gb
                f = loss(W, b, X, Y, self.alpha)
            else:
                g = np.concatenate([gW, gb[:, None]], axis=1).ravel()
                step = np.linalg.lstsq(hessian(W, b, X, self.alpha), -g, rcond=None)[0]
                S = step.reshape(k, d + 1)
                t = 1.0
                while True:  # backtracking: halve until the loss drops enough (Armijo)
                    W2, b2 = W + t * S[:, :d], b + t * S[:, d]
                    f2 = loss(W2, b2, X, Y, self.alpha)
                    if f2 <= f + 1e-4 * t * (g @ step) or t < 1e-10:
                        break
                    t /= 2
                W, b, f = W2, b2, f2
            self.history_.append(f)
            self.n_iter_ += 1
        self.coef_, self.intercept_ = W, b - b.mean()
        return self

    def predict_proba(self, X):
        X = np.asarray(X, float)
        if X.ndim != 2 or X.shape[1] != self.coef_.shape[1]:
            raise ValueError(f"X has {X.shape[-1]} columns; the model was fitted on "
                             f"{self.coef_.shape[1]}")
        return softmax(X @ self.coef_.T + self.intercept_)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
