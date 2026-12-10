import numpy as np
import pytest

from ss.softmax import gradient, hessian, loss, softmax


def _problem(seed=0, n=12, d=4, k=3, alpha=0.7):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    Y = np.eye(k)[rng.integers(0, k, n)]
    W = rng.normal(size=(k, d))
    b = rng.normal(size=k)
    return W, b, X, Y, alpha


def test_softmax_rows_sum_to_one():
    P = softmax(np.random.default_rng(1).normal(size=(5, 4)))
    assert np.allclose(P.sum(axis=1), 1)
    assert (P > 0).all()


def test_softmax_stable_for_large_logits():
    P = softmax(np.array([[1000.0, 0.0, -1000.0], [-1000.0, -1000.0, -999.0]]))
    assert np.isfinite(P).all()
    assert np.allclose(P[0], [1, 0, 0])
    W = np.array([[1000.0], [0.0], [-1000.0]])
    value = loss(W, np.zeros(3), np.array([[1.0]]), np.array([[0.0, 0.0, 1.0]]), 0.0)
    assert np.isfinite(value) and value == pytest.approx(2000.0)


def test_loss_hand_example():
    # 2 pictures, 1 feature, 3 classes. W = [1, 0, -1], b = 0, alpha = 0.5.
    # Picture 1: x=1, logits [1, 0, -1], true class 0: p = e/(e + 1 + 1/e) = 0.66524,
    #   -ln p = 0.40761.
    # Picture 2: x=2, logits [2, 0, -2], true class 2: p = e^-2/(e^2 + 1 + e^-2) = 0.015876,
    #   -ln p = 4.14293.
    # Penalty: alpha/2 * (1 + 0 + 1) = 0.5. Total = 5.05054.
    W = np.array([[1.0], [0.0], [-1.0]])
    X = np.array([[1.0], [2.0]])
    Y = np.array([[1.0, 0, 0], [0, 0, 1.0]])
    assert loss(W, np.zeros(3), X, Y, 0.5) == pytest.approx(5.05054, abs=1e-5)


def test_gradient_matches_finite_differences():
    W, b, X, Y, alpha = _problem()
    gW, gb = gradient(W, b, X, Y, alpha)
    h = 1e-6
    for i in np.ndindex(W.shape):
        E = np.zeros_like(W)
        E[i] = h
        num = (loss(W + E, b, X, Y, alpha) - loss(W - E, b, X, Y, alpha)) / (2 * h)
        assert gW[i] == pytest.approx(num, rel=1e-6, abs=1e-8)
    for j in range(len(b)):
        e = np.zeros_like(b)
        e[j] = h
        num = (loss(W, b + e, X, Y, alpha) - loss(W, b - e, X, Y, alpha)) / (2 * h)
        assert gb[j] == pytest.approx(num, rel=1e-6, abs=1e-8)


def test_hessian_matches_finite_differences_of_gradient():
    W, b, X, Y, alpha = _problem(seed=2)
    k, d = W.shape
    H = hessian(W, b, X, alpha)
    assert H.shape == (k * (d + 1), k * (d + 1))
    theta = np.concatenate([W, b[:, None]], axis=1).ravel()  # flattened [W | b], row per class

    def grad(t):
        T = t.reshape(k, d + 1)
        gW, gb = gradient(T[:, :d], T[:, d], X, Y, alpha)
        return np.concatenate([gW, gb[:, None]], axis=1).ravel()

    h = 1e-6
    for j in range(theta.size):
        e = np.zeros_like(theta)
        e[j] = h
        col = (grad(theta + e) - grad(theta - e)) / (2 * h)
        assert np.allclose(H[:, j], col, rtol=1e-5, atol=1e-7)
