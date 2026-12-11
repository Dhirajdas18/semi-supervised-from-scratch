import numpy as np
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.neighbors import NearestNeighbors

from ss import data, graph

X, Y = data.load()


def test_sq_dists_exact_on_digits():
    d = graph.sq_dists(X)
    assert (np.diag(d) == 0).all() and (d >= 0).all() and (d == d.T).all()
    # pixels are multiples of 1/16, so every squared distance is a multiple of 1/256
    assert (d * 256 == np.round(d * 256)).all()
    i, j = 3, 900
    assert d[i, j] == ((X[i] - X[j]) ** 2).sum()


def test_rbf_matches_sklearn():
    for g in (20, 0.25):
        assert np.abs(graph.rbf(X, g) - rbf_kernel(X, X, gamma=g)).max() < 1e-12


def test_knn_includes_self():
    W = graph.knn(X, 7)
    assert (np.diag(W) == 1).all() and (W.sum(axis=1) == 7).all()


def test_knn_matches_sklearn_outside_ties():
    ours = graph.knn(X, 7)
    nn = NearestNeighbors(n_neighbors=7).fit(X)
    theirs = nn.kneighbors_graph(X, 7, mode="connectivity").toarray()
    d = np.sort(graph.sq_dists(X), axis=1)
    tie = d[:, 6] == d[:, 7]  # 7th and 8th nearest (self is the 1st) at the same distance
    assert tie.sum() == 46
    assert (ours[~tie] == theirs[~tie]).all()
    differ = (ours != theirs).any(axis=1)
    assert differ[tie].sum() == differ.sum()  # every row that differs is a tie row


def test_transition_rows_sum_to_one():
    for W in (graph.rbf(X, 20), graph.knn(X, 7)):
        T = graph.transition(W)
        assert np.abs(T.sum(axis=1) - 1).max() < 1e-12
    assert set(np.unique(graph.transition(graph.knn(X, 7)))) == {0, 1 / 7}


def test_unreachable_rows_zero_and_counted():
    # 0 is labelled; 1 -> 0, 2 -> 1 reach it; 3 and 4 point only at each other
    W = np.zeros((5, 5))
    W[1, 0] = W[2, 1] = W[3, 4] = W[4, 3] = 1
    np.fill_diagonal(W, 1)
    labelled = np.array([True, False, False, False, False])
    assert graph.unreachable(graph.transition(W), labelled).tolist() == [False, False, False,
                                                                         True, True]


def test_normalised_matches_scipy():
    from scipy.sparse.csgraph import laplacian

    for W in (graph.knn(X, 7), graph.rbf(X, 20)):
        L = -laplacian(W, normed=True)
        np.fill_diagonal(L, 0)
        assert np.abs(graph.normalised(W) - L).max() < 1e-12


def test_normalised_zero_degree_finite():
    W = graph.knn(X, 7)
    W0 = W - np.diag(np.diag(W))
    assert (W0.sum(axis=0) == 0).sum() == 62  # pictures no other picture lists
    S = graph.normalised(W)
    assert np.isfinite(S).all() and (np.diag(S) == 0).all()
