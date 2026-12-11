import numpy as np
import pytest

from ss import active, data
from ss.spreading import LabelSpreading

X, Y = data.load()
STRATEGIES = ("least_confidence", "margin", "entropy")


def test_uncertainty_values():
    P = np.array([[1.0, 0, 0], [0.5, 0.5, 0], [0, 0, 0]])
    lc, m, e = (active.uncertainty(P, s) for s in STRATEGIES)
    assert lc[:2].tolist() == [0, 0.5] and m[:2].tolist() == [-1, 0]
    assert e[0] == 0 and np.isclose(e[1], np.log(2))
    assert np.isinf(lc[2]) and np.isinf(m[2]) and np.isinf(e[2])
    with pytest.raises(ValueError):
        active.uncertainty(P, "random")


def test_query_ties_by_index():
    P = np.array([[0.5, 0.5], [0.9, 0.1], [0.5, 0.5], [0.5, 0.5]])
    assert active.query(P, np.array([3, 2, 1, 0]), "entropy", 2).tolist() == [0, 2]


def test_zero_rows_most_uncertain():
    P = np.array([[0.4, 0.6], [0.0, 0.0], [0.5, 0.5]])
    for s in STRATEGIES:
        assert active.query(P, np.arange(3), s, 1).tolist() == [1]


@pytest.mark.parametrize("picker", ["spreading", "softmax"])
def test_never_picks_scoring_set(picker):
    for s in STRATEGIES + ("random",):
        r = active.run(0, s, picker, X=X, y=Y)
        assert not set(r["picked"]) & set(r["score_idx"].tolist())
        assert len(set(r["picked"])) == 50 and r["n_labels"] == [10, 15, 20, 25, 30, 35, 40, 45, 50]
        assert len(r["acc"]) == len(r["n_labels"]) == len(r["digits_seen"])


def test_scoring_labels_only_score():
    # the split is stratified by spec, so it reads labels; once fixed, scoring labels only score
    split = data.split(3, Y)
    y2 = Y.copy()
    y2[split[0]] = np.random.default_rng(0).permutation(y2[split[0]])
    a = active.run(3, X=X, y=Y, split=split)
    b = active.run(3, X=X, y=y2, split=split)
    assert a["picked"] == b["picked"] and a["acc"] != b["acc"]


def test_random_matches_same_start():
    a = active.run(2, "entropy", X=X, y=Y)
    b = active.run(2, "random", X=X, y=Y)
    assert (a["start_idx"] == b["start_idx"]).all() and a["picked"][:10] == b["picked"][:10]
    rest = np.setdiff1d(data.split(2, Y)[1], b["start_idx"])
    order = rest[np.random.default_rng(2 + 2000).permutation(len(rest))]
    assert b["picked"][10:] == order[:40].tolist()


def test_order_matches_run():
    pool = data.split(3, Y)[1]
    seq = active.order(3, pool)
    assert sorted(seq.tolist()) == pool.tolist()
    assert active.run(3, "random", X=X, y=Y)["picked"] == seq[:50].tolist()


def test_missing_digits_at_start():
    seed = next(s for s in range(50)
                if active.run(s, "random", budget=10, X=X, y=Y)["digits_seen"][0] < 10)
    r = active.run(seed, "entropy", X=X, y=Y)
    assert r["digits_seen"][0] < 10 and r["n_labels"][-1] == 50
    r = active.run(seed, "entropy", "softmax", X=X, y=Y)
    assert r["n_labels"][-1] == 50


def test_last_batch_cut_to_budget():
    assert active.run(0, batch=15, X=X, y=Y)["n_labels"] == [10, 25, 40, 50]


def test_matches_sklearn_example():
    """scikit-learn's examples/semi_supervised/plot_label_propagation_digits_active_learning.py,
    run with scikit-learn and scipy, picks the same pictures as our spreading + query."""
    from scipy import stats
    from sklearn import datasets
    from sklearn.semi_supervised import LabelSpreading as SkLS

    digits = datasets.load_digits()
    rng = np.random.RandomState(0)
    indices = np.arange(len(digits.data))
    rng.shuffle(indices)
    Xe, ye = digits.data[indices[:330]], digits.target[indices[:330]]
    unl_sk = np.arange(330)[40:]
    unl_ours = unl_sk.copy()
    skipped = []
    for i in range(5):
        y_train = ye.copy()
        y_train[unl_sk] = -1
        sk = SkLS(gamma=0.25, max_iter=20).fit(Xe, y_train)
        ent = stats.distributions.entropy(sk.label_distributions_.T)
        order = np.argsort(ent)[::-1]
        picks_sk = order[np.isin(order, unl_sk)][:5]

        y_ours = ye.copy()
        y_ours[unl_ours] = -1
        ours = LabelSpreading(gamma=0.25, max_iter=20).fit(Xe, y_ours)
        picks_ours = active.query(ours.label_distributions_, unl_ours, "entropy", 5)

        if sorted(picks_sk.tolist()) != sorted(picks_ours.tolist()):
            ranked = np.sort(ent[unl_sk])[::-1]
            assert ranked[4] - ranked[5] <= 1e-12  # differ only where 5th and 6th tie
            skipped.append(i)
        unl_sk = np.setdiff1d(unl_sk, picks_sk)
        unl_ours = np.setdiff1d(unl_ours, picks_sk)  # both continue with the example's picks
    print(f"skipped rounds: {skipped}")
    assert len(skipped) <= 1
