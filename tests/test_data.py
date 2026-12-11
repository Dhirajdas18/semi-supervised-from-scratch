import numpy as np

from ss import data

X, Y = data.load()


def test_split_stratified():
    score, pool = data.split(0, Y)
    assert len(score) == 497 and len(pool) == 1300
    assert not set(score) & set(pool)
    assert sorted(np.concatenate([score, pool]).tolist()) == list(range(1797))
    assert (np.diff(score) > 0).all() and (np.diff(pool) > 0).all()
    want = np.bincount(Y) * 497 / 1797
    assert (np.abs(np.bincount(Y[score], minlength=10) - want) < 1).all()
    again, _ = data.split(0, Y)
    assert (again == score).all()
    assert (data.split(1, Y)[0] != score).any()
