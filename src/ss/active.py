"""Active learning: start from a few random labels, then keep asking for the labels of the
pictures the model is least sure about.

Every draw sets aside a scoring set (data.split) that is never asked about; labels are asked for
only from the pool. Asking reveals that picture's true label, as a person labelling it would.
The scoring set's labels are read only to score.
"""

import numpy as np

from ss import data, graph
from ss.softmax import Softmax
from ss.spreading import LabelSpreading

STRATEGIES = ("least_confidence", "margin", "entropy")


def uncertainty(P, strategy):
    """Higher = less sure. P holds normalised belief rows; an all-zero row (nothing reached it)
    is +inf under every strategy, because nothing is known about it."""
    P = np.asarray(P, float)
    if strategy == "least_confidence":
        u = 1 - P.max(axis=1)
    elif strategy == "margin":
        top = -np.sort(-P, axis=1)
        second = top[:, 1] if P.shape[1] > 1 else 0.0
        u = -(top[:, 0] - second)
    elif strategy == "entropy":
        with np.errstate(divide="ignore", invalid="ignore"):
            u = -np.where(P > 0, P * np.log(P), 0.0).sum(axis=1)
    else:
        raise ValueError(f"unknown strategy {strategy!r}")
    return np.where(P.sum(axis=1) == 0, np.inf, u)


def query(P, candidates, strategy, batch):
    """The batch candidates with the highest uncertainty; ties go to the lower picture index."""
    c = np.sort(np.asarray(candidates))
    u = uncertainty(np.asarray(P)[c], strategy)
    return c[np.argsort(-u, kind="stable")[:batch]]


def order(seed, pool, start=10):
    """The seeded random label order over the pool: start pictures (seed + 1000), sorted, then
    the rest in one seed + 2000 permutation. Its first n are the random labels at n."""
    start_idx = np.sort(np.random.default_rng(seed + 1000).choice(pool, start, replace=False))
    rest = np.setdiff1d(pool, start_idx)
    perm = np.random.default_rng(seed + 2000).permutation(len(rest))
    return np.concatenate([start_idx, rest[perm]])


def run(seed, strategy="entropy", picker="spreading", start=10, batch=5, budget=50, X=None,
        y=None, S=None, split=None):
    """One draw: start random labels from the pool, then ask batch at a time until budget.
    picker "spreading" (scikit-learn's default LabelSpreading: RBF, gamma 20, alpha 0.2) or
    "softmax" (alpha 1); the same model scores the scoring set after every step.
    strategy "random" adds pool pictures in a fixed seeded order instead (the paired baseline).
    split: (scoring set, pool), default data.split(seed, y); stratifying reads labels, by design."""
    if X is None:
        X, y = data.load()
    y = np.asarray(y)
    score, pool = split if split is not None else data.split(seed, y)
    seq = order(seed, pool, start)
    start_idx = seq[:start]
    if picker == "spreading" and S is None:
        S = graph.normalised(graph.rbf(X, 20.0))
    picked = start_idx.tolist()
    out = {"n_labels": [], "acc": [], "digits_seen": [], "score_idx": score,
           "start_idx": start_idx}
    while True:
        lab = np.array(picked)
        if picker == "spreading":
            partial = np.full(len(y), -1)
            partial[lab] = y[lab]
            model = LabelSpreading().fit_graph(S, partial)
            P, guess = model.label_distributions_, model.transduction_[score]
        elif picker == "softmax":
            model = Softmax(alpha=1.0).fit(X[lab], y[lab])
            P, guess = model.predict_proba(X), model.predict(X[score])
        else:
            raise ValueError(f"unknown picker {picker!r}")
        out["n_labels"].append(len(picked))
        out["acc"].append(float((guess == y[score]).mean()))
        out["digits_seen"].append(len(np.unique(y[lab])))
        if len(picked) >= budget:
            break
        k = min(batch, budget - len(picked))
        if strategy == "random":
            new = seq[len(picked): len(picked) + k]
        else:
            new = query(P, np.setdiff1d(pool, lab), strategy, k)
        picked += new.tolist()
    out["picked"] = picked
    return out
