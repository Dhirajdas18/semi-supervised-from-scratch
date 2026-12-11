"""The digits set (1,797 8x8 pictures) and the random draws of which 50 have labels."""

import numpy as np

SEEDS = range(20)  # every headline number is the mean and range over these 20 draws
N_LABELLED = 50


def load():
    """Pixels scaled to 0..1 (divided by 16, a fixed rule that uses no labels) and labels 0..9."""
    from sklearn.datasets import load_digits  # dataset file only; no model code from scikit-learn

    d = load_digits()
    return d.data / 16.0, d.target.astype(int)


def draw(seed: int, n: int = N_LABELLED, n_total: int = 1797) -> np.ndarray:
    """Sorted indices of the n labelled pictures: uniform, no replacement, not stratified."""
    return np.sort(np.random.default_rng(seed).choice(n_total, size=n, replace=False))


def split(seed: int, y, n_score: int = 497) -> tuple[np.ndarray, np.ndarray]:
    """(scoring set, pool): a stratified set of n_score pictures no method may label, and the rest.

    Class quotas: floor(n_c * n_score / n), then +1 for the largest remainders (lower digit first
    on ties) until they sum to n_score. Within a class, pictures follow one seeded permutation.
    """
    y = np.asarray(y)
    classes, counts = np.unique(y, return_counts=True)
    exact = counts * n_score / len(y)
    quota = np.floor(exact).astype(int)
    order = np.argsort(-(exact - quota), kind="stable")
    quota[order[: n_score - quota.sum()]] += 1
    perm = np.random.default_rng(seed).permutation(len(y))
    score = np.concatenate([perm[y[perm] == c][:q] for c, q in zip(classes, quota, strict=True)])
    score = np.sort(score)
    return score, np.setdiff1d(np.arange(len(y)), score)
