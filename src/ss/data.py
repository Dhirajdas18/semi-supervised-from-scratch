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
