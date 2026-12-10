"""Self-training on top of the softmax classifier, with scikit-learn's SelfTrainingClassifier rules.

Unlabelled pictures carry y = -1. Each round: fit on every picture that has a label (real or
pseudo), predict the rest, and hand the most confident guesses a pseudo-label. A pseudo-label is
never revised, so an early wrong guess stays in the training set for good (confirmation bias).
"""

import numpy as np

from ss.softmax import Softmax


class SelfTraining:
    """criterion="threshold": label every picture whose top probability is > threshold (strict).
    criterion="k_best": label the k_best most confident pictures (all of them if k_best >= left).
    """

    def __init__(self, alpha=1.0, criterion="threshold", threshold=0.75, k_best=10, max_iter=10):
        if criterion not in ("threshold", "k_best"):
            raise ValueError(f"unknown criterion {criterion!r}")
        if not 0 <= threshold < 1:
            raise ValueError(f"threshold must be in [0, 1), got {threshold}")
        if k_best < 1:
            raise ValueError(f"k_best must be >= 1, got {k_best}")
        self.alpha, self.criterion, self.threshold = alpha, criterion, threshold
        self.k_best, self.max_iter = k_best, max_iter

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y)
        has_label = y != -1
        self.transduction_ = y.copy()
        self.labeled_iter_ = np.where(has_label, 0, -1)
        self.n_iter_ = 0
        # per round: how close the nearest confidence came to the cut (a near-tie there means
        # a 1e-11 difference in probabilities could change which pictures get picked)
        self.margins_ = []
        while not has_label.all() and (self.max_iter is None or self.n_iter_ < self.max_iter):
            self.n_iter_ += 1
            model = Softmax(alpha=self.alpha).fit(X[has_label], self.transduction_[has_label])
            prob = model.predict_proba(X[~has_label])
            pred = model.classes_[prob.argmax(axis=1)]
            top = prob.max(axis=1)
            if self.criterion == "threshold":
                selected = np.flatnonzero(top > self.threshold)
                self.margins_.append(float(np.abs(top - self.threshold).min()))
            else:
                n = min(self.k_best, len(top))
                if n == len(top):
                    selected = np.arange(n)
                    self.margins_.append(np.inf)
                else:
                    selected = np.argpartition(-top, n)[:n]
                    s = np.sort(top)[::-1]
                    self.margins_.append(float(s[n - 1] - s[n]))
            full = np.flatnonzero(~has_label)[selected]
            self.transduction_[full] = pred[selected]
            has_label[full] = True
            self.labeled_iter_[full] = self.n_iter_
            if len(full) == 0:
                self.termination_condition_ = "no_change"
                break
        if self.n_iter_ == self.max_iter:
            self.termination_condition_ = "max_iter"
        if has_label.all():
            self.termination_condition_ = "all_labeled"
        self.model_ = Softmax(alpha=self.alpha).fit(X[has_label], self.transduction_[has_label])
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.model_.predict(X)
