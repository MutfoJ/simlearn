"""Learned posterior variance for any learner.

Wei & Jiang obtain Var(θ|m) from a network trained with a Gaussian loss. The
same object can be learned by any regressor: Var(θ|m) = E[(θ − E[θ|m])² | m],
so regress squared errors on the moments. The errors must be *out-of-fold*:
in-sample residuals of flexible learners (forests, boosting) are close to zero
and would make the variance far too small.
"""

import numpy as np
from sklearn.model_selection import KFold


class CrossFitVariance:
    """Cross-fitted estimate of Var(θ|m) in unit-box coordinates.

    ``train(X, Y, seed)`` must return a fitted learner; it is used both for the
    K out-of-fold mean fits and for the final variance regression.
    """

    def __init__(self, train, folds=5, seed=0, clip=True):
        self.train, self.folds, self.seed, self.clip = train, folds, seed, clip

    def fit(self, X, Y):
        residuals = np.empty_like(Y, dtype=float)
        for k, (fit_rows, held_out) in enumerate(KFold(self.folds, shuffle=True, random_state=self.seed).split(X)):
            mean = self.train(X[fit_rows], Y[fit_rows], self.seed + 1 + k)
            prediction = np.asarray(mean.predict(X[held_out])).reshape(len(held_out), -1)
            residuals[held_out] = Y[held_out] - (np.clip(prediction, 0, 1) if self.clip else prediction)
        squared = residuals ** 2
        self.scale_ = np.maximum(squared.mean(0), 1e-12)  # rescale targets to O(1) for any learner
        self.model_ = self.train(X, (squared / self.scale_).astype(np.float32), self.seed + 1 + self.folds)
        return self

    def predict(self, X):
        """Var(θ|m) for each row of X, unit-box scale (multiply SD by box width)."""
        out = np.asarray(self.model_.predict(X)).reshape(len(X), -1)
        return np.maximum(out, 0) * self.scale_
