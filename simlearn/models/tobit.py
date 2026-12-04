"""Tobit (left-censored regression) and its maximum likelihood benchmark."""

import numpy as np

from ._regression import FixedDesign, maximize, mills


class Tobit(FixedDesign):
    """y = max(x·β + σ·ε, c); parameters b0..bK and sigma."""

    def __init__(self, n=500, n_features=2, censor=0.0, seed=0, **kwargs):
        self.censor = float(censor)
        super().__init__(n, n_features, seed, sigma=True, **kwargs)

    def simulate(self, theta, rng):
        latent = self.index(theta[:, :-1]) + theta[:, -1:] * rng.normal(len(theta), self.n)
        return {"y": latent.clamp_min(self.censor)}

    def moments(self, data, M):
        y = data["y"]
        M.mean(y, "y").var(y, "y").mean(y <= self.censor, "censored")
        self.add_covariances(y, M)

    def benchmark(self, data):
        """Censored-normal MLE (analytic gradient), one fit per dataset."""
        Y, X = self.numpy(data["y"])
        return np.stack([_tobit_mle(y, X, self.censor) for y in Y])


def _tobit_mle(y, X, c):
    cens = y <= c
    Xc, Xo, yo = X[cens], X[~cens], y[~cens]
    beta0 = np.linalg.lstsq(X, y, rcond=None)[0]

    def objective(v):
        beta, log_s = v[:-1], v[-1]
        s = np.exp(log_s)
        zc, zo = (c - Xc @ beta) / s, (yo - Xo @ beta) / s
        log_p, ratio = mills(zc)
        loglik = log_p.sum() - (0.5 * zo ** 2 + log_s + 0.5 * np.log(2 * np.pi)).sum()
        grad_beta = (Xo.T @ zo - Xc.T @ ratio) / s
        grad_log_s = (zo ** 2 - 1).sum() - (ratio * zc).sum()
        return -loglik / len(y), -np.r_[grad_beta, grad_log_s] / len(y)

    start = np.r_[beta0, np.log(max(np.std(y - X @ beta0), 0.1))]
    v = maximize(objective, start, [(-20, 20)] * X.shape[1] + [(np.log(0.01), np.log(20))])
    return np.r_[v[:-1], np.exp(v[-1])]
