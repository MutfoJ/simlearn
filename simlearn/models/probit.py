"""Binary probit with a fixed design and its maximum likelihood benchmark."""

import numpy as np

from ._regression import FixedDesign, maximize, mills


class Probit(FixedDesign):
    """y = 1{x·β + ε > 0}, ε ~ N(0, 1); parameters b0..bK."""

    def __init__(self, n=500, n_features=2, seed=0, **kwargs):
        super().__init__(n, n_features, seed, **kwargs)

    def simulate(self, theta, rng):
        return {"y": (self.index(theta) + rng.normal(len(theta), self.n) > 0).to(self.dtype)}

    def moments(self, data, M):
        M.mean(data["y"], "y")
        self.add_covariances(data["y"], M)

    def benchmark(self, data):
        """Probit MLE (analytic gradient), one fit per dataset."""
        Y, X = self.numpy(data["y"])
        return np.stack([_probit_mle(y, X) for y in Y])


def _probit_mle(y, X):
    signed = (2 * y[:, None] - 1) * X

    def objective(beta):
        log_p, ratio = mills(signed @ beta)
        return -log_p.mean(), -(signed.T @ ratio) / len(y)

    return maximize(objective, np.zeros(X.shape[1]), [(-10, 10)] * X.shape[1])
