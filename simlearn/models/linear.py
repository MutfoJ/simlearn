"""Gaussian linear regression: the sanity check, where OLS is efficient."""

import torch

from ._regression import FixedDesign


class Linear(FixedDesign):
    """y = x·β + σ·ε with a fixed design; parameters b0..bK and sigma.

    Moments (mean, variance, covariances with each regressor) are sufficient up
    to a smooth map, so a good learner should approach OLS accuracy.
    """

    def __init__(self, n=200, n_features=2, seed=0, **kwargs):
        super().__init__(n, n_features, seed, sigma=True, **kwargs)

    def simulate(self, theta, rng):
        return {"y": self.index(theta[:, :-1]) + theta[:, -1:] * rng.normal(len(theta), self.n)}

    def moments(self, data, M):
        M.mean(data["y"], "y").var(data["y"], "y")
        self.add_covariances(data["y"], M)

    def benchmark(self, data):
        """OLS coefficients and the residual standard deviation (vectorized)."""
        y = torch.as_tensor(data["y"], dtype=torch.float64, device=self.device)
        X = self.design.double()
        beta = torch.linalg.lstsq(X, y.T).solution.T
        resid = y - beta @ X.T
        sigma = (resid.square().sum(1) / (self.n - X.shape[1])).sqrt()
        return torch.cat([beta, sigma[:, None]], 1)
