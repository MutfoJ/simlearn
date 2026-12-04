"""Shared pieces of the fixed-design regression models (linear, probit, Tobit)."""

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import log_ndtr

from ..model import Model


class FixedDesign(Model):
    """y depends on x·β with a covariate matrix drawn once and held fixed."""

    def __init__(self, n, n_features, seed, sigma=False, **kwargs):
        self.n, self.n_features = n, n_features
        self.params = {f"b{i}": (-2.0, 2.0) for i in range(n_features + 1)}
        self.truth = {f"b{i}": 0.6 * (-1) ** i for i in range(n_features + 1)}
        if sigma:
            self.params["sigma"], self.truth["sigma"] = (0.25, 2.0), 1.0
        super().__init__(**kwargs)
        self.x = self.rng(seed).normal(n, n_features)
        self.design = torch.cat([torch.ones(n, 1, device=self.device, dtype=self.dtype), self.x], 1)

    def index(self, beta):
        """Linear index x·β for every dataset: [B, n]."""
        return beta @ self.design.T

    def add_covariances(self, y, M):
        for j in range(self.n_features):
            M.cov(y, self.x[:, j], f"y_x{j + 1}")

    def numpy(self, y):
        return np.asarray(torch.as_tensor(y).detach().cpu(), dtype=float), self.design.cpu().double().numpy()


def mills(z):
    """log Φ(z) and the inverse Mills ratio φ(z)/Φ(z), numerically stable."""
    log_cdf = log_ndtr(z)
    return log_cdf, np.exp(-0.5 * z ** 2 - 0.5 * np.log(2 * np.pi) - log_cdf)


def maximize(objective, start, bounds):
    """Minimize a (value, gradient) objective with L-BFGS-B inside bounds."""
    return minimize(objective, start, jac=True, method="L-BFGS-B", bounds=bounds,
                    options={"maxiter": 500}).x
