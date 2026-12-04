"""Stationary AR(1) with the six moment sets of Wei & Jiang (2025, Table 2)."""

import numpy as np
import torch
from scipy.optimize import minimize_scalar

from ..model import Model


class AR1(Model):
    """y_t = β y_{t−1} + ε_t, ε ~ N(0, 1), y_1 from the stationary law; β ∈ [0, 0.9].

    ``moment_set`` 1–6 reproduces Table 2: (1) y_t y_{t−1}; (2) + y_t²;
    (3) lags 1–3; (4) lags 1–10; (5) lag 1 plus y_t² y_{t−1} and y_t y_{t−1}²;
    (6) all three products at lags 1–3. Sets 4–6 add redundant moments that hurt
    GMM in finite samples but should not hurt a well-trained learner.
    """

    params = {"beta": (0.0, 0.9)}
    truth = {"beta": 0.6}
    _lags = {1: 1, 2: 1, 3: 3, 4: 10, 5: 1, 6: 3}

    def __init__(self, n=100, moment_set=1, **kwargs):
        if moment_set not in self._lags:
            raise ValueError("moment_set must be 1, ..., 6")
        self.n, self.moment_set = n, moment_set
        self.lags = range(1, self._lags[moment_set] + 1)
        super().__init__(**kwargs)

    def simulate(self, theta, rng):
        beta = theta[:, 0]
        eps = rng.normal(len(theta), self.n)
        y = [eps[:, 0] / (1 - beta ** 2).sqrt()]
        for t in range(1, self.n):  # sequential in time, vectorized across datasets
            y.append(beta * y[-1] + eps[:, t])
        return {"y": torch.stack(y, 1)}

    def _terms(self, y):
        """(name, first usable index, products) for every moment of the set."""
        terms = [(f"lag{k}", k, y[..., k:] * y[..., :-k]) for k in self.lags]
        if self.moment_set == 2:
            terms.append(("square", 0, y ** 2))
        if self.moment_set in (5, 6):
            for k in self.lags:
                terms += [(f"lag{k}_sq_current", k, y[..., k:] ** 2 * y[..., :-k]),
                          (f"lag{k}_sq_previous", k, y[..., k:] * y[..., :-k] ** 2)]
        return terms

    def moments(self, data, M):
        for name, _, products in self._terms(data["y"]):
            M.add(products.mean(-1), name)

    def _population(self, beta):
        beta = np.asarray(beta, dtype=float)
        var = 1 / (1 - beta ** 2)
        values = [beta ** k * var for k in self.lags]
        if self.moment_set == 2:
            values.append(var)
        if self.moment_set in (5, 6):  # odd moments of a Gaussian process are zero
            values += [np.zeros_like(beta)] * (2 * len(self.lags))
        return np.stack(values, -1)

    def benchmark(self, data):
        """Two-step GMM with a Bartlett (HAC) weighting matrix, per dataset."""
        Y = torch.as_tensor(data["y"]).detach().cpu().double().numpy()
        grid = np.linspace(0.0, 0.9, 91)
        grid_moments = self._population(grid)
        out = []
        for y in Y:
            terms = self._terms(y)
            sample = np.array([p.mean() for _, _, p in terms])
            beta1 = self._gmm(sample, np.eye(len(terms)), grid, grid_moments)
            expected = self._population(beta1)
            contrib = np.zeros((self.n, len(terms)))
            for j, (_, start, products) in enumerate(terms):  # align each product with its date
                contrib[start:, j] = (products - expected[j]) * self.n / (self.n - start)
            out.append([self._gmm(sample, _hac_inverse(contrib), grid, grid_moments)])
        return np.array(out)

    def _gmm(self, sample, W, grid, grid_moments):
        gap = sample - grid_moments
        best = int(np.einsum("gi,ij,gj->g", gap, W, gap).argmin())
        lo, hi = grid[max(best - 1, 0)], grid[min(best + 1, len(grid) - 1)]
        objective = lambda b: (d := sample - self._population(b)) @ W @ d
        return minimize_scalar(objective, bounds=(lo, hi), method="bounded").x


def _hac_inverse(contrib):
    """Inverse Newey–West long-run covariance of the moment contributions."""
    u = contrib - contrib.mean(0)
    n = len(u)
    S = u.T @ u / n
    bandwidth = int(4 * (n / 100) ** (2 / 9))
    for lag in range(1, bandwidth + 1):
        G = u[lag:].T @ u[:-lag] / n
        S += (1 - lag / (bandwidth + 1)) * (G + G.T)
    return np.linalg.pinv(S + 1e-10 * np.trace(S) / len(S) * np.eye(len(S)))
