"""The g-and-k distribution: trivial to simulate, no closed-form likelihood."""

import torch

from ..model import Model


class GAndK(Model):
    """Quantile function Q(z) = a + b (1 + 0.8 tanh(g z / 2)) (1 + z²)^k z, z ~ N(0, 1).

    A classic simulation-based-inference benchmark: a (location), b (scale),
    g (skewness) and k (tail weight) are identified only through the shape of
    the distribution. Moments are octiles; compare against ``benchmark="smm"``.
    """

    params = {"a": (0.0, 5.0), "b": (0.1, 3.0), "g": (0.0, 4.0), "k": (0.0, 1.0)}
    truth = {"a": 3.0, "b": 1.0, "g": 2.0, "k": 0.5}

    def __init__(self, n=1000, **kwargs):
        self.n = n
        super().__init__(**kwargs)

    def simulate(self, theta, rng):
        a, b, g, k = (theta[:, i:i + 1] for i in range(4))
        z = rng.normal(len(theta), self.n)
        return {"y": a + b * (1 + 0.8 * torch.tanh(g * z / 2)) * (1 + z ** 2) ** k * z}

    def moments(self, data, M):
        M.quantiles(data["y"], [i / 8 for i in range(1, 8)], "y")
