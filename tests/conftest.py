import matplotlib
import pytest

import simlearn as sl

matplotlib.use("Agg")  # plots render without a display


class Normal(sl.Model):
    """Tiny model used across the tests: y ~ N(mu, sigma²), 100 observations."""

    params = {"mu": (-1.0, 1.0), "sigma": (0.5, 2.0)}
    truth = {"mu": 0.3, "sigma": 1.2}

    def simulate(self, theta, rng):
        return {"y": theta[:, :1] + theta[:, 1:] * rng.normal(len(theta), 100)}

    def moments(self, data, M):
        M.mean(data["y"], "y").var(data["y"], "y")

    def units(self, data):                     # every observation is a unit with one number
        return data["y"][..., None]


@pytest.fixture
def model():
    return Normal(device="cpu")


@pytest.fixture
def sims(model):
    return model.simulate_moments(3000, seed=1)
