"""Panel mixed logit with a normally distributed, person-specific coefficient."""

import numpy as np
import torch
from scipy.special import logsumexp

from ..model import Model
from ._regression import maximize


class MixedLogit(Model):
    """n people choose among J alternatives in T periods. Utility
    u_ijt = asc_j + β_i x_ijt + ε_ijt with β_i ~ N(beta_mean, beta_sd²) fixed over
    time and Gumbel ε. The likelihood is an integral over β_i, so the classical
    benchmark is simulated maximum likelihood (SMLE): simulation is the
    computational burden, the case simulation-trained estimators target.
    """

    def __init__(self, n=200, periods=5, n_alternatives=3, seed=0, **kwargs):
        self.n, self.periods, self.J = n, periods, n_alternatives
        self.params = {f"asc{j}": (-1.5, 1.5) for j in range(1, n_alternatives)}
        self.params.update(beta_mean=(-2.0, 2.0), beta_sd=(0.1, 2.0))
        self.truth = {f"asc{j}": 0.4 * (-1) ** j for j in range(1, n_alternatives)}
        self.truth.update(beta_mean=0.7, beta_sd=0.85)
        super().__init__(**kwargs)
        self.x = self.rng(seed).normal(n, periods, n_alternatives)
        self.unit_covariates = self.x.reshape(n, -1).cpu().numpy()                 # each person's x, [n, T·J]

    def simulate(self, theta, rng):
        B = len(theta)
        beta = theta[:, -2:-1] + theta[:, -1:] * rng.normal(B, self.n)          # [B, n]
        asc = torch.cat([theta.new_zeros(B, 1), theta[:, :-2]], 1)                # [B, J], asc_0 = 0
        utility = beta[:, :, None, None] * self.x + asc[:, None, None, :]
        return {"choice": (utility + rng.gumbel(B, self.n, self.periods, self.J)).argmax(-1)}

    def moments(self, data, M):
        y = data["choice"]                                                         # [B, n, T]
        M.shares(y, range(1, self.J), "choice")
        M.mean(y[:, :, 1:] != y[:, :, :-1], "switch")
        chosen_x = self.x.expand(len(y), -1, -1, -1).gather(-1, y[..., None]).squeeze(-1)
        excess = chosen_x - self.x.mean(-1)                                        # x advantage of the choice
        person = excess.mean(-1)
        M.mean(person, "chosen_x").var(person, "chosen_x")                         # heterogeneity across people
        M.mean(excess[:, :, 1:] * excess[:, :, :-1], "chosen_x_persistence")      # persistence over time

    def units(self, data):
        """For the set network: one row per person, their choices one-hot over
        periods × alternatives, [B, n, T·J] (0/1, stored as uint8)."""
        y = data["choice"]
        return torch.nn.functional.one_hot(y.long(), self.J).flatten(2)

    def benchmark(self, data, R=100, seed=0):
        """SMLE with R antithetic draws of β_i and an analytic gradient."""
        Y = np.asarray(data["choice"].cpu())
        x = self.x.cpu().double().numpy()
        half = np.random.default_rng(seed).normal(size=((R + 1) // 2, self.n))
        draws = np.concatenate([half, -half])[:R]
        return np.stack([_smle(y, x, draws) for y in Y])


def _smle(y, x, draws):
    J = x.shape[-1]
    chosen_x = np.take_along_axis(x, y[..., None], -1)[..., 0]
    chosen = y[..., None] == np.arange(J)

    def objective(v):
        asc, mean, sd = np.r_[0.0, v[:-2]], v[-2], np.exp(v[-1])
        beta = mean + sd * draws                                                    # [R, n]
        utility = beta[..., None, None] * x + asc
        denom = logsumexp(utility, -1)
        log_cond = (beta[..., None] * chosen_x + asc[y] - denom).sum(-1)            # [R, n]
        log_lik = logsumexp(log_cond, 0) - np.log(len(draws))
        w = np.exp(log_cond - logsumexp(log_cond, 0))                               # posterior weights of draws
        probs = np.exp(utility - denom[..., None])
        d_asc = (chosen - probs).sum(-2)[..., 1:]
        d_beta = (chosen_x - (probs * x).sum(-1)).sum(-1)
        score = np.concatenate([d_asc, d_beta[..., None], (d_beta * sd * draws)[..., None]], -1)
        return -log_lik.mean(), -(w[..., None] * score).sum(0).mean(0)

    start = np.r_[np.zeros(J), np.log(0.7)]
    v = maximize(objective, start, [(-10, 10)] * J + [(np.log(0.02), np.log(5))])
    return np.r_[v[:-1], np.exp(v[-1])]
