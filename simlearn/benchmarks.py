"""Classical comparison estimators.

A benchmark is any function ``benchmark(model, data) -> [B, p]`` taking a batch
of datasets. Pass ``"model"`` (the model's own ``benchmark`` method, e.g. OLS or
MLE), ``"smm"`` (generic simulated method of moments, works for every model),
``"prior"`` (the prior midpoint: the learned-nothing baseline) or a function.
"""

import warnings
from functools import partial

import numpy as np
from scipy.optimize import minimize


def prior_mean(model, data):
    """The midpoint of the prior box for every dataset."""
    size = len(next(iter(data.values())))
    return np.tile((model.lower + model.upper) / 2, (size, 1))


def smm(model, data, *, R=50, seed=0, weighting="diagonal", maxiter=1000):
    """Simulated method of moments with the model's own simulator and moments.

    For each dataset, minimizes ``(m_obs − mean_r m_r(θ))' W (m_obs − mean_r m_r(θ))``
    over the prior box, simulating ``R`` datasets per evaluation with common
    random numbers (a fixed seed), so the objective is smooth in θ up to
    simulation of discrete outcomes. ``weighting``: ``"identity"``, ``"diagonal"``
    (inverse moment variances at the prior midpoint) or ``"optimal"`` (two-step,
    inverse covariance at the first-step estimate).
    """
    observed, _ = model.moment_matrix(data, batched=True)

    def simulated(unit):
        theta = np.tile(model.from_unit(np.clip(unit, 0, 1)), (R, 1))
        return model.moment_matrix(model.simulate_batch(theta, seed), batched=True)[0].astype(float)

    def weight(unit):
        draws = simulated(unit)
        if weighting == "identity":
            return np.eye(draws.shape[1])
        if weighting == "diagonal":
            return np.diag(1 / np.maximum(draws.var(0), 1e-12))
        cov = np.cov(draws, rowvar=False) + 1e-8 * np.eye(draws.shape[1])
        return np.linalg.pinv(cov)

    def solve(m_obs, start, W):
        objective = lambda u: float((d := simulated(u).mean(0) - m_obs) @ W @ d)
        result = minimize(objective, start, method="Nelder-Mead", bounds=[(0, 1)] * len(start),
                          options={"maxiter": maxiter, "xatol": 1e-4, "fatol": 1e-10})
        return result.x, result.success

    start = np.full(len(model.lower), 0.5)
    W0 = weight(start) if weighting != "optimal" else np.diag(1 / np.maximum(simulated(start).var(0), 1e-12))
    estimates, failures = [], 0
    for m_obs in observed.astype(float):
        unit, ok = solve(m_obs, start, W0)
        if weighting == "optimal":
            unit, ok = solve(m_obs, unit, weight(unit))
        estimates.append(unit)
        failures += not ok
    if failures:
        warnings.warn(f"SMM optimizer did not converge for {failures} of {len(observed)} datasets", stacklevel=2)
    return model.from_unit(np.array(estimates))


def model_benchmark(model, data):
    """The model's own ``benchmark`` method (OLS, MLE, ...)."""
    return model.benchmark(data)


def resolve(benchmark, **options):
    """Turn a benchmark spec into a function ``(model, data) -> [B, p]``."""
    if benchmark is None or callable(benchmark):
        return benchmark
    if benchmark == "model":
        return model_benchmark
    if benchmark == "smm":
        return partial(smm, **options)
    if benchmark == "prior":
        return prior_mean
    raise ValueError("benchmark must be None, 'model', 'smm', 'prior' or a function")
