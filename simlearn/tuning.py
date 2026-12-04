"""Hyperparameter search scored on held-out simulations.

Simulated data are free and i.i.d., so a holdout split is an unbiased and cheap
validation set; ``validation="cv"`` (k-fold) reuses every draw and is worth it
when the simulator is expensive.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, ParameterGrid

from .backend import Timer
from .learners import fit_learner, learner_space


def tune(X, Y, learner, params=None, *, space=None, n_trials=20, search="random",
         validation="holdout", folds=5, holdout=0.2, seed=0, device="cpu"):
    """Search hyperparameters for ``learner`` on standardized moments ``X`` and
    unit parameters ``Y``. Returns ``(best_params, trials)``; ``trials`` has one
    row per candidate with its validation RMSE (unit scale) and fit time.

    ``space`` maps names to lists or scipy distributions (default: the learner's
    registered space); ``params`` are fixed settings applied to every candidate.
    """
    candidates = _candidates(learner_space(learner) if space is None else space, n_trials, search, seed)
    splits = _splits(len(X), validation, folds, holdout, seed)
    rows = []
    for trial, candidate in enumerate(candidates):
        options = {**(params or {}), **candidate}
        with Timer(device) as timer:
            sq_errors = []
            for k, (train, val) in enumerate(splits):
                fitted = fit_learner(learner, options, X[train], Y[train], device, seed + k)
                sq_errors.append((np.clip(fitted.predict(X[val]), 0, 1) - Y[val]) ** 2)
        rows.append({"trial": trial, **candidate, "rmse_unit": float(np.sqrt(np.concatenate(sq_errors).mean())),
                     "seconds": timer.seconds})
    trials = pd.DataFrame(rows).sort_values("rmse_unit", ignore_index=True)
    best = candidates[int(trials.loc[0, "trial"])]  # original values: a frame turns [4, None] into floats
    return {**(params or {}), **best}, trials


def _candidates(space, n_trials, search, seed):
    if not space:
        raise ValueError("Nothing to tune: give a search space")
    if search == "grid":
        # Continuous distributions enter the grid through three quantiles.
        grid = list(ParameterGrid({k: list(v.ppf([0.1, 0.5, 0.9])) if hasattr(v, "ppf") else v
                                   for k, v in space.items()}))
        rng = np.random.default_rng(seed)
        return [grid[i] for i in sorted(rng.choice(len(grid), min(n_trials, len(grid)), replace=False))]
    rng = np.random.default_rng(seed)

    def draw(values):
        if hasattr(values, "rvs"):
            return float(values.rvs(random_state=rng))
        return values[rng.integers(len(values))]

    return [{k: _plain(draw(v)) for k, v in space.items()} for _ in range(n_trials)]


def _splits(n, validation, folds, holdout, seed):
    order = np.random.default_rng(seed).permutation(n)
    if validation == "holdout":
        cut = max(1, int(holdout * n))
        return [(order[cut:], order[:cut])]
    if validation == "cv":
        return list(KFold(folds, shuffle=True, random_state=seed).split(order))
    raise ValueError("validation must be 'holdout' or 'cv'")


def _plain(value):
    return value.item() if isinstance(value, np.generic) else value
