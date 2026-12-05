"""Hyperparameter search scored on held-out simulations.

Simulated data are free and i.i.d., so a holdout split is an unbiased and cheap
validation set; ``validation="cv"`` (k-fold) reuses every draw and is worth it
when the simulator is expensive.

The default search is *successive halving*: many candidates are trained on a
small share of the simulations, the best third moves on to three times more
data, and so on until the finalists compete on the full training set. It
explores ~3x more candidates than random search for the same cost, and the
winner is chosen at full size (the best network size grows with the data).
"""

from math import floor, log
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, ParameterGrid

from .learners import fit_learner, learner_space


def tune(X, Y, learner, params=None, *, space=None, search="halving", n_trials=None, factor=3,
         timeout=None, validation="holdout", folds=5, holdout=0.2, seed=0, device="cpu"):
    """Search hyperparameters for ``learner`` on standardized moments ``X`` and
    unit-scale parameters ``Y``. Returns ``(best_params, trials)``.

    Parameters
    ----------
    space : dict
        Names → lists or scipy distributions (default: the learner's registered
        space). Required for sklearn regressors passed as instances.
    params : dict
        Fixed settings applied to every candidate.
    search : "halving", "random" or "grid"
        ``"halving"`` (default): successive halving over ``n_trials`` random
        candidates (default 27), keeping the best ``1/factor`` at each rung.
        ``"random"``: ``n_trials`` (default 20) random candidates on the full
        training split. ``"grid"``: up to ``n_trials`` grid points (continuous
        ranges enter at their 10/50/90% quantiles).
    timeout : float
        Seconds; no new candidate starts after this, and the best one evaluated
        at the largest rung reached wins.
    validation : "holdout" or "cv"
        Score on a ``holdout`` share of the simulations, or by ``folds``-fold CV.

    ``trials`` has one row per candidate and rung: its training size, validation
    RMSE on the unit scale (``rmse_unit``) and seconds, best first.
    """
    n_trials = n_trials or (27 if search == "halving" else 20)
    candidates = _candidates(learner_space(learner) if space is None else space, n_trials, search, seed)
    splits = _splits(len(X), validation, folds, holdout, seed)
    rungs = max(1, floor(log(len(candidates), factor) + 1e-9)) if search == "halving" else 1
    start, rows, alive = perf_counter(), [], list(range(len(candidates)))

    for rung in range(rungs):
        share = float(factor) ** (rung - rungs + 1)  # ..., 1/9, 1/3, 1
        for trial in alive:
            if timeout is not None and rows and perf_counter() - start > timeout:
                break
            t0, sq_errors = perf_counter(), []
            for k, (train, val) in enumerate(splits):
                subset = train[:max(50, int(share * len(train)))]  # train is shuffled: a random subset
                fitted = fit_learner(learner, {**(params or {}), **candidates[trial]}, X[subset], Y[subset],
                                     device, seed + k)
                sq_errors.append((np.clip(fitted.predict(X[val]), 0, 1) - Y[val]) ** 2)
            rows.append({"trial": trial, "rung": rung, "n_train": len(subset), **candidates[trial],
                         "rmse_unit": float(np.sqrt(np.concatenate(sq_errors).mean())),
                         "seconds": perf_counter() - t0})
        scored = sorted((r["rmse_unit"], r["trial"]) for r in rows if r["rung"] == rung)
        alive = [trial for _, trial in scored[:max(1, len(alive) // factor)]]
        if timeout is not None and perf_counter() - start > timeout:
            break

    trials = (pd.DataFrame(rows).sort_values(["rung", "rmse_unit"], ascending=[False, True], ignore_index=True))
    best = candidates[int(trials.loc[0, "trial"])]  # original values: a frame turns [4, None] into floats
    return {**(params or {}), **best}, trials


def _candidates(space, n_trials, search, seed):
    if not space:
        raise ValueError("Nothing to tune: give a search space, e.g. tune={'space': {'max_depth': [3, 5, None]}}")
    rng = np.random.default_rng(seed)
    if search == "grid":
        grid = list(ParameterGrid({k: list(v.ppf([0.1, 0.5, 0.9])) if hasattr(v, "ppf") else v
                                   for k, v in space.items()}))
        return [grid[i] for i in sorted(rng.choice(len(grid), min(n_trials, len(grid)), replace=False))]
    if search not in ("halving", "random"):
        raise ValueError("search must be 'halving', 'random' or 'grid'")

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
        return [(order[train], order[val]) for train, val in KFold(folds).split(order)]  # rows in random order
    raise ValueError("validation must be 'holdout' or 'cv'")


def _plain(value):
    return value.item() if isinstance(value, np.generic) else value
