"""The Estimator: learn the map moments → parameters from simulations, then use
it like a classical estimator (estimates, standard errors, intervals)."""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from .backend import Timer, derive_seed, get_device
from .learners import fit_learner
from .tuning import tune as tune_learner
from .uncertainty import CrossFitVariance


class Estimator:
    """Simulation-trained estimator of a structural model (Wei & Jiang, 2025).

    1. draw θ from the prior box and simulate one dataset per draw,
    2. compute the moments m of every dataset,
    3. train ``learner`` to predict θ from m, i.e. learn E[θ | m],
    4. apply it to the moments of the observed data.

    >>> est = Estimator(model, "nn").fit(L=20_000)              # doctest: +SKIP
    >>> est.summary(data)                                        # doctest: +SKIP

    Parameters
    ----------
    learner : str or sklearn regressor
        ``"nn"``, ``"xgb"``, ``"lgbm"``, ``"catboost"``, ``"rf"``, ``"ridge"``, ``"knn"``, any
        registered name, or an sklearn regressor instance.
    params : dict
        Overrides of the learner's default hyperparameters.
    tune : None, True, "holdout", "cv" or dict
        Hyperparameter search before training (see :func:`simlearn.tune`).
        ``True`` = successive halving over the learner's search space on a
        holdout; a dict sets options, e.g. ``{"timeout": 300}``,
        ``{"search": "random", "n_trials": 30}`` or ``{"space": {...}}``.
    folds : int
        Cross-fitting folds for the learned posterior variance (computed lazily,
        the first time standard errors are requested).
    clip : bool
        Keep estimates inside the prior box.
    """

    def __init__(self, model, learner="nn", params=None, *, tune=None, folds=5, clip=True,
                 seed=0, device="auto"):
        self.model, self.learner, self.params = model, learner, dict(params or {})
        self.tune = ({"validation": tune} if isinstance(tune, str) else {} if tune is True
                     else None if tune is False else tune)
        self.folds, self.clip, self.seed = folds, clip, seed
        self.device = get_device(device)

    # -- training -----------------------------------------------------------------
    def fit(self, L=None, *, sims=None, n_jobs="auto", chunk="auto", cache=None):
        """Simulate ``L`` training pairs (or reuse ``sims``) and train the learner.

        ``n_jobs``, ``chunk`` and ``cache`` are passed to
        :meth:`Model.simulate_moments`.
        """
        if sims is None:
            if L is None:
                raise ValueError("Pass the number of simulations L or precomputed sims")
            sims = self.model.simulate_moments(L, self.seed, chunk=chunk, n_jobs=n_jobs, cache=cache)
        if list(sims.param_names) != self.model.param_names:
            raise ValueError("Simulations were generated for different parameters")
        self.timings = {"simulate": sims.seconds}
        raw = np.asarray(sims.moments, dtype=np.float64)
        sd = raw.std(0)
        self.keep_ = np.flatnonzero(sd > 1e-12 * (1 + np.abs(raw.mean(0))))  # drop constant moments
        self.all_moment_names_ = list(sims.moment_names)
        self.moment_names_ = [sims.moment_names[i] for i in self.keep_]
        self.center_, self.scale_ = raw.mean(0)[self.keep_], sd[self.keep_]
        X = self._standardize(raw[:, self.keep_])
        Y = self.model.to_unit(sims.theta).astype(np.float32)

        self.params_, self.trials_, self.timings["tune"] = dict(self.params), None, 0.0
        if self.tune is not None:
            with Timer(self.device) as t:
                self.params_, self.trials_ = tune_learner(X, Y, self.learner, self.params, seed=self.seed,
                                                          device=self.device, **self.tune)
            self.timings["tune"] = t.seconds
        with Timer(self.device) as t:
            self.learner_ = fit_learner(self.learner, self.params_, X, Y, self.device, self.seed)
        self.timings["train"] = t.seconds
        self._train_data, self._variance = (X, Y), None
        self.n_train_ = len(X)
        return self

    def _standardize(self, raw):
        return ((raw - self.center_) / self.scale_).astype(np.float32)

    def _check_fitted(self):
        if not hasattr(self, "learner_"):
            raise RuntimeError("Call fit() first")

    # -- prediction ---------------------------------------------------------------
    def _X(self, moments):
        """Standardized learner input from a full moment matrix or DataFrame."""
        self._check_fitted()
        if isinstance(moments, pd.DataFrame):
            return self._standardize(moments[self.moment_names_].to_numpy(np.float64))
        moments = np.atleast_2d(np.asarray(moments, dtype=np.float64))
        if moments.shape[1] != len(self.all_moment_names_):
            raise ValueError(f"Expected {len(self.all_moment_names_)} moments, got {moments.shape[1]}")
        return self._standardize(moments[:, self.keep_])

    def _unit(self, X):
        unit = np.asarray(self.learner_.predict(X), dtype=float).reshape(len(X), -1)
        return np.clip(unit, 0, 1) if self.clip else unit

    def _named(self, values, single):
        frame = pd.DataFrame(values, columns=self.model.param_names)
        return frame.iloc[0].rename("estimate") if single else frame

    def predict(self, moments):
        """Estimates from moment vectors (rows as produced by the model's moments)."""
        X = self._X(moments)
        return self._named(self.model.from_unit(self._unit(X)), False)

    def estimate(self, data, batched=False):
        """Point estimate from observed data (a dict like ``model.sample_data()``)."""
        X = self._X(self.model.moment_matrix(data, batched)[0])
        return self._named(self.model.from_unit(self._unit(X)), not batched)

    # -- uncertainty ----------------------------------------------------------------
    def posterior_sd(self, X):
        """Learned SD of θ given the moments, in parameter units.

        This is the limited-information posterior SD under the box prior: from the
        Gaussian head if the learner has one, otherwise from a cross-fitted
        regression of squared out-of-fold errors (fitted once, on first use).
        """
        if getattr(self.learner_, "has_variance", False):
            var = self.learner_.predict_variance(X)
        else:
            if self._variance is None:
                with Timer(self.device) as t:
                    train = lambda X_, Y_, seed: fit_learner(self.learner, self.params_, X_, Y_, self.device, seed)
                    self._variance = CrossFitVariance(train, self.folds, self.seed, self.clip).fit(*self._train_data)
                self.timings["uncertainty"] = t.seconds
            var = self._variance.predict(X)
        return np.sqrt(np.maximum(var, 0)) * self.model.width

    def bootstrap(self, data, B=200, seed=0, batched=False, n_jobs="auto"):
        """Parametric bootstrap: re-estimate on ``B`` datasets simulated at the
        estimate. Returns draws ``[n_datasets, B, p]``."""
        points = self.model.from_unit(self._unit(self._X(self.model.moment_matrix(data, batched)[0])))
        return self._bootstrap_points(points, B, seed, n_jobs)

    def _bootstrap_points(self, points, B, seed, n_jobs="auto"):
        # All datasets' bootstrap samples in one vectorized simulation call.
        sims = self.model.simulate_moments(theta=np.repeat(points, B, axis=0), seed=derive_seed(seed, 7),
                                           n_jobs=n_jobs)
        draws = self.model.from_unit(self._unit(self._X(sims.moments)))
        return draws.reshape(len(points), B, -1)

    def summary(self, data, se="posterior", level=0.95, *, B=200, seed=0, batched=False):
        """Estimates with standard errors and ``level`` intervals.

        * ``se="posterior"``: learned posterior SD, interval estimate ± z·SD.
        * ``se="bootstrap"``: parametric bootstrap SD plus its estimate of the
          estimator's bias; the interval is the bias-corrected *basic* bootstrap
          interval (2·θ̂ − upper quantile, 2·θ̂ − lower quantile).
        * ``se=None``: estimates only.

        Intervals are clipped to the prior box.
        """
        X = self._X(self.model.moment_matrix(data, batched)[0])
        point = self.model.from_unit(self._unit(X))
        out = {"estimate": point}
        if se == "posterior":
            sd = self.posterior_sd(X)
            z = norm.ppf(0.5 + level / 2)
            out.update(se=sd, ci_lo=point - z * sd, ci_hi=point + z * sd)
        elif se == "bootstrap":
            draws = self.bootstrap(data, B, seed, batched)
            lo, hi = np.quantile(draws, [0.5 - level / 2, 0.5 + level / 2], axis=1)
            out.update(se=draws.std(1, ddof=1), bias=draws.mean(1) - point, ci_lo=2 * point - hi, ci_hi=2 * point - lo)
        elif se is not None:
            raise ValueError("se must be 'posterior', 'bootstrap' or None")
        if "ci_lo" in out:
            for k in ("ci_lo", "ci_hi"):
                out[k] = np.clip(out[k], self.model.lower, self.model.upper)
        names = self.model.param_names
        index = (pd.Index(names, name="parameter") if not batched else
                 pd.MultiIndex.from_product([range(len(point)), names], names=["dataset", "parameter"]))
        return pd.DataFrame({k: np.asarray(v).ravel() for k, v in out.items()}, index=index)

    # -- evaluation & persistence -------------------------------------------------------
    def evaluate(self, n=500, **options):
        """Accuracy on fresh simulations; see :func:`simlearn.evaluate`."""
        from .evaluate import evaluate
        return evaluate(self, n=n, **options)

    def save(self, path):
        """Save the fitted estimator (model and learner included) to one file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            _pickler().dump(self, f)  # by-value pickling: works for notebook-defined models

    @staticmethod
    def load(path):
        """Load an estimator saved with :meth:`save` (only load files you trust)."""
        with open(path, "rb") as f:
            return pickle.load(f)

    def __repr__(self):
        name = self.learner if isinstance(self.learner, str) else type(self.learner).__name__
        fitted = f", fitted on L={self.n_train_}" if hasattr(self, "n_train_") else ""
        return f"Estimator({type(self.model).__name__}, learner={name!r}{fitted})"


def _pickler():
    """cloudpickle (pickles notebook-defined classes by value) if available, else pickle."""
    try:
        import cloudpickle
    except ImportError:
        try:
            from joblib.externals import cloudpickle
        except ImportError:
            return pickle
    return cloudpickle
