"""The Estimator: learn the map data → parameters from simulations, then use it
like a classical estimator (estimates, standard errors, intervals)."""

import copy
import pickle
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.stats import norm

from ._version import __version__
from .backend import Timer, derive_seed, get_device
from .learners import train_learner, uses_units
from .model import _run_chunks, source_key, unit_draws
from .neural import MLP, SetNet
from .tuning import tune as tune_learner
from .uncertainty import CrossFitVariance


class Estimator:
    """Simulation-trained estimator of a structural model (Wei & Jiang, 2025).

    1. draw θ from the prior box and simulate one dataset per draw,
    2. summarize every dataset by its moments (or keep its units, for the set network),
    3. train ``learner`` to predict θ from them, i.e. learn E[θ | data],
    4. apply it to the observed data.

    >>> est = Estimator(model, "nn").fit(L=20_000)              # doctest: +SKIP
    >>> est.summary(data)                                        # doctest: +SKIP

    Parameters
    ----------
    learner : str or sklearn regressor
        ``"nn"``, ``"setnet"``, ``"xgb"``, ``"lgbm"``, ``"rf"``, ``"ridge"``, ``"knn"``,
        any registered name, or an sklearn regressor instance.
    params : dict
        Overrides of the learner's default hyperparameters.
    tune : None, True, "holdout", "cv" or dict
        Hyperparameter search before training (see :func:`simlearn.tune`).
    folds : int
        Cross-fitting folds for the learned posterior variance (``se="posterior"``).
    clip : bool
        Keep estimates inside the box.
    val_frac : float
        Share of the simulations held out to validate every learner (early
        stopping, the ridge penalty, and the validation RMSE ``val_rmse_``).
    box : None or (lower, upper)
        Train on a smaller box than the model's prior (local refinement does this).
    design : "random" or "sobol"
        How θ is drawn in the box: independent uniform draws, or a scrambled Sobol
        sequence that fills the box more evenly (see :meth:`Model.sample_prior`).
    device : "auto" or a torch device
        Where learners that can use a GPU train ("auto": CUDA, else Apple MPS, else CPU).

    Fitted attributes: ``learner_``, ``val_rmse_`` (validation RMSE per parameter,
    in parameter units), ``timings`` (seconds), ``n_train_`` (simulations used),
    ``n_dropped_`` (corner datasets dropped), ``steps_`` (early stopping: best / maximum).
    """

    def __init__(self, model, learner="nn", params=None, *, tune=None, folds=5, clip=True, seed=0,
                 device="auto", val_frac=0.1, box=None, design="random"):
        self.model, self.learner, self.params = model, learner, dict(params or {})
        self.tune = ({"validation": tune} if isinstance(tune, str) else {} if tune is True
                     else None if tune is False else tune)
        self.folds, self.clip, self.seed, self.val_frac = folds, clip, seed, val_frac
        self.design = design
        self.device = get_device(device, mps=True)
        self.uses_units = uses_units(learner)
        lower, upper = (model.lower, model.upper) if box is None else box
        self.lower_ = np.maximum(np.asarray(lower, dtype=float), model.lower)
        self.upper_ = np.minimum(np.asarray(upper, dtype=float), model.upper)
        if not np.all(self.upper_ > self.lower_):
            raise ValueError("The box needs lower < upper for every parameter")

    # -- the box -------------------------------------------------------------------
    @property
    def width_(self):
        return self.upper_ - self.lower_

    def _to_unit(self, theta):
        return (np.asarray(theta, dtype=float) - self.lower_) / self.width_

    def _from_unit(self, unit):
        return self.lower_ + np.asarray(unit, dtype=float) * self.width_

    def _sample_box(self, L, seed):
        # Same draws as model.sample_prior when the box is the model's prior.
        return self._from_unit(unit_draws(L, len(self.lower_), seed, getattr(self, "design", "random")))

    # -- training -----------------------------------------------------------------
    def fit(self, L=None, *, sims=None, n_jobs="auto", chunk="auto", cache=None, init_from=None):
        """Simulate ``L`` training pairs (or reuse ``sims``) and train the learner.

        ``cache="dir"`` stores the trained estimator (and the simulations) and loads
        them when called again with identical settings: same model code and
        attributes, learner, hyperparameters, seed, box and L. Cached estimators are
        pickles, loaded automatically: use a folder that only you can write to.

        ``init_from``: a fitted Estimator of the same model and learner (e.g. the
        previous refinement round) whose network starts this training (warm start;
        ``nn`` and ``setnet`` only, other learners train from scratch).
        """
        previous = self._warm_source(init_from)
        path = None
        if cache is not None:
            path = Path(cache) / f"estimator_{self._fit_key(L, sims, chunk, previous)}.pt"
            if path.exists():
                loaded = Estimator._load(path, device=self.device, legacy=False)
                self.__dict__.update(loaded.__dict__)
                self.from_cache_ = True
                return self
        self.from_cache_ = False
        if sims is None:
            if L is None:
                raise ValueError("Pass the number of simulations L or precomputed sims")
            sims = self.model.simulate_moments(theta=self._sample_box(L, self.seed), seed=self.seed, chunk=chunk,
                                               n_jobs=n_jobs, cache=cache, units=self.uses_units)
        if list(sims.param_names) != self.model.param_names:
            raise ValueError("Simulations were generated for different parameters")
        if self.uses_units and sims.units is None:
            raise ValueError(f"{self.learner!r} learns from the units: simulate with units=True")
        self.timings = {"simulate": sims.seconds}
        self.n_train_ = len(sims)

        # Corner datasets (no information) are dropped before training.
        corner = self.model.corner_cases(pd.DataFrame(sims.moments, columns=sims.moment_names))
        rows = slice(None) if corner is None else np.flatnonzero(~np.asarray(corner, dtype=bool))
        self.n_dropped_ = 0 if corner is None else int(np.sum(corner))
        if self.n_dropped_ == len(sims):
            raise ValueError("corner_cases() dropped every simulated dataset")

        raw = np.asarray(sims.moments[rows], dtype=np.float64)
        sd = raw.std(0)
        self.keep_ = np.flatnonzero(sd > 1e-12 * (1 + np.abs(raw.mean(0))))  # drop constant moments
        self.all_moment_names_ = list(sims.moment_names)
        self.moment_names_ = [sims.moment_names[i] for i in self.keep_]
        self.center_, self.scale_ = raw.mean(0)[self.keep_], sd[self.keep_]
        X = sims.units[rows] if self.uses_units else self._standardize(raw[:, self.keep_])
        Y = self._to_unit(sims.theta[rows]).astype(np.float32)

        # Validation split: the last val_frac of the simulations.
        # Slices, not copies: units can take gigabytes.
        n_val = int(round(self.val_frac * len(X))) if len(X) >= 20 else 0
        cut = len(X) - n_val
        X_fit, Y_fit = X[:cut], Y[:cut]
        X_val, Y_val = (X[cut:], Y[cut:]) if n_val else (None, None)

        fixed = dict(self.params)
        covariates = self.model.unit_covariates
        if self.uses_units and covariates is not None:  # fixed unit characteristics, appended to every unit
            fixed.setdefault("covariates", covariates.detach().cpu().numpy() if torch.is_tensor(covariates)
                             else np.asarray(covariates))
        self.params_, self.trials_, self.timings["tune"] = fixed, None, 0.0
        if self.tune is not None:
            with Timer(self.device) as t:
                self.params_, self.trials_ = tune_learner(X, Y, self.learner, fixed, seed=self.seed,
                                                          device=self.device, **self.tune)
            self.timings["tune"] = t.seconds
        with Timer(self.device) as t:
            self.learner_ = train_learner(self.learner, self.params_, X_fit, Y_fit, X_val, Y_val, self.device,
                                          self.seed, init=self._warm_init(previous))
        self.timings["train"] = t.seconds
        self.steps_ = getattr(self.learner_, "steps", None)
        names = self.model.param_names
        if n_val:
            error = (self._unit(X_val) - Y_val) * self.width_
            self.val_rmse_ = pd.Series(np.sqrt((error ** 2).mean(0)), index=names, name="val_rmse")
        else:
            self.val_rmse_ = pd.Series(np.nan, index=names, name="val_rmse")
        self._train_data, self._variance = (X_fit, Y_fit), None
        if path is not None:
            self.save(path)
        return self

    def _warm_source(self, previous):
        if (isinstance(getattr(previous, "learner_", None), (MLP, SetNet)) and previous.learner == self.learner
                and previous.model.param_names == self.model.param_names):
            return copy.copy(previous) if previous is self else previous
        return None

    def _warm_init(self, previous):
        """``(previous learner, transform)`` for a warm start from the fitted Estimator
        ``previous``, or None. The transform maps the previous network's coordinates
        (its box, its moment standardization) to this one's."""
        if previous is None:
            return None
        transform = {"out_scale": previous.width_ / self.width_,
                     "out_shift": (previous.lower_ - self.lower_) / self.width_}
        if (not self.uses_units and np.array_equal(previous.keep_, self.keep_)
                and previous.moment_names_ == self.moment_names_):
            transform["in_scale"] = self.scale_ / previous.scale_
            transform["in_shift"] = (self.center_ - previous.center_) / previous.scale_
        return previous.learner_, transform

    def _fit_key(self, L, sims, chunk, previous):
        learner = self.learner if isinstance(self.learner, str) else joblib.hash(self.learner)
        data = (("L", L, chunk) if sims is None else
                ("sims", joblib.hash((sims.theta, sims.moments, sims.units, sims.param_names, sims.moment_names))))
        start = None
        if previous is not None:
            network = previous.learner_
            weights = [{name: value.detach().cpu().numpy() for name, value in module.state_dict().items()}
                       for module in network._modules()]
            inputs = ((previous.keep_, previous.moment_names_, previous.center_, previous.scale_)
                      if isinstance(network, MLP) else
                      (network.pooling, network.unit_mean.cpu().numpy(), network.unit_sd.cpu().numpy(),
                       None if network.covariates is None else network.covariates.cpu().numpy()))
            start = (type(network), network.activation, network.loss, previous.lower_, previous.upper_, weights, inputs)
        return joblib.hash((source_key(self.model), learner, self.params, self.tune, self.clip, self.seed,
                            self.folds, self.val_frac, self.lower_, self.upper_, data, start,
                            getattr(self, "design", "random"),
                            __version__, torch.__version__))

    def _standardize(self, raw):
        return ((raw - self.center_) / self.scale_).astype(np.float32)

    def _check_fitted(self):
        if not hasattr(self, "learner_"):
            raise RuntimeError("Call fit() first")

    # -- prediction ---------------------------------------------------------------
    def _raw(self, data, batched=False):
        """Observed data → the learner's raw input: full moment matrix, or units."""
        if self.uses_units:
            return self.model.unit_matrix(data, batched)
        return self.model.moment_matrix(data, batched)[0]

    def _X(self, inputs):
        """Standardized learner input from a full moment matrix / DataFrame, or units."""
        self._check_fitted()
        if self.uses_units:
            units = np.asarray(inputs)
            return units[None] if units.ndim == 2 else units
        if isinstance(inputs, pd.DataFrame):
            return self._standardize(inputs[self.moment_names_].to_numpy(np.float64))
        moments = np.atleast_2d(np.asarray(inputs, dtype=np.float64))
        if moments.shape[1] != len(self.all_moment_names_):
            raise ValueError(f"Expected {len(self.all_moment_names_)} moments, got {moments.shape[1]}")
        return self._standardize(moments[:, self.keep_])

    def _unit(self, X):
        unit = np.asarray(self.learner_.predict(X), dtype=float).reshape(len(X), -1)
        return np.clip(unit, 0, 1) if self.clip else unit

    def _point(self, X):
        return self._from_unit(self._unit(X))

    def _named(self, values, single):
        frame = pd.DataFrame(values, columns=self.model.param_names)
        return frame.iloc[0].rename("estimate") if single else frame

    def predict(self, inputs):
        """Estimates from moment vectors (rows as produced by the model's moments),
        or from units ``[B, n, d]`` for the set network."""
        return self._named(self._point(self._X(inputs)), False)

    def estimate(self, data, batched=False):
        """Point estimate from observed data (a dict like ``model.sample_data()``)."""
        point = self._point(self._X(self._raw(data, batched)))
        self._warn_edges(point)
        return self._named(point, not batched)

    def _warn_edges(self, point, tolerance=0.01):
        unit = self._to_unit(np.atleast_2d(point))
        edge = (unit < tolerance) | (unit > 1 - tolerance)
        if edge.any():
            names = sorted({self.model.param_names[j] for j in np.flatnonzero(edge.any(0))})
            warnings.warn(f"Estimates at the edge of the box for {names}: the truth may lie outside it. "
                          "Widen these parameters' ranges and retrain.", stacklevel=3)

    # -- uncertainty ----------------------------------------------------------------
    def posterior_sd(self, X):
        """Learned SD of θ given the data, in parameter units: the limited-information
        posterior SD under the box prior. From the variance output if the learner has
        one (``loss="gaussian"``), otherwise from a cross-fitted regression of
        squared out-of-fold errors (about 5 extra trainings, fitted once on first use).
        """
        if getattr(self.learner_, "has_variance", False):
            var = self.learner_.predict_variance(X)
        else:
            if self._variance is None:
                if self._train_data is None:
                    raise RuntimeError("Posterior SDs need the training data, which this saved estimator "
                                       "does not keep: save(..., training_data=True) or use se='bootstrap'")
                with Timer(self.device) as t:
                    from .learners import fit_learner
                    train = lambda X_, Y_, seed: fit_learner(self.learner, self.params_, X_, Y_, self.device, seed)
                    self._variance = CrossFitVariance(train, self.folds, self.seed, self.clip).fit(*self._train_data)
                self.timings["uncertainty"] = t.seconds
            var = self._variance.predict(X)
        return np.sqrt(np.maximum(var, 0)) * self.width_

    def bootstrap(self, data, B=200, seed=0, batched=False, n_jobs="auto"):
        """Parametric bootstrap: re-estimate on ``B`` datasets simulated at the
        estimate. Returns draws ``[n_datasets, B, p]``."""
        return self._bootstrap_points(self._point(self._X(self._raw(data, batched))), B, seed, n_jobs)

    def _bootstrap_points(self, points, B, seed, n_jobs="auto"):
        theta, sample_seed = np.repeat(points, B, axis=0), derive_seed(seed, 7)
        if self.uses_units and isinstance(self.learner_, SetNet):
            # Keep only the predicted parameters from each block of simulated units.
            blocks = _run_chunks(self.model, theta, sample_seed, "auto", n_jobs, models=(), units=True,
                                 transform=lambda block: self._point(self._X(block[4])))
            draws = np.concatenate(blocks)
        else:
            sims = self.model.simulate_moments(theta=theta, seed=sample_seed, n_jobs=n_jobs, units=self.uses_units)
            draws = self._point(self._X(sims.units if self.uses_units else sims.moments))
        return draws.reshape(len(points), B, -1)

    def summary(self, data, se="bootstrap", level=0.95, *, B=200, seed=0, batched=False, n_jobs="auto"):
        """Estimates with standard errors and ``level`` intervals, one row per parameter.

        * ``se="bootstrap"`` (default): simulate ``B`` datasets at the estimate and
          re-estimate. Columns: ``se`` (SD of the re-estimates), ``bias`` (their mean
          minus the estimate), ``rmse`` = √(se² + bias²), and the bias-corrected
          *basic* interval [2θ̂ − q_hi, 2θ̂ − q_lo]. Costs B simulations, no training.
        * ``se="posterior"``: learned posterior SD; interval estimate ± z·SD.
        * ``se=None``: estimates only.

        Intervals are clipped to the box.
        """
        X = self._X(self._raw(data, batched))
        point = self._point(X)
        self._warn_edges(point)
        out = {"estimate": point}
        if se == "bootstrap":
            draws = self._bootstrap_points(point, B, seed, n_jobs)
            sd, bias = draws.std(1, ddof=1), draws.mean(1) - point
            lo, hi = np.quantile(draws, [0.5 - level / 2, 0.5 + level / 2], axis=1)
            out.update(se=sd, bias=bias, rmse=np.sqrt(sd ** 2 + bias ** 2), ci_lo=2 * point - hi, ci_hi=2 * point - lo)
        elif se == "posterior":
            sd = self.posterior_sd(X)
            z = norm.ppf(0.5 + level / 2)
            out.update(se=sd, ci_lo=point - z * sd, ci_hi=point + z * sd)
        elif se is not None:
            raise ValueError("se must be 'bootstrap', 'posterior' or None")
        if "ci_lo" in out:
            for k in ("ci_lo", "ci_hi"):
                out[k] = np.clip(out[k], self.lower_, self.upper_)
        names = self.model.param_names
        index = (pd.Index(names, name="parameter") if not batched else
                 pd.MultiIndex.from_product([range(len(point)), names], names=["dataset", "parameter"]))
        return pd.DataFrame({k: np.asarray(v).ravel() for k, v in out.items()}, index=index)

    # -- refinement, evaluation, persistence ---------------------------------------------
    def refine(self, data, rounds=2, **options):
        """Local refinement for one dataset: retrain on a small box around this
        dataset's estimate. See :func:`simlearn.refine`."""
        from .refine import refine
        return refine(self, self._raw(data), rounds=rounds, **options)

    def evaluate(self, n=500, **options):
        """Accuracy on fresh simulations; see :func:`simlearn.evaluate`."""
        from .evaluate import evaluate
        return evaluate(self, n=n, **options)

    def to(self, device):
        """Move the trained learner to ``device`` (and the model's tensors to the
        matching simulation device). Returns the estimator."""
        self.device = get_device(device, mps=True)
        for learner in (getattr(self, "learner_", None), getattr(getattr(self, "_variance", None), "model_", None)):
            if learner is not None and hasattr(learner, "to"):
                learner.to(self.device)
        self.model = self.model.to(self.device if self.device.type == "cuda" else "cpu")
        return self

    def save(self, path, training_data=False):
        """Save the fitted estimator (model and learner included) to one file.

        Loads on any machine: a model trained on a GPU loads on a CPU-only laptop.
        The training data are left out unless ``training_data=True`` (they are only
        needed for a posterior SD that was not computed before saving).
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = copy.copy(self)
        if not training_data:
            state._train_data = None
        torch.save(state, path, pickle_module=_pickler())  # by value: works for notebook-defined models

    @staticmethod
    def load(path, device="auto"):
        """Load an estimator saved with :meth:`save` onto ``device`` ("auto": the
        best available). Only load files you trust (they are pickles)."""
        return Estimator._load(path, device)

    @staticmethod
    def _load(path, device="auto", legacy=True):
        if not legacy:
            with open(path, "rb") as f:
                # torch.load itself tries a legacy pickle reader for files without this header.
                if f.read(4) != b"PK\x03\x04":
                    raise RuntimeError("Fit cache entries must use the current estimator format")
                f.seek(0)
                return torch.load(f, map_location="cpu", weights_only=False).to(device)
        try:
            est = torch.load(path, map_location="cpu", weights_only=False)
        except (pickle.UnpicklingError, RuntimeError):
            with open(path, "rb") as f:  # files saved by simlearn < 0.4
                est = pickle.load(f)
        return est.to(device)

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
