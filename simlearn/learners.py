"""Learner registry. A learner maps standardized moments ``X [L, k]`` (or, for
the set network, units ``X [L, n, d]``) to parameters in unit-box coordinates
``Y [L, p]`` through

    fit(X, Y, X_val=None, Y_val=None)   and   predict(X) -> [n, p]

The Estimator holds out a validation split for every learner; learners with
``early_stopping = True`` (or ``uses_validation = True``) receive it.
Add your own with :func:`register`, or pass any sklearn regressor directly:
``Estimator(model, learner=ExtraTreesRegressor())``.
"""

import itertools
from dataclasses import dataclass
from importlib import import_module
from math import comb

import numpy as np
import torch
from scipy.stats import loguniform
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor

from .neural import MLP, SetNet


@dataclass
class LearnerSpec:
    build: callable        # build(device=..., seed=..., **params) -> learner
    defaults: dict
    space: dict            # tuning search space: lists or scipy distributions
    gpu: bool = False
    units: bool = False    # learns from the units (raw data) instead of the moments


LEARNERS: dict[str, LearnerSpec] = {}


def register(name, build, defaults=None, space=None, gpu=False, units=False):
    """Register (or replace) a learner under ``name``.

    >>> from sklearn.ensemble import ExtraTreesRegressor
    >>> register("et", lambda device, seed, **p: SklearnLearner(ExtraTreesRegressor(random_state=seed, **p)),
    ...          defaults={"n_estimators": 300}, space={"min_samples_leaf": [1, 5, 10]})
    """
    LEARNERS[name] = LearnerSpec(build, dict(defaults or {}), dict(space or {}), gpu, units)


def uses_units(learner):
    """Does this learner read the units (raw data) rather than the moments?"""
    if isinstance(learner, str):
        return learner in LEARNERS and LEARNERS[learner].units
    return getattr(learner, "uses_units", False)


def make_learner(learner, params=None, device="cpu", seed=0):
    """Build a fresh learner from a registered name or an sklearn regressor."""
    params = dict(params or {})
    if isinstance(learner, str):
        if learner not in LEARNERS:
            raise ValueError(f"Unknown learner {learner!r}; available: {sorted(LEARNERS)}")
        spec = LEARNERS[learner]
        device = torch.device(device) if spec.gpu else torch.device("cpu")
        return spec.build(device=device, seed=seed, **{**spec.defaults, **params})
    if hasattr(learner, "get_params"):  # an sklearn estimator instance
        est = clone(learner).set_params(**params)
        if "random_state" in est.get_params():
            est.set_params(random_state=seed)
        return SklearnLearner(est)
    return learner


def wants_validation(learner):
    return getattr(learner, "early_stopping", False) or getattr(learner, "uses_validation", False)


def train_learner(learner, params, X, Y, X_val=None, Y_val=None, device="cpu", seed=0, init=None):
    """Build and train a learner on (X, Y); the validation pairs go to learners that use them.
    ``init=(previous learner, transform)`` warm-starts learners that support it (the
    neural networks); the others ignore it."""
    model = make_learner(learner, params, device, seed)
    warm = {"init": init} if init is not None and isinstance(model, (MLP, SetNet)) else {}
    if X_val is not None and wants_validation(model):
        return model.fit(X, Y, X_val, Y_val, **warm)
    return model.fit(X, Y, **warm)


def fit_learner(learner, params, X, Y, device="cpu", seed=0, val_frac=0.1):
    """Build and train a learner, splitting off a random validation share for
    learners that use one (tuning and cross-fitting call this)."""
    model = make_learner(learner, params, device, seed)
    if wants_validation(model) and len(X) >= 20:
        order = np.random.default_rng(seed).permutation(len(X))
        cut = max(2, int(val_frac * len(X)))
        val, train = order[:cut], order[cut:]
        return model.fit(X[train], Y[train], X[val], Y[val])
    return model.fit(X, Y)


def learner_space(learner):
    return LEARNERS[learner].space if isinstance(learner, str) else {}


class SklearnLearner:
    """Adapter for any sklearn regressor; single-output models are wrapped in
    :class:`~sklearn.multioutput.MultiOutputRegressor`."""

    early_stopping = False

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, Y, X_val=None, Y_val=None):
        est = self.estimator
        if getattr(est, "n_neighbors", 0) > len(X):  # k-NN on tiny training sets
            est = clone(est).set_params(n_neighbors=len(X))
        if Y.shape[1] > 1 and not _multi_output(est):
            est = MultiOutputRegressor(est)
        self.fitted = est.fit(X, Y[:, 0] if Y.shape[1] == 1 else Y)
        return self

    def predict(self, X):
        return np.asarray(self.fitted.predict(X)).reshape(len(X), -1)


def _multi_output(est):
    try:
        from sklearn.utils import get_tags
        return get_tags(est).target_tags.multi_output
    except ImportError:  # sklearn < 1.6
        return est._get_tags().get("multioutput", False)


class XGBLearner:
    """XGBoost with one multi-output booster and early stopping (trains on CUDA if
    available, predicts on the CPU where the data are)."""

    early_stopping = True

    def __init__(self, device, seed, early_stopping_rounds=50, **params):
        device = "cuda" if torch.device(device).type == "cuda" else "cpu"   # XGBoost knows no MPS
        self.params = dict(params, random_state=seed, device=device, tree_method="hist")
        self.rounds = early_stopping_rounds

    def fit(self, X, Y, X_val=None, Y_val=None):
        xgb = import_module("xgboost")
        validate = X_val is not None
        self.model = xgb.XGBRegressor(**self.params, early_stopping_rounds=self.rounds if validate else None)
        self.model.fit(X, Y, eval_set=[(X_val, Y_val)] if validate else None, verbose=False)
        if validate:
            self.steps = (self.model.best_iteration + 1, self.params.get("n_estimators", 100))
        self.model.set_params(device="cpu")  # predict where the numpy data are: no device warning
        return self

    def predict(self, X):
        return np.asarray(self.model.predict(X)).reshape(len(X), -1)


class LGBMLearner:
    """LightGBM with early stopping. LightGBM has no multi-output mode, so it
    fits one booster per parameter (each using all cores)."""

    early_stopping = True

    def __init__(self, device, seed, early_stopping_rounds=50, **params):
        self.params = dict(params, random_state=seed, verbose=-1)
        self.rounds = early_stopping_rounds

    def fit(self, X, Y, X_val=None, Y_val=None):
        import inspect

        lgb = import_module("lightgbm")
        new_api = "eval_X" in inspect.signature(lgb.LGBMRegressor.fit).parameters  # LightGBM >= 4.6
        self.models = []
        for j in range(Y.shape[1]):
            model, y = lgb.LGBMRegressor(**self.params), np.ascontiguousarray(Y[:, j])
            if X_val is None:
                model.fit(X, y)
            else:
                y_val = np.ascontiguousarray(Y_val[:, j])
                validation = {"eval_X": (X_val,), "eval_y": (y_val,)} if new_api else {"eval_set": [(X_val, y_val)]}
                model.fit(X, y, callbacks=[lgb.early_stopping(self.rounds, verbose=False)], **validation)
            self.models.append(model)
        return self

    def predict(self, X):
        # The booster directly: same predictions (best iteration included) without sklearn's
        # feature-name check, which warns on every call with recent sklearn/LightGBM versions.
        return np.column_stack([m.booster_.predict(X) for m in self.models])


class PolynomialRidge:
    """Ridge regression on all products of up to ``degree`` moments, in PyTorch
    (GPU if available).

    1. The terms (degree 2: the moments, their squares and pairwise products) are
       standardized, so one penalty treats them alike; the targets are centred.
    2. One eigendecomposition of T'T gives the solution for every penalty α at
       almost no extra cost.
    3. **Each parameter gets its own α**: the one with the lowest error on the
       validation pairs (or, without them, the lowest generalized cross-validation
       error). Parameters differ in how hard they are to learn, so one shared α is
       a compromise.

    The data pass in chunks of ``chunk`` rows, so memory stays bounded by the
    terms × terms matrix. ``max_terms`` guards against degrees whose number of
    terms explodes (100 moments: 5,150 terms at degree 2, 176,850 at degree 3).
    """

    uses_validation = True

    def __init__(self, degree=2, alphas=None, max_terms=20_000, chunk=20_000, device="cpu", seed=0):
        self.degree = degree
        self.alphas = np.logspace(-6, 3, 19) if alphas is None else np.asarray(alphas, dtype=float)
        device = torch.device(device)
        self.max_terms, self.chunk = max_terms, chunk
        self.device = torch.device("cpu") if device.type == "mps" else device   # MPS has no float64

    def _terms(self, X):
        X = torch.as_tensor(np.asarray(X), dtype=torch.float32, device=self.device)
        return torch.cat([X[:, index].prod(-1) for index in self.index], dim=1)

    def _standardized(self, X):
        return (self._terms(X) - self.mean_) / self.sd_

    def _chunks(self, X):
        return (X[i:i + self.chunk] for i in range(0, len(X), self.chunk))

    def fit(self, X, Y, X_val=None, Y_val=None):
        k = X.shape[1]
        n_terms = comb(k + self.degree, self.degree) - 1
        if n_terms > self.max_terms:
            raise ValueError(f"ridge: degree {self.degree} on {k} moments makes {n_terms:,} terms "
                             f"(max_terms={self.max_terms:,}); use degree=1 or fewer moments")
        self.index = [torch.tensor(list(itertools.combinations_with_replacement(range(k), d)), device=self.device)
                      for d in range(1, self.degree + 1)]
        f64 = dict(dtype=torch.float64, device=self.device)
        # Pass 1: mean and SD of every term. Pass 2: the Gram matrix of the standardized terms.
        total, squares = torch.zeros(n_terms, **f64), torch.zeros(n_terms, **f64)
        for part in self._chunks(X):
            T = self._terms(part).double()
            total += T.sum(0)
            squares += (T ** 2).sum(0)
        mean = total / len(X)
        sd = (squares / len(X) - mean ** 2).clamp_min(0).sqrt()
        self.mean_, self.sd_ = mean.float(), torch.where(sd > 1e-12, sd, torch.ones_like(sd)).float()
        Y = torch.as_tensor(np.asarray(Y), **f64)
        self.y_mean_ = Y.mean(0)
        TT, TY = torch.zeros(n_terms, n_terms, **f64), torch.zeros(n_terms, Y.shape[1], **f64)
        for i, part in enumerate(self._chunks(X)):
            T = self._standardized(part)
            TT += (T.T @ T).double()
            TY += T.double().T @ (Y[i * self.chunk:i * self.chunk + len(part)] - self.y_mean_)
        values, vectors = torch.linalg.eigh(TT)
        values = values.clamp_min(0)
        projected = vectors.T @ TY                                   # [terms, p]
        alphas = torch.as_tensor(self.alphas, **f64)
        if X_val is not None:
            T_val = self._standardized(X_val).double()
            Y_val = torch.as_tensor(np.asarray(Y_val), **f64)
            fitted = (T_val @ (vectors @ (projected / (values + a)[:, None])) + self.y_mean_ for a in alphas)
            errors = torch.stack([((f - Y_val) ** 2).mean(0) for f in fitted])     # [alphas, p]
        else:  # generalized cross-validation, from the eigenvalues alone
            yy, n, errors = ((Y - self.y_mean_) ** 2).sum(0), len(X), []
            for a in alphas:
                # RSS(α) = y'y − Σ z² (λ + 2α) / (λ + α)²,  degrees of freedom = 1 + Σ λ / (λ + α)
                rss = yy - (projected ** 2 * ((values + 2 * a) / (values + a) ** 2)[:, None]).sum(0)
                dof = 1 + (values / (values + a)).sum()
                errors.append(n * rss / (n - dof) ** 2)
            errors = torch.stack(errors)
        best = errors.argmin(0)                                      # one α per parameter
        self.alpha_ = self.alphas[best.cpu().numpy()]
        self.coef_ = torch.stack([vectors @ (projected[:, j] / (values + alphas[best[j]]))
                                  for j in range(Y.shape[1])], 1).float()
        self.y_mean_ = self.y_mean_.float()
        return self

    def predict(self, X):
        X = np.asarray(X)
        return torch.cat([self._standardized(part) @ self.coef_ + self.y_mean_
                          for part in self._chunks(X)]).cpu().numpy()

    def to(self, device):
        device = torch.device(device)
        self.device = torch.device("cpu") if device.type == "mps" else device
        for name in ("mean_", "sd_", "coef_", "y_mean_"):
            setattr(self, name, getattr(self, name).to(self.device))
        self.index = [i.to(self.device) for i in self.index]
        return self


def _setnet(device, seed, **params):
    return SetNet(device=device, seed=seed, **params)


register("nn", lambda device, seed, **p: MLP(device=device, seed=seed, **p),
         defaults=dict(width=128, depth=2, lr=2e-3, weight_decay=1e-4, batch_size="auto", epochs=500, patience=30,
                       compile=False, amp=False),
         space=dict(width=[32, 64, 128, 256], depth=[1, 2, 3], lr=loguniform(5e-4, 5e-3),
                    weight_decay=[0, 1e-5, 1e-4, 1e-3], batch_size=[128, 256, 512, 1024]),
         gpu=True)
register("setnet", _setnet,
         defaults=dict(K=0, k_per_parameter=6, pooling="mean+max", unit_width=128, unit_depth=1, width=128, depth=1,
                       lr=1e-3, weight_decay=1e-4, batch_size=64, epochs=300, patience=30, compile=False,
                       amp=False),
         space=dict(k_per_parameter=[4, 6, 12], pooling=["mean", "mean+max"], unit_width=[64, 128],
                    lr=loguniform(3e-4, 3e-3)),
         gpu=True, units=True)
register("rf", lambda device, seed, **p: SklearnLearner(RandomForestRegressor(random_state=seed, **p)),
         defaults=dict(n_estimators=200, min_samples_leaf=5, max_features=0.5, n_jobs=-1),
         space=dict(min_samples_leaf=[1, 2, 5, 10, 20], max_features=[0.2, 0.33, 0.5, 0.75, 1.0]))
register("xgb", lambda device, seed, **p: XGBLearner(device, seed, **p),
         defaults=dict(n_estimators=2000, learning_rate=0.05, max_depth=5, subsample=0.8,
                       colsample_bytree=0.8, n_jobs=-1),
         space=dict(max_depth=[3, 4, 5, 6, 8], learning_rate=loguniform(0.01, 0.2),
                    min_child_weight=[1, 5, 10], subsample=[0.6, 0.8, 1.0], colsample_bytree=[0.5, 0.8, 1.0]),
         gpu=True)
register("lgbm", lambda device, seed, **p: LGBMLearner(device, seed, **p),
         defaults=dict(n_estimators=2000, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                       subsample=0.8, subsample_freq=1, colsample_bytree=0.8),
         space=dict(num_leaves=[15, 31, 63, 127], learning_rate=loguniform(0.01, 0.2),
                    min_child_samples=[5, 20, 50], subsample=[0.6, 0.8, 1.0], colsample_bytree=[0.5, 0.8, 1.0]))
register("ridge", lambda device, seed, **p: PolynomialRidge(device=device, seed=seed, **p),
         defaults=dict(degree=2, alphas=np.logspace(-6, 3, 19)), space=dict(degree=[1, 2]), gpu=True)
register("knn", lambda device, seed, k, **p: SklearnLearner(KNeighborsRegressor(n_neighbors=k, **p)),
         defaults=dict(k=20, weights="distance", n_jobs=-1), space=dict(k=[5, 10, 20, 50, 100]))
