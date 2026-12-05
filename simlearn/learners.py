"""Learner registry. A learner maps standardized moments ``X [L, k]`` to
parameters in unit-box coordinates ``Y [L, p]`` through

    fit(X, Y, X_val=None, Y_val=None)   and   predict(X) -> [n, p]

Learners with ``early_stopping = True`` receive a validation split.
Add your own with :func:`register`, or pass any sklearn regressor directly:
``Estimator(model, learner=ExtraTreesRegressor())``.
"""

import inspect
from dataclasses import dataclass
from importlib import import_module

import numpy as np
import torch
from scipy.stats import loguniform
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from .neural import MLP


@dataclass
class LearnerSpec:
    build: callable        # build(device=..., seed=..., **params) -> learner
    defaults: dict
    space: dict            # tuning search space: lists or scipy distributions
    gpu: bool = False


LEARNERS: dict[str, LearnerSpec] = {}


def register(name, build, defaults=None, space=None, gpu=False):
    """Register (or replace) a learner under ``name``.

    >>> from sklearn.ensemble import ExtraTreesRegressor
    >>> register("et", lambda device, seed, **p: SklearnLearner(ExtraTreesRegressor(random_state=seed, **p)),
    ...          defaults={"n_estimators": 300}, space={"min_samples_leaf": [1, 5, 10]})
    """
    LEARNERS[name] = LearnerSpec(build, dict(defaults or {}), dict(space or {}), gpu)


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


def fit_learner(learner, params, X, Y, device="cpu", seed=0, val_frac=0.1):
    """Build and train a learner; early-stopping learners get a random validation split."""
    model = make_learner(learner, params, device, seed)
    if getattr(model, "early_stopping", False) and len(X) >= 20:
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
    """XGBoost with one multi-output booster and early stopping (CUDA if available)."""

    early_stopping = True

    def __init__(self, device, seed, early_stopping_rounds=50, **params):
        self.params = dict(params, random_state=seed, device=device.type, tree_method="hist")
        self.rounds = early_stopping_rounds

    def fit(self, X, Y, X_val=None, Y_val=None):
        xgb = import_module("xgboost")
        validate = X_val is not None
        self.model = xgb.XGBRegressor(**self.params, early_stopping_rounds=self.rounds if validate else None)
        self.model.fit(X, Y, eval_set=[(X_val, Y_val)] if validate else None, verbose=False)
        return self

    def predict(self, X):
        return np.asarray(self.model.predict(X)).reshape(len(X), -1)


class CatBoostLearner:
    """CatBoost with the native multi-target loss (MultiRMSE)."""

    early_stopping = True

    def __init__(self, device, seed, early_stopping_rounds=50, **params):
        self.params = dict(params, random_seed=seed, verbose=False, allow_writing_files=False)
        self.rounds = early_stopping_rounds

    def fit(self, X, Y, X_val=None, Y_val=None):
        cb = import_module("catboost")
        multi = Y.shape[1] > 1
        self.model = cb.CatBoostRegressor(**self.params, loss_function="MultiRMSE" if multi else "RMSE")
        target = (lambda y: y if multi else y[:, 0])
        extra = {} if X_val is None else {"eval_set": (X_val, target(Y_val)), "early_stopping_rounds": self.rounds}
        self.model.fit(X, target(Y), **extra)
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


def _ridge(device, seed, degree, alphas):
    # Polynomial ridge: a cheap, smooth global approximation of E[θ|m].
    poly = PolynomialFeatures(degree, include_bias=False)
    return SklearnLearner(make_pipeline(poly, RidgeCV(alphas=alphas)))


register("nn", lambda device, seed, **p: MLP(device=device, seed=seed, **p),
         defaults=dict(width=128, depth=2, lr=2e-3, weight_decay=1e-4, batch_size="auto", epochs=500, patience=30),
         space=dict(width=[32, 64, 128, 256], depth=[1, 2, 3], lr=loguniform(5e-4, 5e-3),
                    weight_decay=[0, 1e-5, 1e-4, 1e-3], batch_size=[128, 256, 512, 1024]),
         gpu=True)
register("rf", lambda device, seed, **p: SklearnLearner(RandomForestRegressor(random_state=seed, **p)),
         defaults=dict(n_estimators=300, min_samples_leaf=2, max_features=0.5, n_jobs=-1),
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
register("catboost", lambda device, seed, **p: CatBoostLearner(device, seed, **p),
         defaults=dict(iterations=2000, learning_rate=0.05, depth=6),
         space=dict(depth=[4, 6, 8], learning_rate=loguniform(0.01, 0.2), l2_leaf_reg=[1, 3, 10]))
register("ridge", _ridge, defaults=dict(degree=2, alphas=np.logspace(-6, 3, 19)), space=dict(degree=[1, 2, 3]))
register("knn", lambda device, seed, k, **p: SklearnLearner(KNeighborsRegressor(n_neighbors=k, **p)),
         defaults=dict(k=20, weights="distance", n_jobs=-1), space=dict(k=[5, 10, 20, 50, 100]))
