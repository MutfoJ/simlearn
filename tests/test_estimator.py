"""Learners, the Estimator, uncertainty, tuning, saving and caching."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import ExtraTreesRegressor

import simlearn as sl
from simlearn.learners import PolynomialRidge

FAST = {"nn": {"epochs": 30, "width": 32}, "setnet": {"epochs": 20}, "rf": {"n_estimators": 50},
        "xgb": {"n_estimators": 200}, "lgbm": {"n_estimators": 200}, "ridge": {}, "knn": {}}


@pytest.mark.parametrize("learner", list(FAST))
def test_every_learner_estimates_named_parameters(model, learner):
    sims = model.simulate_moments(3000, seed=1, units=learner == "setnet")
    est = sl.Estimator(model, learner, FAST[learner]).fit(sims=sims)
    estimate = est.estimate(model.sample_data(seed=9))
    assert isinstance(estimate, pd.Series) and list(estimate.index) == ["mu", "sigma"]
    assert np.allclose(estimate, model.theta(), atol=0.35)
    assert est.timings["train"] > 0
    assert np.isfinite(est.val_rmse_).all() and (est.val_rmse_ > 0).all()   # validated, whatever the learner


def test_sklearn_instances_and_registered_learners(model, sims):
    data = model.sample_data(seed=9)
    est = sl.Estimator(model, ExtraTreesRegressor(n_estimators=30)).fit(sims=sims)
    assert est.estimate(data).shape == (2,)
    sl.register("et", lambda device, seed, **p: sl.SklearnLearner(ExtraTreesRegressor(random_state=seed, **p)),
                defaults={"n_estimators": 30}, space={"min_samples_leaf": [1, 5]})
    assert sl.Estimator(model, "et", tune={"n_trials": 2}).fit(sims=sims).params_["min_samples_leaf"] in (1, 5)


def test_constant_moments_are_dropped(model):
    class WithConstant(type(model)):
        def moments(self, data, M):
            super().moments(data, M)
            M.add(data["y"].new_ones(len(data["y"])), "one")

    m = WithConstant(device="cpu")
    est = sl.Estimator(m, "ridge").fit(L=500)
    assert est.moment_names_ == ["mean_y", "var_y"]
    assert est.estimate(m.sample_data(seed=1)).shape == (2,)


def test_corner_datasets_are_dropped(model):
    class WithCorners(type(model)):
        def corner_cases(self, moments):
            return moments["var_y"] > 3.0

    m = WithCorners(device="cpu")
    sims = m.simulate_moments(2000, seed=1)
    est = sl.Estimator(m, "ridge").fit(sims=sims)
    assert est.n_dropped_ == int((sims.moments[:, 1] > 3.0).sum()) > 0 and est.n_train_ == 2000


def test_predict_accepts_matrix_and_frame(model, sims):
    est = sl.Estimator(model, "ridge").fit(sims=sims)
    frame = sims.to_frame()[sims.moment_names].iloc[:5]
    assert np.allclose(est.predict(sims.moments[:5]), est.predict(frame))


def test_summary_defaults_to_the_bootstrap(model, sims):
    est = sl.Estimator(model, "ridge").fit(sims=sims)
    data = model.sample_data(seed=2)
    boot = est.summary(data, B=100)
    assert list(boot.columns) == ["estimate", "se", "bias", "rmse", "ci_lo", "ci_hi"]
    assert (boot["se"] > 0).all() and np.allclose(boot["rmse"], np.sqrt(boot["se"] ** 2 + boot["bias"] ** 2))
    assert (boot["ci_lo"] < boot["estimate"]).all() and (boot["estimate"] < boot["ci_hi"]).all()
    assert "uncertainty" not in est.timings                 # no cross-fitting was triggered
    post = est.summary(data, se="posterior")
    assert list(post.columns) == ["estimate", "se", "ci_lo", "ci_hi"] and (post["se"] > 0).all()
    assert list(est.summary(data, se=None).columns) == ["estimate"]
    many = est.summary(model.sample_data(seed=2, n_datasets=3), batched=True, B=50)
    assert many.index.names == ["dataset", "parameter"] and len(many) == 6


def test_gaussian_head_gives_variance_without_crossfit(model, sims):
    est = sl.Estimator(model, "nn", {"loss": "gaussian", "epochs": 30}).fit(sims=sims)
    table = est.summary(model.sample_data(seed=2), se="posterior")
    assert (table["se"] > 0).all() and "uncertainty" not in est.timings


def test_estimates_at_the_edge_of_the_box_warn(model, sims):
    est = sl.Estimator(model, "ridge").fit(sims=sims)
    with pytest.warns(UserWarning, match="edge of the box"):
        est.estimate(model.sample_data(theta=[2.5, 1.0], seed=1))   # truth outside the box
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        est.estimate(model.sample_data(seed=1))


def test_polynomial_ridge_picks_a_penalty_per_parameter_and_guards_its_size():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 5)).astype(np.float32)
    Y = np.c_[X[:, 0] ** 2 + 0.01 * rng.normal(size=2000), rng.normal(size=2000)]   # learnable / pure noise
    validated = PolynomialRidge().fit(X[:1800], Y[:1800], X[1800:], Y[1800:])
    gcv = PolynomialRidge().fit(X, Y)
    for ridge in (validated, gcv):
        assert ridge.alpha_.shape == (2,) and ridge.alpha_[0] < ridge.alpha_[1]   # noise gets the big penalty
        assert np.corrcoef(ridge.predict(X[1800:])[:, 0], Y[1800:, 0])[0, 1] > 0.99
    with pytest.raises(ValueError, match="terms"):
        PolynomialRidge(degree=3).fit(rng.normal(size=(100, 60)), rng.normal(size=(100, 1)))


def test_set_network_defaults_and_shuffle_invariance(model):
    sims = model.simulate_moments(1500, seed=1, units=True)
    assert sims.units.shape == (1500, 100, 1)
    est = sl.Estimator(model, "setnet", {"epochs": 5}).fit(sims=sims)
    assert est.learner_.K_ == 6 * 2 and est.learner_.pooling == "mean+max"
    units = sims.units[:3]
    shuffled = units[:, np.random.default_rng(0).permutation(units.shape[1])]
    assert np.allclose(est.predict(units), est.predict(shuffled), atol=1e-5)
    for pooling in ("mean", "max"):
        assert sl.Estimator(model, "setnet", {"epochs": 2, "pooling": pooling}).fit(sims=sims).learner_.K_ == 12
    with pytest.raises(ValueError, match="units=True"):
        sl.Estimator(model, "setnet").fit(sims=model.simulate_moments(100))


@pytest.mark.parametrize("validation", ["holdout", "cv"])
def test_tuning(model, sims, validation):
    est = sl.Estimator(model, "knn", tune={"validation": validation, "n_trials": 3, "folds": 3}).fit(sims=sims)
    assert len(est.trials_) == 3 and est.trials_["rmse_unit"].is_monotonic_increasing
    assert est.params_["k"] == est.trials_.loc[0, "k"]


def test_tuning_sklearn_regressor_keeps_types(model, sims):
    from sklearn.tree import DecisionTreeRegressor

    space = {"max_depth": [3, None], "min_samples_leaf": [5, 20]}
    est = sl.Estimator(model, DecisionTreeRegressor(), tune={"space": space, "n_trials": 4}).fit(sims=sims)
    assert est.params_["max_depth"] in (3, None) and isinstance(est.params_["min_samples_leaf"], int)


def test_save_and_load_onto_a_device(model, sims, tmp_path):
    data = model.sample_data(seed=4)
    for learner, params in (("rf", {"n_estimators": 30}), ("nn", {"epochs": 10}), ("ridge", {})):
        est = sl.Estimator(model, learner, params).fit(sims=sims)
        est.save(tmp_path / f"{learner}.pt")
        loaded = sl.Estimator.load(tmp_path / f"{learner}.pt", device="cpu")
        assert loaded.device.type == "cpu" and loaded._train_data is None   # training data left out by default
        assert np.allclose(loaded.estimate(data), est.estimate(data))
    with pytest.raises(RuntimeError, match="training data"):
        loaded.summary(data, se="posterior")


def test_fit_cache_reloads_identical_settings(model, tmp_path):
    first = sl.Estimator(model, "nn", {"epochs": 5}).fit(L=800, cache=tmp_path)
    again = sl.Estimator(model, "nn", {"epochs": 5}).fit(L=800, cache=tmp_path)
    other = sl.Estimator(model, "nn", {"epochs": 6}).fit(L=800, cache=tmp_path)
    data = model.sample_data(seed=1)
    assert again.from_cache_ and not first.from_cache_ and not other.from_cache_
    assert np.allclose(first.estimate(data), again.estimate(data))


def test_halving_promotes_the_best_third_to_more_data(model, sims):
    est = sl.Estimator(model, "knn", tune={"n_trials": 9, "space": {"k": [3, 5, 10, 20, 40, 80]}}).fit(sims=sims)
    t = est.trials_
    assert sorted(t.groupby("rung").size().tolist()) == [3, 9]  # 9 candidates, then the best 3
    assert t.loc[0, "rung"] == 1 and t["n_train"].max() == int(0.8 * len(sims))
    assert est.params_["k"] == t.loc[0, "k"]


def test_tune_true_and_timeout(model, sims):
    quick = sl.Estimator(model, "ridge", tune={"timeout": 0.0}).fit(sims=sims)
    assert len(quick.trials_) == 1  # the first candidate always runs
    assert sl.Estimator(model, "knn", tune=True).fit(sims=sims[:600]).trials_["rung"].max() == 2
