"""Learners, the Estimator, uncertainty and tuning."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import ExtraTreesRegressor

import simlearn as sl

FAST = {"nn": {"epochs": 30, "width": 32}, "rf": {"n_estimators": 50}, "xgb": {"n_estimators": 200},
        "lgbm": {"n_estimators": 200}, "catboost": {"iterations": 200}, "ridge": {}, "knn": {}}


@pytest.mark.parametrize("learner", list(FAST))
def test_every_learner_estimates_named_parameters(model, sims, learner):
    est = sl.Estimator(model, learner, FAST[learner]).fit(sims=sims)
    estimate = est.estimate(model.sample_data(seed=9))
    assert isinstance(estimate, pd.Series) and list(estimate.index) == ["mu", "sigma"]
    assert np.allclose(estimate, model.theta(), atol=0.35)
    assert est.timings["train"] > 0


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


def test_predict_accepts_matrix_and_frame(model, sims):
    est = sl.Estimator(model, "ridge").fit(sims=sims)
    frame = sims.to_frame()[sims.moment_names].iloc[:5]
    assert np.allclose(est.predict(sims.moments[:5]), est.predict(frame))


def test_summary_posterior_and_bootstrap(model, sims):
    est = sl.Estimator(model, "ridge").fit(sims=sims)
    data = model.sample_data(seed=2)
    post = est.summary(data)
    assert list(post.columns) == ["estimate", "se", "ci_lo", "ci_hi"] and (post["se"] > 0).all()
    assert (post["ci_lo"] < post["estimate"]).all() and (post["estimate"] < post["ci_hi"]).all()
    boot = est.summary(data, se="bootstrap", B=50)
    assert "bias" in boot and (boot["se"] > 0).all()
    many = est.summary(model.sample_data(seed=2, n_datasets=3), batched=True)
    assert many.index.names == ["dataset", "parameter"] and len(many) == 6


def test_gaussian_head_gives_variance_without_crossfit(model, sims):
    est = sl.Estimator(model, "nn", {"loss": "gaussian", "epochs": 30}).fit(sims=sims)
    table = est.summary(model.sample_data(seed=2))
    assert (table["se"] > 0).all() and "uncertainty" not in est.timings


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


def test_save_and_load(model, sims, tmp_path):
    est = sl.Estimator(model, "rf", FAST["rf"]).fit(sims=sims)
    est.save(tmp_path / "est.pkl")
    data = model.sample_data(seed=4)
    assert np.allclose(sl.Estimator.load(tmp_path / "est.pkl").estimate(data), est.estimate(data))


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
