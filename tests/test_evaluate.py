"""Evaluation, comparison, benchmarks and plots."""

import warnings

import numpy as np
import pandas as pd
import pytest
import torch

import simlearn as sl
from simlearn.models import AR1, Linear


def test_test_set_and_monte_carlo_reports(model, sims):
    est = sl.Estimator(model, "ridge").fit(sims=sims)
    test = sl.evaluate(est, n=200)
    assert set(test.metrics["parameter"]) == {"mu", "sigma", "average"}
    assert (test.table()["r2"] > 0.8).all()
    mc = est.evaluate(n=200, truth=model.truth, se="posterior")
    assert mc.config["kind"] == "monte carlo" and mc.metrics["r2"].isna().all()
    assert 0.8 < mc.table().loc["ridge", "coverage"] <= 1
    assert len(mc.predictions) == 200 * 2


def test_benchmarks_model_smm_prior(tmp_path):
    model = Linear(n=100, n_features=1, device="cpu")
    est = sl.Estimator(model, "ridge").fit(L=3000)
    report = sl.evaluate(est, n=40, truth=model.truth, benchmark="model")
    ratio = report.table()["rmse_ratio"].iloc[0]
    assert 0.7 < ratio < 2.0                      # close to efficient OLS
    with warnings.catch_warnings():  # a few Nelder-Mead runs may stop at maxiter
        warnings.simplefilter("ignore")
        smm = sl.evaluate(est, n=4, truth=model.truth, benchmark="smm", benchmark_options={"R": 20})
    assert np.isfinite(smm.predictions["benchmark"]).all()
    prior = sl.evaluate(est, n=20, benchmark="prior")
    assert prior.table().loc["ridge", "rmse_ratio"] < 1
    assert {"metrics.csv", "predictions.csv", "timings.csv", "config.json"} <= {
        p.name for p in report.save(tmp_path).iterdir()}


def test_compare_shares_data_across_learners_and_moment_sets():
    variants = {"set 1": AR1(moment_set=1, device="cpu"), "set 4": AR1(moment_set=4, device="cpu")}
    report = sl.compare(variants, ["ridge", "knn"], L=[300, 600], n=50, truth={"beta": 0.6})
    assert len(report.timings) == 2 * 2 * 2
    truth = report.predictions.pivot_table(index="dataset", columns="estimator", values="truth")
    assert np.allclose(truth.to_numpy(), 0.6)
    assert set(report.metrics["model"]) == {"set 1", "set 4"} and set(report.metrics["L"]) == {300, 600}


def test_permutation_importance_finds_the_informative_moment(model, sims):
    est = sl.Estimator(model, "ridge").fit(sims=sims)
    table = sl.permutation_importance(est, n=500)
    assert set(table["moment"]) == {"mean_y", "var_y"} and (table["mse_increase"] > 0).all()
    per = sl.permutation_importance(est, n=500, by_parameter=True).set_index("moment")
    assert per.loc["mean_y", "mu"] > per.loc["var_y", "mu"] and per.loc["var_y", "sigma"] > per.loc["mean_y", "sigma"]
    assert np.allclose(per[["mu", "sigma"]].mean(1), per["mse_increase"])
    both = sl.permutation_importance(est, n=500, groups={"all": ["mean", "var"]})
    assert list(both["moment"]) == ["all"] and both.loc[0, "mse_increase"] > table["mse_increase"].max()
    with pytest.raises(ValueError, match="matches no moment"):
        sl.permutation_importance(est, n=50, groups={"x": ["nope"]})


def test_plots_run(model, sims):
    report = sl.compare(model, ["ridge", "knn"], L=[300, 1000], n=50, truth=model.truth, se="posterior")
    for plot in (sl.plots.learning_curve, sl.plots.time_accuracy, sl.plots.heatmap, sl.plots.coverage):
        plot(report)
    sl.plots.estimates(report, "mu")
    sl.plots.predicted_vs_true(sl.evaluate(sl.Estimator(model, "ridge").fit(sims=sims), n=50), "sigma")
    sl.plots.loss_curve(sl.Estimator(model, "nn", {"epochs": 5}).fit(sims=sims))


def test_model_to_copies_and_moves_tensors(model):
    model.table = {"grid": torch.arange(3.0)}
    clone = model.to("cpu")
    assert clone is not model and clone.device.type == "cpu"
    assert torch.equal(clone.table["grid"], model.table["grid"])
    a, b = model.simulate_moments(200, seed=3), clone.simulate_moments(200, seed=3)
    assert np.array_equal(a.moments, b.moments)


def test_benchmarks_of_gpu_models_run_on_cpu_copies(model, sims):
    est = sl.Estimator(model, "ridge").fit(sims=sims)
    seen = []

    def bench(m, data):
        seen.append(m.device.type)
        return sl.prior_mean(m, data)

    cpu_report = sl.evaluate(est, n=64, truth=model.truth, benchmark=bench)
    model.device = torch.device("cuda")  # pretend: simulation and benchmark must not touch it
    gpu_report = sl.evaluate(est, n=64, truth=model.truth, benchmark=bench)
    model.device = torch.device("cpu")
    assert set(seen) == {"cpu"}
    pd.testing.assert_frame_equal(cpu_report.metrics, gpu_report.metrics)
