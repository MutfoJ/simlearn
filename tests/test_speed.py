"""Speed options: warm-started refinement, compiling, mixed precision, Sobol designs,
parallel Monte Carlo refinement; plus the Monte Carlo metric helpers."""

import pickle
import warnings
import weakref

import numpy as np
import pytest
import torch

import simlearn as sl
from simlearn.backend import derive_seed
from simlearn.evaluate import _metrics
from simlearn.model import resolve_chunk as default_chunk
from simlearn.model import unit_draws


def _small_box(model, point, share=8):
    half = model.width / share
    return np.maximum(point - half, model.lower), np.minimum(point + half, model.upper)


def test_streamed_setnet_bootstrap_matches_batch(model, monkeypatch):
    est = sl.Estimator(model, "setnet", {"epochs": 2, "unit_width": 8, "width": 8}, device="cpu").fit(L=100)
    data = model.sample_data(n_datasets=5, seed=3)
    points = est.estimate(data, batched=True).to_numpy()
    B, seed, size = 17, 5, 11
    sims = model.simulate_moments(theta=np.repeat(points, B, axis=0), seed=derive_seed(seed, 7),
                                 n_jobs=1, units=True, chunk=size)
    expected = est.predict(sims.units).to_numpy().reshape(len(points), B, -1)
    monkeypatch.setattr(sl.model, "resolve_chunk", lambda model, chunk: default_chunk(model, size))
    for jobs in (1, 2):
        actual = est.bootstrap(data, B=B, seed=seed, batched=True, n_jobs=jobs)
        np.testing.assert_allclose(actual, expected, atol=1e-6)


@pytest.mark.parametrize("loss", ["mse", "gaussian"])
@pytest.mark.parametrize("depth", [0, 2])
def test_warm_start_mlp_starts_from_the_previous_function(model, loss, depth):
    params = {"epochs": 20, "width": 32, "loss": loss, "depth": depth}
    est = sl.Estimator(model, "nn", params).fit(L=2000)
    box = _small_box(model, est.estimate(model.sample_data(seed=5)).to_numpy())
    # epochs=0: no training, so the network is exactly the warm start
    nxt = sl.Estimator(model, "nn", {**params, "epochs": 0}, box=box, clip=False)
    nxt.fit(L=1500, init_from=est)
    assert nxt.learner_.warm_started_
    X = model.simulate_moments(200, seed=9, n_jobs=1).moments
    before = est._from_unit(est.learner_.predict(est._X(X)))
    after = nxt._from_unit(nxt.learner_.predict(nxt._X(X)))
    assert np.allclose(before, after, atol=1e-4)
    if loss == "gaussian":   # the variance output is rescaled too: same SD in parameter units
        sd_before = np.sqrt(est.learner_.predict_variance(est._X(X))) * est.width_
        sd_after = np.sqrt(nxt.learner_.predict_variance(nxt._X(X))) * nxt.width_
        assert np.allclose(sd_before, sd_after, rtol=1e-3)


def test_warm_start_setnet_starts_from_the_previous_function(model):
    est = sl.Estimator(model, "setnet", {"epochs": 3, "unit_width": 16, "width": 16}).fit(L=600)
    box = _small_box(model, est.estimate(model.sample_data(seed=5)).to_numpy())
    nxt = sl.Estimator(model, "setnet", {"epochs": 0, "unit_width": 16, "width": 16}, box=box, clip=False)
    nxt.fit(L=300, init_from=est)
    assert nxt.learner_.warm_started_
    units = model.simulate_moments(50, seed=9, n_jobs=1, units=True).units
    before = est._from_unit(est.learner_.predict(units))
    after = nxt._from_unit(nxt.learner_.predict(units))
    assert np.allclose(before, after, atol=1e-4)


def test_warm_start_falls_back_to_a_cold_start(model):
    est = sl.Estimator(model, "nn", {"epochs": 5, "width": 32}).fit(L=1000)
    other = sl.Estimator(model, "nn", {"epochs": 5, "width": 16}).fit(L=1000, init_from=est)  # other shape
    assert not other.learner_.warm_started_
    ridge = sl.Estimator(model, "ridge").fit(L=1000, init_from=est)                           # no warm start
    assert ridge.learner_ is not None


def test_fit_cache_distinguishes_warm_start_weights(model, tmp_path):
    params = {"epochs": 0, "width": 16}
    first = sl.Estimator(model, "nn", params, seed=1).fit(L=100)
    other = sl.Estimator(model, "nn", params, seed=2).fit(L=100)
    cold = sl.Estimator(model, "nn", params).fit(L=100, cache=tmp_path)
    warm = sl.Estimator(model, "nn", params).fit(L=100, cache=tmp_path, init_from=first)
    again = sl.Estimator(model, "nn", params).fit(L=100, cache=tmp_path, init_from=first)
    different = sl.Estimator(model, "nn", params).fit(L=100, cache=tmp_path, init_from=other)
    assert not cold.learner_.warm_started_
    assert warm.learner_.warm_started_ and not warm.from_cache_
    assert again.learner_.warm_started_ and again.from_cache_
    assert different.learner_.warm_started_ and not different.from_cache_


def test_refit_warm_start_keeps_the_previous_standardization(model):
    est = sl.Estimator(model, "nn", {"epochs": 0}, clip=False).fit(L=100)
    X = model.simulate_moments(20, seed=3).moments
    before = est.predict(X)
    est.seed = 5
    est.fit(L=150, init_from=est)
    assert est.learner_.warm_started_
    np.testing.assert_allclose(before, est.predict(X), atol=1e-6)


def test_fit_cache_rejects_legacy_pickle(model, tmp_path):
    params = {"epochs": 0, "width": 16}
    fitted = sl.Estimator(model, "nn", params).fit(L=100, cache=tmp_path)
    path = next(tmp_path.glob("estimator_*.pt"))
    path.write_bytes(pickle.dumps(fitted))
    with pytest.raises(RuntimeError, match="current estimator format"):
        sl.Estimator(model, "nn", params).fit(L=100, cache=tmp_path)
    assert sl.Estimator.load(path, device="cpu").n_train_ == 100


def test_refine_warm_start_option(model):
    est = sl.Estimator(model, "nn", {"epochs": 20, "width": 32}).fit(L=2000)
    data = model.sample_data(seed=5)
    warm = est.refine(data, rounds=3, box="rmse", L=1000).rounds
    assert warm.loc[warm["round"] == 1, "warm"].eq(False).all()
    assert warm.loc[warm["round"] > 1, "warm"].all()
    cold = est.refine(data, rounds=2, box="rmse", L=1000, warm_start=False).rounds
    assert not cold["warm"].any()


def test_parallel_refinement_matches_serial(model):
    est = sl.Estimator(model, "nn", {"epochs": 20, "width": 32}).fit(L=2000)
    options = {"rounds": 2, "box": "rmse", "L": 800}
    serial = sl.evaluate(est, n=10, refine=options, n_refine=3, n_jobs=1).refinement
    parallel = sl.evaluate(est, n=10, refine=options, n_refine=3, n_jobs=2).refinement
    keys = ["dataset", "round", "parameter"]
    assert np.allclose(serial.sort_values(keys)["estimate"], parallel.sort_values(keys)["estimate"], atol=1e-6)


def test_sobol_design(model):
    u = unit_draws(1000, 2, seed=3, design="sobol")
    assert u.shape == (1000, 2) and (u >= 0).all() and (u < 1).all()
    assert np.allclose(u, unit_draws(1000, 2, seed=3, design="sobol"))
    # more even than independent draws: every cell of a 10 x 10 grid gets close to 10 points
    counts = np.histogram2d(u[:, 0], u[:, 1], bins=10, range=[[0, 1], [0, 1]])[0]
    random = np.histogram2d(*unit_draws(1000, 2, seed=3).T, bins=10, range=[[0, 1], [0, 1]])[0]
    assert counts.std() < random.std()
    theta = model.sample_prior(500, seed=1, design="sobol")
    assert ((theta >= model.lower) & (theta <= model.upper)).all()
    est = sl.Estimator(model, "ridge", design="sobol").fit(L=1000)
    assert est.n_train_ == 1000
    with pytest.raises(ValueError, match="design"):
        unit_draws(10, 2, design="grid")


def test_compile_options_fall_back_or_match(model):
    X = model.simulate_moments(100, seed=5, n_jobs=1).moments
    plain = sl.Estimator(model, "nn", {"epochs": 10, "width": 32}).fit(L=1000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        compiled = sl.Estimator(model, "nn", {"epochs": 10, "width": 32, "compile": True}).fit(L=1000)
    assert np.allclose(plain.predict(X), compiled.predict(X), atol=1e-4)
    pickle.loads(pickle.dumps(compiled.learner_))          # compiled runners are not pickled

    reference = model.simulate_moments(64, seed=2, n_jobs=1).moments
    model.compile = True
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            again = model.simulate_moments(64, seed=2, n_jobs=1).moments
    finally:
        model.compile = False
    assert np.allclose(reference, again, atol=1e-5)


def test_amp_is_ignored_on_cpu(model):
    X = model.simulate_moments(100, seed=5, n_jobs=1).moments
    plain = sl.Estimator(model, "nn", {"epochs": 10, "width": 32}).fit(L=1000)
    amp = sl.Estimator(model, "nn", {"epochs": 10, "width": 32, "amp": True}).fit(L=1000)
    assert np.allclose(plain.predict(X), amp.predict(X), atol=1e-6)


def test_compiled_simulator_cache_does_not_keep_model_alive(model, monkeypatch):
    compiled = []

    def fake_compile(function, **kwargs):
        compiled.append(function)
        return function

    monkeypatch.setattr(torch, "compile", fake_compile)
    temporary = type(model)(device="cpu", compile=True)
    temporary.sample_data(seed=1)
    temporary.sample_data(seed=2)
    assert len(compiled) == 1
    model_ref = weakref.ref(temporary)
    del temporary
    assert model_ref() is None


def test_monte_carlo_metric_helpers(model):
    rng = np.random.default_rng(0)
    n = 20_000
    theta = np.tile([0.0, 1.0], (n, 1))
    point = theta + rng.normal(size=(n, 2)) * [1.0, 0.5]
    nan = np.full((n, 2), np.nan)
    m = _metrics({"estimator": "x"}, model, theta, point, nan, nan, nan, False, np.array([np.nan, np.nan]))
    rows = m.set_index("parameter")
    # delta method: SE(RMSE) ≈ sd / √(2n) for normal errors
    assert np.allclose(rows.loc[["mu", "sigma"], "rmse_se"], np.array([1.0, 0.5]) / np.sqrt(2 * n), rtol=0.05)
    rmse = rows.loc[["mu", "sigma"], "rmse"].to_numpy()
    assert np.isclose(rows.loc["average", "euclidean_rmse"], np.sqrt((rmse ** 2).sum()))
    assert rows.loc[["mu", "sigma"], "euclidean_rmse"].isna().all()
