"""Random numbers, moments, models and simulation of training pairs."""

import numpy as np
import pytest
import torch

import simlearn as sl
from simlearn.moments import MomentBuilder


def test_rng_is_reproducible_and_has_correct_moments():
    a, b = sl.RNG(3).normal(4, 5), sl.RNG(3).normal((4, 5))
    assert torch.equal(a, b) and a.shape == (4, 5)
    g = sl.RNG(0).gumbel(200_000)
    assert abs(g.mean().item() - 0.5772) < 0.01 and abs(g.var().item() - np.pi ** 2 / 6) < 0.03
    assert sl.RNG(0).integers(3, 1000).unique().tolist() == [0, 1, 2]


def test_moment_builder_names_values_and_shared_covariates():
    y = torch.arange(12.0).reshape(2, 6)
    x = torch.arange(6.0)                      # shared covariate, no batch dimension
    matrix, names = MomentBuilder(2).mean(y, "y").var(y, "y").cov(y, x, "yx").shares(y > 5, [True], "hi").build()
    assert names == ["mean_y", "var_y", "cov_yx", "share_hi_True"]
    assert torch.allclose(matrix[:, 0], torch.tensor([2.5, 8.5]))
    assert torch.allclose(matrix[:, 2], matrix[:, 1])  # y = x + const within each dataset
    with pytest.raises(ValueError, match="Duplicate"):
        MomentBuilder(2).mean(y, "y").mean(y, "y")


def test_simulation_is_reproducible_and_parallel_matches_serial(model):
    a = model.simulate_moments(500, seed=4, chunk=128)
    b = model.simulate_moments(500, seed=4, chunk=128)
    c = model.simulate_moments(500, seed=4, chunk=128, n_jobs=2)
    d = model.simulate_moments(500, seed=4, chunk=128, n_jobs="auto")
    assert all(np.array_equal(a.moments, x.moments) for x in (b, c, d))
    assert a.moment_names == ["mean_y", "var_y"] and a.theta.shape == (500, 2)
    assert np.all((a.theta >= model.lower) & (a.theta <= model.upper))
    assert not np.array_equal(a.moments, model.simulate_moments(500, seed=5, chunk=128).moments)


def test_sample_data_and_moment_matrix(model):
    one = model.sample_data(seed=2)
    assert one["y"].shape == (100,)                       # like real data: no batch dimension
    many = model.sample_data(seed=2, n_datasets=3)
    assert many["y"].shape == (3, 100)
    m, names = model.moment_matrix(one)
    assert m.shape == (1, 2) and names == ["mean_y", "var_y"]
    assert model.moment_matrix(many, batched=True)[0].shape == (3, 2)


def test_unit_box_round_trip(model):
    theta = model.sample_prior(10)
    assert np.allclose(model.from_unit(model.to_unit(theta)), theta)
    assert np.allclose(model.theta(), [0.3, 1.2]) and np.allclose(model.theta({"mu": 0, "sigma": 1}), [0, 1])


def test_non_vectorized_and_auto_moment_models():
    class Loop(sl.Model):
        params = {"p": (0.1, 0.9)}
        vectorized = False
        moments = "auto"

        def simulate(self, theta, rng):          # one parameter vector at a time
            return {"y": (rng.uniform(50) < theta[0]).float()}

    sims = Loop(device="cpu").simulate_moments(200)
    assert sims.moment_names == ["mean_y", "var_y"]
    assert np.corrcoef(sims.theta[:, 0], sims.moments[:, 0])[0, 1] > 0.9


def test_tensor_returning_moments():
    class Raw(sl.Model):
        params = {"m": (0, 1)}

        def simulate(self, theta, rng):
            return {"y": theta + rng.normal(len(theta), 20)}

        def moments(self, data):
            return torch.stack([data["y"].mean(1), data["y"].median(1).values], 1)

    assert Raw(device="cpu").simulate_moments(10).moment_names == ["m_0", "m_1"]


def test_simulations_slicing_cache_and_save(model, tmp_path):
    sims = model.simulate_moments(100, cache=tmp_path)
    again = model.simulate_moments(100, cache=tmp_path)
    assert np.array_equal(sims.moments, again.moments) and len(list(tmp_path.iterdir())) == 1
    assert len(sims[:40]) == 40 and sims[:40].seconds <= sims.seconds
    sims.save(tmp_path / "s.npz")
    loaded = sl.Simulations.load(tmp_path / "s.npz")
    assert loaded.moment_names == sims.moment_names and np.array_equal(loaded.theta, sims.theta)
    assert list(sims.to_frame().columns) == ["mu", "sigma", "mean_y", "var_y"]


@pytest.mark.parametrize("name", ["Linear", "Probit", "Tobit", "AR1", "MixedLogit", "GAndK"])
def test_builtin_models_simulate(name):
    import simlearn.models as models

    model = getattr(models, name)(device="cpu")
    sims = model.simulate_moments(64)
    assert np.isfinite(sims.moments).all() and sims.moments.shape[0] == 64
    assert model.sample_data(seed=1) is not None


@pytest.mark.parametrize("name, tol", [("Linear", 0.15), ("Probit", 0.3), ("Tobit", 0.2), ("AR1", 0.15)])
def test_builtin_benchmarks_recover_truth(name, tol):
    import simlearn.models as models

    model = getattr(models, name)(device="cpu")
    estimates = np.asarray(model.benchmark(model.sample_data(seed=3, n_datasets=20)))
    assert np.allclose(estimates.mean(0), model.theta(), atol=tol)


def test_auto_parallel_switches_on_for_slow_work_and_keeps_results(model, monkeypatch):
    from simlearn import backend
    serial = model.simulate_moments(400, seed=2, chunk=100, n_jobs=1)
    monkeypatch.setattr(backend, "PARALLEL_AFTER", 0.0)  # treat everything as slow
    calls = []
    real = backend.Parallel
    monkeypatch.setattr(backend, "Parallel", lambda *a, **k: calls.append(k) or real(*a, **k))
    auto = model.simulate_moments(400, seed=2, chunk=100, n_jobs="auto")
    assert calls and calls[0]["n_jobs"] == 3  # first chunk timed serially, 3 left for the workers
    assert np.array_equal(serial.moments, auto.moments)


def test_auto_chunk_depends_on_simulator(model):
    from simlearn.model import resolve_chunk
    assert resolve_chunk(model, "auto") == 4096 and resolve_chunk(model, 100) == 100
    model.vectorized = False
    assert resolve_chunk(model, "auto") == 256
