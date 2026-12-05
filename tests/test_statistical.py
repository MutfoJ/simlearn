"""Statistical validation (slow): does the method deliver what the theory promises?

Run with ``pytest -m slow``.
"""

import pytest

import simlearn as sl
from simlearn.models import AR1, Linear

pytestmark = pytest.mark.slow


def test_learners_approach_ols_on_the_linear_model():
    # Moments are sufficient, so a well-trained learner should be nearly as accurate as OLS.
    model = Linear(n=100, n_features=1, device="cpu")
    sims = model.simulate_moments(20_000, seed=1)
    # Bounds hold across evaluation seeds: nn 1.02-1.04; polynomial ridge 1.14-1.26 (it learns sigma poorly).
    for learner, bound in (("nn", 1.10), ("ridge", 1.35)):
        est = sl.Estimator(model, learner).fit(sims=sims)
        report = sl.evaluate(est, n=300, truth=model.truth, benchmark="model")
        assert report.table()["rmse_ratio"].iloc[0] < bound, learner


@pytest.mark.parametrize("learner", ["ridge", "knn"])
def test_learned_posterior_intervals_have_close_to_nominal_coverage(learner):
    # Averaged over the prior (a test set), posterior intervals are calibrated by construction.
    model = Linear(n=100, n_features=1, device="cpu")
    est = sl.Estimator(model, learner).fit(L=10_000)
    coverage = sl.evaluate(est, n=1000, se="posterior").table()["coverage"].iloc[0]
    assert 0.88 < coverage < 0.99


def test_redundant_moments_hurt_gmm_but_not_the_learner():
    # Wei & Jiang (2025), Table 2: GMM bias grows with redundant moments, the learned estimator's does not.
    variants = {s: AR1(moment_set=s, device="cpu") for s in (1, 6)}
    report = sl.compare(variants, ["nn"], L=[2000], n=300, truth={"beta": 0.6}, benchmark="model",
                        params={"nn": {"width": 32, "depth": 1}})
    m = report.metrics.query("parameter == 'beta'").set_index("model")
    gmm_rmse = m["benchmark_rmse"]
    assert gmm_rmse[6] > 1.3 * gmm_rmse[1]                 # GMM degrades
    assert m.loc[6, "rmse"] < 1.15 * m.loc[1, "rmse"]       # the learner does not
    assert m.loc[6, "rmse"] < gmm_rmse[6]
