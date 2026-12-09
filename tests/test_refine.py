"""Local refinement and its evaluation."""

import numpy as np
import pytest

import simlearn as sl
from simlearn.refine import box_around


@pytest.fixture
def est(model):
    return sl.Estimator(model, "nn", {"epochs": 30, "width": 32}).fit(L=2000)


def test_refinement_rounds_shrink_the_box_around_the_estimate(model, est):
    result = est.refine(model.sample_data(seed=5), rounds=3, L=1500)
    rounds = result.rounds
    assert sorted(rounds["round"].unique()) == [1, 2, 3]
    first = rounds[rounds["round"] == 1].set_index("parameter")
    assert np.allclose(first["lower"], model.lower) and np.allclose(first["upper"], model.upper)
    for r in (2, 3):
        box = rounds[rounds["round"] == r].set_index("parameter")
        assert ((box["upper"] - box["lower"]) < 0.8 * model.width).all()              # a much smaller box
        assert ((box["lower"] <= box["estimate"]) & (box["estimate"] <= box["upper"])).all()
        assert (box["seconds"] > 0).all()
    assert list(result.table().columns) == ["round 1", "round 2", "round 3", "lower", "upper"]
    assert np.allclose(result.estimate, rounds[rounds["round"] == 3]["estimate"])
    assert result.estimator.n_train_ == 1500


def test_box_rules(model, est):
    point = est.estimate(model.sample_data(seed=5)).to_numpy()
    lo, hi = box_around(est, point, "rmse", width=4)
    assert np.allclose(hi - lo, np.minimum(8 * est.val_rmse_, hi - lo))                # ± 4 RMSE (clipped)
    lo_b, hi_b = box_around(est, point, "bootstrap", B=100)
    assert np.all(lo_b < point) and np.all(point < hi_b) and np.all(hi_b - lo_b < model.width)
    with pytest.raises(ValueError, match="box must be"):
        box_around(est, point, "nope")


def test_evaluate_reports_refinement_and_box_coverage(model, est, tmp_path):
    report = sl.evaluate(est, n=40, truth=model.truth, refine={"L": 1000}, n_refine=3)
    table = report.refinement_table()
    assert list(table.index.get_level_values("round")) == [1, 2]
    assert (table["datasets"] == 3).all() and table.loc[("nn", 1), "box_coverage"] == 1.0
    assert set(report.refinement.columns) >= {"dataset", "round", "parameter", "estimate", "truth", "inside"}
    sl.plots.refinement(report)
    loaded = sl.Report.load(report.save(tmp_path))
    assert loaded.refinement_table().shape == table.shape
