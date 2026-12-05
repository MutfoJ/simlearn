"""Evaluate and compare estimators on fresh simulations.

* ``truth=None``: a *test set* of parameters drawn from the prior; measures how
  well the estimator recovers θ across the whole box (R², nRMSE).
* ``truth=...``: a *Monte Carlo* study at a fixed θ; measures bias, SD, RMSE and
  interval coverage like a classical simulation study.

Every estimator and the benchmark see exactly the same datasets.
"""

import json
from dataclasses import dataclass, field
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from .backend import Timer, derive_seed
from .benchmarks import resolve
from .estimator import Estimator
from .model import _simulate_chunks, resolve_chunk


@dataclass
class Report:
    """Results of :func:`evaluate` / :func:`compare`.

    * ``metrics``: one row per estimator × parameter (plus ``"average"``) with
      rmse, nrmse (RMSE / prior width), mae, bias, sd, r2, the benchmark's rmse,
      rmse_ratio (< 1 beats the benchmark) and, with standard errors,
      coverage and mean interval width;
    * ``predictions``: one row per estimator × dataset × parameter;
    * ``timings``: seconds per estimator for simulate / tune / train /
      uncertainty, per-dataset prediction and benchmark cost, and the number of
      datasets after which training pays off against the benchmark.
    """

    metrics: pd.DataFrame
    predictions: pd.DataFrame
    timings: pd.DataFrame
    config: dict = field(default_factory=dict)

    def table(self, parameter="average", columns=("nrmse", "rmse", "bias", "r2", "rmse_ratio", "coverage")):
        """Compact view of the metrics for one parameter (default: the average)."""
        rows = self.metrics[self.metrics["parameter"] == parameter].set_index("estimator")
        return rows[[c for c in columns if c in rows and rows[c].notna().any()]]

    @classmethod
    def concat(cls, reports, labels=None):
        """Stack several reports (e.g. one per model). ``labels`` are prefixed to the
        estimator names to keep them distinct (e.g. one label per SE method)."""
        reports, frames = list(reports), {"metrics": [], "predictions": [], "timings": []}
        for i, report in enumerate(reports):
            for name, store in frames.items():
                frame = getattr(report, name).copy()
                if labels is not None:
                    frame["estimator"] = f"{labels[i]} | " + frame["estimator"].astype(str)
                store.append(frame)
        return cls(*(pd.concat(store, ignore_index=True) for store in frames.values()),
                   {**reports[0].config, "kind": "combined"})

    def save(self, directory):
        """Write metrics, predictions and timings as CSV plus the configuration as JSON."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for name in ("metrics", "predictions", "timings"):
            getattr(self, name).to_csv(directory / f"{name}.csv", index=False)
        (directory / "config.json").write_text(json.dumps(self.config, indent=2, default=str))
        return directory

    def __repr__(self):
        return f"Report({self.config.get('kind', '')})\n{self.table().round(4).to_string()}"


def evaluate(estimators, n=500, *, truth=None, seed=0, benchmark=None, benchmark_options=None,
             se=None, level=0.95, B=100, simulator=None, n_jobs="auto", chunk="auto", info=None):
    """Evaluate one or several fitted estimators on ``n`` fresh datasets.

    Parameters
    ----------
    estimators : Estimator, list or {label: Estimator}
    truth : None, dict or array
        None draws θ from the prior (test set); otherwise a fixed truth (Monte Carlo).
    benchmark : None, "model", "smm", "prior" or function
        Classical estimator run on the same datasets (see :mod:`simlearn.benchmarks`).
    se : None, "posterior" or "bootstrap"
        Also compute standard errors and report interval coverage.
    simulator : Model
        Generate evaluation data with a different model (misspecification checks).
    n_jobs : "auto" or int
        CPU processes for simulation and benchmark; ``"auto"`` goes parallel only
        when the work is slow (e.g. a per-dataset MLE or SMM benchmark).
    """
    ests = _as_dict(estimators)
    first = next(iter(ests.values()))
    simulator = simulator or first.model
    for est in ests.values():
        est._check_fitted()
        if est.model.param_names != simulator.param_names:
            raise ValueError("All estimators and the simulator must share the same parameters")
    theta = (simulator.sample_prior(n, derive_seed(seed, 90)) if truth is None
             else np.tile(simulator.theta(truth), (n, 1)))

    # Simulate the evaluation data once; compute every distinct moment set from it.
    models = list({id(e.model): e.model for e in ests.values()}.values())
    bench = resolve(benchmark, **(benchmark_options or {}))
    if chunk == "auto":  # with a benchmark: 32 small chunks spread its work over the workers
        chunk = ceil(n / 32) if bench else resolve_chunk(simulator, "auto")
    run_simulator, run_models = simulator, models
    if bench is not None and simulator.device.type == "cuda":
        # Benchmarks (per-dataset MLE, SMM) are long chains of small steps: faster on CPU copies
        # of the models, spread over the cores, than one after another on the GPU. The evaluation
        # datasets are few, so simulating them on the CPU is cheap; the estimators still use the GPU.
        run_simulator, run_models = simulator.to("cpu"), [m.to("cpu") for m in models]
    outputs = _simulate_chunks(run_simulator, theta, derive_seed(seed, 91), chunk, n_jobs, run_models, bench)
    moments, reference, bench_seconds = {}, {}, {}
    for i, m in enumerate(models):
        moments[id(m)] = np.concatenate([out[0][i] for out in outputs])
        reference[id(m)] = np.concatenate([out[2][i] for out in outputs]) if bench else np.full(theta.shape, np.nan)
        bench_seconds[id(m)] = sum(out[3][i] for out in outputs) if bench else np.nan  # single-core cost

    z = norm.ppf(0.5 + level / 2)
    metrics, predictions, timings = [], [], []
    for label, est in ests.items():
        with Timer(est.device) as t:
            X = est._X(moments[id(est.model)])
            point = est.model.from_unit(est._unit(X))
        predict_seconds = t.seconds
        sd = np.full(point.shape, np.nan)
        if se == "posterior":
            sd = est.posterior_sd(X)
            lo, hi = point - z * sd, point + z * sd
        elif se == "bootstrap":
            draws = est._bootstrap_points(point, B, derive_seed(seed, 92), n_jobs)
            sd = draws.std(1, ddof=1)
            q_lo, q_hi = np.quantile(draws, [0.5 - level / 2, 0.5 + level / 2], axis=1)
            lo, hi = 2 * point - q_hi, 2 * point - q_lo
        elif se is not None:
            raise ValueError("se must be None, 'posterior' or 'bootstrap'")
        else:
            lo = hi = np.full(point.shape, np.nan)
        tags = {"estimator": label, **_info(est, (info or {}).get(label))}
        ref = reference[id(est.model)]
        metrics.append(_metrics(tags, simulator, theta, point, ref, lo, hi, truth is None))
        predictions.append(_predictions(tags, simulator, theta, point, ref, sd, lo, hi))
        timings.append(_timings(tags, est, predict_seconds, bench_seconds[id(est.model)], n))

    config = {"kind": "test set" if truth is None else "monte carlo", "n": n, "seed": seed,
              "truth": None if truth is None else simulator.theta(truth).tolist(),
              "benchmark": str(benchmark), "se": se, "level": level, "simulator": type(simulator).__name__}
    return Report(pd.concat(metrics, ignore_index=True), pd.concat(predictions, ignore_index=True),
                  pd.DataFrame(timings), config)


def compare(model, learners=("nn", "rf", "xgb", "ridge"), L=(1000, 5000), *, n=500, truth=None,
            benchmark=None, benchmark_options=None, params=None, tune=None, se=None, seed=0,
            n_jobs="auto", chunk="auto", device="auto"):
    """Train every learner at every budget ``L`` on shared simulations and evaluate
    them all on the same test datasets.

    ``model`` may be a dict ``{label: Model}`` of moment-set variants of one
    simulator: with a common seed they see identical simulated data, so the
    comparison isolates the effect of the moments. ``params`` maps learner names to
    hyperparameter overrides.
    """
    variants = model if isinstance(model, dict) else {type(model).__name__: model}
    budgets = sorted(set(np.atleast_1d(L).tolist()))
    ests, info = {}, {}
    for vlabel, variant in variants.items():
        sims = variant.simulate_moments(budgets[-1], seed, chunk=chunk, n_jobs=n_jobs)
        for learner in learners:
            name = learner if isinstance(learner, str) else type(learner).__name__
            for budget in budgets:
                label = " | ".join([name] + [str(vlabel)] * (len(variants) > 1) + [f"L={budget}"] * (len(budgets) > 1))
                ests[label] = Estimator(variant, learner, (params or {}).get(name), tune=tune,
                                        seed=seed, device=device).fit(sims=sims[:budget])
                info[label] = {"model": vlabel, "learner": name, "L": budget}
    report = evaluate(ests, n, truth=truth, seed=seed + 1, benchmark=benchmark,
                      benchmark_options=benchmark_options, se=se, simulator=next(iter(variants.values())),
                      n_jobs=n_jobs, info=info)
    report.config.update(kind="comparison", learners=[str(x) for x in learners], L=budgets,
                         models=list(variants))
    return report


def permutation_importance(est, n=1000, seed=0, repeats=3, groups=None, by_parameter=False):
    """Increase in unit-scale MSE when a moment is randomly permuted across
    simulated datasets: which moments does the learner actually use?

    ``groups={"durations": ["found_job_by", "mean_duration"], ...}`` permutes the
    moments whose names start with any listed prefix together (one row per group),
    so that near-duplicate moments do not hide each other's importance. Moments in
    no group keep their own row. ``by_parameter=True`` adds one column per parameter
    next to the average ``mse_increase``."""
    sims = est.model.simulate_moments(n, derive_seed(seed, 93))
    X, Y = est._X(sims.moments), est.model.to_unit(sims.theta)
    names, params = est.moment_names_, est.model.param_names
    blocks = {}
    for label, prefixes in (groups or {}).items():
        prefixes = [prefixes] if isinstance(prefixes, str) else prefixes
        blocks[label] = [j for j, m in enumerate(names) if m.startswith(tuple(prefixes))]
        if not blocks[label]:
            raise ValueError(f"Group {label!r} matches no moment; moments: {names}")
    grouped = {j for cols in blocks.values() for j in cols}
    blocks.update({m: [j] for j, m in enumerate(names) if j not in grouped})

    base = ((est._unit(X) - Y) ** 2).mean(0)
    rng, rows = np.random.default_rng(seed), []
    for label, cols in blocks.items():
        increase = 0
        for _ in range(repeats):
            Xp = X.copy()
            Xp[:, cols] = X[rng.permutation(len(X))][:, cols]  # one shuffle for the whole group
            increase = increase + (((est._unit(Xp) - Y) ** 2).mean(0) - base) / repeats
        rows.append({"moment": label, **(dict(zip(params, increase, strict=True)) if by_parameter else {}),
                     "mse_increase": increase.mean()})
    return pd.DataFrame(rows).sort_values("mse_increase", ascending=False, ignore_index=True)


# -- helpers ---------------------------------------------------------------------------
def _as_dict(estimators):
    if isinstance(estimators, Estimator):
        estimators = [estimators]
    if isinstance(estimators, dict):
        return estimators
    labels = [e.learner if isinstance(e.learner, str) else type(e.learner).__name__ for e in estimators]
    if len(set(labels)) < len(labels):
        labels = [f"{label} #{i}" for i, label in enumerate(labels)]
    return dict(zip(labels, estimators, strict=True))


def _info(est, extra):
    name = est.learner if isinstance(est.learner, str) else type(est.learner).__name__
    return {"model": type(est.model).__name__, "learner": name, "L": est.n_train_, **(extra or {})}


def _metrics(tags, model, theta, point, reference, lo, hi, test_set):
    err, width = point - theta, model.width
    rows = {
        "rmse": np.sqrt((err ** 2).mean(0)), "mae": np.abs(err).mean(0), "bias": err.mean(0),
        "sd": point.std(0, ddof=1),
        "r2": 1 - (err ** 2).mean(0) / ((theta - (model.lower + model.upper) / 2) ** 2).mean(0)
        if test_set else np.full(len(width), np.nan),
        "benchmark_rmse": np.sqrt(((reference - theta) ** 2).mean(0)),
        "coverage": ((lo <= theta) & (theta <= hi)).mean(0) if np.isfinite(lo).all() else np.full(len(width), np.nan),
        "width": (hi - lo).mean(0),
    }
    rows["nrmse"] = rows["rmse"] / width
    rows["rmse_ratio"] = rows["rmse"] / rows["benchmark_rmse"]
    frame = pd.DataFrame(rows, index=model.param_names)
    frame.loc["average"] = frame.mean()
    frame = frame.rename_axis("parameter").reset_index()
    order = ["parameter", "nrmse", "rmse", "mae", "bias", "sd", "r2", "benchmark_rmse", "rmse_ratio",
             "coverage", "width"]
    return pd.concat([pd.DataFrame([tags] * len(frame)), frame[order]], axis=1)


def _predictions(tags, model, theta, point, reference, sd, lo, hi):
    n, p = theta.shape
    frame = pd.DataFrame({"dataset": np.repeat(np.arange(n), p), "parameter": np.tile(model.param_names, n),
                          "truth": theta.ravel(), "estimate": point.ravel(), "benchmark": reference.ravel(),
                          "se": sd.ravel(), "ci_lo": lo.ravel(), "ci_hi": hi.ravel()})
    return pd.concat([pd.DataFrame([tags] * len(frame)), frame], axis=1)


def _timings(tags, est, predict_seconds, bench_seconds, n):
    t = {**tags, **{k: est.timings.get(k, 0.0) for k in ("simulate", "tune", "train", "uncertainty")}}
    t["predict_per_dataset"] = predict_seconds / n
    t["benchmark_per_dataset"] = bench_seconds / n
    setup = t["simulate"] + t["tune"] + t["train"]
    saving = t["benchmark_per_dataset"] - t["predict_per_dataset"]
    # Number of datasets to estimate before the one-off training cost is recovered.
    t["break_even_datasets"] = ceil(setup / saving) if saving > 0 else np.nan
    return t
