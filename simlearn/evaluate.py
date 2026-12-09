"""Evaluate and compare estimators on fresh simulations.

* ``truth=None``: a *test set* of parameters drawn from the prior; measures how
  well the estimator recovers θ across the whole box (R², nRMSE).
* ``truth=...``: a *Monte Carlo* study at a fixed θ; measures bias, SD, RMSE and
  interval coverage like a classical simulation study.

Every estimator and the benchmark see exactly the same datasets.
"""

import copy
import json
from dataclasses import dataclass, field
from functools import partial
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from .backend import Timer, derive_seed, pmap
from .benchmarks import resolve
from .estimator import Estimator
from .learners import uses_units
from .model import _simulate_chunks, resolve_chunk


@dataclass
class Report:
    """Results of :func:`evaluate` / :func:`compare`.

    * ``metrics``: one row per estimator × parameter (plus ``"average"``) with
      nrmse (RMSE / prior width), rmse and its Monte Carlo standard error
      ``rmse_se``, mae, bias (± ``bias_se``), sd, r2, the benchmark's rmse,
      rmse_ratio (< 1 beats the benchmark), the learner's validation RMSE
      ``val_rmse`` and ``rmse_vs_val`` (the error here ÷ its average error over
      the prior box: > 1 means this truth is harder than average), and, with
      standard errors, coverage (± ``coverage_se``) and mean interval width. The
      ``"average"`` row also has ``euclidean_rmse`` = √(Σ rmse²);
    * ``predictions``: one row per estimator × dataset × parameter;
    * ``timings``: seconds per estimator for simulate / tune / train /
      uncertainty, per-dataset prediction and benchmark cost, and the number of
      datasets after which training pays off against the benchmark;
    * ``refinement`` (with ``evaluate(refine=...)``): one row per estimator ×
      dataset × round × parameter: estimate, truth, box and whether the box
      contains the truth. :meth:`refinement_table` summarizes it.
    """

    metrics: pd.DataFrame
    predictions: pd.DataFrame
    timings: pd.DataFrame
    config: dict = field(default_factory=dict)
    refinement: pd.DataFrame | None = None

    def table(self, parameter="average", columns=("nrmse", "rmse", "bias", "r2", "rmse_ratio", "coverage")):
        """Compact view of the metrics for one parameter (default: the average)."""
        rows = self.metrics[self.metrics["parameter"] == parameter].set_index("estimator")
        return rows[[c for c in columns if c in rows and rows[c].notna().any()]]

    def refinement_table(self):
        """Per estimator and round: the average nRMSE over the refined datasets, the
        share of datasets whose box contained the whole truth, and seconds per dataset."""
        if self.refinement is None:
            raise ValueError("No refinement in this report: evaluate(..., refine=True)")
        r = self.refinement.assign(sq=lambda d: (d["estimate"] - d["truth"]) ** 2)
        per = r.groupby(["estimator", "round", "parameter"], sort=False).agg(
            mse=("sq", "mean"), width=("prior_width", "first")).reset_index()
        per["nrmse"] = np.sqrt(per["mse"]) / per["width"]
        out = per.groupby(["estimator", "round"], sort=False)["nrmse"].mean().to_frame()
        datasets = r.groupby(["estimator", "round", "dataset"], sort=False).agg(
            inside=("inside", "all"), seconds=("seconds", "first"))
        out["box_coverage"] = datasets.groupby(["estimator", "round"], sort=False)["inside"].mean()
        out["seconds"] = datasets.groupby(["estimator", "round"], sort=False)["seconds"].mean()
        out["datasets"] = datasets.groupby(["estimator", "round"], sort=False).size()
        return out

    @classmethod
    def concat(cls, reports, labels=None):
        """Stack several reports (e.g. one per model). ``labels`` are prefixed to the
        estimator names to keep them distinct (e.g. one label per SE method)."""
        reports, frames = list(reports), {"metrics": [], "predictions": [], "timings": [], "refinement": []}
        for i, report in enumerate(reports):
            for name, store in frames.items():
                frame = getattr(report, name)
                if frame is None:
                    continue
                frame = frame.copy()
                if labels is not None:
                    frame["estimator"] = f"{labels[i]} | " + frame["estimator"].astype(str)
                store.append(frame)
        stacked = {name: pd.concat(store, ignore_index=True) if store else None for name, store in frames.items()}
        return cls(stacked["metrics"], stacked["predictions"], stacked["timings"],
                   {**reports[0].config, "kind": "combined"}, stacked["refinement"])

    def save(self, directory):
        """Write metrics, predictions, timings (and refinement) as CSV plus the configuration as JSON."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for name in ("metrics", "predictions", "timings", "refinement"):
            if getattr(self, name) is not None:
                getattr(self, name).to_csv(directory / f"{name}.csv", index=False)
        (directory / "config.json").write_text(json.dumps(self.config, indent=2, default=str))
        return directory

    @classmethod
    def load(cls, directory):
        """Read a report written by :meth:`save`."""
        directory = Path(directory)
        frames = {name: pd.read_csv(directory / f"{name}.csv") if (directory / f"{name}.csv").exists() else None
                  for name in ("metrics", "predictions", "timings", "refinement")}
        config = json.loads((directory / "config.json").read_text())
        return cls(frames["metrics"], frames["predictions"], frames["timings"], config, frames["refinement"])

    def __repr__(self):
        return f"Report({self.config.get('kind', '')})\n{self.table().round(4).to_string()}"


def evaluate(estimators, n=500, *, truth=None, seed=0, benchmark=None, benchmark_options=None,
             se=None, level=0.95, B=100, simulator=None, refine=None, n_refine=10, n_jobs="auto", chunk="auto",
             info=None):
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
    refine : None, True or dict
        Also refine the first ``n_refine`` datasets, each on its own box (see
        :func:`simlearn.refine`; a dict passes options, e.g. ``{"rounds": 3,
        "box": "rmse"}``). Results in ``report.refinement`` and
        ``report.refinement_table()``. Each refined dataset costs a training; on a
        CPU the datasets are refined in parallel processes (see ``n_jobs``), so
        their ``seconds`` are measured under that load.
    n_jobs : "auto" or int
        CPU processes for simulation, benchmark and refinement; ``"auto"`` goes
        parallel only when the work is slow (e.g. a per-dataset MLE or SMM
        benchmark, or several refinements); ``1`` keeps everything serial.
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
    need_units = any(e.uses_units for e in ests.values())
    outputs = _simulate_chunks(run_simulator, theta, derive_seed(seed, 91), chunk, n_jobs, run_models, bench,
                               units=need_units)
    moments, reference, bench_seconds = {}, {}, {}
    for i, m in enumerate(models):
        moments[id(m)] = np.concatenate([out[0][i] for out in outputs])
        reference[id(m)] = np.concatenate([out[2][i] for out in outputs]) if bench else np.full(theta.shape, np.nan)
        bench_seconds[id(m)] = sum(out[3][i] for out in outputs) if bench else np.nan  # single-core cost
    units = np.concatenate([out[4] for out in outputs]) if need_units else None

    z = norm.ppf(0.5 + level / 2)
    metrics, predictions, timings, refined = [], [], [], []
    for label, est in ests.items():
        inputs = units if est.uses_units else moments[id(est.model)]
        with Timer(est.device) as t:
            X = est._X(inputs)
            point = est._point(X)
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
        val_rmse = np.asarray(getattr(est, "val_rmse_", np.full(theta.shape[1], np.nan)), dtype=float)
        metrics.append(_metrics(tags, simulator, theta, point, ref, lo, hi, truth is None, val_rmse))
        predictions.append(_predictions(tags, simulator, theta, point, ref, sd, lo, hi))
        timings.append(_timings(tags, est, predict_seconds, bench_seconds[id(est.model)], n))
        if refine and n_refine > 0:
            refined.append(_refinements(tags, est, inputs, theta, simulator, min(n_refine, n),
                                        {} if refine is True else dict(refine), derive_seed(seed, 94), n_jobs))

    config = {"kind": "test set" if truth is None else "monte carlo", "n": n, "seed": seed,
              "truth": None if truth is None else simulator.theta(truth).tolist(),
              "benchmark": str(benchmark), "se": se, "level": level, "simulator": type(simulator).__name__,
              "refine": None if not refine else ({} if refine is True else dict(refine)),
              "n_refine": min(n_refine, n) if refine else 0}
    return Report(pd.concat(metrics, ignore_index=True), pd.concat(predictions, ignore_index=True),
                  pd.DataFrame(timings), config, pd.concat(refined, ignore_index=True) if refined else None)


def _refinements(tags, est, inputs, theta, model, n_refine, options, seed, n_jobs="auto"):
    """Refine each of the first ``n_refine`` datasets on its own box; one row per
    dataset × round × parameter. The refinements are independent: on a CPU they run
    in parallel processes (:func:`~simlearn.backend.pmap`), on a GPU one after another."""
    light = copy.copy(est)
    light._train_data, light._variance = None, None   # workers do not need the training data
    jobs = n_jobs if est.device.type == est.model.device.type == "cpu" else 1
    options.setdefault("n_jobs", n_jobs)
    work = partial(_refine_one, light, options=options)
    results = pmap(work, [(inputs[i:i + 1], derive_seed(seed, i)) for i in range(n_refine)], jobs)
    frames = []
    for i, result in enumerate(results):
        rows = result.copy()
        truth = dict(zip(model.param_names, theta[i], strict=True))
        rows["truth"] = rows["parameter"].map(truth)
        rows["inside"] = (rows["lower"] <= rows["truth"]) & (rows["truth"] <= rows["upper"])
        rows["prior_width"] = rows["parameter"].map(dict(zip(model.param_names, model.width, strict=True)))
        rows.insert(0, "dataset", i)
        frames.append(rows)
    out = pd.concat(frames, ignore_index=True)
    return pd.concat([pd.DataFrame([tags] * len(out)), out], axis=1)


def _refine_one(est, item, options):
    """One dataset's refinement rounds (a worker task: returns only the table)."""
    from .refine import refine
    inputs, seed = item
    return refine(est, inputs, seed=seed, **options).rounds


def compare(model, learners=("nn", "rf", "xgb", "ridge"), L=(1000, 5000), *, n=500, truth=None,
            benchmark=None, benchmark_options=None, params=None, tune=None, se=None, refine=None, n_refine=10,
            seed=0, n_jobs="auto", chunk="auto", device="auto", design="random"):
    """Train every learner at every budget ``L`` on shared simulations and evaluate
    them all on the same test datasets.

    ``model`` may be a dict ``{label: Model}`` of moment-set variants of one
    simulator: with a common seed they see identical simulated data, so the
    comparison isolates the effect of the moments. ``params`` maps learner names to
    hyperparameter overrides. ``design="sobol"`` draws the training θ as a
    scrambled Sobol sequence (see :meth:`Model.sample_prior`).
    """
    variants = model if isinstance(model, dict) else {type(model).__name__: model}
    budgets = sorted(set(np.atleast_1d(L).tolist()))
    ests, info = {}, {}
    units = any(uses_units(learner) for learner in learners)
    for vlabel, variant in variants.items():
        sims = variant.simulate_moments(budgets[-1], seed, chunk=chunk, n_jobs=n_jobs, units=units, design=design)
        for learner in learners:
            name = learner if isinstance(learner, str) else type(learner).__name__
            for budget in budgets:
                label = " | ".join([name] + [str(vlabel)] * (len(variants) > 1) + [f"L={budget}"] * (len(budgets) > 1))
                ests[label] = Estimator(variant, learner, (params or {}).get(name), tune=tune,
                                        seed=seed, device=device, design=design).fit(sims=sims[:budget])
                info[label] = {"model": vlabel, "learner": name, "L": budget}
    report = evaluate(ests, n, truth=truth, seed=seed + 1, benchmark=benchmark,
                      benchmark_options=benchmark_options, se=se, simulator=next(iter(variants.values())),
                      refine=refine, n_refine=n_refine, n_jobs=n_jobs, info=info)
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
    if est.uses_units:
        raise ValueError("permutation_importance permutes moments; the set network learns its own")
    sims = est.model.simulate_moments(n, derive_seed(seed, 93))
    X, Y = est._X(sims.moments), est._to_unit(sims.theta)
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


def _metrics(tags, model, theta, point, reference, lo, hi, test_set, val_rmse):
    err, width, n = point - theta, model.width, len(theta)
    sq = err ** 2
    rmse = np.sqrt(sq.mean(0))
    nan = np.full(len(width), np.nan)
    covered = ((lo <= theta) & (theta <= hi)).mean(0) if np.isfinite(lo).all() else nan
    rows = {
        "rmse": rmse,
        # Monte Carlo standard errors: how precisely n datasets pin each metric down (delta method for the RMSE).
        "rmse_se": sq.std(0, ddof=1) / np.sqrt(n) / (2 * np.maximum(rmse, 1e-300)) if n > 1 else nan,
        "mae": np.abs(err).mean(0), "bias": err.mean(0),
        "bias_se": err.std(0, ddof=1) / np.sqrt(n) if n > 1 else nan,
        "sd": point.std(0, ddof=1) if n > 1 else nan,
        "r2": 1 - sq.mean(0) / ((theta - (model.lower + model.upper) / 2) ** 2).mean(0) if test_set else nan,
        "benchmark_rmse": np.sqrt(((reference - theta) ** 2).mean(0)),
        "coverage": covered, "coverage_se": np.sqrt(covered * (1 - covered) / n),
        "width": (hi - lo).mean(0),
        "val_rmse": val_rmse,
    }
    rows["nrmse"] = rows["rmse"] / width
    rows["rmse_ratio"] = rows["rmse"] / rows["benchmark_rmse"]
    rows["rmse_vs_val"] = rows["rmse"] / val_rmse
    frame = pd.DataFrame(rows, index=model.param_names)
    frame.loc["average"] = frame.mean()
    frame["euclidean_rmse"] = np.nan
    frame.loc["average", "euclidean_rmse"] = np.sqrt((rmse ** 2).sum())
    frame = frame.rename_axis("parameter").reset_index()
    order = ["parameter", "nrmse", "rmse", "rmse_se", "mae", "bias", "bias_se", "sd", "r2", "benchmark_rmse",
             "rmse_ratio", "coverage", "coverage_se", "width", "val_rmse", "rmse_vs_val", "euclidean_rmse"]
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
