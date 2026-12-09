# API reference

Everything below is available as `sl.<name>` after `import simlearn as sl`. Built-in models live in
`simlearn.models`.

## Estimator

```python
sl.Estimator(model, learner="nn", params=None, *, tune=None, folds=5, clip=True, seed=0,
             device="auto", val_frac=0.1, box=None, design="random")
```

| argument | meaning |
|---|---|
| `model` | a `sl.Model` instance |
| `learner` | a name (`"nn"`, `"setnet"`, `"ridge"`, `"xgb"`, `"lgbm"`, `"rf"`, `"knn"`, or registered), or a scikit-learn regressor |
| `params` | overrides of the [learner's defaults](learners.md), including `compile` and `amp` for `nn` and `setnet` |
| `tune` | `True`, `"holdout"`, `"cv"` or a dict of [tuning options](learners.md#tuning) |
| `folds` | cross-fitting folds for the posterior SD |
| `clip` | keep estimates inside the box |
| `seed` | randomness of simulation and training |
| `device` | where learners train; `"auto"` picks CUDA, then Apple MPS, then CPU |
| `val_frac` | share of simulations held out for validation |
| `box` | `(lower, upper)` to train on a smaller box than the prior (refinement uses this) |
| `design` | `"random"` for independent uniform training draws, or `"sobol"` for a scrambled Sobol sequence |

| method | returns |
|---|---|
| `fit(L=None, *, sims=None, n_jobs="auto", chunk="auto", cache=None, init_from=None)` | the estimator, trained on `L` new simulations or on `sims`. `init_from` supplies a fitted estimator with a compatible `nn` or `setnet` for a warm start |
| `estimate(data, batched=False)` | a Series of estimates (a DataFrame if `batched`) |
| `summary(data, se="bootstrap", level=0.95, *, B=200, seed=0, batched=False, n_jobs="auto")` | estimates with `se`, `bias`, `rmse`, `ci_lo`, `ci_hi` |
| `bootstrap(data, B=200, seed=0, batched=False, n_jobs="auto")` | bootstrap re-estimates, `[datasets, B, p]` |
| `posterior_sd(X)` | learned posterior SDs for standardized inputs `X` |
| `predict(inputs)` | estimates from moment vectors `[N, k]`, or units `[N, n, d]` for the set network |
| `refine(data, rounds=2, **options)` | a `Refinement` (see [refinement](refinement.md#options)) |
| `evaluate(n=500, **options)` | a `Report` (see `sl.evaluate`) |
| `save(path, training_data=False)` | writes one file |
| `Estimator.load(path, device="auto")` | a saved estimator, on `device` |
| `to(device)` | the estimator, moved |

Fitted attributes: `learner_`, `params_`, `trials_` (with tuning), `moment_names_`, `val_rmse_`
(a Series, parameter units), `timings`, `n_train_`, `n_dropped_`, `steps_`, `from_cache_`.

With `batched=True`, `data` holds several datasets along the first dimension, as
`model.sample_data(n_datasets=10)` returns.

## Model

Subclass `sl.Model` and define `params`, `simulate` and `moments`; see
[models and moments](models.md).

```python
sl.Model(device="auto", dtype=torch.float32, compile=None)
```

`compile=True` compiles the simulator when available. Leaving it as `None` uses the model's
class setting, which defaults to `False`. See [simulator compilation](performance.md#compiling-the-simulator).

| method | returns |
|---|---|
| `simulate_moments(L=None, seed=0, *, theta=None, chunk="auto", n_jobs="auto", cache=None, units=False, design="random")` | `Simulations` for `L` prior draws from `design`, or for the given `theta` |
| `sample_data(theta=None, seed=0, n_datasets=None)` | one simulated dataset at `theta` (default: `truth`), or a batch |
| `sample_prior(L, seed=0, design="random")` | `[L, p]` draws from the box, with `"random"` or `"sobol"` |
| `theta(values=None)` | a parameter vector from a dict, list or `truth` |
| `moment_matrix(data, batched=False)` | the moments of a dataset |
| `unit_matrix(data, batched=False)` | the units of a dataset (models with `units`) |
| `simulate_batch(theta, seed=0)` | the raw simulated data for `[B, p]` parameters |
| `to_unit(theta)`, `from_unit(unit)` | rescale to and from [0, 1] over the box |
| `rng(seed=0)` | an `sl.RNG` on the model's device |
| `to(device)` | the model, moved |

Attributes: `param_names`, `lower`, `upper`, `width`, `device`, `has_units`.

## Simulations

| | |
|---|---|
| `theta`, `moments`, `units` | arrays `[L, p]`, `[L, k]`, `[L, n, d]` or `None` |
| `moment_names`, `param_names`, `seconds` | names and the time it took |
| `sims[:1000]`, `len(sims)` | slicing and length |
| `to_frame()` | a DataFrame: parameters, then moments |
| `save(path)`, `Simulations.load(path)` | `.npz` files |

## MomentBuilder

Passed to `moments(data, M)` as `M`. Methods return the builder, so they chain:
`mean`, `var`, `cov`, `quantiles`, `shares`, `hist`, `autocov`, `add`, `auto`. See
[moments](models.md#moments).

## Learners

| | |
|---|---|
| `sl.LEARNERS` | the registry: `sl.LEARNERS["nn"].defaults`, `.space` |
| `sl.register(name, build, defaults=None, space=None, gpu=False, units=False)` | add a learner; `build(device, seed, **params)` returns an object with `fit` and `predict` |
| `sl.SklearnLearner(regressor)` | wraps a scikit-learn regressor (one per parameter if needed) |
| `sl.tune(X, Y, learner, params=None, *, space=None, search="halving", n_trials=None, timeout=None, validation="holdout", ...)` | `(best_params, trials)` on your own arrays |

## Refinement

```python
sl.refine(est, inputs, rounds=2, box="bootstrap", *, width=4.0, inflate=1.5, level=0.99, B=200,
          L=None, edge=0.05, max_retries=2, warm_start=True, seed=0, n_jobs="auto")
```

Returns a `Refinement` with `estimate` (Series), `rounds` (one row per round and parameter with
the estimate, bounds, seconds, number of retries and whether it was warm-started), `estimator`
(the last round's) and `table()`.

## Evaluation

```python
sl.evaluate(estimators, n=500, *, truth=None, seed=0, benchmark=None, benchmark_options=None,
            se=None, level=0.95, B=100, simulator=None, refine=None, n_refine=10, n_jobs="auto",
            chunk="auto", info=None)

sl.compare(model, learners=("nn", "rf", "xgb", "ridge"), L=(1000, 5000), *, n=500, truth=None,
           benchmark=None, benchmark_options=None, params=None, tune=None, se=None, refine=None,
           n_refine=10, seed=0, n_jobs="auto", chunk="auto", device="auto", design="random")

sl.permutation_importance(est, n=1000, seed=0, repeats=3, groups=None, by_parameter=False)
```

`estimators` is one estimator, a list, or a dict `{label: estimator}`. Both functions return a
`Report`: `metrics`, `predictions`, `timings`, `refinement`, `config`, and the methods `table()`,
`refinement_table()`, `save(dir)`, `Report.load(dir)`, `Report.concat(reports, labels=None)`.
`n_jobs` also controls CPU parallelism across refined datasets. `compare` applies `design` to the
shared training draws.

## Benchmarks

`sl.smm(model, data, *, R=50, seed=0, weighting="diagonal", maxiter=1000)` and
`sl.prior_mean(model, data)`; pass them, or your own `f(model, data) -> [B, p]`, as `benchmark=`.

## Plots

`sl.plots.learning_curve`, `time_accuracy`, `heatmap`, `estimates`, `predicted_vs_true`,
`coverage`, `refinement`, `loss_curve`. See [plots](evaluation.md#plots).

## Utilities

| | |
|---|---|
| `sl.get_device(device="auto", mps=False)` | the torch device `"auto"` resolves to |
| `sl.RNG(seed, device="cpu")` | the random number generator passed to `simulate` |
| `sl.backend.PARALLEL_AFTER` | seconds of serial work before going parallel (10) |
| `sl.__version__` | the installed version |
