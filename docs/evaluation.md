# Evaluation

Before trusting an estimator, measure it on fresh simulations, where the true parameters are
known. `evaluate` simulates new datasets once. Every estimator, and the benchmark if you ask for
one, is run on exactly the same data.

```python
report = est.evaluate(n=1000)                                    # a test set over the prior box
report = est.evaluate(n=300, truth=model.truth, benchmark="model", se="bootstrap")   # Monte Carlo
report.table()
```

## Two kinds of check

| | `truth=None` *(test set)* | `truth={...}` *(Monte Carlo)* |
|---|---|---|
| datasets | parameters drawn from the prior box | all at one fixed truth |
| answers | did it learn every parameter, everywhere in the box? | how does it behave at this truth: bias, spread, coverage? |
| key metrics | `nrmse`, `r2` | `rmse`, `bias`, `sd`, `coverage`, `rmse_ratio` |

## Metrics

`report.metrics` has one row per estimator and parameter, plus an `average` row.

| metric | meaning |
|---|---|
| `rmse` (± `rmse_se`) | root mean squared error, with its Monte Carlo standard error |
| `nrmse` | RMSE divided by the width of the prior box: comparable across parameters |
| `bias` (± `bias_se`), `sd`, `mae` | mean error, spread of the estimates, mean absolute error |
| `r2` | share of the parameter's variance explained (test set only) |
| `benchmark_rmse`, `rmse_ratio` | the benchmark's RMSE; a ratio below 1 means simlearn wins |
| `coverage` (± `coverage_se`), `width` | share of intervals containing the truth, and their mean width (with `se=`) |
| `val_rmse`, `rmse_vs_val` | the estimator's validation RMSE, and the RMSE here divided by it |
| `euclidean_rmse` | √(Σ RMSE²) over all parameters (`average` row) |

`rmse_vs_val` compares the error at this truth with the estimator's average error over the box.
Near 1, the truth is typical; above 1, this region of the box is harder than average. On a test
set it checks that the validation RMSE was an honest guide.

The Monte Carlo standard errors tell you whether a difference is real: two RMSEs that differ by
less than about twice their `rmse_se` are not distinguishable with this many datasets.

## Benchmarks

| `benchmark=` | runs |
|---|---|
| `"model"` | the model's own `benchmark` method (OLS, MLE, GMM for the built-in models) |
| `"smm"` | a generic simulated method of moments with the model's simulator and moments; works for any model, slow |
| `"prior"` | the middle of the box: the learned-nothing baseline |
| a function | `f(model, data) -> [B, p]`, your own estimator |

Options go in `benchmark_options`, for example `{"R": 20, "weighting": "optimal"}` for SMM. Slow
benchmarks (a per-dataset MLE or SMM) run in parallel automatically.

```python
mc = est.evaluate(n=200, truth=model.truth, benchmark="model")
mc.table(columns=["rmse", "bias", "sd", "benchmark_rmse", "rmse_ratio"])
mc.timings[["train", "predict_per_dataset", "benchmark_per_dataset", "break_even_datasets"]]
```

`break_even_datasets` is the number of estimates after which training has paid for itself against
the benchmark.

## Misspecification

Evaluate on data from a different simulator to see what happens when the model is wrong:

```python
heavy = est.evaluate(n=300, truth=model.truth, simulator=HeavyTailedVersion(n=100))
```

## Learning curves

`compare` trains every learner at every budget on nested subsets of the same simulations and
scores them all on the same test datasets:

```python
cmp = sl.compare(model, ["nn", "ridge", "lgbm"], L=[2_000, 5_000, 20_000], n=500)
sl.plots.learning_curve(cmp)               # accuracy against simulations
sl.plots.time_accuracy(cmp)                # accuracy against training time
```

`compare(..., design="sobol")` uses scrambled Sobol draws for the shared training simulations.
`evaluate(..., refine=..., n_jobs=...)` can [refine datasets in parallel on a CPU](refinement.md#does-it-help-on-my-model).

A curve that is still falling says more simulations will help. Curves that flatten at the same
level for every learner say the moments are the limit.

Give `compare` a dict of models, `{"basic": ModelA(), "rich": ModelB()}`, to compare moment sets
of one simulator. With a common seed they see identical simulated data.

## Reports

| | |
|---|---|
| `report.table(parameter="average", columns=...)` | the compact view |
| `report.metrics`, `report.predictions`, `report.timings` | the full tables (pandas) |
| `report.refinement_table()` | per refinement round (with `refine=`) |
| `report.save("results/probit")` | CSV files and the configuration as JSON |
| `sl.Report.load("results/probit")` | read it back, for new tables or plots later |
| `sl.Report.concat([r1, r2], labels=["a", "b"])` | stack several reports |

## Plots

All plots take an optional matplotlib `ax`.

| plot | shows |
|---|---|
| `sl.plots.predicted_vs_true(report, "b")` | estimates against the truth on a test set |
| `sl.plots.estimates(report, "b")` | histogram of Monte Carlo estimates, with the benchmark |
| `sl.plots.coverage(report)` | interval coverage against the nominal level |
| `sl.plots.learning_curve(cmp)`, `sl.plots.time_accuracy(cmp)` | from `compare` |
| `sl.plots.heatmap(sl.Report.concat(reports))` | learners × models |
| `sl.plots.refinement(report)` | nRMSE by refinement round |
| `sl.plots.loss_curve(est)` | a network's training and validation loss |

## Which moments matter

Permutation importance shuffles one moment across datasets and measures how much worse the
estimates get:

```python
sl.permutation_importance(est, by_parameter=True)
sl.permutation_importance(est, groups={"durations": ["mean_dur", "var_dur"]})   # shuffle together
```
