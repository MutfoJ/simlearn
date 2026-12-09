# Standard errors

`summary` gives one row per parameter: the estimate, its standard error, the estimator's bias and
a 95% interval.

```python
est.summary(data)                          # parametric bootstrap, the default
est.summary(data, se="posterior")          # learned posterior SD
est.summary(data, se=None)                 # estimates only
est.summary(data, level=0.9, B=500)        # 90% intervals from 500 bootstrap datasets
```

| `se=` | what it measures | cost |
|---|---|---|
| `"bootstrap"` *(default)* | how much the estimate would vary across datasets drawn at θ̂, and how biased it is there | B simulations per estimate, no training: about a second |
| `"posterior"` | how much θ still varies among simulations whose moments look like yours | fitted once (about 6 trainings, or free with a Gaussian head), then free |
| `None` | nothing | free |

## Parametric bootstrap (default)

1. Simulate B = 200 datasets at the estimate θ̂.
2. Re-estimate each one. Each re-estimate θ̂* is a single prediction.
3. Report

| column | formula | meaning |
|---|---|---|
| `se` | SD of the re-estimates θ̂* | the standard error |
| `bias` | mean(θ̂*) − θ̂ | the estimator's bias at θ̂; the learned estimator shrinks towards the middle of the box, and this measures by how much |
| `rmse` | √(se² + bias²) | the typical total error |
| `ci_lo`, `ci_hi` | [2θ̂ − q₉₇.₅, 2θ̂ − q₂.₅] | the *basic* bootstrap interval; q₂.₅ and q₉₇.₅ are the 2.5% and 97.5% quantiles of the re-estimates |

The basic interval reflects the bootstrap distribution around θ̂. If re-estimates land too close
to the middle of the box, it moves the interval away from the middle to correct for the shrinkage.
Intervals are clipped to the box.

The bootstrap needs no extra training, works for every learner, and stays valid after
[saving and loading](performance.md#saving-and-loading). The raw draws are available too:

```python
draws = est.bootstrap(data, B=1000)        # [datasets, B, parameters]
```

For `setnet`, bootstrap simulation and prediction run in chunks. Only the parameter draws are
kept for the full run, which reduces peak memory when many datasets are bootstrapped together.

## Posterior standard deviation

The learner estimates E[θ | moments], the mean of θ among simulations with your moments. The
posterior SD is the spread of θ around that mean: √Var(θ | moments), under the prior box.
simlearn learns it in one of two ways:

* **Gaussian head.** A network trained with `loss="gaussian"` predicts a variance next to every
  parameter, so the SD is free.
* **Cross-fitting** (every other learner). Split the simulations into 5 folds. Predict each fold
  with a learner trained on the other four, and square the errors. Then train one more learner to
  predict those squared errors from the moments. The errors must come from data the learner did
  not see: a flexible learner nearly memorizes its training data, and its in-sample errors would
  make the SD far too small. This costs `folds` + 1 = 6 extra trainings, the first time you ask.

Intervals are estimate ± 1.96 × SD.

```python
gauss = sl.Estimator(model, "nn", {"loss": "gaussian"}).fit(L=20_000)
gauss.summary(data, se="posterior")
```

## Which one to report

The bootstrap is the default because it answers the frequentist question at your estimate and
it reports the bias. The posterior SD is calibrated *on average over the prior box*, so it is
convenient when you estimate thousands of datasets with one estimator, where it is free once
fitted.

Neither is guaranteed at every truth, so check them on your model. The coverage of the intervals
in a Monte Carlo study tells you whether a 95% interval contains the truth about 95% of the time:

```python
mc = est.evaluate(n=300, truth=model.truth, se="bootstrap", B=200)
mc.table(columns=["rmse", "bias", "coverage", "coverage_se"])
```

`coverage_se` is the Monte Carlo standard error of the coverage: with 300 datasets, 0.95 is
measured to about ± 0.013.

## Standard errors after refinement

A [refined](refinement.md) estimate has its own estimator, trained on the small box. Use its
bootstrap:

```python
refined = est.refine(data)
refined.estimator.summary(data)
```
