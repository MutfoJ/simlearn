# Quickstart

A full estimation in five minutes: describe a model, train an estimator, get estimates with
standard errors, sharpen them, and check the estimator's accuracy. It runs on a laptop CPU. The
same steps are in the notebook
[01_quickstart](../notebooks/01_quickstart.ipynb).

```bash
pip install "simlearn @ git+https://github.com/MutfoJ/simlearn"
```

## 1. Describe the model

A Poisson regression with one covariate: yᵢ ~ Poisson(exp(a + b xᵢ)). A model declares a box of
plausible parameter values, simulates datasets, and summarizes each one by moments.

```python
import torch
import simlearn as sl

class PoissonRegression(sl.Model):
    params = {"a": (-1.0, 1.0), "b": (-1.0, 1.0)}   # the prior box
    truth = {"a": 0.5, "b": -0.3}                    # optional, for checks

    def __init__(self, n=300, seed=0, **kwargs):
        super().__init__(**kwargs)
        self.x = self.rng(seed).normal(n)            # a fixed covariate

    def simulate(self, theta, rng):                  # theta: [B, 2] -> B datasets at once
        rate = torch.exp(theta[:, :1] + theta[:, 1:] * self.x)
        return {"y": torch.poisson(rate, generator=rng.generator)}

    def moments(self, data, M):                      # how to summarize a dataset
        M.mean(data["y"], "y").var(data["y"], "y").cov(data["y"], self.x, "y_x")

model = PoissonRegression()
```

## 2. Train

Simulate 20,000 datasets with parameters drawn from the box, and train the default learner, a
neural network, to map their moments back to the parameters:

```python
est = sl.Estimator(model).fit(L=20_000)
```

On a laptop CPU this takes about 15 seconds: half a second to simulate, the rest to train
(`est.timings` has the breakdown).

## 3. Estimate

Your data is a dict of arrays, `{"y": df["y"].to_numpy()}`. Here we simulate a dataset at the
truth instead:

```python
data = model.sample_data(seed=1)
est.summary(data)
```

```text
           estimate        se      bias      rmse     ci_lo     ci_hi
parameter
a          0.563969  0.042379 -0.001638  0.042411  0.486085  0.656626
b         -0.271049  0.046642 -0.004516  0.046860 -0.359142 -0.190708
```

The truth is a = 0.5, b = −0.3: both 95% intervals contain it.

The standard errors come from a parametric bootstrap: 200 datasets simulated at the estimate and
re-estimated, which takes about a second. `bias` is the estimator's bias at the estimate, and the
interval corrects for it. See [standard errors](uncertainty.md) for the alternative,
`se="posterior"`.

## 4. Sharpen with local refinement

The network was trained on the whole box. `refine` trains a second one on simulations from a small
box around this dataset's estimate:

```python
refined = est.refine(data)
refined.table()
```

```text
    round 1   round 2     lower     upper
a  0.563969  0.564414  0.389752  0.736792
b -0.271049 -0.262863 -0.491087 -0.104324
```

`lower` and `upper` are the refinement box: under a fifth of the prior range for each parameter.

`refined.estimate` is the refined estimate, and `refined.estimator.summary(data)` gives its
standard errors. More in [local refinement](refinement.md).

## 5. Check the estimator

Estimate 1,000 fresh datasets whose true parameters are known:

```python
report = est.evaluate(n=1000)
report.table()
```

```text
              nrmse      rmse      bias       r2
estimator
nn         0.029903  0.059805  0.002201  0.98915
```

`nrmse` is the error as a share of the box width, and `r2` is the share of each parameter's
variation the estimator explains. Plot it with `sl.plots.predicted_vs_true(report, "b")`.

## 6. Against a classical estimator

Built-in models come with their classical estimator. A Monte Carlo study at the truth runs both on
the same 200 datasets:

```python
from simlearn.models import Probit

probit = Probit(n=500)
est_p = sl.Estimator(probit).fit(L=20_000)
mc = est_p.evaluate(n=200, truth=probit.truth, benchmark="model")
mc.table(columns=["rmse", "bias", "sd", "benchmark_rmse", "rmse_ratio"])
```

```text
               rmse      bias        sd  benchmark_rmse  rmse_ratio
estimator
nn         0.065914  0.013818  0.064601          0.0707    0.929946
```

`rmse_ratio` below 1 means the learned estimator is more accurate than maximum likelihood here.
`mc.timings` shows the other side: a learned estimate takes 3 microseconds against 1.3
milliseconds for the MLE, so after about 12,000 estimates the training time has paid for itself.

## 7. Save it

```python
est.save("poisson.pt")
est = sl.Estimator.load("poisson.pt")
```

## Next

* Write your own model: [models and moments](models.md).
* Choose and tune a learner: [learners](learners.md).
* Trust the intervals: [standard errors](uncertainty.md) and [evaluation](evaluation.md).
