# simlearn

**Simulation-based learned estimation of structural models.** If you can simulate your model,
simlearn estimates its parameters: it draws parameters from a prior box, simulates datasets,
summarizes them by moments, and trains a machine-learning regressor to map moments back to
parameters (Wei & Jiang, 2025, *Estimating Parameters of Structural Models Using Neural
Networks*, Marketing Science 44(1)). Once trained,
estimation is a single prediction: no likelihood, no optimizer, cheap to repeat.

```python
import simlearn as sl
from simlearn.models import Probit

model = Probit(n=500)                                  # or your own model, ~15 lines
est = sl.Estimator(model, "nn").fit(L=20_000)          # simulate, train
est.summary(model.sample_data(seed=1))                 # estimates, SEs, 95% intervals
est.evaluate(n=300, truth=model.truth, benchmark="model").table()   # vs probit MLE
```

* **Any simulable model**: from OLS-like toys to sequential search; vectorized or loop-based simulators.
* **Any learner**: neural net (PyTorch), XGBoost, LightGBM, CatBoost, random forest, polynomial ridge,
  kNN, any sklearn regressor, or your own; one-flag tuning (`tune=True`: successive halving).
* **Uncertainty for every learner**: learned posterior SDs (cross-fitted) and a bias-corrected
  parametric bootstrap.
* **Evaluation built in**: test sets over the prior, Monte Carlo at a fixed truth, coverage,
  classical benchmarks (the model's OLS/MLE/GMM, or generic SMM), learning curves, timings.
* **Fast by default**: vectorized simulation on CPU or CUDA in automatically sized chunks; parallel
  CPU processes switch on by themselves when a simulator or benchmark is slow; results are identical
  either way; disk caching.

## Install

```bash
pip install "simlearn[boost] @ git+https://github.com/MutfoJ/simlearn"   # boost = xgboost, lightgbm, catboost
```

For development: clone, then `pip install -e ".[all]"`. On a CPU-only machine install the small
PyTorch build first: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.

## Write a model

```python
import torch
import simlearn as sl

class PoissonRegression(sl.Model):
    params = {"a": (-1.0, 1.0), "b": (-1.0, 1.0)}   # prior box
    truth = {"a": 0.5, "b": -0.3}                    # optional

    def __init__(self, n=300, **kwargs):
        super().__init__(**kwargs)
        self.x = self.rng(0).normal(n)               # fixed covariate

    def simulate(self, theta, rng):                  # theta [B, p] -> B datasets
        rate = torch.exp(theta[:, :1] + theta[:, 1:] * self.x)
        return {"y": torch.poisson(rate, generator=rng.generator)}

    def moments(self, data, M):                      # named summary statistics
        M.mean(data["y"], "y").var(data["y"], "y").cov(data["y"], self.x, "y_x")
```

Real data is a dict of arrays: `est.summary({"y": df["y"].to_numpy()})`.

## Learn more

| notebook | what it shows |
|---|---|
| [01_quickstart](notebooks/01_quickstart.ipynb) | the whole workflow in five minutes |
| [02_models_and_moments](notebooks/02_models_and_moments.ipynb) | writing simulators and moments; loop-based simulators; built-in models; real data |
| [03_learners_and_tuning](notebooks/03_learners_and_tuning.ipynb) | all learners, sklearn and custom learners, tuning, learning curves |
| [04_uncertainty](notebooks/04_uncertainty.ipynb) | posterior SDs, Gaussian head, bootstrap, coverage |
| [05_evaluation_and_benchmarks](notebooks/05_evaluation_and_benchmarks.ipynb) | Monte Carlo vs MLE/SMM, Wei & Jiang's Table 2, robustness |
| [06_performance](notebooks/06_performance.ipynb) | chunking, parallel processes, caching, GPUs |

The [guide](docs/guide.md) explains every component and its design choices.

## Package layout

```
simlearn/
  model.py        Model base class, chunked/parallel simulation, Simulations container
  moments.py      MomentBuilder: named moments (mean, var, cov, quantiles, shares, ...)
  learners.py     learner registry: nn, xgb, lgbm, catboost, rf, ridge, knn, sklearn adapter
  neural.py       PyTorch MLP (MSE or Gaussian loss), GPU-ready
  estimator.py    Estimator: fit / estimate / summary / bootstrap / save
  uncertainty.py  cross-fitted posterior variance for any learner
  tuning.py       successive halving, random or grid search; holdout or k-fold CV
  benchmarks.py   model benchmark, generic SMM, prior mean
  evaluate.py     evaluate, compare, Report, permutation importance
  plots.py        learning curves, time-accuracy, heatmaps, histograms, coverage
  backend.py      devices, RNG, timing, parallel map
  models/         Linear, Probit, Tobit, AR1, MixedLogit, GAndK
```

## Tests

```bash
pytest            # fast unit tests (~15 s)
pytest -m slow    # statistical validation: near-OLS accuracy, coverage, Wei & Jiang's Table 2
```

TSE Machine Learning project — Dragos Florin Vasile and Alan Wong.
