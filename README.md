# simlearn

**Estimate the parameters of any model you can simulate.**

simlearn draws parameter values from a box you choose, simulates a dataset for each draw,
summarizes every dataset by moments, and trains a machine-learning model to map the moments back
to the parameters (Wei and Jiang, 2025, *Estimating Parameters of Structural Models Using Neural
Networks*, Marketing Science 44(1)). Once trained, estimation is a single prediction: no
likelihood, no optimizer, cheap to repeat.

**Documentation: [simlearn-docs.vercel.app](https://simlearn-docs.vercel.app)**

```python
import simlearn as sl
from simlearn.models import Probit

model = Probit(n=500)                                  # or your own model, about 15 lines
est = sl.Estimator(model).fit(L=20_000)                # simulate 20,000 datasets, train a neural net
est.summary(model.sample_data(seed=1))                 # estimates, bootstrap SEs, bias, 95% intervals
est.refine(model.sample_data(seed=1)).table()          # a second round on a small box around the estimate
est.evaluate(n=300, truth=model.truth, benchmark="model").table()   # against the probit MLE
```

## Install

```bash
pip install "simlearn @ git+https://github.com/MutfoJ/simlearn"
pip install "simlearn[boost] @ git+https://github.com/MutfoJ/simlearn"   # adds XGBoost and LightGBM
```

Python 3.10 or newer. On a machine without a GPU, install the small CPU build of PyTorch first:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`. GPUs (CUDA, and Apple
silicon for the networks) are used automatically. Details: [install](docs/install.md).

## What it does

* **Any simulable model.** Write `params`, `simulate` and `moments`; vectorized or loop-based
  simulators; real data is a dict of arrays.
* **Seven learners with good defaults.** A neural network (2 × 128), a set network that learns its
  own moments from the raw units (K = 6 per parameter, mean and max pooling), polynomial ridge,
  XGBoost, LightGBM, random forest, kNN; any scikit-learn regressor; one-flag tuning.
* **Standard errors by default.** A parametric bootstrap reports the SE, the estimator's bias and
  a bias-corrected interval; learned posterior SDs are the alternative.
* **Local refinement.** Retrain on a small box around your estimate, chosen from the bootstrap,
  with a check that the box did not miss the truth.
* **Evaluation built in.** Test sets over the prior, Monte Carlo studies at a fixed truth,
  coverage, Monte Carlo standard errors of every metric, classical benchmarks (OLS, MLE, GMM, or
  generic SMM), learning curves, timings and plots.
* **Performance options.** Vectorized simulation, CPU-parallel Monte Carlo refinement, and caching
  of simulations and fitted estimators. Optional scrambled Sobol draws, `torch.compile`, and CUDA
  mixed precision. See [performance](docs/performance.md).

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

The [documentation](https://simlearn-docs.vercel.app) covers every feature with examples. Its
pages are also in [docs/](docs/index.md). The notebooks run end to end:

| notebook | what it shows |
|---|---|
| [01_quickstart](notebooks/01_quickstart.ipynb) | the whole workflow: estimate, standard errors, refinement, evaluation |
| [02_models_and_moments](notebooks/02_models_and_moments.ipynb) | writing simulators and moments; loop-based simulators; built-in models; real data |
| [03_learners_and_tuning](notebooks/03_learners_and_tuning.ipynb) | all learners, the set network, sklearn and custom learners, tuning, learning curves |
| [04_uncertainty](notebooks/04_uncertainty.ipynb) | bootstrap, posterior SDs, Gaussian head, coverage |
| [05_evaluation_and_benchmarks](notebooks/05_evaluation_and_benchmarks.ipynb) | Monte Carlo against MLE and SMM, Wei and Jiang's Table 2, refinement, robustness |
| [06_performance](notebooks/06_performance.ipynb) | chunking, parallel processes, caching, saving, GPUs |

## Package layout

```
simlearn/
  model.py        Model base class, chunked and parallel simulation, Simulations container
  moments.py      MomentBuilder: named moments (mean, var, cov, quantiles, shares, ...)
  learners.py     learner registry: nn, setnet, ridge, xgb, lgbm, rf, knn, sklearn adapter
  neural.py       PyTorch MLP and set network (MSE or Gaussian loss), GPU-ready
  estimator.py    Estimator: fit, estimate, summary, bootstrap, refine, save, load
  refine.py       local refinement: box rules, edge check
  uncertainty.py  cross-fitted posterior variance for any learner
  tuning.py       successive halving, random or grid search; holdout or k-fold CV
  benchmarks.py   model benchmark, generic SMM, prior mean
  evaluate.py     evaluate, compare, Report, permutation importance
  plots.py        learning curves, time-accuracy, heatmaps, histograms, coverage, refinement
  backend.py      devices, RNG, timing, parallel map
  models/         Linear, Probit, Tobit, AR1, MixedLogit, GAndK
docs/             documentation pages and the website builder (python docs/build_site.py)
```

## Tests

```bash
pytest            # fast unit tests, about a minute
pytest -m slow    # statistical validation and the tutorial notebooks
```

TSE Machine Learning project: Dragos Florin Vasile and Alan Wong.
