# Models and moments

A model is a small Python class. You declare the parameters and their ranges, write a function
that simulates datasets, and say how to summarize a dataset. Everything else (simulating in
chunks, on the GPU or in parallel, training, standard errors) is done for you.

## A complete model

```python
import torch
import simlearn as sl

class PoissonRegression(sl.Model):
    params = {"a": (-1.0, 1.0), "b": (-1.0, 1.0)}   # the prior box Θ: one range per parameter
    truth = {"a": 0.5, "b": -0.3}                    # optional: a default point for tests

    def __init__(self, n=300, seed=0, **kwargs):
        super().__init__(**kwargs)
        self.x = self.rng(seed).normal(n)            # a fixed covariate, shared by all datasets

    def simulate(self, theta, rng):                  # theta: [B, 2], one row per dataset
        rate = torch.exp(theta[:, :1] + theta[:, 1:] * self.x)
        return {"y": torch.poisson(rate, generator=rng.generator)}   # y: [B, n]

    def moments(self, data, M):                      # named summary statistics
        M.mean(data["y"], "y").var(data["y"], "y").cov(data["y"], self.x, "y_x")
```

What each part does:

| part | what you write | notes |
|---|---|---|
| `params` | `{name: (low, high)}` | the uniform prior box Θ; estimates are kept inside it |
| `simulate(self, theta, rng)` | `theta` is a `[B, p]` tensor; return a dict of arrays whose first dimension is B | simulate all B datasets at once (vectorized) |
| `moments(self, data, M)` | add columns with the builder `M` | or return a `[B, k]` tensor, or set `moments = "auto"` |
| `truth` *(optional)* | `{name: value}` | default point for `sample_data` and Monte Carlo studies |
| `benchmark(self, data)` *(optional)* | a classical estimator returning `[B, p]` | compared against in `evaluate` |
| `units(self, data)` *(optional)* | the raw data as `[B, n, d]`, one row per unit | needed for the set network |
| `corner_cases(self, moments)` *(optional)* | a boolean mask of datasets to drop | see [below](#corner-cases) |

Try it:

```python
model = PoissonRegression()
model.simulate_moments(5).to_frame()      # 5 draws: parameters, then moments
data = model.sample_data(seed=1)          # one dataset at the truth: {"y": tensor of 300}
```

## Randomness

All randomness must come from the `rng` argument. That is what makes simulations reproducible and
lets simlearn run chunks in any order, on any number of processes, with identical results.

| method | draws |
|---|---|
| `rng.normal(*shape, mean=0, std=1)` | normal |
| `rng.uniform(*shape, low=0, high=1)` | uniform |
| `rng.exponential(*shape, rate=1)` | exponential |
| `rng.gumbel(*shape)` | Gumbel (type I extreme value, for logit errors) |
| `rng.integers(high, *shape)` | integers in 0 … high−1 |
| `rng.bernoulli(p)` | 0/1 with probabilities `p` |
| `rng.generator` | a `torch.Generator`, for any other torch sampler |

Fixed covariates (a design matrix, prices, distances) are drawn once in `__init__` with
`self.rng(seed)` and stored on the model. They are the same in every simulated dataset, and in
your real data you replace them with the observed values.

## Moments

The builder `M` collects named columns. Calls can be chained, and a 1-D array (like `self.x`
above) is treated as a covariate shared by all datasets.

| method | adds |
|---|---|
| `M.mean(y, "y")`, `M.var(y, "y")` | `mean_y`, `var_y` |
| `M.cov(y, x, "y_x")` | `cov_y_x` |
| `M.quantiles(y, [0.25, 0.5, 0.75], "y")` | `q25_y`, `q50_y`, `q75_y` |
| `M.shares(choice, [0, 1, 2], "choice")` | `share_choice_0`, … (discrete choices) |
| `M.hist(y, edges, "y")` | the share of observations in each bin |
| `M.autocov(y, [1, 2], "y")` | `autocov1_y`, `autocov2_y` (time series) |
| `M.add(values, "name")` | anything else, `[B]` or `[B, k]` |

Each moment is computed over all observations of a dataset. Two other ways to define moments:

```python
class Automatic(PoissonRegression):
    moments = "auto"                 # means, variances and covariances of everything
    def __init__(self, **kw):
        super().__init__(**kw)
        self.covariates = {"x": self.x}

class Raw(PoissonRegression):
    def moments(self, data):         # return a [B, k] tensor
        y = data["y"]
        return torch.stack([y.mean(1), y.std(1)], 1)
```

**Choosing moments.** Moments must move when the parameters move. Redundant moments do not hurt
the way they hurt GMM, so when in doubt add more. Moments that are constant across simulations are
dropped automatically. To see which moments the learner relies on, use
`sl.permutation_importance(est, by_parameter=True)`.

## Simulators that cannot be vectorized

If your simulator loops over datasets (a dynamic program solved per parameter, an agent-based
model), set `vectorized = False`. `simulate` then receives **one** parameter vector `[p]` and
returns arrays without the batch dimension:

```python
class SearchLoop(sl.Model):
    params = {"mu": (-1.0, 1.0), "threshold": (0.0, 2.0)}
    vectorized = False

    def simulate(self, theta, rng):
        mu, threshold = theta.tolist()
        ...                                   # plain Python loops are fine here
        return {"searches": torch.tensor(searches)}
```

simlearn stacks the results and, when the work would take more than ten seconds, spreads it over
all CPU cores by itself. Vectorizing is still much faster when it is possible: loops over time
periods or search steps are fine, loops over datasets are what to avoid.

## Units, for the set network

The [set network](learners.md#set-network) learns its own moments from the raw data. It needs
the data as a set of independent units (consumers, firms, markets): `units(data)` returns one row
per unit, `[B, n, d]`. Fixed unit characteristics go in `unit_covariates` (`[n, c]`) and are
appended to every dataset's units.

```python
class MixedLogit(sl.Model):
    ...
    def __init__(self, n=200, periods=5, n_alternatives=3, **kwargs):
        ...
        self.unit_covariates = self.x.reshape(n, -1).cpu().numpy()   # each person's x: [n, T·J]

    def units(self, data):                    # each person's choices, one-hot: [B, n, T·J]
        return torch.nn.functional.one_hot(data["choice"], self.J).flatten(2)
```

Units are only kept when you ask for them (`simulate_moments(L, units=True)`; `Estimator.fit`
does it for you). They are stored compactly: as bytes when every value is a small integer, as
one-hot choices are.

## Corner cases

Some parameter values produce datasets that carry almost no information: nobody buys, everybody
searches to the end, every outcome is censored. Training on many of them wastes simulations.
`corner_cases` receives the moments as a DataFrame (one column per moment) and returns a boolean
mask of datasets to drop before training:

```python
class Search(sl.Model):
    ...
    def corner_cases(self, moments):
        return moments["mean_bought"] < 0.01          # nobody buys: drop
```

The number dropped is in `est.n_dropped_`. Your real data is still estimated normally.

## Real data

Your data is a dict with the same keys as `simulate` returns, without the batch dimension:

```python
import pandas as pd

df = pd.read_csv("visits.csv")
est.summary({"y": df["y"].to_numpy()})
```

Covariates stored on the model (`self.x`) must match your data: build the model from your
observed covariates, for example by passing them to `__init__`.

## Simulations you can reuse

`simulate_moments` returns a `Simulations` object: parameters `theta [L, p]`, moments `[L, k]`,
their names, the seconds it took, and the units if requested. Simulate once and reuse:

```python
sims = model.simulate_moments(50_000, seed=1)
nn = sl.Estimator(model, "nn").fit(sims=sims)
ridge = sl.Estimator(model, "ridge").fit(sims=sims[:10_000])     # a slice is a smaller budget
sims.save("poisson.npz"); sims = sl.Simulations.load("poisson.npz")
model.simulate_moments(50_000, seed=1, cache="sim_cache")          # reloads if already simulated
```

## Several parameter sets per class

To let an instance choose its parameters (for example the number of covariates), set
`self.params` and `self.truth` in `__init__` **before** calling `super().__init__()`.

## Built-in models

| model | parameters | benchmark |
|---|---|---|
| `Linear(n=200, n_features=2)` | `b0 … bK`, `sigma` | OLS |
| `Probit(n=500, n_features=2)` | `b0 … bK` | MLE |
| `Tobit(n=500, n_features=2, censor=0.0)` | `b0 … bK`, `sigma` | MLE |
| `AR1(n=100, moment_set=1)` | `beta` | GMM (six moment sets, as in Wei and Jiang's Table 2) |
| `MixedLogit(n=200, periods=5, n_alternatives=3)` | `asc1`, `asc2`, `beta_mean`, `beta_sd` | simulated MLE; has units |
| `GAndK(n=1000)` | `a`, `b`, `g`, `k` | none (no closed-form density): use `benchmark="smm"` |

```python
from simlearn.models import MixedLogit
model = MixedLogit(n=500)
```
