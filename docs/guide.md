# simlearn guide

## 1. The method

For a model with parameters θ ∈ Θ (a box) that can be simulated:

1. draw θ⁽ˡ⁾ ~ Uniform(Θ), ℓ = 1, …, L, and simulate one dataset per draw;
2. compute moments m⁽ˡ⁾ of every dataset;
3. train a learner f on {(m⁽ˡ⁾, θ⁽ˡ⁾)} with squared loss, so f(m) → E[θ | m] as L grows
   (Wei & Jiang 2025, Proposition 1; the result needs only a learner whose capacity grows with L,
   not a neural network specifically);
4. estimate θ̂ = f(m_obs).

E[θ | m] is a *limited-information posterior mean* under the box prior. Two consequences worth
remembering: estimates shrink towards the interior of the box when the moments are not very
informative, and adding redundant moments cannot hurt in the limit (unlike GMM, where redundant
moments add finite-sample bias).

## 2. Models — `simlearn.Model`

```python
class MyModel(sl.Model):
    params = {"name": (low, high), ...}     # prior box; estimates are clipped to it
    truth = {...}                           # optional
    vectorized = True                       # default

    def simulate(self, theta, rng): ...     # theta: [B, p] tensor -> {"y": [B, n, ...], ...}
    def moments(self, data, M): ...         # add columns with the MomentBuilder M
    def benchmark(self, data): ...          # optional classical estimator -> [B, p]
```

* Everything random must come from `rng` (`normal`, `uniform`, `exponential`, `gumbel`,
  `integers`, `bernoulli`, or `rng.generator` with any torch sampler). This is what makes
  simulations reproducible and safely parallel.
* Fixed covariates are drawn once in `__init__` (`self.x = self.rng(seed).normal(n)`) and shared
  by all datasets. Pass them to the builder as 1-D arrays.
* `vectorized = False`: `simulate(theta_row, rng)` handles one `[p]` vector and returns unbatched
  arrays; simlearn stacks them and spreads chunks over CPU cores automatically.
* Parameters per instance: set `self.params` (and `self.truth`) in `__init__` *before* calling
  `super().__init__()` (see `models/_regression.py`).

Useful methods: `sample_prior(L)`, `to_unit / from_unit`, `theta(values)`,
`sample_data(theta=None, seed, n_datasets=None)`, `moment_matrix(data, batched=False)`,
`simulate_batch(theta, seed)`, `simulate_moments(L, seed, chunk, n_jobs, cache)`.

### Simulation engine

`simulate_moments` splits the work into chunks of `chunk` datasets. Chunk *i* uses the seed
`derive_seed(seed, 1, i)`, so results are reproducible for a given `(seed, chunk)`, independent
of `n_jobs`, and chunks can run in any order:

* `chunk="auto"` (default): 4096 rows on CPU, 32768 on CUDA (halved automatically if the GPU runs
  out of memory), 256 for non-vectorized simulators so that many chunks keep all cores busy;
* on **CUDA** chunks run one after another on the GPU;
* on **CPU**, `n_jobs="auto"` (default) runs the first chunk, times it, and processes the rest in
  parallel processes (joblib/loky) only if they would take longer than
  `simlearn.backend.PARALLEL_AFTER` seconds (10): worker start-up costs a few seconds, so short
  jobs stay serial. `n_jobs=1` forces serial, `-1` all cores. The pool is reused across calls and
  each worker gets its share of torch threads;
* only the moment matrix leaves the device: memory stays bounded by one chunk of raw data.

The result is a `Simulations` object (`theta [L, p]`, `moments [L, k]`, names, seconds) that you
can slice, save, cache (`cache="dir"`, keyed on the model's code and settings) and reuse for any
number of learners.

## 3. Moments — `MomentBuilder`

| method | columns |
|---|---|
| `mean(y, name)`, `var(y, name)` | `mean_name`, `var_name` |
| `cov(y, x, name)` | `cov_name` (x may be a shared covariate) |
| `quantiles(y, qs, name)` | `q25_name`, … |
| `shares(y, categories, name)` | `share_name_c` — discrete choices |
| `hist(y, edges, name)` | share of observations per bin |
| `autocov(y, lags, name)` | `autocov1_name`, … along the last axis |
| `add(values, name)` | anything else, `[B]` or `[B, k]` |
| `auto(data, covariates)` | means, variances, covariances (used by `moments = "auto"`) |

Moments are averaged over all non-batch dimensions. Constant moments are dropped automatically
at training time. Choose moments that move with every parameter; check with
`permutation_importance(est, by_parameter=True)` (which moments identify which parameter).
Near-duplicate moments hide each other's importance: permute them together with
`groups={"durations": ["found_job_by", "mean_duration"]}` (name prefixes).

## 4. Learners

| name | implementation | device | notes |
|---|---|---|---|
| `nn` | PyTorch MLP, AdamW, LR on plateau, early stopping | CUDA/CPU | `loss="gaussian"` adds a variance head |
| `xgb` | XGBoost, one multi-output booster, early stopping | CUDA/CPU | strong default for tabular moments |
| `lgbm` | LightGBM, one booster per parameter, early stopping | CPU | fastest booster on large L |
| `catboost` | CatBoost MultiRMSE, early stopping | CPU | |
| `rf` | sklearn random forest | CPU, all cores | robust, little tuning |
| `ridge` | polynomial features + RidgeCV | CPU | fast smooth baseline; `degree` 1–3 |
| `knn` | k-nearest neighbours | CPU | ABC-like baseline |

* `params={...}` overrides defaults (`sl.LEARNERS["xgb"].defaults`).
* Any sklearn regressor instance works: `Estimator(model, HistGradientBoostingRegressor())`.
* `sl.register(name, build, defaults, space, gpu)` adds a learner; `build(device, seed, **params)`
  returns an object with `fit(X, Y, X_val=None, Y_val=None)` and `predict(X)`. Set
  `early_stopping = True` on it to receive a validation split.
* Inputs are standardized moments; targets are parameters scaled to [0, 1]. Predictions are
  clipped to the box (`clip=False` to disable).

### Tuning

`Estimator(..., tune=True)` runs `simlearn.tune` before training, scored by unit-scale RMSE on a
20% holdout of the simulations (simulations are i.i.d., so the holdout is a clean validation set).

* **search** — `"halving"` (default): 27 random candidates from the learner's `space` are trained on
  1/9 of the training split, the best 9 on 1/3, the best 3 on all of it. About as costly as 9 full
  trainings, and the winner is picked at full size (the best network size grows with L).
  `"random"` (20 full-size candidates) and `"grid"` are also available.
* **timeout** — seconds; no new candidate starts after it (`tune={"timeout": 300}`).
* **validation** — `"holdout"` or `"cv"` (k-fold; worth it only when simulating is expensive).
* **space** — your own ranges, required for sklearn regressors passed as instances:
  `tune={"space": {"max_depth": [3, 5, None], "learning_rate": loguniform(0.02, 0.3)}}`.

Trials are kept in `est.trials_` (one row per candidate and rung); tuning time is in
`est.timings["tune"]`. Tuning only shrinks the learner's approximation error: if learning curves of
several learners are flat at the same level, improve the moments instead.

## 5. Uncertainty

* **Posterior SD** (`se="posterior"`, default): for the `nn` Gaussian head, its variance output;
  otherwise `CrossFitVariance`: K-fold out-of-fold residuals r = θ − f₋ₖ(m), then a regression of
  r² on m. Out-of-fold matters: flexible learners nearly interpolate their training data, so
  in-sample residuals would make the variance far too small. Fitted lazily on first use.
* **Parametric bootstrap** (`se="bootstrap"`): simulate B datasets at θ̂ (one vectorized call),
  re-estimate, report SD, the bias estimate mean(θ̂*) − θ̂, and the *basic* interval
  [2θ̂ − q₉₇.₅, 2θ̂ − q₂.₅], which corrects for the estimator's shrinkage.

Posterior intervals are calibrated *on average over the prior*; at a fixed truth neither method is
guaranteed. Always check coverage with `evaluate(..., truth=..., se=...)`.

## 6. Evaluation

`evaluate(estimators, n, truth=None, benchmark=None, se=None, simulator=None)`
simulates `n` fresh datasets once; every estimator and the benchmark see the same data.

* `truth=None`: test set from the prior → `nrmse` (RMSE / box width), `r2` (vs the prior mean).
* `truth=...`: Monte Carlo at a fixed θ → `bias`, `sd`, `rmse`, `coverage`, `width`.
* `benchmark`: `"model"` (the model's `benchmark`), `"smm"` (generic simulated method of moments
  using the model's simulator and moments; `benchmark_options={"R": ..., "weighting": ...}`),
  `"prior"`, or a function `(model, data) -> [B, p]`. Computed per model, so moment-set variants
  get their own GMM. Slow benchmarks (per-dataset MLE, SMM) run in parallel automatically; when the
  model lives on a GPU they run on CPU copies of it (`model.to("cpu")`) spread over the cores, which
  beats a GPU for many small sequential optimizer steps.
* `simulator=`: evaluate on data from another model (misspecification).

`compare(model_or_variants, learners, L, ...)` fits every learner at every budget on nested
subsets of shared simulations and evaluates all of them together. Variants of one simulator
(a dict of models with different moments) see identical data.

A `Report` has `metrics` (one row per estimator × parameter, including `average`),
`predictions` (per dataset), `timings` (simulate / tune / train / uncertainty / per-dataset
predict and benchmark cost / break-even number of datasets) and `config`. `report.table()` is the
compact view; `Report.concat` stacks reports; `report.save(dir)` writes CSV + JSON.

Plots (`sl.plots`): `learning_curve`, `time_accuracy`, `heatmap`, `estimates`,
`predicted_vs_true`, `coverage`, `loss_curve`.

## 7. Performance checklist

1. Vectorize `simulate` across datasets. Loops over time periods or search steps are fine; loops
   over datasets are not.
2. Keep moments as tensor operations; they run on the simulation device.
3. Simulate once, reuse `Simulations` for every learner and budget (`sims[:L]`).
4. Defaults are automatic (`chunk="auto"`, `n_jobs="auto"`): parallel processes start only when the
   work is slow. Lower `simlearn.backend.PARALLEL_AFTER` to go parallel sooner in a long session.
5. GPU → `nn`/`xgb` learners; chunks are already large.
6. Cheapest learners first: `ridge` and `lgbm` train in seconds; check with `compare` whether
   `nn` is worth its cost on your model.
