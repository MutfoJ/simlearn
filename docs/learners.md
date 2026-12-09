# Learners

The learner is the machine-learning model that maps moments to parameters. Pick it by name; the
defaults are chosen to work without tuning.

```python
est = sl.Estimator(model)                        # "nn", the default
est = sl.Estimator(model, "ridge")               # by name
est = sl.Estimator(model, "nn", {"width": 256})  # change a default
```

| name | what it is | trains on | good for |
|---|---|---|---|
| `nn` *(default)* | neural network: 2 hidden layers of 128 | GPU or CPU | most models; the method of Wei and Jiang |
| `setnet` | set network: learns its own moments from the raw units | GPU or CPU | data made of many similar units (consumers, markets) |
| `ridge` | polynomial ridge regression (degree 2) | GPU or CPU | a fast, smooth baseline; often surprisingly strong |
| `xgb` | XGBoost gradient boosting | GPU or CPU | many moments, threshold-like effects |
| `lgbm` | LightGBM gradient boosting | CPU | the fastest booster on large budgets |
| `rf` | random forest | CPU, all cores | robust, little tuning |
| `knn` | k-nearest neighbours | CPU | a simple reference (close to ABC) |

All learners see the same inputs: moments standardized to mean 0 and SD 1, and parameters rescaled
to [0, 1] over the prior box. A random 10% of the simulations (`val_frac=0.1`) is held out to
stop training at the right time and to report the validation RMSE `est.val_rmse_` (per parameter,
in parameter units).

The defaults of any learner: `sl.LEARNERS["nn"].defaults`.

## Neural network

`nn` is a multilayer perceptron: the standardized moments go through two hidden layers of 128 ReLU
units to one output per parameter. It trains with AdamW and stops early when the validation loss
has not improved for 30 epochs, keeping the best weights.

| setting | default | meaning |
|---|---|---|
| `width`, `depth` | 128, 2 | units per hidden layer, number of hidden layers |
| `lr`, `weight_decay` | 0.002, 0.0001 | AdamW learning rate (lowered on plateaus) and weight decay |
| `batch_size` | `"auto"` | grows with the number of simulations |
| `epochs`, `patience` | 500, 30 | maximum epochs; early-stopping patience |
| `activation` | `"relu"` | also `"gelu"` or `"tanh"` |
| `loss` | `"mse"` | `"gaussian"` adds a second output per parameter: its variance |
| `compile` | `False` | compile the network with `torch.compile` (see [speed](performance.md#long-runs-compile-and-mixed-precision)) |
| `amp` | `False` | bfloat16 mixed precision on a CUDA GPU |

The network predicts only the parameters by default. If you also want it to learn its own
uncertainty, ask for the Gaussian loss (Wei and Jiang's loss C2):

```python
est = sl.Estimator(model, "nn", {"loss": "gaussian"})
est.fit(L=20_000).summary(data, se="posterior")      # SD from the variance output
```

## Set network

When a dataset is a set of exchangeable units (consumers, households, markets), the set network
skips hand-made moments and learns its own:

1. **φ** reads every unit: d inputs, one hidden layer of 128, then K features. The same φ is
   applied to every unit.
2. **Pooling** averages and maximizes each feature over the units: 2K learned moments.
3. **ρ** maps the learned moments to θ: one hidden layer of 128, then one output per parameter.

φ and ρ train together, so φ learns the features whose averages and maxima predict θ best.
Shuffling the units cannot change the estimate, and the number of weights does not grow with the
number of units.

```python
from simlearn.models import MixedLogit

model = MixedLogit(n=500)                          # has a units(data) method
est = sl.Estimator(model, "setnet").fit(L=20_000)  # simulates the units for you
est.summary(model.sample_data(seed=1))
```

| setting | default | meaning |
|---|---|---|
| `K` | `0` | features per unit; 0 means `k_per_parameter` × the number of parameters |
| `k_per_parameter` | 6 | so a 4-parameter model gets K = 24 |
| `pooling` | `"mean+max"` | also `"mean"` (K moments) or `"max"` |
| `unit_width`, `unit_depth` | 128, 1 | the size of φ |
| `width`, `depth` | 128, 1 | the size of ρ |
| `lr`, `batch_size`, `epochs`, `patience` | 0.001, 64, 300, 30 | training |
| `loss` | `"mse"` | `"gaussian"` adds variance outputs, as for `nn` |
| `compile`, `amp` | `False`, `False` | the same compilation and mixed-precision options as `nn` |

The model must define `units(data)`; see [units](models.md#units-for-the-set-network). Unit
covariates declared on the model are appended to every unit automatically.

## Polynomial ridge

`ridge` fits a ridge regression on all moments, their squares and pairwise products
(`degree=2`), standardized. The penalty is chosen **separately for every parameter** on the
validation split, so a well-identified parameter is not over-smoothed because another one is
noisy. It trains in seconds, on the GPU when there is one.

| setting | default | meaning |
|---|---|---|
| `degree` | 2 | 1 is plain ridge; 3 grows fast with the number of moments |
| `alphas` | 19 values from 10⁻⁶ to 10³ | penalties to choose from |
| `max_terms` | 20,000 | refuses degree/moment combinations with more terms than this |

With 100 moments, degree 2 makes 5,150 terms and degree 3 makes 176,850. That is why `max_terms`
stops you with a clear error rather than running out of memory.

## Gradient boosting, forests, neighbours

`xgb` and `lgbm` (install the `boost` extra) grow up to 2,000 trees with learning rate 0.05 and stop
early on the validation split. `rf` grows 200 trees with leaves of at least 5 simulations. `knn`
averages the 20 nearest simulations, weighted by distance.

## Any scikit-learn regressor

Pass an instance. Single-output regressors are wrapped automatically, one per parameter.

```python
from sklearn.ensemble import HistGradientBoostingRegressor
est = sl.Estimator(model, HistGradientBoostingRegressor(max_iter=300)).fit(L=20_000)
```

## Your own learner

Register a builder that returns an object with `fit(X, Y, X_val=None, Y_val=None)` and
`predict(X)`. Defaults and a search space make it usable by name and by the tuner:

```python
from sklearn.ensemble import ExtraTreesRegressor

sl.register(
    "et",
    lambda device, seed, **p: sl.SklearnLearner(ExtraTreesRegressor(random_state=seed, **p)),
    defaults={"n_estimators": 300, "min_samples_leaf": 3, "n_jobs": -1},
    space={"min_samples_leaf": [1, 3, 10], "max_features": [0.5, 1.0]},
)
est = sl.Estimator(model, "et")
```

Set `uses_validation = True` (or `early_stopping = True`) on your learner class to receive the
validation split in `fit`.

## Tuning

`tune=True` searches the learner's hyperparameters before training, by **successive halving**: 27
random candidates train on 1/9 of the data, the best 9 on 1/3, the best 3 on all of it. That costs
about 9 full trainings, and the winner is picked at full size.

```python
est = sl.Estimator(model, "lgbm", tune=True).fit(L=20_000)
est.params_          # the chosen hyperparameters
est.trials_          # every candidate: its size, validation RMSE and seconds
```

| option | example | meaning |
|---|---|---|
| `timeout` | `tune={"timeout": 300}` | no new candidate starts after 300 seconds |
| `search` | `{"search": "random", "n_trials": 20}` | random or `"grid"` search instead of halving |
| `validation` | `{"validation": "cv"}` | k-fold cross-validation instead of one holdout |
| `space` | `{"space": {"max_depth": [3, 5, None]}}` | your own ranges (required for sklearn instances) |

Tuning usually changes little: the defaults are close to the best for most models. When several
learners reach the same accuracy, more simulations or better moments are what help.

## Which learner?

1. Start with the default `nn` and a quick `ridge` as a baseline.
2. If your data are many similar units and you are unsure which moments to use, try `setnet`.
3. Let the data decide: `sl.compare(model, ["nn", "ridge", "lgbm"], L=[5_000, 20_000])` trains every
   learner at every budget on the same simulations and scores them on the same test datasets (see
   [evaluation](evaluation.md#learning-curves)).
