# simlearn

**Estimate the parameters of any model you can simulate.**

simlearn draws parameter values from a box you choose, simulates a dataset for each draw,
summarizes every dataset by a few statistics (moments), and trains a machine-learning model to map
those statistics back to the parameters. Applied to your real data, that trained model is your
estimator. This is the method of Wei and Jiang (2025, *Marketing Science*).

```python
import simlearn as sl
from simlearn.models import Probit

model = Probit(n=500)                     # or your own model, about 15 lines
est = sl.Estimator(model).fit(L=20_000)   # simulate 20,000 datasets, train
est.summary(model.sample_data(seed=1))    # estimates with standard errors
```

No likelihood and no optimizer: once trained, an estimate is a single prediction, so bootstraps,
Monte Carlo studies and estimating many markets cost almost nothing.

## When it is a good fit

* **The likelihood is hard or slow**: simulated choice models, consumer search, dynamic models,
  distributions without a closed-form density.
* **You estimate many times**: bootstraps, Monte Carlo studies, one estimate per market or per
  period.
* **You want a check on a classical estimator**: every built-in model ships its OLS, MLE or GMM
  benchmark, and a generic simulated method of moments works for any model.

It is a weaker fit when the likelihood is cheap and well behaved (maximum likelihood is then
efficient and simpler), or when there are dozens of parameters: simulations spread over a large box
become thin, so you need many more of them (local refinement helps).

## How it works

1. **Simulate.** Draw θ from the prior box Θ and simulate one dataset per draw.
2. **Summarize.** Compute the moments of every dataset: means, variances, covariances, shares,
   quantiles. The set network can learn its own moments from the raw units instead.
3. **Learn.** Train a learner (neural network, gradient boosting, forest, polynomial ridge, any
   scikit-learn regressor) to predict θ from the moments. With enough simulations it learns
   E[θ | moments].
4. **Estimate.** Compute the same moments on your data and predict.

Two optional steps sharpen and check the answer:

5. **Refine.** Train again on a small box around your estimate, where every simulation is close to
   the truth.
6. **Check.** Measure accuracy, bias and interval coverage on fresh simulations, against a
   classical estimator.

## What is included

* Seven learners with sensible defaults, plus any scikit-learn regressor or your own, and
  one-flag hyperparameter tuning.
* Parametric bootstrap standard errors by default (with the estimator's bias and a bias-corrected
  interval), and learned posterior standard deviations as an alternative.
* Local refinement with automatic box choice and a check that the box did not miss the truth.
* Evaluation: test sets over the prior, Monte Carlo studies at a fixed truth, coverage, Monte Carlo
  standard errors of every metric, learning curves, timings, plots.
* Speed without settings: vectorized simulation on CPU or GPU in automatically sized chunks,
  parallel processes when a simulator is slow, caching of simulations and fitted estimators.

## Where next

* [Install](install.md) the package.
* Work through the [quickstart](quickstart.md): a full estimation in five minutes.
* Write your own model: [models and moments](models.md).
* Pick a learner: [learners](learners.md).

## Citing

Wei, Y. and Jiang, Z. (2025). Estimating parameters of structural models using neural networks.
*Marketing Science*, 44(1).

simlearn is written by Dragos Florin Vasile and Alan Wong (Toulouse School of Economics).
