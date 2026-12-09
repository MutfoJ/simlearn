# Questions

## How do I choose the prior box?

Wide enough that you are sure it contains the truth, and no wider. Every simulation outside the
plausible region is wasted, and estimates are kept inside the box. Use economic restrictions (a
price coefficient is negative), published estimates, or a quick classical estimate. If an estimate
lands at the edge of the box, simlearn warns you. Widen that parameter's range and retrain.

## How many simulations do I need?

Start with 20,000 and check. The validation RMSE (`est.val_rmse_`) tells you how accurate the
estimator is on average. A learning curve tells you whether more simulations would help:

```python
cmp = sl.compare(model, ["nn"], L=[5_000, 20_000, 80_000])
sl.plots.learning_curve(cmp)
```

If the curve is still falling, simulate more. If it is flat, the moments are the limit.
[Refinement](refinement.md) gets the effect of many more simulations near your estimate.

## Which learner should I use?

The default `nn` works for most models. Try `ridge` alongside it: it trains in seconds and is
often close. Use `setnet` when your data are many similar units and you are unsure which moments
to compute. See [which learner](learners.md#which-learner).

## Can I use simlearn instead of PyBLP for a BLP model?

For a standard BLP demand model, use PyBLP. It is built for exactly that model (the contraction
mapping, optimal instruments, supply side, micro moments) and is fast and well tested.

simlearn is worth it when your model leaves what PyBLP supports: a different consumer search or
learning process, a different equilibrium, nonstandard heterogeneity. It also helps when you need
many re-estimations. You then write a simulator of the whole market: draw consumers and demand
shocks, compute choices (and prices, if they come from an equilibrium) given θ. You also pick
moments: market shares, their covariances with characteristics and instruments, and the
regression coefficients you would report anyway. Then the workflow is the same as for any model.
Checking it against PyBLP on a standard specification first is a good test of your simulator.

## Why does my estimate sit at the edge of the box?

Either the truth is outside the box (widen it), or the data barely identify that parameter, so the
estimator falls back on the prior. A large bootstrap `se` or a wide posterior SD points to the
second case.

## The estimates shrink towards the middle of the box. Is that a bug?

No. The learner estimates E[θ | moments], a posterior mean under the box prior. When the moments
are not very informative, it pulls towards the middle. The bootstrap measures this (`bias`), its
interval corrects for it, and more informative moments or more simulations reduce it.

## Are results reproducible?

Yes, for a given `seed`: simulation gives identical results whatever the number of processes or
the chunk order. Training on a GPU can differ in the last digits between runs, as with any PyTorch
code.

## My GPU runs out of memory.

Simulation halves its chunk size and retries by itself. For the set network, which keeps every
dataset's units, lower `batch_size` in `params` or simulate fewer datasets per call. Network inputs
that do not fit on the GPU are kept on the CPU and sent batch by batch.

## Can I estimate many datasets at once?

Yes. Stack them along a first dimension and pass `batched=True`:

```python
many = model.sample_data(n_datasets=100, seed=1)
est.summary(many, batched=True)          # one block of rows per dataset
```

## Is loading a saved estimator safe?

Saved estimators are pickles, which can run code when loaded. Only load files you made or trust.
`fit(cache=...)` automatically loads estimator pickles, so use a cache directory only you can
write to. Cached simulations are stored separately as `.npz` arrays.

## How do I cite it?

Cite the method: Wei, Y. and Jiang, Z. (2025). Estimating parameters of structural models using
neural networks. *Marketing Science*, 44(1). Please also mention the package.
