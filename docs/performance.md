# Speed, saving and caching

simlearn picks fast settings by itself. This page explains what it does, and the few knobs worth
knowing when a model is slow.

## Devices

| work | runs on |
|---|---|
| simulation and moments | the model's device: CUDA if available, otherwise the CPU |
| `nn`, `setnet` | CUDA, or Apple's GPU (MPS), otherwise the CPU |
| `xgb`, `ridge` | CUDA, otherwise the CPU |
| `lgbm`, `rf`, `knn` | the CPU, all cores |
| benchmarks (MLE, SMM) | the CPU, in parallel |

Everything defaults to `device="auto"`. Pass `device="cpu"` to a model or an estimator to override
it. If the GPU runs out of memory, simulation retries with smaller chunks and network inputs fall
back to the CPU.

## Simulation

`simulate_moments` (and `fit`, which calls it) splits the work into chunks:

* `chunk="auto"`: 4,096 datasets per chunk on the CPU, 32,768 on a GPU, 256 for simulators that
  are not vectorized. The raw simulator output is processed one chunk at a time. The returned
  moments and any requested units are kept in CPU memory for the full run.
* `n_jobs="auto"`: the first chunk runs and is timed. If the rest would take more than 10 seconds
  (`sl.backend.PARALLEL_AFTER`), it is spread over all CPU cores; otherwise it stays serial,
  because starting workers costs a few seconds. `n_jobs=1` forces serial and `n_jobs=-1` all cores.
* Every chunk has its own seed, so results are identical serial or parallel.

### Sobol designs

The default draws θ independently and uniformly in the box. `design="sobol"` draws a scrambled
Sobol sequence for more even coverage. Use budgets that are powers of two to retain the sequence's
balance. Compare validation error at the same `L` to see whether it helps your model.

```python
sims = model.simulate_moments(16_384, design="sobol")
est = sl.Estimator(model, "nn", design="sobol").fit(sims=sims)   # refinement rounds use it too
report = sl.compare(model, ["nn", "ridge"], L=[4_096, 16_384], design="sobol")
```

### Compiling the simulator

`Model(compile=True)` (or `model.compile = True`) runs `simulate` through `torch.compile`. It can
fuse chains of element-wise operations. Random draws and loops whose length depends on the data
can split the compiled graph, so benchmark your simulator. Compilation needs a working backend.
If compilation fails, simlearn warns once and restarts the simulation with the same seed.

## Parallel Monte Carlo refinement

`evaluate(..., refine=..., n_jobs="auto")` can refine independent datasets in parallel when the
estimator and simulator use the CPU. `n_jobs=1` runs them serially. Time the entire call to measure
the gain, since the per-dataset `seconds` in `report.refinement` include time spent sharing the CPU.

## Caching

Simulating and training are the expensive steps. Both can be cached on disk. Fit cache keys
include the model's code and settings, the learner and its hyperparameters, the seed, training
data or simulation settings, and any warm-start weights and scaling.

```python
sims = model.simulate_moments(50_000, cache="sim_cache")      # reloads on the second call
est = sl.Estimator(model, "nn").fit(L=50_000, cache="fit_cache")
est.from_cache_                                               # True if it was loaded
```

Cached simulations are plain arrays (`.npz`). Cached estimators are pickles that `fit` loads
automatically. **Use a cache folder that only you can write to.**

## Saving and loading

```python
est.save("probit_nn.pt")
est = sl.Estimator.load("probit_nn.pt")            # device="auto": onto a GPU if there is one
```

The file holds the model and the trained learner, so it loads on any machine, including a model
trained on a GPU loaded on a laptop without one. Models defined in a notebook are saved by value.

The training simulations are left out to keep files small. They are only needed for a posterior
SD that was not computed before saving. Keep them with `est.save(path, training_data=True)`; the
bootstrap never needs them.

Saved estimators are pickles: **only load files you trust**.

Evaluation reports save as plain CSV and JSON: `report.save("results/run1")` and
`sl.Report.load("results/run1")`.

## Making a slow model fast

1. **Vectorize `simulate` across datasets.** Loops over time periods or search steps are fine;
   loops over datasets are what makes simulation slow.
2. **Compute moments with tensor operations** inside `moments`; they run on the GPU with the
   simulation.
3. **Simulate once, reuse often.** Fit every learner and budget from the same `Simulations`
   (`sims[:5000]`).
4. **If you cannot vectorize**, set `vectorized = False`: chunks of 256 datasets spread over all
   cores automatically.
5. **Try cheap learners first.** `ridge` and `lgbm` train in seconds. `compare` shows whether `nn`
   is worth its cost on your model.
6. **On a GPU, use large budgets.** Simulation in chunks of 32,768 makes 200,000 simulations cheap.

## Long runs: compile and mixed precision

Two learner options for `nn` and `setnet`, off by default because they only pay off on long runs:

| option | what it does | worth it when |
|---|---|---|
| `compile=True` | compiles the network with `torch.compile` | runs long enough to make up the initial compilation cost |
| `amp=True` | trains and predicts in bfloat16 mixed precision on a CUDA GPU | hardware with fast bfloat16 math, especially for `setnet` |

```python
est = sl.Estimator(model, "setnet", {"compile": True, "amp": True}).fit(L=30_000)
```

Like the compiled simulator, `compile=True` falls back to normal execution, with a warning, where
compiling is unavailable. Saved estimators drop the compiled version and compile again after
loading.

## A timing breakdown

Every estimator records where its time went:

```python
est.timings          # {"simulate": 4.1, "train": 21.5, ...} in seconds
est.steps_           # early stopping: (best epoch or tree count, maximum allowed)
```
