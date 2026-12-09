# Changelog

## 0.5.0

### New

* `nn` and `setnet` accept `compile=True` for `torch.compile` and `amp=True` for CUDA bfloat16
  mixed precision. `Model(compile=True)` compiles the simulator. Compilation falls back to
  eager execution with a warning when unavailable.
* `design="sobol"` draws training parameters from a scrambled Sobol sequence in
  `Model.sample_prior`, `Model.simulate_moments`, `Estimator` and `compare`.

### Changed

* Local refinement warm-starts `nn` and `setnet` from the previous round by default. It adjusts
  the weights for the new box, records `warm` in the round table and accepts `warm_start=False`.
* `evaluate(..., refine=...)` can refine independent datasets in parallel on the CPU.
* Neural predictions run under PyTorch inference mode.
* The SetNet bootstrap predicts in chunks and retains the parameter draws, reducing peak memory
  for batched bootstrap intervals.

### Fixed

* Automatic fit-cache loading accepts the current estimator format. Explicit `Estimator.load`
  still supports older estimator files. Use a private cache directory because estimators contain
  pickles.
* Fit cache keys distinguish cold starts from warm starts and account for the source network's
  weights and scaling.

## 0.4.0

### New

* **Set network** (`learner="setnet"`): DeepSets learner that learns its own moments from a
  dataset's units. φ = one hidden layer of 128 → K features per unit (K = 6 × the number of
  parameters by default), pooled by `"mean+max"` (or `"mean"`, `"max"`), then ρ = one hidden layer
  of 128. Models opt in with `units(data)` and optional `unit_covariates`; units are stored
  compactly (uint8 when they are small integers). `MixedLogit` has units.
* **Local refinement**: `Estimator.refine(data)` and `sl.refine` retrain on a small box around one
  dataset's estimate. Box from the 99% bootstrap interval × 1.5 (default) or ± 4 validation RMSEs,
  with an edge check that widens a box that missed. `evaluate(..., refine=...)` reports nRMSE,
  box coverage and seconds per round (`Report.refinement_table()`, `sl.plots.refinement`).
* **Corner cases**: `Model.corner_cases(moments)` drops uninformative simulated datasets before
  training (`est.n_dropped_`).
* **Fit cache**: `fit(..., cache="dir")` reloads an identical fit (`est.from_cache_`).
* **Metrics**: Monte Carlo standard errors (`rmse_se`, `bias_se`, `coverage_se`), the learner's
  validation RMSE (`val_rmse`, `rmse_vs_val`) and `euclidean_rmse`. `Report.load`.
* **Validation RMSE** for every learner: `est.val_rmse_` (per parameter, parameter units).
* Edge warning when an estimate sits at the edge of the box.
* `sl.__version__`; documentation website (`python docs/build_site.py`).

### Changed

* `summary(data)` now defaults to the **parametric bootstrap** (`se="bootstrap"`): columns
  `estimate, se, bias, rmse, ci_lo, ci_hi`. The learned posterior SD is `se="posterior"`.
* Smaller default networks: `nn` has 2 hidden layers of 128 and predicts the parameters only
  (`loss="mse"`); the variance output is opt-in with `loss="gaussian"`.
* Every learner trains on the same 90% of the simulations and is validated on the last 10%
  (`val_frac`); tuning still uses all of them.
* **Polynomial ridge** rewritten in PyTorch: runs on the GPU, chooses the penalty separately for
  each parameter (on the validation split, or by GCV), and refuses degree/moment combinations with
  more than `max_terms` terms.
* Estimators save with `torch.save` and load onto any device: `Estimator.load(path, device="auto")`.
  Training data are left out unless `save(..., training_data=True)`. Files from 0.3 still load.
* Apple silicon: networks train on MPS automatically.

### Removed

* The CatBoost learner (`xgb` and `lgbm` cover gradient boosting).
