# Contributing

* Read `README.md` and `docs/guide.md` first; they describe the design.
* Keep the package small and readable: short modules, plain functions, docstrings that explain
  *why*. No new dependencies beyond numpy, scipy, pandas, scikit-learn, torch, matplotlib, joblib
  and cloudpickle (xgboost, lightgbm and catboost are optional and imported lazily).
* Randomness goes through `RNG` / `derive_seed`; simulation must stay reproducible for a given
  `(seed, chunk)` and identical between serial and parallel runs.
* Public outputs are pandas objects labelled with parameter / moment names.
* Before committing: `ruff check simlearn tests`, `pytest`, and for statistical changes
  `pytest -m slow`. Notebooks in `notebooks/` are tutorials; re-execute them after API changes.
