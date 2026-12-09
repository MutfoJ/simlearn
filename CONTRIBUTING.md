# Contributing

* Read `README.md` and the pages in `docs/` first; they describe the design and the API.
* Keep the package small and readable: short modules, plain functions, docstrings that explain
  *why*. No new dependencies beyond numpy, scipy, pandas, scikit-learn, torch, matplotlib, joblib
  and cloudpickle (xgboost and lightgbm are optional and imported lazily).
* Randomness goes through `RNG` / `derive_seed`; simulation must stay reproducible for a given
  `(seed, chunk)` and identical between serial and parallel runs.
* Public outputs are pandas objects labelled with parameter / moment names.
* Before committing: `ruff check simlearn tests`, `pytest`, and for statistical changes
  `pytest -m slow`. Notebooks in `notebooks/` are tutorials; re-execute them after API changes.
* Documentation: edit the Markdown in `docs/`, then `python docs/build_site.py` builds the website
  into `site/` (preview with `python -m http.server -d site`). Record user-facing changes in
  `CHANGELOG.md` and bump `simlearn/_version.py`.
