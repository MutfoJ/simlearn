# Install

simlearn needs Python 3.10 or newer. It installs from GitHub with pip:

```bash
pip install "simlearn @ git+https://github.com/MutfoJ/simlearn"
```

Add XGBoost and LightGBM (the `xgb` and `lgbm` learners) with the `boost` extra:

```bash
pip install "simlearn[boost] @ git+https://github.com/MutfoJ/simlearn"
```

Check that it works, and which device it will use:

```python
import simlearn as sl
print(sl.__version__, sl.get_device())      # e.g. 0.4.0 cpu
```

## Choose your PyTorch

simlearn runs on PyTorch. pip installs the default build for your platform, which is large on
Linux because it bundles CUDA. Pick the build you need **before** installing simlearn:

| your machine | install first | what simlearn does |
|---|---|---|
| laptop or server without a GPU | `pip install torch --index-url https://download.pytorch.org/whl/cpu` | simulates and trains on the CPU, using every core |
| NVIDIA GPU | the CUDA build from [pytorch.org](https://pytorch.org/get-started/locally/) | simulates and trains on the GPU |
| Mac with Apple silicon | `pip install torch` | simulates on the CPU, trains the networks on the GPU (MPS) |
| Google Colab | nothing, PyTorch is preinstalled | uses the GPU if the runtime has one |

You never have to pass a device: everything defaults to `device="auto"`, which picks CUDA, then
Apple's GPU for the learners, then the CPU.

## Google Colab

```python
!pip install -q "simlearn[boost] @ git+https://github.com/MutfoJ/simlearn"
import simlearn as sl
sl.get_device()          # device(type='cuda') on a GPU runtime
```

## Optional extras

| extra | adds | for |
|---|---|---|
| `boost` | xgboost, lightgbm | the `xgb` and `lgbm` learners |
| `docs` | markdown, pygments | building this website |
| `dev` | pytest, nbclient, nbformat, ipykernel, ruff | running the tests and notebooks |
| `all` | all of the above | development |

## For development

```bash
git clone https://github.com/MutfoJ/simlearn
cd simlearn
pip install -e ".[all]"
pytest                 # fast tests, about a minute
pytest -m slow         # statistical validation and the tutorial notebooks
```
