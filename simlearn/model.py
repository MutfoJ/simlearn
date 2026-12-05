"""Structural models: prior box, simulator and moments, plus fast simulation of
(parameter, moment) training pairs."""

import copy
import inspect
import warnings
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from .backend import RNG, Timer, derive_seed, get_device, pmap
from .moments import MomentBuilder


class Model:
    """Base class for a structural model. A subclass declares

    * ``params``: ``{name: (low, high)}``, the uniform prior box Θ;
    * ``simulate(theta, rng)``: ``theta`` is a ``[B, p]`` tensor; return a dict of
      arrays with leading dimension B (one simulated dataset per row);
    * ``moments(data, M)``: add summary statistics with the
      :class:`~simlearn.moments.MomentBuilder` ``M`` (or return a ``[B, k]``
      tensor, or set ``moments = "auto"``);

    and optionally ``truth`` (for Monte Carlo studies) and ``benchmark(data)``,
    a classical estimator (OLS, MLE, GMM...) returning a ``[B, p]`` array.

    Set ``vectorized = False`` if ``simulate`` can only handle one parameter vector
    at a time: it then receives a ``[p]`` tensor and returns unbatched arrays.

    >>> class Normal(Model):
    ...     params = {"mu": (-1, 1), "sigma": (0.5, 2)}
    ...     def simulate(self, theta, rng):
    ...         return {"y": theta[:, :1] + theta[:, 1:] * rng.normal(len(theta), 50)}
    ...     def moments(self, data, M):
    ...         M.mean(data["y"], "y").var(data["y"], "y")
    >>> sims = Normal(device="cpu").simulate_moments(100)
    >>> sims.moments.shape
    (100, 2)
    """

    params: dict = {}
    truth: dict | None = None
    vectorized = True

    def __init__(self, device="auto", dtype=torch.float32):
        if not self.params:
            raise ValueError("Declare params = {name: (low, high), ...} on the model")
        self.device, self.dtype = get_device(device), dtype
        self.param_names = list(self.params)
        bounds = np.asarray(list(self.params.values()), dtype=float)
        self.lower, self.upper = bounds[:, 0], bounds[:, 1]
        if not np.all(self.upper > self.lower):
            raise ValueError("Every prior bound needs low < high")

    # -- to be provided by subclasses ---------------------------------------------
    def simulate(self, theta, rng):
        raise NotImplementedError("Implement simulate(theta, rng)")

    def moments(self, data, M):
        raise NotImplementedError('Implement moments(data, M) or set moments = "auto"')

    def benchmark(self, data):
        raise NotImplementedError(f"{type(self).__name__} has no benchmark; try benchmark='smm'")

    # -- small helpers -------------------------------------------------------------
    @property
    def width(self):
        return self.upper - self.lower

    def to(self, device):
        """A copy of the model on ``device``. Tensor attributes (also inside dicts,
        lists and tuples) are moved; the original model is unchanged."""
        clone = copy.copy(self)
        target = get_device(device)
        for name, value in vars(self).items():
            setattr(clone, name, _move(value, target))
        clone.device = target
        return clone

    def tensor(self, x):
        """Convert to a tensor on the model's device and dtype."""
        return torch.as_tensor(x, device=self.device, dtype=self.dtype)

    def rng(self, seed=0):
        """A random generator on the model's device (e.g. to draw fixed covariates)."""
        return RNG(seed, self.device, self.dtype)

    def to_unit(self, theta):
        """Map parameters to [0, 1] coordinates of the prior box."""
        return (np.asarray(theta, dtype=float) - self.lower) / self.width

    def from_unit(self, unit):
        """Map [0, 1] box coordinates back to parameters."""
        return self.lower + np.asarray(unit, dtype=float) * self.width

    def sample_prior(self, L, seed=0):
        """``[L, p]`` draws from the uniform prior box."""
        return self.from_unit(np.random.default_rng(derive_seed(seed, 0)).random((L, len(self.lower))))

    def theta(self, values=None):
        """Parameter vector from a dict, a sequence, or (default) the model's truth."""
        values = self.truth if values is None else values
        if values is None:
            raise ValueError("Pass parameter values or declare truth on the model")
        if isinstance(values, dict):
            values = [values[name] for name in self.param_names]
        values = np.asarray(values, dtype=float).reshape(-1)
        if len(values) != len(self.param_names):
            raise ValueError(f"Expected {len(self.param_names)} parameter values")
        return values

    # -- simulation ----------------------------------------------------------------
    def simulate_batch(self, theta, seed=0):
        """Simulate one dataset per row of ``theta`` (``[B, p]``); returns a dict."""
        rng = self.rng(seed)
        theta = self.tensor(np.atleast_2d(theta))
        with torch.no_grad():
            if self.vectorized:
                return self.simulate(theta, rng)
            rows = [self.simulate(row, rng) for row in theta]
            return {k: torch.stack([self.tensor(r[k]) for r in rows]) for k in rows[0]}

    def sample_data(self, theta=None, seed=0, n_datasets=None):
        """Simulate observed-style data at ``theta`` (default: the truth).

        Returns one dataset without a batch dimension, exactly like real data,
        or ``n_datasets`` datasets stacked along a leading dimension.
        """
        rows = np.tile(self.theta(theta), (n_datasets or 1, 1))
        data = self.simulate_batch(rows, seed)
        return data if n_datasets else {k: v[0] for k, v in data.items()}

    def moment_matrix(self, data, batched=False):
        """Moments of observed data → ``(numpy [B, k], names)``.

        ``batched=False`` (default) treats ``data`` as a single dataset.
        """
        data = {k: torch.as_tensor(v, device=self.device) for k, v in data.items()}
        if not batched:
            data = {k: v.unsqueeze(0) for k, v in data.items()}
        size = next(v.shape[0] for v in data.values() if v.ndim > 0)
        with torch.no_grad():
            matrix, names = self._moments(data, size)
        return matrix.detach().cpu().numpy().astype(np.float32), names

    def _moments(self, data, size):
        M = MomentBuilder(size, self.device, self.dtype)
        if self.moments == "auto":
            M.auto(data, getattr(self, "covariates", None))
        else:
            builder_style = len(inspect.signature(self.moments).parameters) >= 2
            out = self.moments(data, M) if builder_style else self.moments(data)
            if out is not None and out is not M:
                M.add(out, "m")
        return M.build()

    def simulate_moments(self, L=None, seed=0, *, theta=None, chunk="auto", n_jobs="auto", cache=None):
        """Simulate training pairs: draw θ from the prior (or use ``theta``),
        simulate one dataset per θ and compute its moments.

        Work is split into chunks of ``chunk`` datasets, each with its own seed,
        so results are reproducible for a given ``(seed, chunk)`` whatever
        ``n_jobs`` is. ``chunk="auto"``: 4096 on CPU, 32768 on CUDA (halved if
        the GPU runs out of memory), 256 for non-vectorized simulators.
        ``n_jobs="auto"`` runs chunks in parallel CPU processes when the serial
        run would be slow (see :func:`simlearn.backend.pmap`); ``1`` = serial,
        ``-1`` = all cores; CUDA chunks always run one after another.
        ``cache="dir"`` stores the result and reloads it when called again with
        identical settings.
        """
        theta = self.sample_prior(L, seed) if theta is None else np.atleast_2d(np.asarray(theta, float))
        size = resolve_chunk(self, chunk)
        if cache is not None:
            path = Path(cache) / f"{_cache_key(self, theta, seed, size)}.npz"
            if path.exists():
                return Simulations.load(path)
        with Timer(self.device) as timer:
            while True:
                try:
                    outputs = _simulate_chunks(self, theta, seed, size, n_jobs)
                    break
                except torch.cuda.OutOfMemoryError:
                    if chunk != "auto" or size <= 256:
                        raise
                    torch.cuda.empty_cache()
                    size //= 2
                    warnings.warn(f"GPU out of memory: retrying with chunk={size}", stacklevel=2)
        moments = np.concatenate([out[0][0] for out in outputs])
        names = outputs[0][1][0]
        sims = Simulations(theta, moments, names, list(self.param_names), timer.seconds)
        if cache is not None:
            sims.save(path)
        return sims


def _move(value, device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {k: _move(v, device) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_move(v, device) for v in value)
    return value


def resolve_chunk(model, chunk):
    """Rows per simulation chunk; ``"auto"`` depends on the device and simulator type."""
    if chunk != "auto":
        return int(chunk)
    if not model.vectorized:
        return 256  # loop-based: many small chunks keep all CPU workers busy
    return 32768 if model.device.type == "cuda" else 4096


def _simulate_chunks(simulator, theta, seed, chunk, n_jobs, models=None, benchmark=None):
    """Simulate ``theta`` in blocks of ``chunk`` rows (in parallel processes on CPU).

    Each block returns ``(matrices, names, estimates, seconds)`` with one entry
    per model in ``models`` (default: the simulator itself; several models =
    several moment sets of the *same* data): its moment matrix and names and,
    if ``benchmark`` is given, that model's benchmark estimates and their time.
    """
    blocks = [(theta[s:s + chunk], derive_seed(seed, 1, i))
              for i, s in enumerate(range(0, len(theta), chunk))]
    jobs = 1 if simulator.device.type == "cuda" else n_jobs
    work = partial(_chunk, simulator, models=models or (simulator,), benchmark=benchmark)
    return pmap(work, blocks, jobs)


def _chunk(simulator, block, models, benchmark=None):
    theta, seed = block
    data = simulator.simulate_batch(theta, seed)
    matrices, names = zip(*(m.moment_matrix(data, batched=True) for m in models), strict=True)
    estimates, seconds = [], []
    if benchmark is not None:  # one benchmark per model: e.g. GMM depends on the moment set
        for m in models:
            with Timer() as timer:
                out = benchmark(m, data)
            estimates.append((out.detach().cpu().numpy() if torch.is_tensor(out) else np.asarray(out)).astype(float))
            seconds.append(timer.seconds)
    return matrices, names, estimates, seconds


def _cache_key(model, theta, seed, chunk):
    try:
        source = inspect.getsource(type(model))
    except (OSError, TypeError):
        source = type(model).__qualname__
    state = {k: v.cpu().numpy() if torch.is_tensor(v) else v for k, v in vars(model).items()}
    state["device"], state["dtype"] = str(model.device), str(model.dtype)
    return joblib.hash((source, state, theta, seed, chunk, torch.__version__))


@dataclass
class Simulations:
    """Simulated training pairs: parameters ``theta [L, p]`` and ``moments [L, k]``.

    Simulate once and reuse the same pairs for every learner. Slicing
    (``sims[:1000]``) gives a smaller training set; ``seconds`` is prorated.
    """

    theta: np.ndarray
    moments: np.ndarray
    moment_names: list
    param_names: list
    seconds: float = 0.0

    def __len__(self):
        return len(self.theta)

    def __getitem__(self, index):
        theta = self.theta[index]
        return Simulations(theta, self.moments[index], self.moment_names, self.param_names,
                           self.seconds * len(theta) / max(len(self), 1))

    def to_frame(self):
        """One row per simulated dataset: parameters followed by moments."""
        return pd.concat([pd.DataFrame(self.theta, columns=self.param_names),
                          pd.DataFrame(self.moments, columns=self.moment_names)], axis=1)

    def save(self, path):
        """Save to a ``.npz`` file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, theta=self.theta, moments=self.moments, seconds=self.seconds,
                 moment_names=np.array(self.moment_names), param_names=np.array(self.param_names))

    @classmethod
    def load(cls, path):
        """Load pairs saved with :meth:`save`."""
        with np.load(path) as f:
            return cls(f["theta"], f["moments"], f["moment_names"].tolist(),
                       f["param_names"].tolist(), float(f["seconds"]))
