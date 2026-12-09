"""Structural models: prior box, simulator and moments, plus fast simulation of
(parameter, moment) training pairs."""

import copy
import inspect
import warnings
import weakref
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

    and optionally

    * ``truth`` (for Monte Carlo studies);
    * ``benchmark(data)``: a classical estimator (OLS, MLE, GMM...) returning ``[B, p]``;
    * ``units(data)``: the raw data as ``[B, n, d]``, one row per independent unit
      (consumer, firm...), for the set network; ``unit_covariates`` (``[n, c]``)
      are fixed unit characteristics appended to every dataset's units;
    * ``corner_cases(moments)``: a boolean mask of simulated datasets that carry
      almost no information (nobody buys, everybody searches...); they are
      dropped before training.

    ``Model(compile=True)`` (or ``model.compile = True``) runs ``simulate`` through
    :func:`torch.compile`: fewer passes over memory for long chains of element-wise
    steps, mostly worth it on a GPU. Random draws and loops that depend on the data
    split the compiled graph, so the gain varies; where compiling is unavailable it
    warns and runs normally.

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
    unit_covariates = None
    compile = False

    def __init__(self, device="auto", dtype=torch.float32, compile=None):
        if not self.params:
            raise ValueError("Declare params = {name: (low, high), ...} on the model")
        self.device, self.dtype = get_device(device), dtype
        if compile is not None:
            self.compile = bool(compile)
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

    def units(self, data):
        raise NotImplementedError(f"{type(self).__name__} has no units(data): the set network needs it")

    def corner_cases(self, moments):
        """Datasets to drop before training (``moments`` is a DataFrame with the
        moment names as columns). Default: none."""
        return None

    @property
    def has_units(self):
        return type(self).units is not Model.units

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

    def sample_prior(self, L, seed=0, design="random"):
        """``[L, p]`` draws from the uniform prior box: independent uniform draws
        (``design="random"``) or a scrambled Sobol sequence (``"sobol"``), which
        covers the box more evenly, so the same accuracy needs fewer simulations."""
        return self.from_unit(unit_draws(L, len(self.lower), seed, design))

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
        theta = self.tensor(np.atleast_2d(theta))
        compiled = _compiled(self)
        if compiled is not None:
            try:
                return self._simulate_with(compiled, theta, self.rng(seed))
            except torch.cuda.OutOfMemoryError:
                raise   # let the caller retry with a smaller chunk
            except Exception as error:  # no C++ compiler / Triton, unsupported operation...
                _compile_failed(self, error)   # then simulate normally, from a fresh generator
        return self._simulate_with(self.simulate, theta, self.rng(seed))

    def _simulate_with(self, simulate, theta, rng):
        with torch.no_grad():
            if self.vectorized:
                return simulate(theta, rng)
            rows = [simulate(row, rng) for row in theta]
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

    def unit_matrix(self, data, batched=False):
        """Units of observed data → numpy ``[B, n, d]`` (compact dtype, see :func:`compact`)."""
        data = {k: torch.as_tensor(v, device=self.device) for k, v in data.items()}
        if not batched:
            data = {k: v.unsqueeze(0) for k, v in data.items()}
        with torch.no_grad():
            return compact(self.units(data))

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

    def simulate_moments(self, L=None, seed=0, *, theta=None, chunk="auto", n_jobs="auto", cache=None,
                         units=False, design="random"):
        """Simulate training pairs: draw θ from the prior (or use ``theta``),
        simulate one dataset per θ and compute its moments (and, with
        ``units=True``, keep its units for the set network).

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
        if theta is None:
            theta = self.sample_prior(L, seed) if design == "random" else self.sample_prior(L, seed, design=design)
        theta = np.atleast_2d(np.asarray(theta, float))
        if units and not self.has_units:
            raise ValueError(f"{type(self).__name__} has no units(data) method")
        size = resolve_chunk(self, chunk)
        if cache is not None:
            path = Path(cache) / f"{_cache_key(self, theta, seed, size, units)}.npz"
            if path.exists():
                return Simulations.load(path)
        with Timer(self.device) as timer:
            outputs = _run_chunks(self, theta, seed, chunk, n_jobs, units=units)
        moments = np.concatenate([out[0][0] for out in outputs])
        names = outputs[0][1][0]
        unit_array = np.concatenate([out[4] for out in outputs]) if units else None
        sims = Simulations(theta, moments, names, list(self.param_names), timer.seconds, unit_array)
        if cache is not None:
            sims.save(path)
        return sims


def unit_draws(L, p, seed=0, design="random"):
    """``[L, p]`` points in the unit cube: uniform draws or scrambled Sobol."""
    if design == "random":
        return np.random.default_rng(derive_seed(seed, 0)).random((L, p))
    if design == "sobol":
        from scipy.stats import qmc
        m = max(0, int(np.ceil(np.log2(max(L, 1)))))   # whole 2^m blocks keep Sobol's balance
        return qmc.Sobol(p, scramble=True, seed=derive_seed(seed, 0)).random_base2(m)[:L]
    raise ValueError("design must be 'random' or 'sobol'")


_COMPILED = weakref.WeakKeyDictionary()  # model -> compiled simulate, or False (kept out of vars(model))


def _call_simulate(model, theta, rng):
    return model.simulate(theta, rng)


def _compiled(model):
    """The compiled ``model.simulate`` if ``model.compile`` and compiling works, else None."""
    if not getattr(model, "compile", False):
        return None
    try:
        entry = _COMPILED.get(model)
    except TypeError:                     # an unhashable model: skip compiling
        return None
    if entry is None:
        try:
            # A bound method would keep the model alive through the cache value.
            entry = _COMPILED[model] = torch.compile(_call_simulate, dynamic=True)
        except Exception as error:
            _compile_failed(model, error)
            return None
    return partial(entry, model) if entry else None


def _compile_failed(model, error):
    """Remember that compiling failed for ``model`` and warn once."""
    _COMPILED[model] = False
    warnings.warn(f"torch.compile is unavailable for {type(model).__name__}.simulate "
                  f"({type(error).__name__}); simulating without compiling", stacklevel=3)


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


def compact(values):
    """Units as a compact numpy array: ``uint8`` when every value is an integer in
    0…255 (choices, counts, positions: 4× less memory), ``float32`` otherwise."""
    values = values.detach() if torch.is_tensor(values) else torch.as_tensor(values)
    if values.numel():
        if values.dtype == torch.bool:
            return values.to(torch.uint8).cpu().numpy()
        in_range = (values >= 0) & (values <= 255)
        if values.is_floating_point():
            in_range &= values == values.round()
        if bool(in_range.all()):
            return values.to(torch.uint8).cpu().numpy()
    return values.to(torch.float32).cpu().numpy()


def _run_chunks(simulator, theta, seed, chunk, n_jobs, **options):
    """Run simulation, reducing the automatic chunk size if GPU memory runs out."""
    size = resolve_chunk(simulator, chunk)
    while True:
        try:
            return _simulate_chunks(simulator, theta, seed, size, n_jobs, **options)
        except torch.cuda.OutOfMemoryError:
            if chunk != "auto" or size <= 256:
                raise
            torch.cuda.empty_cache()
            size //= 2
            warnings.warn(f"GPU out of memory: retrying with chunk={size}", stacklevel=3)


def _simulate_chunks(simulator, theta, seed, chunk, n_jobs, models=None, benchmark=None, units=False, transform=None):
    """Simulate ``theta`` in blocks of ``chunk`` rows (in parallel processes on CPU).

    Each block returns ``(matrices, names, estimates, seconds, units)`` with one
    entry per model in ``models`` (default: the simulator itself; several models =
    several moment sets of the *same* data): its moment matrix and names and,
    if ``benchmark`` is given, that model's benchmark estimates and their time;
    ``units`` is the simulator's unit array if requested, else None.
    """
    blocks = [(theta[s:s + chunk], derive_seed(seed, 1, i))
              for i, s in enumerate(range(0, len(theta), chunk))]
    jobs = 1 if simulator.device.type == "cuda" else n_jobs
    work = partial(_chunk, simulator, models=(simulator,) if models is None else models,
                   benchmark=benchmark, units=units)
    return pmap(work, blocks, jobs, transform=transform)


def _chunk(simulator, block, models, benchmark=None, units=False):
    theta, seed = block
    data = simulator.simulate_batch(theta, seed)
    matrices, names = zip(*(m.moment_matrix(data, batched=True) for m in models), strict=True) if models else ((), ())
    estimates, seconds = [], []
    if benchmark is not None:  # one benchmark per model: e.g. GMM depends on the moment set
        for m in models:
            with Timer() as timer:
                out = benchmark(m, data)
            estimates.append((out.detach().cpu().numpy() if torch.is_tensor(out) else np.asarray(out)).astype(float))
            seconds.append(timer.seconds)
    unit_array = None
    if units:
        with torch.no_grad():
            unit_array = compact(simulator.units(data))
    return matrices, names, estimates, seconds, unit_array


def source_key(model):
    """The model's code and settings, for cache keys: editing the class or
    changing an attribute gives a new key."""
    try:
        source = inspect.getsource(type(model))
    except (OSError, TypeError):
        source = type(model).__qualname__
    state = {k: v.cpu().numpy() if torch.is_tensor(v) else v for k, v in vars(model).items()}
    state["device"], state["dtype"] = str(model.device), str(model.dtype)
    return source, state


def _cache_key(model, theta, seed, chunk, units=False):
    return joblib.hash((source_key(model), theta, seed, chunk, bool(units), torch.__version__))


@dataclass
class Simulations:
    """Simulated training pairs: parameters ``theta [L, p]`` and ``moments [L, k]``,
    plus ``units [L, n, d]`` when simulated with ``units=True`` (set network).

    Simulate once and reuse the same pairs for every learner. Slicing
    (``sims[:1000]``) gives a smaller training set; ``seconds`` is prorated.
    """

    theta: np.ndarray
    moments: np.ndarray
    moment_names: list
    param_names: list
    seconds: float = 0.0
    units: np.ndarray | None = None

    def __len__(self):
        return len(self.theta)

    def __getitem__(self, index):
        theta = self.theta[index]
        return Simulations(theta, self.moments[index], self.moment_names, self.param_names,
                           self.seconds * len(theta) / max(len(self), 1),
                           None if self.units is None else self.units[index])

    def to_frame(self):
        """One row per simulated dataset: parameters followed by moments."""
        return pd.concat([pd.DataFrame(self.theta, columns=self.param_names),
                          pd.DataFrame(self.moments, columns=self.moment_names)], axis=1)

    def save(self, path):
        """Save to a ``.npz`` file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        extra = {} if self.units is None else {"units": self.units}
        np.savez(path, theta=self.theta, moments=self.moments, seconds=self.seconds,
                 moment_names=np.array(self.moment_names), param_names=np.array(self.param_names), **extra)

    @classmethod
    def load(cls, path):
        """Load pairs saved with :meth:`save`."""
        with np.load(path) as f:
            return cls(f["theta"], f["moments"], f["moment_names"].tolist(),
                       f["param_names"].tolist(), float(f["seconds"]), f.get("units"))
