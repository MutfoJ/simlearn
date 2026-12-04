"""Devices, random numbers, timing and parallel execution."""

from time import perf_counter

import numpy as np
import torch
from joblib import Parallel, cpu_count, delayed


def get_device(device="auto"):
    """Return a torch device; "auto" picks CUDA when it is available."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    return device


def derive_seed(seed, *keys):
    """Deterministic, independent child seed, e.g. one per simulation chunk."""
    return int(np.random.SeedSequence([seed, *keys]).generate_state(1, np.uint64)[0] >> 1)


def _shape(shape):
    # Accept rng.normal(3, 4) as well as rng.normal((3, 4)).
    return tuple(shape[0]) if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape


class RNG:
    """Random draws on the model's device; every simulator receives one.

    >>> rng = RNG(0)
    >>> rng.normal(2, 3).shape
    torch.Size([2, 3])

    For anything not covered here use ``rng.generator`` with any torch sampler.
    """

    def __init__(self, seed=0, device="cpu", dtype=torch.float32):
        self.device, self.dtype = torch.device(device), dtype
        self.generator = torch.Generator(device=self.device).manual_seed(int(seed))

    def _kw(self):
        return {"generator": self.generator, "device": self.device, "dtype": self.dtype}

    def normal(self, *shape, mean=0.0, std=1.0):
        """Gaussian draws."""
        return torch.randn(_shape(shape), **self._kw()) * std + mean

    def uniform(self, *shape, low=0.0, high=1.0):
        """Uniform draws on [low, high)."""
        return torch.rand(_shape(shape), **self._kw()) * (high - low) + low

    def exponential(self, *shape, rate=1.0):
        """Exponential draws with the given rate."""
        return -torch.log1p(-self.uniform(*shape)) / rate

    def gumbel(self, *shape):
        """Standard Gumbel (type-I extreme value) draws, e.g. logit errors."""
        tiny = torch.finfo(self.dtype).tiny
        exponential = -torch.log(self.uniform(*shape).clamp_min(tiny))
        return -torch.log(exponential.clamp_min(tiny))

    def integers(self, high, *shape):
        """Integers uniform on {0, ..., high - 1}."""
        return torch.randint(int(high), _shape(shape), generator=self.generator, device=self.device)

    def bernoulli(self, p):
        """0/1 draws with success probabilities ``p`` (a tensor)."""
        return torch.bernoulli(p, generator=self.generator)


class Timer:
    """Wall-clock seconds; waits for queued CUDA work so GPU timings are honest."""

    def __init__(self, device="cpu"):
        self.cuda = torch.device(device).type == "cuda"
        self.seconds = 0.0

    def __enter__(self):
        if self.cuda:
            torch.cuda.synchronize()
        self._start = perf_counter()
        return self

    def __exit__(self, *exc):
        if self.cuda:
            torch.cuda.synchronize()
        self.seconds = perf_counter() - self._start


def n_workers(n_jobs):
    """Translate joblib-style ``n_jobs`` (-1 = all cores) into a worker count."""
    if n_jobs is None:
        return 1
    return max(1, cpu_count() + 1 + n_jobs if n_jobs < 0 else n_jobs)


def pmap(function, items, n_jobs=1):
    """``[function(item) for item in items]``, in parallel processes when n_jobs != 1.

    Each worker limits torch to its share of the cores so processes do not
    oversubscribe the CPU. Results keep the input order. The process pool is
    reused across calls with the same ``n_jobs``: the start-up cost (a few
    seconds, workers import torch) is paid once per session.
    """
    items = list(items)
    workers = n_workers(n_jobs)
    if workers <= 1 or len(items) <= 1:
        return [function(item) for item in items]
    threads = max(1, cpu_count() // workers)
    return Parallel(n_jobs=workers, backend="loky")(
        delayed(_with_threads)(function, item, threads) for item in items
    )


def _with_threads(function, item, threads):
    torch.set_num_threads(threads)
    return function(item)
