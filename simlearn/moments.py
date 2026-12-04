"""Named moment (summary statistic) construction for batches of datasets.

Every simulated array has a leading dataset dimension ``[B, ...]``; the
remaining dimensions are observations and are averaged over. A 1-D array is a
covariate shared by all datasets (e.g. a fixed regressor ``x`` of length n).
"""

from itertools import pairwise

import torch


class MomentBuilder:
    """Collect named columns of the moment matrix; methods can be chained.

    >>> import torch
    >>> y = torch.randn(4, 100)                 # 4 datasets, 100 observations each
    >>> M = MomentBuilder(4)
    >>> M.mean(y, "y").var(y, "y").quantiles(y, [0.25, 0.75], "y").names
    ['mean_y', 'var_y', 'q25_y', 'q75_y']
    """

    def __init__(self, size, device="cpu", dtype=torch.float32):
        self.size, self.device, self.dtype = size, device, dtype
        self.columns, self.names = [], []

    # -- generic -----------------------------------------------------------------
    def add(self, values, name):
        """Add ``[B]`` or ``[B, k]`` values; a k-column block named ``name`` becomes
        ``name_0 … name_{k-1}`` unless ``name`` is a list of k names."""
        values = torch.as_tensor(values, device=self.device, dtype=self.dtype)
        values = values.reshape(self.size, -1)
        if isinstance(name, str):
            names = [name] if values.shape[1] == 1 else [f"{name}_{i}" for i in range(values.shape[1])]
        else:
            names = list(name)
        if len(names) != values.shape[1]:
            raise ValueError(f"{len(names)} names for {values.shape[1]} moment columns")
        if duplicates := set(names) & set(self.names):
            raise ValueError(f"Duplicate moment names: {sorted(duplicates)}")
        self.columns.append(values)
        self.names.extend(names)
        return self

    def build(self):
        """Return ``(matrix [B, k], names)``."""
        if not self.columns:
            raise ValueError("The moments function added no moments")
        return torch.cat(self.columns, dim=1), list(self.names)

    def _obs(self, y):
        """Reshape to [B, n_observations]. A 1-D array is a covariate shared by
        all datasets and is broadcast; batched arrays must be at least 2-D."""
        y = torch.as_tensor(y, device=self.device).to(self.dtype)
        if y.ndim == 1:
            return y.expand(self.size, -1)
        if y.shape[0] != self.size:
            raise ValueError(f"Expected a leading dataset dimension of {self.size}, got {tuple(y.shape)}")
        return y.reshape(self.size, -1)

    # -- standard summaries ------------------------------------------------------
    def mean(self, y, name):
        """Sample mean → ``mean_{name}``."""
        return self.add(self._obs(y).mean(1), f"mean_{name}")

    def var(self, y, name):
        """Sample variance → ``var_{name}``."""
        return self.add(self._obs(y).var(1, correction=0), f"var_{name}")

    def cov(self, y, x, name):
        """Covariance of two equally long series → ``cov_{name}``.
        ``x`` may be a shared covariate (no batch dimension)."""
        y, x = self._obs(y), self._obs(x)
        yc, xc = y - y.mean(1, keepdim=True), x - x.mean(1, keepdim=True)
        return self.add((yc * xc).mean(1), f"cov_{name}")

    def quantiles(self, y, qs, name):
        """Quantiles → ``q{100q}_{name}``, robust alternatives to mean/variance."""
        y = self._obs(y)
        values = torch.quantile(y, torch.as_tensor(qs, device=y.device, dtype=y.dtype), dim=1).T
        return self.add(values, [f"q{100 * q:g}_{name}" for q in qs])

    def shares(self, y, categories, name):
        """Share of observations equal to each category → ``share_{name}_{c}``.
        The workhorse for discrete choices."""
        y = self._obs(y)
        values = torch.stack([(y == c).to(self.dtype).mean(1) for c in categories], 1)
        return self.add(values, [f"share_{name}_{c}" for c in categories])

    def hist(self, y, edges, name):
        """Share of observations in each bin ``[edges[i], edges[i+1])``."""
        y, pairs = self._obs(y), list(pairwise(edges))
        bins = [((y >= a) & (y < b)).to(self.dtype).mean(1) for a, b in pairs]
        return self.add(torch.stack(bins, 1), [f"hist_{name}_{a:g}_{b:g}" for a, b in pairs])

    def autocov(self, y, lags, name):
        """Autocovariances of a time series along its last axis → ``autocov{k}_{name}``."""
        y = torch.as_tensor(y, device=self.device).to(self.dtype)
        y = y - y.mean(-1, keepdim=True)
        for k in lags:
            self.add((y[..., k:] * y[..., : y.shape[-1] - k]).reshape(self.size, -1).mean(1),
                     f"autocov{k}_{name}")
        return self

    # -- automatic ---------------------------------------------------------------
    def auto(self, data, covariates=None):
        """Generic moments: mean and variance of every array, covariances between
        arrays of equal length and with every covariate column.

        Constant columns are harmless: the estimator drops them at training time.
        """
        series = {name: self._obs(value) for name, value in data.items()}
        for name, y in series.items():
            self.mean(y, name).var(y, name)
        names = list(series)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                if series[a].shape == series[b].shape:
                    self.cov(series[a], series[b], f"{a}_{b}")
        for cname, x in (covariates or {}).items():
            x = torch.as_tensor(x, device=self.device).to(self.dtype)
            columns = x.reshape(len(x), -1).T
            for j, column in enumerate(columns):
                label = cname if len(columns) == 1 else f"{cname}{j}"
                for name, y in series.items():
                    if y.shape[1] == len(column):
                        self.cov(y, column, f"{name}_{label}")
        return self
