"""Neural-network learners (PyTorch), GPU-ready.

* :class:`MLP`: a feed-forward network from the moments to θ.
* :class:`SetNet`: a set network (DeepSets) that learns its own moments from
  the raw data, one unit (consumer, firm...) at a time.

Both predict one value per parameter (squared-error loss, so they learn
E[θ | data]). ``loss="gaussian"`` adds a variance output per parameter, trained
with the Gaussian negative log-likelihood (Wei & Jiang's loss C2), for learned
posterior standard deviations.

Options for long runs (both off by default): ``compile=True`` compiles the
network with :func:`torch.compile` (falls back to normal execution, with a
warning, where compiling is unavailable); ``amp=True`` trains and predicts in
bfloat16 mixed precision on a CUDA GPU (ignored elsewhere).

Warm start: ``fit(..., init=(previous, transform))`` starts from a previous
network's weights (local refinement does this between rounds); see
:meth:`_Network.warm_start`.
"""

import contextlib
import warnings

import numpy as np
import torch
from torch import nn

ACTIVATIONS = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh}


def mlp(n_in, width, depth, n_out, activation="relu"):
    """``depth`` hidden layers of ``width`` units, then a linear output layer."""
    layers = []
    for _ in range(depth):
        layers += [nn.Linear(n_in, width), ACTIVATIONS[activation]()]
        n_in = width
    return nn.Sequential(*layers, nn.Linear(n_in, n_out))


def to_device(array, device, dtype=None):
    """A tensor on ``device`` if it fits there, otherwise on the CPU (training then
    moves one batch at a time). Integer arrays keep their compact dtype."""
    tensor = torch.as_tensor(np.asarray(array))
    if dtype is not None:
        tensor = tensor.to(dtype)
    try:
        return tensor.to(device)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return tensor


class _Compiled:
    """A module compiled with :func:`torch.compile` on first use; if compiling or
    running the compiled version fails, it warns once and runs the module as is."""

    def __init__(self, module):
        self.module, self.compiled, self.failed = module, None, False

    def __call__(self, x):
        if not self.failed:
            try:
                if self.compiled is None:
                    self.compiled = torch.compile(self.module, dynamic=True)
                return self.compiled(x)
            except Exception as error:  # no C++ compiler / Triton, unsupported op...
                self.failed = True
                warnings.warn(f"torch.compile is unavailable here ({type(error).__name__}); "
                              "running without compiling", stacklevel=3)
        return self.module(x)


class _Network:
    """Shared training: AdamW, learning rate halved on plateaus, mini-batches,
    early stopping on the validation loss (the best weights are kept)."""

    early_stopping = True

    def __init__(self, lr, weight_decay, batch_size, epochs, patience, activation, loss, device, seed,
                 compile=False, amp=False):
        if loss not in ("mse", "gaussian"):
            raise ValueError("loss must be 'mse' or 'gaussian'")
        self.lr, self.weight_decay, self.batch_size = lr, weight_decay, batch_size
        self.epochs, self.patience, self.activation, self.loss = epochs, patience, activation, loss
        self.device, self.seed, self.compile, self.amp = torch.device(device), seed, compile, amp
        self._runners = {}

    def __getstate__(self):  # compiled functions do not pickle: recompiled after loading
        state = self.__dict__.copy()
        state["_runners"] = {}
        return state

    def _run(self, name):
        """The module ``name`` (an attribute), compiled if ``compile=True``."""
        module = getattr(self, name)
        if not getattr(self, "compile", False):
            return module
        runner = self._runners.get(name)
        if runner is None or runner.module is not module:
            runner = self._runners[name] = _Compiled(module)
        return runner

    def _autocast(self):
        """bfloat16 mixed precision on CUDA when ``amp=True``; otherwise a no-op."""
        if getattr(self, "amp", False) and self.device.type == "cuda":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def warm_start(self, previous, transform):
        """Copy ``previous``'s weights into this freshly built network, adjusted so
        that it starts out computing exactly the previous function in the new
        coordinates. ``transform`` holds ``out_scale``/``out_shift`` (new unit θ =
        scale × old unit θ + shift, per parameter) and, for moment learners,
        ``in_scale``/``in_shift`` (old standardized input = scale × new + shift).
        Returns False (and changes nothing) if the networks do not match."""
        if (type(previous) is not type(self) or previous.loss != self.loss
                or previous.activation != self.activation or not self._compatible_inputs(previous, transform)):
            return False
        mods, prev = self._modules(), previous._modules()
        if len(mods) != len(prev) or any(
                {k: v.shape for k, v in a.state_dict().items()} != {k: v.shape for k, v in b.state_dict().items()}
                for a, b in zip(mods, prev, strict=True)):
            return False
        with torch.no_grad():
            for m, p in zip(mods, prev, strict=True):
                m.load_state_dict(p.state_dict())
            self._copy_inputs(previous, transform)
            last = [layer for layer in mods[-1] if isinstance(layer, nn.Linear)][-1]
            a = torch.as_tensor(transform["out_scale"], dtype=torch.float32, device=self.device)
            b = torch.as_tensor(transform["out_shift"], dtype=torch.float32, device=self.device)
            p = len(a)
            last.weight[:p] *= a[:, None]
            last.bias[:p] = a * last.bias[:p] + b
            if self.loss == "gaussian":            # log-variance outputs: var scales by a²
                last.bias[p:] += 2 * torch.log(a)
        return True

    @property
    def has_variance(self):
        return self.loss == "gaussian"

    def _n_out(self, p):
        return p * (2 if self.loss == "gaussian" else 1)

    def _split(self, output):
        if self.loss == "mse":
            return output, None
        mean, log_var = output.chunk(2, dim=1)
        return mean, log_var.clamp(-20, 10).exp()

    def _criterion(self, output, target):
        mean, var = self._split(output)
        if var is None:
            return nn.functional.mse_loss(mean, target)
        return nn.functional.gaussian_nll_loss(mean, target, var)

    def _modules(self):
        raise NotImplementedError

    def _forward(self, x):
        raise NotImplementedError

    def _batched(self, X, size=None):
        """Network output for every row of X, ``size`` rows at a time (bounded memory)."""
        size = size or len(X)
        with self._autocast():
            out = [self._forward(X[i:i + size].to(self.device)) for i in range(0, len(X), size)]
        return torch.cat(out).float()

    def _train(self, X, Y, X_val, Y_val, batch, val_chunk=None):
        modules = self._modules()
        weights = [w for m in modules for w in m.parameters()]
        opt = torch.optim.AdamW(weights, lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=max(1, self.patience // 3))
        gen = torch.Generator(device=X.device).manual_seed(self.seed)
        best, best_state, stale = float("inf"), None, 0
        self.history, self.steps = {"train": [], "val": []}, (0, self.epochs)
        for epoch in range(1, self.epochs + 1):
            for m in modules:
                m.train()
            total = torch.zeros((), device=self.device)
            for idx in torch.randperm(len(X), generator=gen, device=X.device).split(batch):
                opt.zero_grad(set_to_none=True)
                target = Y[idx.to(Y.device)]
                with self._autocast():
                    output = self._forward(X[idx].to(self.device, non_blocking=True))
                loss = self._criterion(output.float(), target)
                loss.backward()
                opt.step()
                total += loss.detach() * len(idx)
            self.history["train"].append(total.item() / len(X))
            if X_val is None:
                continue
            for m in modules:
                m.eval()
            with torch.no_grad():
                val = self._criterion(self._batched(X_val, val_chunk), Y_val).item()
            self.history["val"].append(val)
            sched.step(val)
            if val < best - 1e-7:
                best, stale, self.steps = val, 0, (epoch, self.epochs)
                best_state = [{k: v.detach().clone() for k, v in m.state_dict().items()} for m in modules]
            elif (stale := stale + 1) >= self.patience:
                break
        if best_state is not None:
            for m, state in zip(modules, best_state, strict=True):
                m.load_state_dict(state)
        for m in modules:
            m.eval()
        return self

    def _outputs(self, X, chunk=None):
        with torch.inference_mode():
            return self._split(self._batched(torch.as_tensor(np.asarray(X)), chunk))

    def predict(self, X):
        return self._outputs(X, self._predict_chunk)[0].cpu().numpy()

    def predict_variance(self, X):
        """Var(θ | data) from the variance output (requires ``loss="gaussian"``)."""
        if not self.has_variance:
            raise ValueError("predict_variance requires loss='gaussian'")
        return self._outputs(X, self._predict_chunk)[1].cpu().numpy()

    def to(self, device):
        """Move the trained network to ``device`` (e.g. after loading on a CPU)."""
        self.device = torch.device(device)
        for m in self._modules():
            m.to(self.device)
        for name in ("unit_mean", "unit_sd", "covariates"):
            if getattr(self, name, None) is not None:
                setattr(self, name, getattr(self, name).to(self.device))
        return self


class MLP(_Network):
    """Feed-forward network from standardized moments to θ.

    Defaults: 2 hidden layers of 128 ReLU units, one output per parameter.
    The training set lives on the device (or, if it does not fit, on the CPU,
    one batch at a time). ``batch_size="auto"`` gives about 32 updates per
    epoch, between 64 and 1024 rows per batch.
    """

    _predict_chunk = 65_536

    def __init__(self, width=128, depth=2, lr=2e-3, weight_decay=1e-4, batch_size="auto", epochs=500,
                 patience=30, activation="relu", loss="mse", compile=False, amp=False, device="cpu", seed=0):
        super().__init__(lr, weight_decay, batch_size, epochs, patience, activation, loss, device, seed,
                         compile, amp)
        self.width, self.depth = width, depth

    def _modules(self):
        return [self.net]

    def _forward(self, x):
        return self._run("net")(x.float())

    def _compatible_inputs(self, previous, transform):
        return "in_scale" in transform

    def _copy_inputs(self, previous, transform):
        """Fold the change of moment standardization into the first layer."""
        s = torch.as_tensor(transform["in_scale"], dtype=torch.float32, device=self.device)
        t = torch.as_tensor(transform["in_shift"], dtype=torch.float32, device=self.device)
        first = self.net[0]
        first.bias.add_(first.weight @ t)
        first.weight.mul_(s[None, :])

    def fit(self, X, Y, X_val=None, Y_val=None, init=None):
        """Train on (X, Y), early-stopping on (X_val, Y_val). ``init=(previous, transform)``
        starts from a previous MLP's weights (see :meth:`warm_start`)."""
        with torch.random.fork_rng(devices=[]):  # seeded initial weights, global RNG untouched
            torch.manual_seed(self.seed)
            self.net = mlp(X.shape[1], self.width, self.depth, self._n_out(Y.shape[1]), self.activation)
        self.net.to(self.device)
        self.warm_started_ = bool(init is not None and self.warm_start(*init))
        X, Y = to_device(X, self.device, torch.float32), torch.as_tensor(Y, dtype=torch.float32, device=self.device)
        if X_val is not None:
            X_val = to_device(X_val, self.device, torch.float32)
            Y_val = torch.as_tensor(Y_val, dtype=torch.float32, device=self.device)
        batch = min(1024, max(64, len(X) // 32)) if self.batch_size == "auto" else self.batch_size
        return self._train(X, Y, X_val, Y_val, batch)


def set_size(K, k_per_parameter, n_parameters):
    """The set network's number of learned features K: ``K`` if given (> 0),
    otherwise ``k_per_parameter`` × the number of parameters."""
    return int(K) if K and K > 0 else int(k_per_parameter * n_parameters)


class SetNet(_Network):
    """Set network (DeepSets; Zaheer et al., 2017): learns its own moments.

    A dataset is a set of n independent units (consumers, firms...), given as
    ``X [datasets, n, d]`` by ``model.units(data)``; fixed unit characteristics
    (``covariates [n, c]``) are appended to every dataset.

    1. **φ** — the same small network reads every unit: d inputs → ``unit_depth``
       layers of ``unit_width`` ReLU → K features;
    2. **pooling** — each feature is averaged (``"mean"``), maximised (``"max"``)
       or both (``"mean+max"``, default) over the units: K or 2K learned moments;
    3. **ρ** — ``depth`` layers of ``width`` ReLU → θ.

    φ and ρ are trained together, so φ learns the features whose averages and
    maxima predict θ best. Shuffling the units cannot change the estimate, and
    the number of weights does not grow with n. ``K = 0`` (default) means
    ``k_per_parameter`` (6) features per parameter.
    """

    _predict_chunk = 256

    def __init__(self, K=0, k_per_parameter=6, pooling="mean+max", unit_width=128, unit_depth=1, width=128,
                 depth=1, lr=1e-3, weight_decay=1e-4, batch_size=64, epochs=300, patience=30, activation="relu",
                 loss="mse", covariates=None, compile=False, amp=False, device="cpu", seed=0):
        super().__init__(lr, weight_decay, batch_size, epochs, patience, activation, loss, device, seed,
                         compile, amp)
        pooling = pooling.replace(" ", "")
        if pooling not in ("mean", "max", "mean+max"):
            raise ValueError("pooling must be 'mean', 'max' or 'mean+max'")
        self.K, self.k_per_parameter, self.pooling = K, k_per_parameter, pooling
        self.unit_width, self.unit_depth, self.width, self.depth = unit_width, unit_depth, width, depth
        self.covariates = None
        if covariates is not None:                         # [n] or [n, c] -> [n, c]
            covariates = torch.as_tensor(np.asarray(covariates, dtype=np.float32), device=self.device)
            self.covariates = covariates.reshape(len(covariates), -1)

    def _modules(self):
        return [self.phi, self.rho]

    def _units(self, x):
        """Units as floats on the device, with the fixed covariates appended."""
        x = x.float()
        if self.covariates is not None:
            x = torch.cat([x, self.covariates.expand(len(x), -1, -1)], dim=-1)
        return x

    def _forward(self, x):
        h = self._run("phi")((self._units(x) - self.unit_mean) / self.unit_sd)          # [B, n, K]
        pooled = {"mean": [h.mean(1)], "max": [h.amax(1)], "mean+max": [h.mean(1), h.amax(1)]}[self.pooling]
        return self._run("rho")(torch.cat(pooled, dim=1))

    def _compatible_inputs(self, previous, transform):
        if self.pooling != previous.pooling:
            return False
        if self.covariates is None or previous.covariates is None:
            return self.covariates is previous.covariates
        return torch.equal(self.covariates, previous.covariates.to(self.device))

    def _copy_inputs(self, previous, transform):
        """Keep the previous network's unit scaling, so φ sees the same inputs."""
        self.unit_mean = previous.unit_mean.to(self.device)
        self.unit_sd = previous.unit_sd.to(self.device)

    def fit(self, X, Y, X_val=None, Y_val=None, init=None):
        """Train on units X [datasets, n, d]. ``init=(previous, transform)`` starts
        from a previous SetNet's weights and unit scaling (see :meth:`warm_start`)."""
        X = to_device(X, self.device)                       # compact dtype; converted batch by batch
        Y = torch.as_tensor(Y, dtype=torch.float32, device=self.device)
        if X_val is not None:
            X_val = to_device(X_val, self.device)
            Y_val = torch.as_tensor(Y_val, dtype=torch.float32, device=self.device)
        sample = self._units(X[:500].to(self.device)).flatten(0, 1)   # scale each unit feature to sd 1
        self.unit_mean, self.unit_sd = sample.mean(0), sample.std(0) + 1e-6
        self.K_ = set_size(self.K, self.k_per_parameter, Y.shape[1])
        n_pooled = self.K_ * (2 if self.pooling == "mean+max" else 1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            self.phi = mlp(sample.shape[-1], self.unit_width, self.unit_depth, self.K_, self.activation)
            self.rho = mlp(n_pooled, self.width, self.depth, self._n_out(Y.shape[1]), self.activation)
        self.phi.to(self.device)
        self.rho.to(self.device)
        self.warm_started_ = bool(init is not None and self.warm_start(*init))
        return self._train(X, Y, X_val, Y_val, self.batch_size, val_chunk=256)
