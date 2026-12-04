"""Feed-forward network learner (PyTorch), GPU-ready, with an optional Gaussian head."""

import numpy as np
import torch
from torch import nn


class MLP:
    """Multi-layer perceptron regressor trained with AdamW and early stopping.

    ``loss="mse"`` learns E[θ|m] (Wei & Jiang's loss C1). ``loss="gaussian"``
    also outputs a variance per parameter and is trained with the Gaussian
    negative log-likelihood (their loss C2), so ``predict_variance`` gives
    Var(θ|m) directly.

    The whole training set lives on the device and is shuffled with index
    tensors: no DataLoader overhead, one host sync per epoch.
    """

    early_stopping = True

    def __init__(self, width=128, depth=2, lr=2e-3, weight_decay=1e-4, batch_size="auto",
                 epochs=500, patience=30, activation="gelu", loss="mse", device="cpu", seed=0):
        if loss not in ("mse", "gaussian"):
            raise ValueError("loss must be 'mse' or 'gaussian'")
        self.width, self.depth, self.lr, self.weight_decay = width, depth, lr, weight_decay
        self.batch_size, self.epochs, self.patience = batch_size, epochs, patience
        self.activation, self.loss = activation, loss
        self.device, self.seed = torch.device(device), seed

    @property
    def has_variance(self):
        return self.loss == "gaussian"

    def _network(self, n_in, n_out):
        act = {"gelu": nn.GELU, "relu": nn.ReLU, "tanh": nn.Tanh}[self.activation]
        with torch.random.fork_rng(devices=[]):  # seeded init without touching global state
            torch.manual_seed(self.seed)
            layers = []
            for _ in range(self.depth):
                layers += [nn.Linear(n_in, self.width), act()]
                n_in = self.width
            out = n_out * (2 if self.loss == "gaussian" else 1)
            net = nn.Sequential(*layers, nn.Linear(n_in, out))
        return net.to(self.device)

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

    def _t(self, x):
        return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=self.device)

    def fit(self, X, Y, X_val=None, Y_val=None):
        X, Y = self._t(X), self._t(Y)
        validate = X_val is not None
        if validate:
            X_val, Y_val = self._t(X_val), self._t(Y_val)
        self.net = self._network(X.shape[1], Y.shape[1])
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=max(1, self.patience // 3))
        gen = torch.Generator(device=self.device).manual_seed(self.seed)
        # "auto": about 32 updates per epoch, between 64 and 1024 rows per batch.
        batch = min(1024, max(64, len(X) // 32)) if self.batch_size == "auto" else self.batch_size
        best, best_state, stale = float("inf"), None, 0
        self.history = {"train": [], "val": []}
        for _ in range(self.epochs):
            self.net.train()
            total = torch.zeros((), device=self.device)
            for idx in torch.randperm(len(X), generator=gen, device=self.device).split(batch):
                opt.zero_grad(set_to_none=True)
                loss = self._criterion(self.net(X[idx]), Y[idx])
                loss.backward()
                opt.step()
                total += loss.detach() * len(idx)
            self.history["train"].append(total.item() / len(X))
            if not validate:
                continue
            self.net.eval()
            with torch.no_grad():
                val = self._criterion(self.net(X_val), Y_val).item()
            self.history["val"].append(val)
            sched.step(val)
            if val < best - 1e-7:
                best, stale = val, 0
                best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
            elif (stale := stale + 1) >= self.patience:
                break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    def _forward(self, X):
        self.net.eval()
        with torch.no_grad():
            return self._split(self.net(self._t(X)))

    def predict(self, X):
        return self._forward(X)[0].cpu().numpy()

    def predict_variance(self, X):
        """Var(θ|m) from the Gaussian head (requires ``loss="gaussian"``)."""
        if not self.has_variance:
            raise ValueError("predict_variance requires loss='gaussian'")
        return self._forward(X)[1].cpu().numpy()
