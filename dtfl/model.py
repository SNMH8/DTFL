"""MLP for binary misbehaviour classification.

Two interchangeable backends with the SAME interface:
  * TorchMLP  - PyTorch (used in the thesis; GPU if available)
  * NumpyMLP  - pure NumPy fallback (no PyTorch needed)
Federated learning works on a single flat parameter vector, so both expose
get_params() / set_params().
"""
from __future__ import annotations

import numpy as np


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


# ======================================================================== NumPy
class NumpyMLP:
    backend = "numpy"

    def __init__(self, n_in: int, hidden: list[int], seed: int = 0, **_):
        rng = np.random.default_rng(seed)
        sizes = [n_in] + list(hidden) + [1]
        self.shapes = []
        self.W, self.b = [], []
        for a, c in zip(sizes[:-1], sizes[1:]):
            self.W.append((rng.standard_normal((a, c)) * np.sqrt(2.0 / a)).astype(np.float32))
            self.b.append(np.zeros(c, dtype=np.float32))
        self.n_params = int(sum(w.size + b.size for w, b in zip(self.W, self.b)))

    # ---- flat parameter vector
    def get_params(self) -> np.ndarray:
        return np.concatenate([np.concatenate([w.ravel(), b]) for w, b in zip(self.W, self.b)]).astype(np.float32)

    def set_params(self, flat: np.ndarray):
        i = 0
        for k in range(len(self.W)):
            n = self.W[k].size
            self.W[k] = flat[i:i + n].reshape(self.W[k].shape).astype(np.float32); i += n
            n = self.b[k].size
            self.b[k] = flat[i:i + n].astype(np.float32); i += n

    # ---- forward / backward
    def _forward(self, X):
        acts = [X]
        h = X
        for k in range(len(self.W) - 1):
            h = np.maximum(h @ self.W[k] + self.b[k], 0.0)
            acts.append(h)
        z = (h @ self.W[-1] + self.b[-1]).ravel()
        return acts, z

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        out = []
        for i in range(0, len(X), 8192):
            out.append(_sigmoid(self._forward(X[i:i + 8192])[1]))
        return np.concatenate(out)

    def train_epochs(self, X, y, epochs: int, batch_size: int, lr: float, pos_weight: float, rng,
                     optimizer: str = "sgd"):
        n = len(X)
        adam = optimizer == "adam"
        if adam:   # fresh optimizer state for every local training (standard in FL)
            b1, b2, eps, step = 0.9, 0.999, 1e-8, 0
            mW = [np.zeros_like(w) for w in self.W]; vW = [np.zeros_like(w) for w in self.W]
            mb = [np.zeros_like(b) for b in self.b]; vb = [np.zeros_like(b) for b in self.b]
        for _ in range(epochs):
            order = rng.permutation(n)
            for s in range(0, n, batch_size):
                bi = order[s:s + batch_size]
                xb, yb = X[bi], y[bi].astype(np.float32)
                acts, z = self._forward(xb)
                p = _sigmoid(z)
                w = np.where(yb == 1, pos_weight, 1.0).astype(np.float32)
                g = ((p - yb) * w / len(bi))[:, None]          # dLoss/dz for weighted BCE
                grads = []
                for k in range(len(self.W) - 1, -1, -1):
                    gW = acts[k].T @ g
                    gb = g.sum(axis=0)
                    if k > 0:
                        g = (g @ self.W[k].T) * (acts[k] > 0)
                    grads.append((k, gW, gb))
                if adam:
                    step += 1
                for k, gW, gb in grads:
                    if adam:
                        mW[k] = b1 * mW[k] + (1 - b1) * gW; vW[k] = b2 * vW[k] + (1 - b2) * gW ** 2
                        mb[k] = b1 * mb[k] + (1 - b1) * gb; vb[k] = b2 * vb[k] + (1 - b2) * gb ** 2
                        c1, c2 = 1 - b1 ** step, 1 - b2 ** step
                        self.W[k] -= (lr * (mW[k] / c1) / (np.sqrt(vW[k] / c2) + eps)).astype(np.float32)
                        self.b[k] -= (lr * (mb[k] / c1) / (np.sqrt(vb[k] / c2) + eps)).astype(np.float32)
                    else:
                        self.W[k] -= lr * gW.astype(np.float32)
                        self.b[k] -= lr * gb.astype(np.float32)


# ======================================================================== PyTorch
class TorchMLP:
    backend = "torch"

    def __init__(self, n_in: int, hidden: list[int], seed: int = 0, device: str = "auto", **_):
        import torch
        import torch.nn as nn
        self.torch = torch
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        torch.manual_seed(seed)
        layers, a = [], n_in
        for h in hidden:
            layers += [nn.Linear(a, h), nn.ReLU()]
            a = h
        layers.append(nn.Linear(a, 1))
        self.net = nn.Sequential(*layers).to(self.device)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)
        self.n_params = int(sum(p.numel() for p in self.net.parameters()))

    def get_params(self) -> np.ndarray:
        from torch.nn.utils import parameters_to_vector
        # .copy(): the returned array must NOT share memory with the model
        return parameters_to_vector(self.net.parameters()).detach().cpu().numpy().astype(np.float32).copy()

    def set_params(self, flat: np.ndarray):
        # IMPORTANT: torch.tensor() COPIES the data. torch.as_tensor() would share memory with the
        # caller's numpy array (the global model), so local training would silently overwrite the
        # global model and every client update (w_local - w_global) would become zero.
        torch = self.torch
        vec = torch.tensor(np.array(flat, dtype=np.float32, copy=True), device=self.device)
        with torch.no_grad():
            i = 0
            for p in self.net.parameters():
                n = p.numel()
                p.copy_(vec[i:i + n].view_as(p))
                i += n

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        torch = self.torch
        self.net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 8192):
                xb = torch.as_tensor(X[i:i + 8192], dtype=torch.float32, device=self.device)
                out.append(torch.sigmoid(self.net(xb)).squeeze(1).cpu().numpy())
        return np.concatenate(out)

    def train_epochs(self, X, y, epochs: int, batch_size: int, lr: float, pos_weight: float, rng,
                     optimizer: str = "sgd"):
        torch = self.torch
        self.net.train()
        # a fresh optimizer for every local training (optimizer state is not shared across rounds)
        if optimizer == "adam":
            opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        else:
            opt = torch.optim.SGD(self.net.parameters(), lr=lr)
        loss_fn = torch.nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=self.device))
        Xt = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        yt = torch.as_tensor(y, dtype=torch.float32, device=self.device)
        n = len(X)
        for _ in range(epochs):
            order = torch.as_tensor(rng.permutation(n), device=self.device)
            for s in range(0, n, batch_size):
                bi = order[s:s + batch_size]
                opt.zero_grad()
                loss = loss_fn(self.net(Xt[bi]).squeeze(1), yt[bi])
                loss.backward()
                opt.step()


# ======================================================================== factory
def torch_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def build_model(cfg: dict, n_in: int, seed: int):
    m = cfg["model"]
    backend = m.get("backend", "auto")
    if backend == "auto":
        backend = "torch" if torch_available() else "numpy"
    cls = TorchMLP if backend == "torch" else NumpyMLP
    return cls(n_in, m["hidden"], seed=seed, device=m.get("device", "auto"))
