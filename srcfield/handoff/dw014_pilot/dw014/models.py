"""Predictor A (reads a only), feature-space baselines, and the shared bottleneck corrector."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


class Scaler:
    """Per-dimension mean / std fitted on training rows only."""

    def __init__(self, x: np.ndarray, eps: float = 1e-6):
        flat = x.reshape(-1, x.shape[-1]).astype(np.float64)
        self.mu = flat.mean(0).astype(np.float32)
        self.sd = np.maximum(flat.std(0), eps).astype(np.float32)

    def fwd(self, x):
        return (x - self.mu) / self.sd

    def inv(self, x):
        return x * self.sd + self.mu


def last_baseline(a: np.ndarray, K: int) -> np.ndarray:
    return np.repeat(a[:, -1:, :], K, axis=1)


def cv_factors(T: int, K: int, prefix_frames: float, future_frames: float) -> np.ndarray:
    """Constant-velocity step multipliers.

    The T history features are taken as evenly spaced windows over the prefix (spacing prefix_frames / T, the last
    centred half a spacing before the prefix end); target segment k is centred at (k + 0.5) * future_frames / K after
    the prefix end.  factor_k = (centre distance from the last history centre) / spacing.
    """
    da = prefix_frames / T
    centres = (np.arange(K) + 0.5) * future_frames / K
    return ((centres + 0.5 * da) / da).astype(np.float32)


def cv_baseline(a: np.ndarray, K: int, prefix_frames: float, future_frames: float) -> np.ndarray:
    v = a[:, -1, :] - a[:, -2, :]
    f = cv_factors(a.shape[1], K, prefix_frames, future_frames)
    return a[:, -1, None, :] + f[None, :, None] * v[:, None, :]


class Predictor(nn.Module):
    """Small nonlinear temporal model: GRU over (x_t, x_t - x_{t-1}); predicts c as a_last + residual."""

    def __init__(self, T: int, D: int, K: int, hidden: int):
        super().__init__()
        self.K, self.D = K, D
        self.inp = nn.Linear(2 * D, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + D, hidden), nn.GELU(), nn.Linear(hidden, K * D))

    def forward(self, a):  # a: [B, T, D] standardized
        d = torch.cat([torch.zeros_like(a[:, :1]), a[:, 1:] - a[:, :-1]], dim=1)
        h = torch.nn.functional.gelu(self.inp(torch.cat([a, d], dim=-1)))
        _, hT = self.gru(h)
        last = a[:, -1]
        out = self.head(torch.cat([hT[0], last], dim=-1)).view(-1, self.K, self.D)
        return last[:, None, :] + out


class Corrector(nn.Module):
    """Shared residual corrector: [a, aux(H)] -> continuous tanh bottleneck -> delta added to the A base.

    Every arm uses this exact class with the same (T, D, K, H, width, bottleneck), so parameter count and initial
    weights (same seed) are identical across arms; only the auxiliary input differs.
    """

    def __init__(self, T: int, D: int, K: int, H: int, width: int, bottleneck: int):
        super().__init__()
        self.K, self.D = K, D
        self.enc_a = nn.Linear(T * D, width)
        self.enc_x = nn.Linear(H, width)
        self.mid = nn.Sequential(nn.GELU(), nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, bottleneck),
                                 nn.Tanh())
        self.out = nn.Linear(bottleneck, K * D)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, a_flat, x):
        z = self.mid(torch.cat([self.enc_a(a_flat), self.enc_x(x)], dim=-1))
        return self.out(z).view(-1, self.K, self.D)


def n_params(m: nn.Module) -> int:
    return int(sum(p.numel() for p in m.parameters()))


def fit(model: nn.Module, inputs: tuple, target: torch.Tensor, steps: int, batch: int, lr: float, wd: float,
        seed: int) -> dict:
    """Fixed-step AdamW with a seeded minibatch order. Returns loss trace summary."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    n = target.shape[0]
    bs = min(batch, n)
    model.train()
    losses = []
    for _ in range(steps):
        idx = torch.randperm(n, generator=g)[:bs]
        pred = model(*(x[idx] for x in inputs))
        loss = torch.mean((pred - target[idx]) ** 2)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    model.eval()
    k = max(1, min(10, steps // 10))
    return {"steps": steps, "loss_first": losses[0] if losses else None,
            "loss_first10_mean": float(np.mean(losses[:k])) if losses else None,
            "loss_last10_mean": float(np.mean(losses[-k:])) if losses else None}
