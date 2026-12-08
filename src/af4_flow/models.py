"""Degree-only profile prediction and an equivariant dense velocity backbone."""
from __future__ import annotations

import torch
from torch import nn


def mlp(n_in: int, hidden: int, n_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(n_in, hidden), nn.SiLU(), nn.Linear(hidden, n_out))


class ProfilePredictor(nn.Module):
    """DeepSets degree encoder queried at m ordered quantile positions."""
    def __init__(self, hidden: int = 64):
        super().__init__()
        self.encoder = mlp(1, hidden, hidden)
        self.head = mlp(hidden + 3, hidden, 1)

    def forward(self, degrees: torch.Tensor) -> torch.Tensor:
        n = len(degrees)
        m = int(degrees.sum().detach().item()) // 2
        if m < 1:
            raise ValueError("A curvature profile requires at least one edge")
        d = degrees.sort().values.float() / max(n - 1, 1)
        pooled = self.encoder(d[:, None]).mean(0)
        quantiles = (torch.arange(m, device=d.device, dtype=d.dtype) + .5) / m
        size = d.new_full((m, 1), n / 100.)
        mean_degree = d.mean().expand(m, 1)
        features = torch.cat([pooled.expand(m, -1), quantiles[:, None], size, mean_degree], -1)
        return self.head(features).squeeze(-1).sort().values


class VelocityNetwork(nn.Module):
    """Message passing and symmetric pair readout; no degree projection."""
    def __init__(self, hidden: int = 64, layers: int = 3):
        super().__init__()
        self.input = mlp(3, hidden, hidden)
        self.layers = nn.ModuleList(mlp(2 * hidden, hidden, hidden) for _ in range(layers))
        self.output = mlp(2 * hidden + 3, hidden, 1)

    def forward(self, a: torch.Tensor, t: torch.Tensor | float, degrees: torch.Tensor) -> torch.Tensor:
        n = len(a)
        time = torch.as_tensor(t, dtype=a.dtype, device=a.device).reshape(())
        h = self.input(torch.stack([degrees / max(n-1, 1), a.sum(-1) / max(n-1, 1), time.expand(n)], -1))
        for layer in self.layers:
            h = h + layer(torch.cat([h, a @ h / n], -1))
        hi, hj = h[:, None, :].expand(n, n, -1), h[None, :, :].expand(n, n, -1)
        features = torch.cat([hi + hj, (hi - hj).abs(), a[..., None],
                              (a @ a / n)[..., None], time.expand(n, n, 1)], -1)
        v = self.output(features).squeeze(-1)
        v = .5 * (v + v.T)
        return v - torch.diag_embed(v.diag())


def linear_bridge(a0: torch.Tensor, a1: torch.Tensor, t: torch.Tensor | float):
    return (1 - t) * a0 + t * a1, a1 - a0


@torch.no_grad()
def integrate(model: VelocityNetwork, a0: torch.Tensor, degrees: torch.Tensor,
              steps: int, method: str = "heun") -> torch.Tensor:
    if steps < 1 or method not in {"euler", "heun"}:
        raise ValueError("Use positive steps and method euler or heun")
    a, dt = a0.clone(), 1. / steps
    for k in range(steps):
        v = model(a, k * dt, degrees)
        if method == "heun":
            v = .5 * (v + model(a + dt*v, (k+1)*dt, degrees))
        a = a + dt * v
        a = .5 * (a + a.T)
        a.fill_diagonal_(0)
    return a

