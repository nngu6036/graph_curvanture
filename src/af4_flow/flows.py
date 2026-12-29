"""Joint categorical graph flows. A state stores n nodes and n(n-1)/2 pairs.

There is no diagonal or padding in the network, loss or sampler. Use one graph
at a time with gradient accumulation for mixed sizes. Pair order is triu(1).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .models import mlp


def encode(nodes, edges, n_types, e_types, device):
    x = torch.tensor(nodes, dtype=torch.long, device=device)
    i, j = torch.triu_indices(len(x), len(x), 1, device=device)
    e = torch.as_tensor(edges, dtype=torch.long, device=device)[i, j]
    return F.one_hot(x, n_types).float(), F.one_hot(e, e_types).float()


def decode(state):
    x, e = state
    n = len(x)
    edges = np.zeros((n, n), dtype=np.int32)
    edges[np.triu_indices(n, 1)] = e.argmax(-1).cpu().numpy()
    return x.argmax(-1).cpu().numpy(), edges + edges.T


class GraphFlow(nn.Module):
    """Equivariant node updates with a separate message channel per edge type."""

    def __init__(self, n_types, e_types, hidden=64, layers=3, pair_chunk=4096, *, pair_only=False):
        super().__init__()
        if min(n_types, e_types - 1, hidden, layers, pair_chunk) < 1:
            raise ValueError("Empty vocabulary, layer or pair chunk")
        if pair_only and (n_types, e_types) != (1, 2):
            raise ValueError("Binary flow requires one constant node class and two pair classes")
        self.n_types, self.e_types, self.chunk = n_types, e_types, pair_chunk
        self.embed = mlp(n_types + 3, hidden, hidden)
        self.layers = nn.ModuleList(
            nn.Sequential(mlp(hidden * e_types, hidden, hidden), nn.LayerNorm(hidden))
            for _ in range(layers)
        )
        self.node_head = None if pair_only else mlp(hidden, hidden, n_types)
        self.pair_head = mlp(2 * hidden + e_types + 2, hidden, e_types)

    def _pairs(self, h, i, j, pair):
        left, right = h[i], h[j]
        return self.pair_head(torch.cat((left + right, (left - right).abs(), pair), dim=1))

    def forward(self, state, t, degrees):
        x, e = state
        n = len(x)
        i, j = torch.triu_indices(n, n, 1, device=x.device)
        typed = e.new_zeros((self.e_types - 1, n, n))
        typed[:, i, j] = e[:, 1:].T
        typed = typed + typed.transpose(1, 2)
        a = typed.sum(0)
        time = x.new_full((n, 1), float(t))
        normalizer = degrees.clamp_min(1).unsqueeze(1)
        features = torch.cat(
            (x, degrees[:, None] / (n - 1), a.sum(1, keepdim=True) / normalizer, time), 1
        )
        h = self.embed(features)
        for layer in self.layers:
            messages = (typed @ h).transpose(0, 1).reshape(n, -1) / normalizer
            h = h + layer(torch.cat((h, messages), 1))
        paths = (a @ a)[i, j] / (n - 1)
        pair = torch.cat((e, paths[:, None], time[0].expand(len(i), 1)), 1)
        outputs = []
        for ii, jj, block in zip(i.split(self.chunk), j.split(self.chunk), pair.split(self.chunk)):
            if self.training and torch.is_grad_enabled() and len(i) > self.chunk:
                # Rebuild only this pair block on backward to bound saved activations.
                out = checkpoint(self._pairs, h, ii, jj, block, use_reentrant=False)
            else:
                out = self._pairs(h, ii, jj, block)
            outputs.append(out)
        # A singleton class stays constant and has identically zero cross-entropy.
        return (x if self.node_head is None else self.node_head(h)), torch.cat(outputs)


def bridge(source, target, t, flow, generator=None):
    if not 0 <= t <= 1:
        raise ValueError("Bridge time must lie in [0, 1]")
    if flow == "continuous":
        return tuple(torch.lerp(a, b, t) for a, b in zip(source, target))
    if flow == "discrete":
        return tuple(
            a if a.shape[-1] == 1 else
            torch.where(torch.rand((len(a), 1), device=a.device, generator=generator) < t, b, a)
            for a, b in zip(source, target)
        )
    raise ValueError(f"Unknown flow {flow}")


def _predict(model, state, t, degrees, flow):
    nodes, edges = model(state, t, degrees)
    # A pair-only model passes the constant node channel through. For an ODE
    # that channel has zero velocity, including at the Heun correction step.
    if flow == "continuous" and getattr(model, "node_head", True) is None:
        nodes = torch.zeros_like(nodes)
    return nodes, edges


def flow_losses(model, source, target, degrees, t, flow, generator=None, *, include_present=False):
    state = bridge(source, target, t, flow, generator)
    predictions = _predict(model, state, t, degrees, flow)
    if flow == "continuous":
        losses = tuple((v - (b - a)).square().sum(-1) for v, a, b in zip(predictions, source, target))
    else:
        losses = tuple(
            F.cross_entropy(logits, y.argmax(-1), reduction="none")
            for logits, y in zip(predictions, target)
        )
    means = tuple(loss.mean() for loss in losses)
    if include_present:
        present = 1 - target[1][:, 0]
        return (*means, (losses[1].detach() * present).sum() / present.sum().clamp_min(1))
    return means


def jump_step(current, logits, probability, generator=None):
    """Euler mixture for the linear path, including unchanged states."""
    if not 0 <= probability <= 1:
        raise ValueError("Invalid discrete step probability")
    probabilities = current.lerp(logits.softmax(-1), probability)
    indices = torch.multinomial(probabilities, 1, generator=generator)
    return torch.zeros_like(current).scatter_(1, indices, 1)


def _project_binary(state, method, step, steps, stage):
    """Project each (absent, present) pair onto the line segment (1-p, p)."""
    nodes, pairs = state
    # Reject invalid model output before clamping, which would hide infinities.
    if not torch.isfinite(pairs).all():
        raise FloatingPointError(
            f"Nonfinite edge state at {method} step {step}/{steps} ({stage})"
        )
    # Euclidean projection. Scale before subtracting to avoid overflow.
    present = (0.5 + (0.5 * pairs[:, 1] - 0.5 * pairs[:, 0])).clamp_(0, 1)
    return nodes, torch.stack((1 - present, present), dim=1)


@torch.no_grad()
def sample(model, source, degrees, steps, flow, method, generator=None):
    allowed = {"continuous": ("euler", "heun"), "discrete": ("categorical",)}
    if steps < 1 or method not in allowed.get(flow, ()):
        raise ValueError(f"Invalid sampler {method} or steps {steps} for {flow}")
    binary = getattr(model, "node_head", True) is None
    state, calls = source, 0
    for k in range(steps):
        predictions = _predict(model, state, k / steps, degrees, flow)
        calls += 1
        if flow == "discrete":
            # h/(1-t) = 1/(steps-k), exactly 1 for the last update.
            state = tuple(
                z if z.shape[-1] == 1 else jump_step(z, pred, 1 / (steps - k), generator)
                for z, pred in zip(state, predictions)
            )
        else:
            proposal = tuple(z + v / steps for z, v in zip(state, predictions))
            # The binary bridge stays on the simplex. Off it, the adjacency
            # fed back into message passing and A @ A can grow without bound.
            if binary:
                proposal = _project_binary(proposal, method, k + 1, steps, "predictor")
            if method == "heun":
                corrected = _predict(model, proposal, (k + 1) / steps, degrees, flow)
                calls += 1
                proposal = tuple(
                    z + (v + u) / (2 * steps) for z, v, u in zip(state, predictions, corrected)
                )
                if binary:
                    proposal = _project_binary(proposal, method, k + 1, steps, "corrector")
            state = proposal
    if not all(torch.isfinite(z).all() for z in state):
        raise FloatingPointError("Nonfinite flow sample")
    return decode(state), calls
