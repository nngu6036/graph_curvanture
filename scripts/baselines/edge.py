"""Adapter for the upstream EDGE degree-guided binomial model."""
from __future__ import annotations

from types import SimpleNamespace
import contextlib
import io
import math

import numpy as np
import torch


def _batch(graphs, degrees=None):
    from torch_geometric.data import Batch, Data

    items = []
    for i, a in enumerate(graphs):
        n = len(a)
        pairs = torch.triu_indices(n, n, offset=1)
        labels = torch.as_tensor(a, dtype=torch.long)[pairs[0], pairs[1]]
        d = a.sum(1) if degrees is None else degrees[i]
        items.append(
            Data(
                num_nodes=n,
                node_attr=torch.zeros(n, dtype=torch.long),
                full_edge_index=pairs,
                full_edge_attr=labels,
                degree=torch.as_tensor(d, dtype=torch.long),
                nodes_per_graph=torch.tensor([n]),
                edges_per_graph=torch.tensor([pairs.shape[1]]),
            )
        )
    return Batch.from_data_list(items)


class Edge:
    def __init__(self, cfg, train, device):
        from model import get_model

        args = SimpleNamespace(
            arch="TGNN_degree_guided",
            num_node_classes=2,
            num_edge_classes=2,
            final_prob_node=[1 - 1e-12, 1e-12],
            final_prob_edge=[1 - 1e-12, 1e-12],
            loss_type="vb_ce_xt_prescribred_st",
            parametrization="xt_prescribed_st",
            max_degree=max(int(a.sum(1).max()) for a in train),
            degree=True,
            sample_time_method="importance",
            noise_schedule="linear",
            augmented_feature_dict={},
            has_node_feature=False,
            norm="None",
            diffusion_dim=cfg["dim"],
            diffusion_steps=cfg["steps"],
            num_heads=cfg["heads"],
            dp_rate=0.1,
            device=device,
        )
        if args.diffusion_steps <= 20:
            raise ValueError("EDGE linear schedule requires more than 20 steps")
        self.device = device
        self.model = get_model(args, self).to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg["learning_rate"])

    def loss(self, graphs):
        batch = _batch(graphs).to(self.device)
        objective = -self.model.log_prob(batch).sum()
        return objective / (math.log(2) * batch.num_entries)

    def sample(self, num_samples):
        """Upstream sampler callback, conditional only on permuted training degrees."""
        if num_samples != len(self.degrees):
            raise ValueError("Unexpected EDGE sample count")
        empty = [np.zeros((len(d), len(d)), dtype=np.uint8) for d in self.degrees]
        return _batch(empty, self.degrees)

    @torch.no_grad()
    def generate(self, degrees):
        self.degrees = degrees
        with contextlib.redirect_stdout(io.StringIO()):
            graph = self.model.sample(len(degrees))
        rows, cols = graph.edge_index.cpu().numpy()
        ptr = graph.ptr.cpu().numpy()
        outputs = []
        for i, d in enumerate(degrees):
            mask = (rows >= ptr[i]) & (rows < ptr[i + 1])
            a = np.zeros((len(d), len(d)), dtype=np.uint8)
            a[rows[mask] - ptr[i], cols[mask] - ptr[i]] = 1
            outputs.append(a | a.T)
        return outputs
