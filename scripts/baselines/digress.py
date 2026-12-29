"""Use the official DiGress discrete model, transitions, features and reverse sampler."""
from __future__ import annotations

from types import SimpleNamespace
import torch
import torch.nn.functional as F


class Digress:
    def __init__(self, cfg, train, device):
        from src.diffusion_model_discrete import DiscreteDenoisingDiffusion
        from src.diffusion.extra_features import DummyExtraFeatures, ExtraFeatures

        n_pairs = sum(len(a) * (len(a) - 1) for a in train)
        n_edges = sum(int(a.sum()) for a in train)
        info = SimpleNamespace(
            input_dims=dict(X=4, E=2, y=6),
            output_dims=dict(X=1, E=2, y=0),
            node_types=torch.ones(1),
            edge_types=torch.tensor([n_pairs - n_edges, n_edges]),
            max_n_nodes=max(map(len, train)),
            nodes_dist=None,
        )
        if cfg["features"] != "cycles":
            raise ValueError("This adapter expects DiGress cycle features")
        w = cfg["width"]
        params = SimpleNamespace(
            general=SimpleNamespace(name="study", log_every_steps=1, number_chain_steps=1),
            train=SimpleNamespace(lr=cfg["learning_rate"], weight_decay=1e-12),
            model=SimpleNamespace(
                transition="marginal",
                diffusion_noise_schedule="cosine",
                diffusion_steps=cfg["steps"],
                n_layers=cfg["layers"],
                lambda_train=[5, 0],
                hidden_dims=dict(
                    dx=w, de=w // 2, dy=w // 2, n_head=8, dim_ffX=w, dim_ffE=w // 2, dim_ffy=w
                ),
                hidden_mlp_dims=dict(X=w, E=w // 2, y=w),
            ),
        )
        self.device = device
        self.model = DiscreteDenoisingDiffusion(
            params, info, None, None, None, ExtraFeatures("cycles", info), DummyExtraFeatures()
        ).to(device)
        self.optimizer = self.model.configure_optimizers()

    def loss(self, graphs):
        width = max(map(len, graphs))
        sizes = torch.tensor(list(map(len, graphs)), device=self.device)
        mask = torch.arange(width, device=self.device)[None] < sizes[:, None]
        pairs = mask[:, :, None] & mask[:, None, :]
        pairs &= ~torch.eye(width, device=self.device, dtype=torch.bool)
        adj = torch.zeros((len(graphs), width, width), dtype=torch.long, device=self.device)
        for i, a in enumerate(graphs):
            adj[i, : len(a), : len(a)] = torch.as_tensor(a, device=self.device)
        x = mask.unsqueeze(-1).float()
        edges = F.one_hot(adj, 2).float() * pairs.unsqueeze(-1)
        y = x.new_zeros((len(graphs), 0))
        noisy = self.model.apply_noise(x, edges, y, mask)
        pred = self.model(noisy, self.model.compute_extra_data(noisy), mask)
        # With one node class and no graph labels, only the edge term is nonzero.
        return self.model.cfg.model.lambda_train[0] * F.cross_entropy(pred.E[pairs], adj[pairs])

    @torch.no_grad()
    def generate(self, degrees):
        sizes = torch.tensor(list(map(len, degrees)), device=self.device)
        values = self.model.sample_batch(
            0, len(degrees), keep_chain=0, number_chain_steps=1, save_final=0, num_nodes=sizes
        )
        return [a.numpy() for _, a in values]
