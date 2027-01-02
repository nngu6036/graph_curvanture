"""CatFlow's Gaussian graph path and categorical endpoint predictor."""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

from scripts.baselines.wrapper import GraphWrapper, pyg_batch, validate_transformer


class CatFlowWrapper(GraphWrapper):
    """Train, sample or score CatFlow using the project's prepared graph splits."""

    name = env = "CATFLOW"
    flow = "continuous"
    entry = "flow_matching.py"
    packages = ("models", "utils", "structural", "flow_matching")

    def adapter(self, data, settings, device):
        return CatFlowAdapter(data, settings, device)

    def validate(self):
        super().validate()
        validate_transformer(self.settings["model"])
        train = self.settings["training"]
        for key in ("learning_rate", "weight_decay", "edge_weight", "grad_clip"):
            value = train[key]
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                raise ValueError(f"training.{key} must be finite and nonnegative")
            if key != "weight_decay" and value == 0:
                raise ValueError(f"training.{key} must be positive")


class CatFlowAdapter:
    def __init__(self, data, settings, device):
        from models.transformer import GraphTransformer

        self.data = data
        self.device = device
        self.steps = settings["generation"]["steps"]
        train, model = settings["training"], settings["model"]
        self.edge_weight = train["edge_weight"]
        # Scale the upstream graph transformer to the pipeline's hidden width.
        width = model["hidden"]
        dims = dict(X=len(data.node_vocab), E=len(data.edge_vocab), y=1)
        self.model = GraphTransformer(
            n_layers=model["layers"],
            input_dims=dims,
            output_dims=dims,
            hidden_mlp_dims=dict(X=2 * width, E=width, y=width),
            hidden_dims=dict(
                dx=width,
                de=width // 2,
                dy=width,
                n_head=model["heads"],
                dim_ffX=2 * width,
                dim_ffE=width // 2,
                dim_ffy=2 * width,
            ),
            act_fn_in=nn.ReLU(),
            act_fn_out=nn.ReLU(),
        ).to(device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=train["learning_rate"], weight_decay=train["weight_decay"]
        )

    def loss(self, indices):
        """Apply train_graph_epoch's KLD objective to one project training batch."""
        from flow_matching import conditional_velocity
        from utils import to_dense

        batch = pyg_batch(self.data, indices).to(self.device)
        graph, mask = to_dense(
            batch.x, batch.edge_index, batch.edge_attr, batch.batch, max_nodes=None
        )
        graph.mask(mask)
        # Keep a batch dimension for the last row, even when it is a singleton.
        t = torch.rand((len(indices), 1), device=self.device)
        # CatFlow requires these arguments even though the Gaussian branch ignores them.
        params = dict(tau_t=None, mu=8, sigma=0)
        x, _ = conditional_velocity("normal", graph.X.float(), t[:, :, None], **params)
        e, _ = conditional_velocity(
            "normal", graph.E.float(), t[:, :, None, None], edge=True, **params
        )
        e.diagonal(dim1=1, dim2=2).zero_()
        pred = self.model(x, e, t, mask)
        # Class zero represents a real absent edge. Only padding and loops have no class.
        pairs = graph.E.any(dim=-1)
        node_loss = F.cross_entropy(pred.X[mask], graph.X[mask].argmax(-1))
        edge_loss = F.cross_entropy(pred.E[pairs], graph.E[pairs].argmax(-1))
        return node_loss + self.edge_weight * edge_loss

    @torch.no_grad()
    def generate(self, sizes):
        """Integrate CatFlow's graph ODE and decode with the original project vocabularies."""
        from flow_matching import ODEFuncGraph, odeint
        from utils import PlaceHolder

        b, n = len(sizes), max(sizes)
        mask = (
            torch.arange(n, device=self.device)[None, :]
            < torch.tensor(sizes, device=self.device)[:, None]
        )
        x = torch.randn(b, n, len(self.data.node_vocab), device=self.device)
        e = torch.randn(b, n, n, len(self.data.edge_vocab), device=self.device)
        # The normal branch of generate_graphs adds a small independent perturbation.
        x = x + 1e-6 * torch.randn_like(x)
        noise = 1e-6 * torch.randn_like(e)
        e = 0.5 * (e + e.transpose(1, 2)) + 0.5 * (noise + noise.transpose(1, 2))
        graph = PlaceHolder(X=x, E=e, y=None).mask(mask)
        state = torch.cat((graph.X.flatten(), graph.E.flatten())).unsqueeze(-1)
        split = x.numel()
        field = ODEFuncGraph(
            self.model,
            x.shape,
            e.shape,
            split,
            n,
            distribution="normal",
            tau_t=None,
            loss_function="kld",
            mu=8,
            gumbel=None,
            mask=mask,
        )
        # Match the upstream fixed Euler path. An explicit grid guarantees exactly
        # 'steps' evaluations, all before the 1/(1-t) singularity at the endpoint.
        grid = torch.linspace(0, 1, self.steps + 1, device=self.device)
        final = odeint(
            field,
            state,
            grid[[0, -1]],
            method="euler",
            options={"grid_constructor": lambda *args: grid},
        )[-1]
        if not torch.isfinite(final).all():
            raise FloatingPointError("Nonfinite CatFlow sample")
        nodes = final[:split].reshape(x.shape).argmax(-1).cpu().numpy()
        upper = torch.triu(final[split:].reshape(e.shape).argmax(-1), diagonal=1)
        edges = (upper + upper.transpose(1, 2)).cpu().numpy()
        return [(x[:size], e[:size, :size]) for x, e, size in zip(nodes, edges, sizes)]
