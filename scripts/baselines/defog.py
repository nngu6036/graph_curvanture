"""Adapt the upstream DeFoG Lightning module to the project's categorical batches."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from scripts.baselines.wrapper import GraphWrapper, positive_int, pyg_batch, validate_transformer


class DeFoGWrapper(GraphWrapper):
    """Train, sample or score DeFoG using the project's prepared graph splits."""

    name = env = "DEFOG"
    flow = "discrete"
    entry = "src/graph_discrete_flow_model.py"
    packages = ("graph_discrete_flow_model", "src", "utils", "models", "metrics", "flow_matching")

    def adapter(self, data, settings, device):
        return DeFoGAdapter(data, settings, device)

    def validate(self):
        super().validate()
        cfg = self.settings
        model = cfg["model"]
        validate_transformer(model)
        positive_int(model["rrwp_steps"], "model.rrwp_steps")
        if model["extra_features"] not in (None, "cycles", "rrwp", "rrwp_only", "all"):
            raise ValueError("Unsupported DeFoG extra_features")
        if model["transition"] not in (
            "uniform",
            "marginal",
            "argmax",
            "absorbfirst",
            "edge_marginal",
            "node_marginal",
        ):
            raise ValueError("Unsupported DeFoG transition")
        for section in ("training", "generation"):
            if cfg[section]["time_distortion"] not in (
                "identity",
                "cos",
                "revcos",
                "polyinc",
                "polydec",
            ):
                raise ValueError(f"Unsupported {section}.time_distortion")
        weights = model["lambda_train"]
        if not isinstance(weights, list) or len(weights) != 2:
            raise ValueError("Expected model.lambda_train: [edge_weight, graph_weight]")
        for value in (
            cfg["training"]["learning_rate"],
            cfg["training"]["weight_decay"],
            cfg["generation"]["eta"],
            cfg["generation"]["omega"],
            *weights,
        ):
            if type(value) not in (float, int) or not np.isfinite(value) or value < 0:
                raise ValueError("DeFoG rates and loss weights must be finite and nonnegative")
        if not cfg["training"]["learning_rate"]:
            raise ValueError("training.learning_rate must be positive")


def _dataset_info(data):
    """Count directed off-diagonal pairs, including absent edges, on training rows."""
    nodes = np.zeros(len(data.node_vocab), dtype=np.int64)
    edges = np.zeros(len(data.edge_vocab), dtype=np.int64)
    sizes = []
    for i in data.connected_splits["train"]:
        x, e = data.nodes[i], data.edges[i]
        sizes.append(len(x))
        nodes += np.bincount(x, minlength=len(nodes))
        edges += np.bincount(e.ravel(), minlength=len(edges))
        edges[0] -= len(x)  # The diagonal is always zero and never a prediction target.
    if not sizes:
        raise ValueError("DeFoG requires connected training graphs")
    return SimpleNamespace(
        output_dims=dict(X=len(nodes), E=len(edges), y=0),
        node_types=torch.tensor(nodes / nodes.sum(), dtype=torch.float32),
        edge_types=torch.tensor(edges / edges.sum(), dtype=torch.float32),
        max_n_nodes=max(sizes),
        # sample_batch always receives explicit sizes from the shared sampling schedule.
        nodes_dist=SimpleNamespace(prob=torch.tensor(np.bincount(sizes) / len(sizes))),
    )


def _parameters(name, settings):
    model, train, sample = settings["model"], settings["training"], settings["generation"]
    width = model["hidden"]
    half = width // 2
    return SimpleNamespace(
        dataset=SimpleNamespace(name=name),
        general=SimpleNamespace(
            name="defog", conditional=False, log_every_steps=50, number_chain_steps=1
        ),
        model=SimpleNamespace(
            transition=model["transition"],
            n_layers=model["layers"],
            lambda_train=model["lambda_train"],
            hidden_dims=dict(
                dx=width,
                de=half,
                dy=half,
                n_head=model["heads"],
                dim_ffX=width,
                dim_ffE=half,
                dim_ffy=width,
            ),
            hidden_mlp_dims=dict(X=width, E=half, y=width),
        ),
        train=SimpleNamespace(
            lr=train["learning_rate"],
            weight_decay=train["weight_decay"],
            time_distortion=train["time_distortion"],
        ),
        sample=SimpleNamespace(
            sample_steps=sample["steps"],
            time_distortion=sample["time_distortion"],
            eta=sample["eta"],
            omega=sample["omega"],
            rdb="general",
            rdb_crit="dummy",
        ),
    )


class DeFoGAdapter:
    def __init__(self, data, settings, device):
        from graph_discrete_flow_model import GraphDiscreteFlowModel
        from metrics.abstract_metrics import TrainAbstractMetricsDiscrete
        from models.extra_features import DummyExtraFeatures, ExtraFeatures
        from src import utils

        self.data = data
        self.device = device
        info = _dataset_info(data)
        model = settings["model"]
        kind = model["extra_features"]
        extra = (
            DummyExtraFeatures() if kind is None else ExtraFeatures(kind, model["rrwp_steps"], info)
        )
        # Infer feature widths from a real training graph as in AbstractDatasetInfos.
        batch = pyg_batch(data, data.connected_splits["train"][:1])
        dense, mask = utils.to_dense(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
        features = extra(dict(X_t=dense.X, E_t=dense.E, y_t=batch.y, node_mask=mask))
        info.input_dims = dict(
            X=batch.x.size(1) + features.X.size(-1),
            E=batch.edge_attr.size(1) + features.E.size(-1),
            y=1 + features.y.size(-1),  # Time is the only conditioning input.
        )
        self.model = GraphDiscreteFlowModel(
            cfg=_parameters(data.metadata["name"], settings),
            dataset_infos=info,
            train_metrics=TrainAbstractMetricsDiscrete(),
            sampling_metrics=None,
            visualization_tools=None,
            extra_features=extra,
            domain_features=DummyExtraFeatures(),
        ).to(device)
        self.optimizer = self.model.configure_optimizers()

    def loss(self, indices):
        batch = pyg_batch(self.data, indices).to(self.device)
        self.model.train_loss.reset()
        # Use a non-logging step so upstream never writes to an active W&B run.
        return self.model.training_step(batch, 1)["loss"]

    @torch.no_grad()
    def generate(self, sizes):
        self.model.eval()
        samples, _ = self.model.sample_batch(
            batch_id=0,
            batch_size=len(sizes),
            keep_chain=0,
            number_chain_steps=1,
            save_final=0,
            num_nodes=torch.as_tensor(sizes, dtype=torch.long, device=self.device),
            save_visualization=False,
        )
        return [(x.numpy(), e.numpy()) for x, e in samples]
