"""Flowette on the project's connected splits and categorical graph archives."""
from __future__ import annotations

from collections import defaultdict
import math
import random

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .flowette_priors import fit_prior, resolve_prior, sample_source, training_statistics
from .wrapper import GraphWrapper, positive_int, pyg_graphs


class FlowetteWrapper(GraphWrapper):
    """Train, sample or evaluate Flowette using the checkout at FLOWETTE."""

    name = env = "FLOWETTE"
    flow = "continuous"
    entry = "fm_graphex/models/velocity_field.py"
    packages = ("fm_graphex",)

    def validate(self):
        super().validate()
        model = self.settings["model"]
        model["prior"] = resolve_prior(self.dataset, model["prior"])
        for key in ("hidden", "layers", "encoder_hidden", "encoder_dim", "encoder_layers"):
            positive_int(model[key], f"model.{key}")
        train = self.settings["training"]
        positive_int(train["encoder_epochs"], "training.encoder_epochs")
        for section, key in (("model", "prior_limit"), ("training", "encoder_limit")):
            value = self.settings[section][key]
            if value is not None:
                positive_int(value, f"{section}.{key}")
        for key in (
            "learning_rate",
            "encoder_learning_rate",
            "grad_clip",
            "alpha_fgw",
            "lambda_x",
            "lambda_e",
            "beta_end",
            "beta_valence",
            "beta_atom_hist",
        ):
            value = train[key]
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"training.{key} must be finite and nonnegative")
            if key in ("learning_rate", "encoder_learning_rate", "grad_clip") and not value:
                raise ValueError(f"training.{key} must be positive")
        if train["alpha_fgw"] > 1:
            raise ValueError("training.alpha_fgw must be in [0, 1]")
        gen = self.settings["generation"]
        if gen["edge_budget"] not in ("sample", "mean", "median"):
            raise ValueError("generation.edge_budget must be sample, mean or median")
        if type(gen["prune_valence"]) is not bool:
            raise ValueError("generation.prune_valence must be a boolean")

    def adapter(self, data, settings, device):
        return FlowetteAdapter(data, settings, device, self.seed)


def _dense(graph, num_nodes, edge_feat_dim):
    """Flowette dense inputs for our bidirectional PyG graphs, without per-edge GPU sync."""
    u, v = graph.edge_index
    a = graph.x.new_zeros(num_nodes, num_nodes)
    e = graph.x.new_zeros(num_nodes, num_nodes, edge_feat_dim)
    a[u, v] = 1
    e[u, v] = graph.edge_attr
    return a, graph.x, e


def _prune(edges, orders, limits):
    """Apply Flowette's highest-order-first pruning while keeping every node and label."""
    weights = orders[edges]
    while True:
        over = np.flatnonzero(weights.sum(axis=1) > limits + 1e-6)
        if not len(over):
            return
        i = over[0]
        j = weights[i].argmax()
        edges[i, j] = edges[j, i] = 0
        weights[i, j] = weights[j, i] = 0


class FlowetteAdapter(nn.Module):
    def __init__(self, data, settings, device, seed):
        super().__init__()
        import fm_graphex.config as cfg

        # FGW imports DEVICE by value. Configure the isolated checkout first.
        cfg.DEVICE = device
        self.nx = cfg.NUM_ATOM_TYPES = len(data.node_vocab)
        self.ne = cfg.NUM_BOND_TYPES = len(data.edge_vocab) - 1
        cfg.EXTRA_NODE_FEATS = 0
        from fm_graphex.flow_matching import training
        from fm_graphex.models.encoder import DenseGINEncoder, GINEncoder
        from fm_graphex.models.velocity_field import VelocityFieldGNNTransformer

        training.build_dense_type_graph = _dense
        self.data, self.settings, self.device, self.seed = data, settings, device, seed
        self.molecular = data.metadata["molecular"]
        self.typed = self.nx > 1 or self.ne > 1
        self.prior = None
        self._block_counts = {}
        model = settings["model"]
        encoder = dict(
            in_dim=self.nx,
            hidden_dim=model["encoder_hidden"],
            out_dim=model["encoder_dim"],
            num_layers=model["encoder_layers"],
        )
        self.encoder = (
            GINEncoder(edge_dim=self.ne, **encoder) if self.typed else DenseGINEncoder(**encoder)
        )
        self.velocity = VelocityFieldGNNTransformer(
            self.nx, self.ne, hidden_dim=model["hidden"], num_layers=model["layers"]
        )
        self.to(device)
        self.optimizer = torch.optim.AdamW(
            self.velocity.parameters(), lr=settings["training"]["learning_rate"]
        )

    @property
    def model(self):
        return self

    def get_extra_state(self):
        return self.prior

    def set_extra_state(self, state):
        import fm_graphex.config as cfg

        self.prior = state
        self.encoder.requires_grad_(False).zero_grad(set_to_none=True)
        self.node_weights = np.asarray(state["node_counts"])
        self.bond_weights = np.asarray(state["bond_counts"])
        self.missing_nodes = torch.as_tensor(self.node_weights == 0, device=self.device)
        self.missing_bonds = torch.as_tensor(self.bond_weights == 0, device=self.device)
        if self.molecular:
            cfg.MAX_VALENCE_PER_TYPE = torch.tensor(state["valence_limits"], device=self.device)
            self.orders = np.r_[0.0, cfg.BOND_ORDERS.numpy()]

    def _targets(self, indices):
        graphs = pyg_graphs(self.data, indices)
        for g in graphs:
            # Flowette predicts presence in A and only present-edge types in E.
            g.edge_attr = g.edge_attr[:, 1:]
        return graphs

    def prepare_training(self):
        from fm_graphex.flow_matching.synthetic_training import pretrain_encoder_reconstruct_adj

        model, train = self.settings["model"], self.settings["training"]
        topology = fit_prior(self.data, model["prior"], self.seed, model["prior_limit"])
        prior = dict(topology=topology, **training_statistics(self.data))
        ids = np.random.permutation(self.data.connected_splits["train"])[: train["encoder_limit"]]
        examples = self._targets(ids)
        if self.typed:
            self._pretrain_typed(examples)
        else:
            pretrain_encoder_reconstruct_adj(
                self.encoder,
                examples,
                num_epochs=train["encoder_epochs"],
                lr=train["encoder_learning_rate"],
                max_graphs=len(examples),
            )
        self.set_extra_state(prior)

    def _pretrain_typed(self, examples):
        """Upstream autoencoder objective with project node types and no external loader."""
        from fm_graphex.models.encoder import SimpleGraphDecoder

        train = self.settings["training"]
        decoder = SimpleGraphDecoder(self.settings["model"]["encoder_dim"], self.nx, self.ne)
        decoder.to(self.device)
        params = list(self.encoder.parameters()) + list(decoder.parameters())
        opt = torch.optim.AdamW(params, lr=train["encoder_learning_rate"])
        bs = train["batch_size"]
        for _ in range(train["encoder_epochs"]):
            order = np.random.permutation(len(examples))
            for start in range(0, len(order), bs):
                opt.zero_grad(set_to_none=True)
                batch = order[start : start + bs]
                for i in batch:
                    graph = examples[i].clone().to(self.device)
                    n = graph.num_nodes
                    if n < 2:
                        continue
                    z = self.encoder(graph.x, graph.edge_index, graph.edge_attr)
                    nodes, edges = decoder(z)
                    # The decoder places the absent-edge class last.
                    truth = graph.edge_index.new_full((n, n), self.ne)
                    u, v = graph.edge_index
                    truth[u, v] = graph.edge_attr.argmax(-1)
                    u, v = torch.triu_indices(n, n, 1, device=self.device)
                    loss = F.cross_entropy(nodes, graph.x.argmax(-1))
                    loss = loss + F.cross_entropy(edges[u, v], truth[u, v])
                    (loss / len(batch)).backward()
                nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                opt.step()

    def _source(self, n, target_blocks=None):
        graph = sample_source(self.prior["topology"], n, target_blocks=target_blocks)
        if self.typed:
            from fm_graphex.features.molecule_like_features import sample_random_noise_features

            # Sample one label per undirected edge. The project encodes all
            # attributes in a single categorical ID and does not use positions.
            u, v = graph.edge_index
            pairs = graph.edge_index[:, u < v]
            graph.x, _, attr, _, _ = sample_random_noise_features(
                n, pairs, self.node_weights, np.arange(self.nx), self.bond_weights
            )
            graph.edge_index = torch.cat((pairs, pairs.flip(0)), dim=1)
            graph.edge_attr = attr.repeat(2, 1)
        return graph.to(self.device)

    def _training_source(self, index, target):
        # As in Flowette's SBM training sampler, match each target's estimated
        # block count. During generation only the fitted mixture is available.
        if self.prior["topology"]["mode"] == "sbm" and index not in self._block_counts:
            from fm_graphex.data import synthetic_graphex_noise as syn

            graph = syn.pyg_to_nx_undirected_simple(target)
            self._block_counts[index] = syn.estimate_k_greedy_modularity(graph)
        return self._source(target.num_nodes, self._block_counts.get(index))

    @torch.no_grad()
    def _pair(self, indices, targets, alpha):
        from fm_graphex.flow_matching.training import _equal_size_assignment
        from fm_graphex.ot.fgw import batch_fgw_distance_matrix

        self.encoder.eval()
        # Flowette constrains the Hungarian assignment to equal sizes. Skip
        # solving the expensive FGW problems for ineligible cross-size pairs.
        groups = defaultdict(list)
        for i, graph in zip(indices, targets):
            groups[graph.num_nodes].append((self._training_source(i, graph), graph))
        pairs = []
        for matches in groups.values():
            sources, group = zip(*matches)
            distances, plans = batch_fgw_distance_matrix(self.encoder, sources, group, alpha)
            rows, cols = _equal_size_assignment(distances, sources, group)
            pairs.extend((sources[i], group[j], plans[i, j]) for i, j in zip(rows, cols))
        return pairs

    def loss(self, indices):
        from fm_graphex.flow_matching.training import fm_batch_loss

        train = self.settings["training"]
        targets = self._targets(indices)
        pairs = self._pair(indices, targets, train["alpha_fgw"])
        return fm_batch_loss(
            self.velocity,
            self.encoder,
            targets,
            precomputed_pairs=pairs,
            # Source sampling has already taken place for the matched pairs.
            cycle_counts=[],
            graphon=None,
            atom_prob=None,
            atom_z=None,
            bond_prob=None,
            formal_charge_prob=None,
            max_atoms=max(g.num_nodes for g in targets),
            lambda_x=train["lambda_x"],
            lambda_e=train["lambda_e"],
            beta_end=train["beta_end"],
            beta_valence=train["beta_valence"] if self.molecular else 0.0,
            beta_atom_hist=train["beta_atom_hist"] if self.molecular else 0.0,
        )

    @torch.no_grad()
    def generate(self, sizes):
        from fm_graphex.flow_matching.sampling import integrate_flow, threshold_adjacency
        from fm_graphex.flow_matching.synthetic_sampling import expected_num_edges_synthetic

        gen = self.settings["generation"]
        draws = []
        for n in sizes:
            initial = _dense(self._source(n), n, self.ne)
            a, x, e = integrate_flow(self.velocity, *initial, n_steps=gen["steps"])
            if not all(torch.isfinite(t).all() for t in (a, x, e)):
                raise FloatingPointError("Nonfinite Flowette sample")
            counts = self.prior["edge_counts"]
            if gen["edge_budget"] == "sample":
                # The upstream helper copies the entire list on every draw.
                # All requested sizes come from this same training population.
                m = random.choice(counts[n])
            else:
                m = expected_num_edges_synthetic(
                    n, counts, fallback_density=0.0, mode=gen["edge_budget"]
                )
            mask = threshold_adjacency(a, n, m)
            x[:, self.missing_nodes] = -torch.inf
            e[:, :, self.missing_bonds] = -torch.inf
            nodes = x.argmax(-1).cpu().numpy()
            edges = ((e.argmax(-1) + 1) * mask.long()).cpu().numpy()
            if self.molecular and gen["prune_valence"]:
                _prune(edges, self.orders, np.asarray(self.prior["valence_limits"])[nodes])
            draws.append((nodes, edges))
        return draws
