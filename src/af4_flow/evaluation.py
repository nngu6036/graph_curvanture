"""Self-contained descriptive graph statistics and explicitly specified MMD.

These are not a reproduction of benchmark-specific ORCA or EMD-based protocols.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Sequence

import networkx as nx
import numpy as np

from .curvature import af4_profile


def _graph(adjacency: np.ndarray) -> nx.Graph:
    a = np.asarray(adjacency)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("Each graph must have a square adjacency matrix")
    if not np.isfinite(a).all() or not np.all((a == 0) | (a == 1)):
        raise ValueError("Evaluation expects binary finite adjacency matrices")
    if not np.array_equal(a, a.T) or np.any(np.diag(a)):
        raise ValueError("Evaluation expects simple undirected graphs")
    return nx.from_numpy_array(a.astype(np.uint8))


def _histogram(values: Sequence[float], bins: np.ndarray) -> np.ndarray:
    """Normalized frequencies and a final indicator for an empty observation set."""
    counts = np.histogram(np.asarray(values), bins=bins)[0].astype(float)
    return np.r_[counts / len(values), 0.] if len(values) else np.r_[counts, 1.]


def gaussian_mmd2(x: np.ndarray, y: np.ndarray, bandwidth: float = 1.) -> float:
    """Biased squared MMD, including diagonals, with exp(-||x-y||²/(2σ²))."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
        raise ValueError("MMD inputs must be two feature matrices of equal width")
    if not len(x) or not len(y) or not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("MMD requires nonempty populations and positive bandwidth")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("MMD features must be finite")

    def kernel(a, b):
        squared = np.maximum((a*a).sum(1)[:, None] + (b*b).sum(1)[None, :] - 2*a@b.T, 0.)
        return np.exp(-squared / (2*bandwidth**2))

    return float(max(0., kernel(x, x).mean() + kernel(y, y).mean() - 2*kernel(x, y).mean()))


def _spectral_values(graph: nx.Graph) -> np.ndarray:
    """Normalized Laplacian eigenvalues; isolated vertices have zero diagonal."""
    if not len(graph):
        return np.empty(0)
    a = nx.to_numpy_array(graph)
    d = a.sum(1)
    positive = d > 0
    inv = np.zeros_like(d)
    inv[positive] = 1/np.sqrt(d[positive])
    laplacian = np.diag(positive.astype(float)) - inv[:, None]*a*inv[None, :]
    return np.clip(np.linalg.eigvalsh(laplacian), 0., 2.)


def _profile(graph: nx.Graph) -> np.ndarray:
    # Generation may produce an edgeless graph; score it rather than discard it.
    return af4_profile(nx.to_numpy_array(graph, dtype=np.uint8)) if graph.number_of_edges() else np.empty(0)


def _topology_key(graph: nx.Graph) -> tuple:
    # A hash is only a prefilter; all equivalence decisions use exact isomorphism.
    labelled = graph.copy()
    nx.set_node_attributes(labelled, dict(graph.degree()), "degree")
    return len(graph), graph.number_of_edges(), nx.weisfeiler_lehman_graph_hash(labelled, node_attr="degree")


def _topology_fractions(generated: list[nx.Graph], train: list[nx.Graph]) -> tuple[float, float]:
    train_buckets, unique_buckets = defaultdict(list), defaultdict(list)
    for graph in train:
        train_buckets[_topology_key(graph)].append(graph)
    unique_count = novel_count = 0
    for graph in generated:
        key = _topology_key(graph)
        if not any(nx.is_isomorphic(graph, other) for other in unique_buckets[key]):
            unique_buckets[key].append(graph)
            unique_count += 1
        if not any(nx.is_isomorphic(graph, other) for other in train_buckets[key]):
            novel_count += 1
    return unique_count/len(generated), novel_count/len(generated)


def evaluate_populations(generated: list[np.ndarray], reference: list[np.ndarray],
                         train: list[np.ndarray], degree_conditions: list[np.ndarray] | None = None) -> dict:
    """Score populations; training graphs are used for novelty and descriptor similarity."""
    if not generated or not reference or not train:
        raise ValueError("Generated, reference, and training populations must be nonempty")
    generated_graphs, reference_graphs, train_graphs = ([_graph(a) for a in group] for group in (generated, reference, train))
    combined = generated_graphs + reference_graphs
    max_degree = max((d for g in combined+train_graphs for _, d in g.degree()), default=0)
    degree_bins = np.arange(max_degree+2)-.5
    clustering_bins, spectral_bins = np.linspace(0, 1, 21), np.linspace(0, 2, 41)
    profiles = [_profile(g) for g in combined]
    values = np.concatenate(profiles)
    low, high = (int(values.min()), int(values.max())) if len(values) else (0, 0)
    af4_bins = np.arange(low, high+2, dtype=float)-.5
    degree_features = np.asarray([_histogram([d for _, d in g.degree()], degree_bins) for g in combined])
    clustering_features = np.asarray([_histogram(list(nx.clustering(g).values()), clustering_bins) for g in combined])
    spectral_features = np.asarray([_histogram(_spectral_values(g), spectral_bins) for g in combined])
    af4_features = np.asarray([_histogram(p, af4_bins) for p in profiles])
    count = len(generated_graphs)
    metrics = {
        "generated_count": count, "reference_count": len(reference_graphs), "train_count": len(train_graphs),
        "mmd_estimator": "biased_squared_including_diagonal", "mmd_kernel": "gaussian_on_normalized_histograms",
        "mmd_bandwidth": 1., "histogram_empty_indicator": True,
        "histogram_support": {"degree": [0, int(max_degree)], "clustering": {"range": [0., 1.], "bins": 20},
                              "normalized_laplacian": {"range": [0., 2.], "bins": 40}, "af4": [low, high]},
        "connected_fraction": float(np.mean([len(g)>0 and nx.is_connected(g) for g in generated_graphs])),
    }
    for name, features in [("degree", degree_features), ("clustering", clustering_features),
                           ("spectral", spectral_features), ("af4", af4_features)]:
        metrics[f"{name}_mmd2"] = gaussian_mmd2(features[:count], features[count:])
    unique, novel = _topology_fractions(generated_graphs, train_graphs)
    metrics.update(unique_fraction=float(unique), novel_fraction=float(novel))
    train_features = np.asarray([_histogram([d for _, d in g.degree()], degree_bins) for g in train_graphs])
    similarities = 1-.5*np.abs(degree_features[:count, None, :]-train_features[None, :, :]).sum(-1)
    metrics["nearest_train_degree_hist_similarity_mean"] = float(similarities.max(1).mean())
    metrics["nearest_train_similarity_note"] = (
        "1 minus total variation between normalized degree histograms; a descriptor similarity, "
        "not a graph edit or topology distance")
    metrics["orbit_mmd2"] = None
    metrics["orbit_status"] = "unavailable: an orbit-count backend such as ORCA has not been configured"
    if degree_conditions is not None:
        if len(degree_conditions) != count:
            raise ValueError("One labelled degree condition is required for each generated graph")
        exact, errors = [], []
        for graph, condition in zip(generated_graphs, degree_conditions):
            condition = np.asarray(condition)
            if condition.shape != (len(graph),) or not np.isfinite(condition).all():
                raise ValueError("Degree condition must be finite and match its graph's node count")
            if np.any(condition < 0) or not np.all(condition == np.floor(condition)):
                raise ValueError("Degree conditions must contain nonnegative integers")
            degree = np.asarray([d for _, d in graph.degree()])
            exact.append(bool(np.array_equal(degree, condition)))
            errors.append(float(np.abs(degree-condition).mean()) if len(graph) else 0.)
        metrics["degree_condition_exact_fraction"] = float(np.mean(exact))
        metrics["degree_condition_mae"] = float(np.mean(errors))
    return metrics
