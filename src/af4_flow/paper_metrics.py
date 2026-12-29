"""Paired test metrics and the separate fixed-degree validation experiment."""
from __future__ import annotations

import math

import networkx as nx
import numpy as np
from scipy.sparse.csgraph import connected_components
import torch

from .categorical import build_source
from .categorical_evaluation import _kernel_mean, topology_histograms
from .categorical_pipeline import stage_seed, subset
from .curvature import af4_profile
from .models import ProfilePredictor
from .orbits import orbit_means


def supported_rows(data, ids, split):
    """Reference rows with sizes represented in the fit, preserving split order."""
    sizes = {len(data.nodes[i]) for i in ids["train"]}
    return np.array([i for i in ids[split] if len(data.nodes[i]) in sizes], dtype=np.int64)


def reference_rows(data, ids, split, sizes=None):
    if sizes is None:
        return ids[split]
    refs = supported_rows(data, ids, split)
    if not len(refs) or [len(data.nodes[i]) for i in refs] != list(sizes):
        raise ValueError("Size-conditioned draws must match the retained references in order")
    return refs


def _features(adj, width):
    a = adj.astype(float)
    degree = a.sum(1).astype(np.int64)
    row = topology_histograms(a, degree, a @ a, width)
    row["orbit"] = orbit_means(adj)
    return row


def _is_grid(a):
    # The order and edge count determine the unordered pair of side lengths.
    n, m = len(a), int(a.sum()) // 2
    for i in range(10, 20):
        j = n // i
        if i <= j <= 19 and i * j == n and 2 * n - i - j == m:
            return nx.vf2pp_is_isomorphic(nx.from_numpy_array(a), nx.grid_2d_graph(i, j))
    return False


def _extras(graphs, name):
    if name == "grid":
        # All squares, including ones with chords. Each has two opposite pairs.
        def squares(a):
            matrix = a.astype(float)
            c = np.triu(matrix @ matrix, 1)
            return int((c * (c - 1)).sum() // 4)

        return dict(
            mean_squares=float(np.mean([squares(a) for a in graphs])),
            grid_fraction=float(np.mean([_is_grid(a) for a in graphs])),
        )
    if name == "planar":
        return dict(
            planar_fraction=float(
                np.mean([nx.check_planarity(nx.from_numpy_array(a))[0] for a in graphs])
            )
        )
    return {}


def paired_structure(groups, conditions, data, reference_ids):
    """Table 2(a). Inputs and outputs are ordered after flow, then source.

    Work in feature space, with blockwise kernel means for large molecular
    test sets. All attempts contribute, even disconnected or edgeless ones.
    """
    count = len(conditions)
    if (
        not count
        or len(groups) != 2
        or any(len(g) != count for g in groups)
        or not len(reference_ids)
    ):
        raise ValueError("Need paired draws and nonempty references")
    draws = [[e != 0 for _, e in group] for group in groups]
    results = structure_scores(draws, data, reference_ids)
    for graphs, result in zip(draws, results):
        errors = [np.abs(a.sum(1) - d).mean() for a, d in zip(graphs, conditions)]
        result.update(
            degree_condition_exact_fraction=float(np.mean(np.asarray(errors) == 0)),
            degree_condition_mae=float(np.mean(errors)),
        )
    results[0]["topology_source_copy_fraction"] = float(
        np.mean([np.array_equal(a, b) for a, b in zip(*draws)])
    )
    results[0]["exact_source_copy_fraction"] = float(
        np.mean(
            [np.array_equal(x, x0) and np.array_equal(e, e0) for (x, e), (x0, e0) in zip(*groups)]
        )
    )
    return results


def structure_scores(draws, data, reference_ids):
    """Common paper evaluator for groups of unpadded, undirected binary graphs."""
    if not len(reference_ids) or not draws or any(not len(group) for group in draws):
        raise ValueError("Empty reference or generation population")
    for group in draws:
        for a in group:
            if (a.ndim != 2 or not len(a) or a.shape[0] != a.shape[1]
                    or np.any(a.diagonal()) or not np.array_equal(a, a.T)
                    or not np.all((a == 0) | (a == 1))):
                raise ValueError("Expected a simple undirected binary graph")
    sizes = [len(data.nodes[i]) for i in reference_ids]
    width = max(max(sizes), max(len(a) for group in draws for a in group))
    ref_sizes = np.bincount(sizes, minlength=width+1) / len(sizes)
    reference = [_features(data.graphs[i], width) for i in reference_ids]
    features = [[_features(a, width) for a in graphs] for graphs in draws]
    name = data.metadata["name"]
    results = []
    for graphs in draws:
        count = len(graphs)
        freq = np.bincount([len(a) for a in graphs], minlength=width+1) / count
        results.append(
            dict(
                generated_count=count,
                reference_count=len(reference_ids),
                size_tv=float(np.abs(freq - ref_sizes).sum() / 2),
                connected_fraction=float(
                    np.mean(
                        [
                            connected_components(a, directed=False, return_labels=False) == 1
                            for a in graphs
                        ]
                    )
                ),
                **_extras(graphs, name),
            )
        )
    for key, bandwidth in (("degree", 1), ("clustering", 1), ("spectral", 1), ("orbit", 30)):
        ref = np.stack([r[key] for r in reference]) / bandwidth
        direct = key == "orbit"
        rr = _kernel_mean(ref, ref, direct=direct)
        for result, rows in zip(results, features):
            x = np.stack([r[key] for r in rows]) / bandwidth
            mmd2 = _kernel_mean(x, x, direct=direct) + rr - 2 * _kernel_mean(x, ref, direct=direct)
            result[key + "_mmd"] = math.sqrt(max(0.0, mmd2))
    for result in results:
        result["avg_mmd"] = (
            sum(result[k + "_mmd"] for k in ("degree", "clustering", "spectral")) / 3
        )
    return results


@torch.no_grad()
def validation_errors(state, data):
    """Table 3(b). Hold labelled degrees, HH, node draws and budgets fixed."""
    cfg = state["config"]
    ids = subset(data, cfg)
    if not np.array_equal(state["degree_bank_graph_indices"].cpu().numpy(), ids["train"]):
        raise ValueError("The checkpoint degree bank differs from the fit rows")
    model = ProfilePredictor(cfg["model"]["hidden"])
    model.load_state_dict(state["profile_state"])
    model.eval()
    rows = []
    for idx in ids["val"]:
        d = data.graphs[idx].sum(1, dtype=np.int64)
        prediction = model(torch.as_tensor(d, dtype=torch.float32)).numpy()
        seed = stage_seed(cfg["training"]["seed"], int(idx), 31)
        candidates = {}
        for variant in ("C1", "A1", "C2", "B2"):
            spec = dict(cfg, categorical=dict(cfg["categorical"], variant=variant))
            x, e, _, hh = build_source(d, prediction, state["priors"], spec, seed, return_hh=True)
            if not candidates:
                candidates["HH"] = hh
                labels = x
            if not np.array_equal(hh, candidates["HH"]) or not np.array_equal(x, labels):
                raise ValueError("Mismatched initialization or node labels between policies")
            candidates[variant] = e != 0

        # The validation target is used only after all candidates are fixed.
        exact = data.profiles[idx].astype(float)
        errors = {"predictor": float(np.mean((prediction - exact) ** 2))}
        for key, a in candidates.items():
            if not np.array_equal(a.sum(1), d):
                raise ValueError(f"{key} changed validation degrees")
            errors[key] = float(np.mean((af4_profile(a) - exact) ** 2))
        rows.append(dict(index=int(idx), seed=seed, **errors))
    means = {k: float(np.mean([row[k] for row in rows])) for k in errors}
    return dict(graphs=len(rows), **means), rows
