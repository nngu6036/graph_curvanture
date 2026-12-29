"""Paired structural and label metrics. Keep every decoded sample, even if invalid."""
from __future__ import annotations

from collections import defaultdict
import operator

import networkx as nx
import numpy as np
from scipy.spatial.distance import cdist

from . import categorical_data as data_io
from .categorical_pipeline import index_hash, subset, thread_budget
from .config import write_json
from .evaluation import _spectral_values, _topology_key


def _category_features(x, e, k, types):
    u, v = np.nonzero(np.triu(e, 1))
    ex = e[u, v]
    # Sorted endpoint classes, not sorted vertex IDs. The first bin of the
    # edge and triple histograms is reserved for edgeless observations.
    joint = (np.minimum(x[u], x[v]) * k + np.maximum(x[u], x[v])) * types + ex
    edge = np.bincount(ex, minlength=types).astype(float)
    # Keep only observed indices until both populations share a bin map.
    # A full K*K*types vector per held-out molecule costs GB on ZINC.
    if not len(ex):
        edge[0] = 1.0
        joint = np.array([0], dtype=np.int64)
    return np.bincount(x, minlength=k) / len(x), edge / max(len(ex), 1), joint


def _compact_histograms(rows, name):
    """Shared histogram support, omitting only bins that are zero everywhere."""
    support = np.unique(np.concatenate([row[name] for row in rows]))
    matrix = np.zeros((len(rows), len(support) + int(name == "af4")))
    for i, row in enumerate(rows):
        values = row[name]
        if len(values):
            bins = np.searchsorted(support, values)
            matrix[i, : len(support)] = np.bincount(bins, minlength=len(support)) / len(values)
        else:
            matrix[i, -1] = 1.0
    return matrix, support


def _kernel_mean(a, b, *, direct=False):
    # MMD with the existing unit-bandwidth Gaussian, including diagonals.
    # Only materialize a block of pair distances, even for large test sets.
    value = 0.0
    norms = np.einsum("ij,ij->i", b, b)
    for start in range(0, len(a), 256):
        block = a[start : start + 256]
        if direct:
            # Direct differences avoid cancellation on large graphlet counts.
            d = cdist(block, b, "sqeuclidean")
        else:
            d = block @ b.T
            d *= -2
            d += norms
            d += np.einsum("ij,ij->i", block, block)[:, None]
            np.maximum(d, 0, out=d)
        d *= -0.5
        value += np.exp(d, out=d).sum()
    return value / (len(a) * len(b))


def _typed(x, e):
    g = nx.from_numpy_array(e)
    nx.set_node_attributes(g, {i: int(c) for i, c in enumerate(x)}, "label")
    return g


def _identity(g, labels):
    if labels:
        return nx.weisfeiler_lehman_graph_hash(g, node_attr="label", edge_attr="weight")
    return _topology_key(g)


def _match(g, h, labels):
    if labels:
        return nx.is_isomorphic(g, h, node_match=operator.eq, edge_match=operator.eq)
    return nx.is_isomorphic(g, h)


def _diversity(groups, data, train_ids, degree_hist):
    # Index the small generated populations. Stream training graphs and only
    # construct NetworkX objects if their degree multiset can match a sample.
    results = [dict() for _ in groups]
    queries = defaultdict(list)
    for group_id, graphs in enumerate(groups):
        for labels, prefix in [(False, ""), (True, "labeled_")]:
            seen = defaultdict(list)
            for g in graphs:
                bucket = seen[_identity(g, labels)]
                found = next((item for item in bucket if _match(g, item[0], labels)), None)
                if found is None:
                    bucket.append([g, 1, True])
                else:
                    found[1] += 1
            results[group_id][prefix + "unique_fraction"] = sum(map(len, seen.values())) / len(graphs)
            for key, items in seen.items():
                for item in items:
                    degrees = tuple(sorted(d for _, d in item[0].degree()))
                    queries[degrees].append((labels, key, item, group_id, prefix))
    best = np.full(len(degree_hist), np.inf)
    for start in range(0, len(train_ids), 512):
        batch = []
        for idx in train_ids[start : start + 512]:
            d = data.graphs[idx].sum(1, dtype=np.int64)
            batch.append(np.bincount(d, minlength=degree_hist.shape[1]) / len(d))
            candidates = queries.get(tuple(sorted(d)), ())
            if not candidates or not any(item[2] for _, _, item, _, _ in candidates):
                continue
            g = _typed(data.nodes[idx], data.edges[idx])
            keys = {labels: _identity(g, labels) for labels in (True, False)}
            for labels, key, item, _, _ in candidates:
                if item[2] and key == keys[labels] and _match(g, item[0], labels):
                    item[2] = False
        best = np.minimum(best, cdist(degree_hist, batch, "cityblock").min(1))
    for result in results:
        result.update(novel_fraction=0.0, labeled_novel_fraction=0.0)
    for items in queries.values():
        for _, _, (_, count, novel), gi, prefix in items:
            if novel:
                results[gi][prefix + "novel_fraction"] += count
    offset = 0
    for graphs, result in zip(groups, results):
        for key in ("novel_fraction", "labeled_novel_fraction"):
            result[key] /= len(graphs)
        result["nearest_train_degree_hist_similarity_mean"] = float(
            1 - 0.5 * best[offset : offset + len(graphs)].mean()
        )
        offset += len(graphs)
    return results


def topology_histograms(a, degree, two, width):
    """Unit-mass histograms shared by pilot MMD² and paper MMD."""
    triangles = (two * a).sum(1)
    clustering = triangles / np.maximum(1, degree * (degree - 1))
    # Eigenvalues on a bin boundary (often exactly 1 for trees) can move a
    # few ulps after node permutation or BLAS workspace reallocation.
    # Round both observations and edges to pin ties to the same upper bin.
    spectral = _spectral_values(nx.from_numpy_array(a)).round(10)
    spectral_bins = np.linspace(0.0, 2.0, 41).round(10)
    return dict(
        degree=np.bincount(degree, minlength=width) / len(a),
        clustering=np.histogram(clustering, bins=np.arange(21) / 20)[0] / len(a),
        spectral=np.histogram(spectral, bins=spectral_bins)[0] / len(a),
    )


def _features(x, e, width, k, types):
    a = (e != 0).astype(np.float64)
    degree = a.sum(1).astype(np.int64)
    two = a @ a
    i, j = np.nonzero(np.triu(a, 1))
    four = (two @ a)[i, j] - degree[i] - degree[j] + 1
    af = (4 - degree[i] - degree[j] + 3 * two[i, j] + 2 * four).astype(np.int64)
    node, edge, joint = _category_features(x.astype(np.int64), e, k, types)
    return dict(
        node_type=node,
        edge_type=edge,
        joint_type=joint,
        **topology_histograms(a, degree, two, width),
        af4=af,
    )


def _read_samples(path, manifest):
    groups = []
    with np.load(path, allow_pickle=False) as saved:
        ns = saved["num_nodes"]
        if len(ns) != manifest["generation"]["count"] or not len(ns) or ns.min() < 2:
            raise ValueError("Bad sample count or graph size")
        ds = saved["degrees"]
        conditions = [d[:n] for d, n in zip(ds, ns)]
        for prefix in ("", "source_"):
            xs = saved[prefix + "nodes"]
            es = saved[prefix + "edges"]
            if (
                len(xs) != len(ns)
                or len(es) != len(ns)
                or np.any(es != es.transpose(0, 2, 1))
                or np.any(es.diagonal(axis1=1, axis2=2))
                or xs.min() < 0
                or es.min() < 0
                or xs.max() >= len(manifest["node_vocab"])
                or es.max() >= len(manifest["edge_vocab"])
                or not np.array_equal(es > 0, saved[prefix + "adjacency"])
            ):
                raise ValueError("Malformed categorical samples or vocabulary mismatch")
            groups.append([(x[:n], e[:n, :n]) for x, e, n in zip(xs, es, ns)])
    return groups, conditions


def evaluate_categorical(dataset_path, samples_path, manifest, split):
    dest = samples_path.parent / f"metrics_{split}.json"
    if dest.exists():
        raise FileExistsError(f"Evaluation already exists: {dest}")
    cfg = manifest["subset_config"]
    with thread_budget(cfg):
        data = data_io.load_dataset(dataset_path)
        if data.node_vocab != manifest["node_vocab"] or data.edge_vocab != manifest["edge_vocab"]:
            raise ValueError("Incompatible categorical vocabulary")
        ids = subset(data, cfg)
        groups, conditions = _read_samples(samples_path, manifest)
        if manifest["variant"] in {"HH", "random", "CF", "C3", "C4"}:
            from .paper_metrics import paired_structure, reference_rows

            refs = reference_rows(data, ids, split, manifest["generation"].get("sizes"))
            results = paired_structure(groups, conditions, data, refs)
            write_json(dest, dict(
                reference_split=split, dataset_sha256=manifest["dataset_sha256"],
                reference_indices_sha256=index_hash(refs),
                reference_retained_fraction=len(refs) / len(ids[split]),
                generated=results[0], source_only=results[1],
                sampling_seconds=manifest["end_to_end_sampling_seconds"],
            ))
            return dest
        results = score_groups(groups, conditions, data, ids["train"], ids[split])
        # Inference has a known node order. This tests exact source copying
        # directly, separately from isomorphism-based uniqueness and novelty.
        copies = [np.array_equal(x, x0) and np.array_equal(e, e0)
                  for (x, e), (x0, e0) in zip(*groups)]
        topology_copies = [np.array_equal(e != 0, e0 != 0)
                           for (_, e), (_, e0) in zip(*groups)]
        results[0].update(exact_source_copy_fraction=float(np.mean(copies)),
                          topology_source_copy_fraction=float(np.mean(topology_copies)))
    write_json(
        dest,
        dict(
            reference_split=split,
            dataset_sha256=manifest["dataset_sha256"],
            reference_population="connected graphs",
            raw_split_count=len(data.splits[split]),
            disconnected_excluded=len(data.splits[split]) - len(data.connected_splits[split]),
            generated=results[0],
            source_only=results[1],
            **{split + "_indices_sha256": index_hash(ids[split])},
            timing={
                k: manifest[k]
                for k in (
                    "end_to_end_sampling_seconds",
                    "mean_seconds_per_sample",
                    "network_evaluations_per_sample",
                )
            },
        ),
    )
    return dest


def score_groups(groups, conditions, data, train_ids, reference_ids):
    count = len(conditions)
    graphs = [[_typed(x, e) for x, e in group] for group in groups]
    width = max(
        max(map(len, conditions)),
        max(len(data.nodes[idx]) for idx in train_ids),
        max(len(data.nodes[idx]) for idx in reference_ids),
    )
    k, types = len(data.node_vocab), len(data.edge_vocab)
    rows = [_features(x, e, width, k, types) for group in groups for x, e in group]
    rows.extend(_features(data.nodes[i], data.edges[i], width, k, types) for i in reference_ids)
    total = count * len(groups)
    results = _diversity(graphs, data, train_ids, np.array([r["degree"] for r in rows[:total]]))
    # Fixed heavy-atom bands for the molecular comparison. Do not choose cut
    # points from the reference split or silently drop empty groups.
    bands = {}
    if data.metadata["molecular"]:
        sizes = np.array([len(d) for d in conditions])
        ref_sizes = np.array([len(data.nodes[j]) for j in reference_ids])
        bounds = {"qm9": (0, 6, 8), "zinc": (0, 20, 30)}.get(data.metadata["name"], (0, 100, 200, 300))
        for lo, hi in zip(bounds, (*bounds[1:], np.inf)):
            name = f"{lo}_plus" if hi == np.inf else f"{lo}_{hi-1}"
            bands[name] = ((sizes >= lo) & (sizes < hi), (ref_sizes >= lo) & (ref_sizes < hi))
        for result in results:
            result["by_size"] = {
                name: dict(generated_count=int(a.sum()), reference_count=int(b.sum()))
                for name, (a, b) in bands.items()
            }
    for name in rows[0]:
        if name in ("joint_type", "af4"):
            features, bins = _compact_histograms(rows, name)
            if name == "af4":
                support = bins
        else:
            features = np.asarray([r[name] for r in rows])
            features = features[:, np.any(features, axis=0)]
        ref = features[total:]
        rr = _kernel_mean(ref, ref)
        for i, result in enumerate(results):
            f = features[i * count : (i + 1) * count]
            result[name + "_mmd2"] = max(0.0, _kernel_mean(f, f) + rr - 2 * _kernel_mean(f, ref))
        for band, (a, b) in bands.items():
            if a.any() and b.any():
                subset_ref = ref[b]
                sub_rr = _kernel_mean(subset_ref, subset_ref)
                for i, result in enumerate(results):
                    sub = features[i * count : (i + 1) * count][a]
                    result["by_size"][band][name + "_mmd2"] = max(
                        0.0, _kernel_mean(sub, sub) + sub_rr - 2 * _kernel_mean(sub, subset_ref)
                    )
    for i, result in enumerate(results):
        errors = [np.abs((e != 0).sum(1) - d).mean() for (_, e), d in zip(groups[i], conditions)]
        result.update(
            generated_count=count,
            mean_edge_density=float(np.mean([nx.density(g) for g in graphs[i]])),
            reference_count=len(reference_ids),
            train_count=len(train_ids),
            spectral_decimals=10,
            degree_condition_mae=float(np.mean(errors)),
            degree_condition_exact_fraction=float(np.mean(np.asarray(errors) == 0)),
            connected_fraction=float(np.mean([nx.is_connected(g) for g in graphs[i]])),
            mmd_bandwidth=1.0,
            mmd_kernel="gaussian_on_normalized_histograms",
            mmd_estimator="biased_squared_including_diagonal",
            histogram_empty_indicator=True,
            histogram_support=dict(
                degree=[0, width - 1],
                af4=support.tolist(),
                clustering=dict(range=[0, 1], bins=20),
                normalized_laplacian=dict(range=[0, 2], bins=40),
            ),
        )
        if data.metadata["molecular"]:
            for band, (a, _) in bands.items():
                if a.any():
                    result["by_size"][band]["degree_condition_mae"] = float(np.mean(np.array(errors)[a]))
            result["molecular"] = data_io.molecular_metrics(
                [x for x, _ in groups[i]], [e for _, e in groups[i]], data.node_vocab, data.edge_vocab
            )
    return results
