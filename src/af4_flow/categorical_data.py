"""Packed categorical graphs with deterministic label, split and input provenance."""
from __future__ import annotations

from collections.abc import Sequence
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components

from .categorical_molecules import molecular_metrics, read_molecules
from .curvature import SparseAF4, af4_profile
from .data import check_splits, split_indices


SCHEMA = "af4-categorical-v2"


def _digest(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        value = np.ascontiguousarray(array)
        digest.update(f"{value.dtype}:{value.shape}:".encode())
        digest.update(value.view(np.uint8))
    return digest.hexdigest()


def _integrity(arrays):
    return _digest(*(arrays[name] for name in sorted(arrays)))


def _dense(n, triples, binary=False):
    mat = np.zeros((n, n), dtype=np.uint8)
    i, j, k = triples.T
    mat[i, j] = mat[j, i] = 1 if binary else k
    return mat


class _Graphs(Sequence):
    """Only materialize an n-by-n matrix for a requested graph."""

    def __init__(self, dataset, field):
        self.data = dataset
        self.field = field

    def __len__(self):
        return len(self.data["num_nodes"])

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        if not -len(self) <= index < len(self):
            raise IndexError(index)
        index = int(index) % len(self)
        offset = "node_offsets" if self.field in ("nodes", "latent_blocks") else "edge_offsets"
        start, end = self.data[offset][index : index + 2]
        if self.field in ("graphs", "edges"):
            return _dense(
                self.data["num_nodes"][index],
                self.data["typed_edges"][start:end],
                binary=self.field == "graphs",
            )
        # Torch may share these buffers. Keep the verified backing store read-only.
        return self.data[self.field][start:end].copy()


class CategoricalDataset:
    def __init__(self, arrays):
        self.metadata = json.loads(str(arrays["metadata"]))
        self.node_vocab = self.metadata["node_vocab"]
        self.edge_vocab = self.metadata["edge_vocab"]
        self.source_rows = arrays["source_rows"]
        self.graph_ids = arrays["graph_ids"]
        self.splits = {key: arrays[f"{key}_indices"] for key in ("train", "val", "test")}
        self.connected_splits = {k: ids[arrays["connected"][ids]] for k, ids in self.splits.items()}
        self.graphs = _Graphs(arrays, "graphs")
        self.edges = _Graphs(arrays, "edges")
        self.nodes = _Graphs(arrays, "nodes")
        self.profiles = _Graphs(arrays, "profiles")
        self.latent_blocks = _Graphs(arrays, "latent_blocks") if "latent_blocks" in arrays else None


def _synthetic(cfg):
    n, count = int(cfg["num_nodes"]), int(cfg["count"])
    if n < 4 or n % 2:
        raise ValueError("The categorical SBM requires two equal blocks and at least four nodes")
    degree = float(cfg.get("expected_degree", 8))
    within = float(cfg.get("within_fraction", 0.8))
    p_in, p_out = degree * within / (n // 2 - 1), degree * (1 - within) / (n // 2)
    flip = float(cfg.get("role_flip", 0.1))
    equal = float(cfg.get("equal_type_probability", 0.8))
    different = float(cfg.get("different_type_probability", 0.2))
    if not all(0 <= p <= 1 for p in (p_in, p_out, flip, equal, different)) or p_out == 0:
        raise ValueError("Check expected degree and probabilities for this connected SBM size")
    splits = split_indices(count, cfg.get("split_seed", 1234))
    rng = np.random.default_rng(cfg.get("seed", 42))
    blocks = np.repeat([0, 1], n // 2).astype(np.uint8)
    i, j = np.triu_indices(n, 1)
    probs = np.where(blocks[i] == blocks[j], p_in, p_out)
    records, latent = [], []
    same_block = flips = rejections = equal_count = equal_one = different_one = 0
    for row in range(count):
        for _ in range(1000):
            active = rng.random(len(i)) < probs
            adjacency = np.zeros((n, n), dtype=np.uint8)
            adjacency[i[active], j[active]] = adjacency[j[active], i[active]] = 1
            if connected_components(adjacency, directed=False, return_labels=False) == 1:
                break
            rejections += 1
        else:
            raise RuntimeError("No connected SBM draw in 1000 attempts")
        order = rng.permutation(n)
        z = blocks[order]
        x = (z ^ (rng.random(n) < flip)).astype(np.int32)
        u, v = np.nonzero(np.triu(adjacency[np.ix_(order, order)], 1))
        matches = x[u] == x[v]
        first = rng.random(len(u)) < np.where(matches, equal, different)
        triples = np.column_stack((u, v, np.where(first, 1, 2))).astype(np.int32)
        records.append((row, x, triples, True))
        latent.append(z)
        same_block += int((z[u] == z[v]).sum())
        flips += int((x != z).sum())
        equal_count += int(matches.sum())
        equal_one += int((matches & first).sum())
        different_one += int((~matches & first).sum())
    m = sum(len(r[2]) for r in records)
    stats = {
        "mean_degree": 2 * m / (n * count),
        "within_edge_fraction": same_block / m,
        "role_flip_fraction": flips / (n * count),
        "disconnected_rejections": rejections,
        "type1_given_equal": equal_one / equal_count if equal_count else None,
        "type1_given_different": different_one / (m - equal_count) if m > equal_count else None,
    }
    info = {
        "generator": cfg,
        "actual": stats,
        "p_in": p_in,
        "p_out": p_out,
        "split_origin": "seeded_64_16_20",
    }
    return records, splits, ["role_0", "role_1"], ["none", "type_1", "type_2"], info, latent


def _profile(adj):
    # Enumerating four-cycles in the dense TU graphs is prohibitively expensive.
    if len(adj) >= 64 and adj.sum() <= 12 * len(adj):
        state = SparseAF4(adj)
        return state.profile(state.scores)
    return af4_profile(adj)


def _pack(records, splits, node_vocab, edge_vocab, info, latent):
    count = len(records)
    check_splits(splits, count)
    sizes = np.array([len(r[1]) for r in records], dtype=np.int64)
    edge_counts = np.array([len(r[2]) for r in records], dtype=np.int64)
    rows = np.array([r[0] for r in records], dtype=np.int64)
    connected = np.array([r[3] for r in records], dtype=bool)
    arrays = {
        "num_nodes": sizes,
        "num_edges": edge_counts,
        "source_rows": rows,
        "node_offsets": np.r_[0, sizes.cumsum()],
        "edge_offsets": np.r_[0, edge_counts.cumsum()],
        "nodes": np.concatenate([r[1] for r in records]),
        "typed_edges": np.concatenate([r[2] for r in records]),
        "connected": connected,
    }
    if latent is not None:
        arrays["latent_blocks"] = np.concatenate(latent)
    for key, ids in splits.items():
        arrays[f"{key}_indices"] = ids
    info.update(
        schema=SCHEMA,
        graph_count=count,
        node_vocab=node_vocab,
        edge_vocab=edge_vocab,
        split_sha256={k: _digest(ids) for k, ids in splits.items()},
        split_counts={k: len(ids) for k, ids in splits.items()},
        disconnected_rows={k: rows[ids[~connected[ids]]].tolist() for k, ids in splits.items()},
        connected_counts={k: int(connected[ids].sum()) for k, ids in splits.items()},
    )
    profiles = np.empty(int(edge_counts.sum()), dtype=np.int64)
    graph_ids = np.empty(count, dtype="S64")
    train_ids = set(splits["train"][connected[splits["train"]]].tolist())
    node_seen, edge_seen = set(), set()
    for i, (_, x, triples, _) in enumerate(records):
        lo, hi = arrays["edge_offsets"][i : i + 2]
        profiles[lo:hi] = _profile(_dense(len(x), triples, binary=True))
        graph_ids[i] = _digest(x, triples)
        if i in train_ids:
            node_seen.update(x.tolist())
            edge_seen.update(triples[:, 2].tolist())
    info["unseen_node_ids"] = sorted(set(range(len(node_vocab))) - node_seen)
    info["unseen_edge_ids"] = sorted(set(range(1, len(edge_vocab))) - edge_seen)
    arrays.update(
        profiles=profiles,
        graph_ids=graph_ids,
        metadata=np.array(json.dumps(info, sort_keys=True, allow_nan=False)),
    )
    return arrays


def _validate(arrays):
    info = json.loads(str(arrays["metadata"]))
    if info.get("schema") != SCHEMA:
        raise ValueError("Expected categorical v2 dataset. Prepare with a categorical dataset config.")
    count = info["graph_count"]
    if (
        not info["node_vocab"]
        or not 2 <= len(info["edge_vocab"]) <= 256
        or info["edge_vocab"][0] != "none"
    ):
        raise ValueError("Invalid label dictionaries")
    splits = {k: arrays[f"{k}_indices"] for k in ("train", "val", "test")}
    check_splits(splits, count)
    for name in ("num_nodes", "num_edges", "source_rows", "connected", "graph_ids"):
        if arrays[name].shape != (count,):
            raise ValueError(f"Wrong {name} count")
    if len(np.unique(arrays["source_rows"])) != count:
        raise ValueError("Duplicate source rows")
    for prefix, field in (("node", "nodes"), ("edge", "typed_edges")):
        offsets = arrays[f"{prefix}_offsets"]
        if (
            offsets.shape != (count + 1,)
            or offsets[0] != 0
            or offsets[-1] != len(arrays[field])
            or not np.array_equal(np.diff(offsets), arrays[f"num_{prefix}s"])
            or np.any(np.diff(offsets) <= 0)
        ):
            raise ValueError(f"Invalid {prefix} offsets")
    x, triples = arrays["nodes"], arrays["typed_edges"]
    if x.ndim != 1 or x.dtype.kind not in "iu" or x.min() < 0 or x.max() >= len(info["node_vocab"]):
        raise ValueError("Out-of-range node labels")
    if triples.shape != (len(arrays["profiles"]), 3) or triples.dtype.kind not in "iu":
        raise ValueError("Expected one typed upper-triangle edge per AF4 value")
    i, j, k = triples.T
    if k.min() <= 0 or k.max() >= len(info["edge_vocab"]):
        raise ValueError("Out-of-range edge labels")
    if (
        np.any(i < 0)
        or np.any(i >= j)
        or np.any(j >= np.repeat(arrays["num_nodes"], arrays["num_edges"]))
    ):
        raise ValueError("Expected a valid undirected edge with i < j")
    # Unique ordered upper triangles imply symmetric, hollow binary and typed graphs by construction.
    unordered = (i[1:] < i[:-1]) | ((i[1:] == i[:-1]) & (j[1:] <= j[:-1]))
    unordered[arrays["edge_offsets"][1:-1] - 1] = False
    if unordered.any():
        raise ValueError("Duplicate or unsorted typed edges")


def prepare_dataset(config: dict, input_path=None, overwrite=False, download=False) -> Path:
    cfg = config["dataset"]
    path = Path(cfg["path"])
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to replace {path}. Use --overwrite explicitly.")
    molecular = cfg["kind"] == "categorical_molecules"
    if molecular:
        records, splits, vocab, types, info = read_molecules(
            cfg, Path(input_path or cfg["input"]), download
        )
        latent = None
    elif cfg["kind"] == "categorical_sbm":
        if download or input_path is not None:
            raise ValueError("Synthetic categorical data does not accept --input or --download")
        records, splits, vocab, types, info, latent = _synthetic(cfg)
    elif cfg["kind"] == "unlabelled":
        from .benchmarks import benchmark_records

        records, splits, info = benchmark_records(
            cfg["name"], input_path or cfg.get("input"), download=download
        )
        vocab, types, latent = ["node"], ["none", "edge"], None
    else:
        raise ValueError(f"Unknown categorical dataset kind {cfg['kind']}")
    info.update(name=cfg["name"], molecular=molecular, split_seed=info.get("split_seed", cfg.get("split_seed")))
    arrays = _pack(records, splits, vocab, types, info, latent)
    _validate(arrays)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb" if overwrite else "xb") as out:
        np.savez_compressed(out, **arrays, content_sha256=_integrity(arrays))
    return path


def load_dataset(path) -> CategoricalDataset:
    with np.load(path, allow_pickle=False) as archive:
        if "content_sha256" not in archive:
            raise ValueError("Expected categorical v2 data. Re-run prepare with the categorical config.")
        arrays = {name: archive[name] for name in archive.files if name != "content_sha256"}
        expected = str(archive["content_sha256"])
    _validate(arrays)
    if _integrity(arrays) != expected:
        raise ValueError("Categorical dataset fingerprint mismatch. Recompute from the verified input.")
    for value in arrays.values():
        value.setflags(write=False)
    return CategoricalDataset(arrays)
