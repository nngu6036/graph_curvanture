"""Strict numeric graph storage, exact AF4 targets and frozen graph-level splits."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json

import networkx as nx
import numpy as np

from .config import file_hash
from .curvature import af4_profile, validate_adjacency


@dataclass
class GraphDataset:
    graphs: list[np.ndarray]
    profiles: list[np.ndarray]
    splits: dict[str, np.ndarray]
    metadata: dict


def check_splits(splits: dict, count: int) -> None:
    if set(splits) != {"train", "val", "test"}:
        raise ValueError("Expected train/val/test splits")
    ids = np.concatenate(list(splits.values()))
    if any(len(x) == 0 for x in splits.values()):
        raise ValueError("Every split must contain at least one graph")
    if sorted(ids.tolist()) != list(range(count)):
        raise ValueError("Splits must partition all graph IDs exactly once")


def split_indices(count: int, seed: int) -> dict[str, np.ndarray]:
    if count < 3:
        raise ValueError("At least three graphs are needed for disjoint splits")
    order = np.random.default_rng(seed).permutation(count)
    n_train = min(max(1, int(0.64 * count)), count - 2)
    n_val = min(max(1, int(0.16 * count)), count - n_train - 1)
    return {"train": order[:n_train], "val": order[n_train:n_train+n_val], "test": order[n_train+n_val:]}


def save_dataset(path: Path, graphs: list[np.ndarray], splits: dict, metadata: dict, *,
                 source_rows: np.ndarray | None = None) -> None:
    check_splits(splits, len(graphs))
    fields = {f"{k}_indices": v for k, v in splits.items()}
    if source_rows is not None:
        if source_rows.shape != (len(graphs),) or source_rows.dtype.kind not in "iu":
            raise ValueError("Expected one integer source row per graph")
        fields["source_rows"] = source_rows
    graphs = [validate_adjacency(a, connected=True) for a in graphs]
    profiles = [af4_profile(a) for a in graphs]
    n_max, m_max = max(map(len, graphs)), max(map(len, profiles))
    adj = np.zeros((len(graphs), n_max, n_max), dtype=np.uint8)
    curv = np.zeros((len(graphs), m_max), dtype=np.float64)
    graph_ids = []
    for i, (a, c) in enumerate(zip(graphs, profiles)):
        adj[i, :len(a), :len(a)] = a
        curv[i, :len(c)] = c
        graph_ids.append(hashlib.sha256(a.tobytes()).hexdigest())
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, adjacency=adj, num_nodes=[len(a) for a in graphs],
                        profiles=curv, num_edges=[len(c) for c in profiles],
                        graph_ids=graph_ids, metadata=json.dumps(metadata), **fields)


def load_dataset(path: str | Path) -> GraphDataset:
    with np.load(path, allow_pickle=False) as data:
        graphs = [validate_adjacency(a[:int(n), :int(n)], connected=True)
                  for a, n in zip(data["adjacency"], data["num_nodes"])]
        profiles = [c[:int(m)].copy() for c, m in zip(data["profiles"], data["num_edges"])]
        splits = {k: data[f"{k}_indices"].copy() for k in ("train", "val", "test")}
        metadata = json.loads(str(data["metadata"]))
    check_splits(splits, len(graphs))
    if len(profiles) != len(graphs):
        raise ValueError("Graph/profile count mismatch")
    for a, c in zip(graphs, profiles):
        if not np.array_equal(af4_profile(a), c):
            raise ValueError("Stored profile disagrees with exact AF4")
    return GraphDataset(graphs, profiles, splits, metadata)


def prepare_dataset(config: dict, *, input_path: str | None = None, overwrite: bool = False,
                    download: bool = False) -> Path:
    if "categorical" in config:
        from .categorical_data import prepare_dataset as prepare_categorical
        return prepare_categorical(config, input_path=input_path, overwrite=overwrite, download=download)
    cfg = config["dataset"]
    dest = Path(cfg["path"])
    if dest.exists() and not overwrite:
        raise FileExistsError(f"Refusing to replace {dest}; use --overwrite explicitly")
    source = input_path or cfg.get("input")
    kind = cfg.get("kind")
    splits = None
    preserved_input_splits = False
    meta = {"name": cfg["name"], "split_seed": cfg.get("split_seed", 1234),
            "preprocessing": "strict simple connected binary graphs; no silent repair/filtering",
            "af4": "4-du-dv+3*triangles+2*all_four_cycles; sorted exact per-edge vector"}
    if kind == "gdss_molecules":
        from .molecules import read_molecules

        graphs, splits, rows, provenance = read_molecules(cfg, Path(source), download=download)
        meta.update(provenance)
        save_dataset(dest, graphs, splits, meta, source_rows=rows)
        return dest
    if download:
        raise ValueError("--download requires a QM9 or ZINC250k dataset config")
    if source:
        path = Path(source)
        if path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as data:
                if len(data["adjacency"]) != len(data["num_nodes"]):
                    raise ValueError("Adjacency and node-count lengths differ")
                graphs = [a[:int(n), :int(n)].copy() for a, n in zip(data["adjacency"], data["num_nodes"])]
                present = [f"{k}_indices" in data for k in ("train", "val", "test")]
                if any(present) and not all(present):
                    raise ValueError("Input has partial split metadata; supply all three splits")
                if all(present):
                    splits = {k: data[f"{k}_indices"].copy() for k in ("train", "val", "test")}
                    preserved_input_splits = True
                meta["upstream_source"] = str(data["source"]) if "source" in data else "numeric_npz"
        elif path.suffix == ".json":
            graphs = [np.asarray(a) for a in json.loads(path.read_text(encoding="utf-8"))]
        else:
            raise ValueError("Use numeric .npz or a JSON list of adjacency matrices")
        meta.update(source=str(path.resolve()), input_sha256=file_hash(path))
    else:
        if kind not in {"toy", "sbm", "regular"}:
            raise FileNotFoundError("Benchmark input is required; set dataset.input or --input")
        rng = np.random.default_rng(cfg.get("seed", 42))
        graphs = []
        for _ in range(int(cfg.get("count", 12))):
            n = int(rng.integers(cfg.get("min_nodes", 8), cfg.get("max_nodes", 10) + 1))
            for attempt in range(1000):
                seed = int(rng.integers(2**31 - 1))
                if kind == "regular":
                    degree = int(cfg.get("degree", 3))
                    if n * degree % 2 or not 0 < degree < n:
                        raise ValueError("Regular control requires 0 < degree < n and even n*degree")
                    graph = nx.random_regular_graph(degree, n, seed=seed)
                else:
                    graph = nx.stochastic_block_model([n//2, n-n//2],
                        [[cfg.get("p_in", .6), cfg.get("p_out", .2)],
                         [cfg.get("p_out", .2), cfg.get("p_in", .6)]], seed=seed)
                if nx.is_connected(graph):
                    graphs.append(nx.to_numpy_array(graph, nodelist=range(n), dtype=np.uint8))
                    break
            else:
                raise RuntimeError("Could not draw a connected synthetic graph in 1000 attempts")
        meta.update(source=f"synthetic_{kind}_connected_rejection", generator=cfg)
    if splits is None:
        splits = split_indices(len(graphs), meta["split_seed"])
    meta["split_origin"] = "input" if preserved_input_splits else "seeded_64_16_20"
    save_dataset(dest, graphs, splits, meta)
    return dest
