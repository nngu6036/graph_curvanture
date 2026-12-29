"""Appendices A/B. Unlabelled benchmarks using the categorical graph storage format."""
from __future__ import annotations

from collections import defaultdict
import hashlib
from pathlib import Path
import pickle
from urllib.request import urlopen
from zipfile import ZipFile

import networkx as nx
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay
from threadpoolctl import threadpool_limits

from .categorical_data import prepare_dataset
from .config import file_hash
from .data import split_indices
from .molecules import REVISION

UNLABELLED = ("ego", "grid", "collab", "imdb_binary", "community", "planar", "mutag", "proteins")
SUPPLEMENTARY = ("grid_55", "proteins_full")
_REFERENCE_COUNTS = dict(zip(UNLABELLED, (1197, 100, 5000, 1000, 1000, 200, 188, 1045)))
_SHA256 = {
    "ind.citeseer.graph": "d79a4ef9d3e7169aee8946145f6b7306e35bc79bffad26346cfb94e10e9912a7",
    "COLLAB.zip": "cb5b772bc4f3a4690d0601378a3fc993b092aeafd63e2b0f2330137dda1cdcc6",
    "IMDB-BINARY.zip": "b291ec8b26d85c70faa2ba0a2433e1f407ed2ef5d0fc072d36b9a95e49a1bb27",
    "MUTAG.zip": "c419bdc853c367d2d83da4973c45100954ae15e10f5ae2cddde6ca431f8207f6",
    "PROTEINS.zip": "2da8de15284b88edabca2888ce5444d62f364ed41159260977088c4e53d4d848",
}


def _raw_file(filename, input_path, download):
    if filename == "ind.citeseer.graph":
        url = f"https://raw.githubusercontent.com/harryjo97/GDSS/{REVISION}/dataset/{filename}"
        existing = Path("../GDSS/dataset") / filename
    else:
        url = f"https://www.chrsmrrs.com/graphkerneldatasets/{filename}"
        existing = Path("tmp/af4_benchmarks") / filename
    path = Path(input_path) if input_path else Path("data/raw/benchmarks") / filename
    if not input_path and not path.exists() and existing.is_file():
        path = existing
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"Supply {path} or use --download")
        with urlopen(url, timeout=180) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != _SHA256[filename]:
            raise ValueError(f"SHA-256 mismatch for {url}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            handle.write(payload)
    if file_hash(path) != _SHA256[filename]:
        raise ValueError(f"SHA-256 mismatch for {path}, expected the pinned {filename}")
    return path, {"source": url, "input_sha256": _SHA256[filename]}


class _CitationReader(pickle.Unpickler):
    """Only the two constructors in the checksum-pinned integer adjacency file."""

    def find_class(self, module, name):
        if (module, name) == ("collections", "defaultdict"):
            return defaultdict
        if (module, name) == ("__builtin__", "list"):
            return list
        raise pickle.UnpicklingError("Unexpected object in CiteSeer adjacency")


def _egos(path):
    with path.open("rb") as handle:
        graph = nx.from_dict_of_lists(_CitationReader(handle).load())
    graph.remove_edges_from(list(nx.selfloop_edges(graph)))
    centers = sorted(max(nx.connected_components(graph), key=len), key=str)
    for rank, center in enumerate(centers):
        nodes = sorted(nx.single_source_shortest_path_length(graph, center, cutoff=2), key=str)
        if 7 <= len(nodes) <= 30:
            yield rank, nx.to_numpy_array(graph, nodelist=nodes, dtype=np.uint8)


def _tu_graphs(path, archive):
    """Load one adjacency per graph, including vertices missing from the edge list."""
    with ZipFile(path) as data:
        prefix = f"{archive}/{archive}"
        with data.open(prefix + "_graph_indicator.txt") as stream:
            graph = np.loadtxt(stream, dtype=np.int32) - 1
        if graph[0] != 0 or np.any(np.diff(graph) < 0) or np.any(np.diff(graph) > 1):
            raise ValueError("Expected contiguous TUDataset graph indicators")
        sizes = np.bincount(graph).astype(np.int64)
        starts = np.r_[0, sizes.cumsum()[:-1]]
        offsets = np.r_[0, (sizes**2).cumsum()]
        flat = np.zeros(offsets[-1], dtype=np.uint8)
        # The raw COLLAB adjacency list is >700 MB. Keep only a chunk in memory.
        with data.open(prefix + "_A.txt") as stream:
            while block := stream.read(4 * 1024**2):
                block += stream.readline()
                u, v = (
                    np.fromstring(block.replace(b",", b" "), dtype=np.int32, sep=" ")
                    .reshape(-1, 2)
                    .T
                    - 1
                )
                rows = graph[u]
                if np.any(graph[v] != rows):
                    raise ValueError("An edge crosses TUDataset graph boundaries")
                i, j = u - starts[rows], v - starts[rows]
                flat[offsets[rows] + i * sizes[rows] + j] = 1
                flat[offsets[rows] + j * sizes[rows] + i] = 1
    for row, n in enumerate(sizes):
        yield row, flat[offsets[row] : offsets[row + 1]].reshape(n, n)


def _communities():
    rng = np.random.default_rng(42)
    for row in range(1000):
        left, right = rng.integers(3, 6, size=2)
        labels = np.arange(left + right) < left
        probabilities = np.where(labels[:, None] == labels[None, :], 0.55, 0.08)
        while True:
            upper = np.triu(rng.random(probabilities.shape) < probabilities, k=1)
            a = (upper | upper.T).astype(np.uint8)
            if connected_components(a, directed=False, return_labels=False) == 1:
                yield row, a
                break


def _planar():
    rng = np.random.default_rng(42)
    for row in range(200):
        triangles = Delaunay(rng.random((64, 2))).simplices
        a = np.zeros((64, 64), dtype=np.uint8)
        a[triangles, np.roll(triangles, 1, axis=1)] = 1
        yield row, a | a.T


def _grids(one_orientation):
    shapes = [(i, j) for i in range(10, 20) for j in range(10, 20) if not one_orientation or i <= j]
    groups = defaultdict(list)
    for row, (i, j) in enumerate(shapes):
        groups[min(i, j), max(i, j)].append(row)
    members = list(groups.values())
    splits = {
        key: np.array([row for g in ids for row in members[g]], dtype=np.int64)
        for key, ids in split_indices(len(members), 1234).items()
    }
    graphs = (
        (row, nx.to_numpy_array(nx.grid_2d_graph(i, j), dtype=np.uint8))
        for row, (i, j) in enumerate(shapes)
    )
    return graphs, splits


def benchmark_records(name, input_path=None, *, download=False):
    """Keep source IDs through size filtering and split before testing connectivity."""
    if name not in UNLABELLED + SUPPLEMENTARY:
        raise ValueError(f"Unknown unlabelled benchmark {name}")
    splits = None
    if name == "ego":
        path, info = _raw_file("ind.citeseer.graph", input_path, download)
        graphs = _egos(path)
    elif name in {"grid", "grid_55", "community", "planar"}:
        if input_path is not None:
            raise ValueError(f"{name} is generated locally and has no input file")
        info = {"source": name}
        if name in {"grid", "grid_55"}:
            graphs, splits = _grids(name == "grid_55")
        else:
            info["generator_seed"] = 42
            graphs = _communities() if name == "community" else _planar()
    else:
        archive = name.removesuffix("_full").upper().replace("_", "-")
        path, info = _raw_file(archive + ".zip", input_path, download)
        graphs = _tu_graphs(path, archive)
    records, loop_counts = [], []
    for row, a in graphs:
        if name == "proteins" and len(a) >= 100:
            continue
        loop_counts.append(int(a.trace()))
        np.fill_diagonal(a, 0)
        connected = connected_components(a, directed=False, return_labels=False) == 1
        u, v = np.nonzero(np.triu(a, 1))
        edges = np.column_stack((u, v, np.ones_like(u))).astype(np.int32)
        records.append((row, np.zeros(len(a), dtype=np.int32), edges, connected))
    if splits is None:
        splits = split_indices(len(records), 1234)
    info.update(
        split_seed=1234,
        split_origin="unordered_grid_shapes" if name == "grid" else "seeded_64_16_20",
        self_loops_removed={k: sum(loop_counts[i] for i in ids) for k, ids in splits.items()},
    )
    return records, splits, info


def prepare_benchmark(name, root, *, download=False, overwrite=False) -> Path:
    if name not in UNLABELLED + SUPPLEMENTARY:
        raise ValueError(f"Unknown unlabelled benchmark {name}")
    config = {
        "dataset": {"kind": "unlabelled", "name": name, "path": str(Path(root) / f"{name}.npz")}
    }
    with threadpool_limits(limits=1, user_api="blas"):
        return prepare_dataset(config, download=download, overwrite=overwrite)


def table4_row(data) -> dict:
    """Average graph statistics over all rows, but report connected split counts."""
    statistics = []
    with threadpool_limits(limits=1, user_api="blas"):
        for adjacency in data.graphs:
            a = adjacency.astype(np.float64)
            d = a.sum(axis=1)
            paths = np.einsum("ij,ij->i", a @ a, a)
            clustering = paths / np.maximum(d * (d - 1), 1)
            statistics.append((len(a), d.mean() / (len(a) - 1), (d == 1).mean(), clustering.mean()))
    nodes, density, leaves, clustering = np.mean(statistics, axis=0).tolist()
    return {
        "ref": _REFERENCE_COUNTS[data.metadata["name"]],
        "local": len(data.graphs),
        "nodes": nodes,
        "density": density,
        "leaves": leaves,
        "clustering": clustering,
        **{k: len(ids) for k, ids in data.connected_splits.items()},
    }
