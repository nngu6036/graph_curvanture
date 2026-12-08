#!/usr/bin/env python3
"""Reconstruct lost numeric benchmark inputs from recorded recipes and local data.

This does not recover the original prepared bytes and does not establish
canonical benchmark identity. No ORC is computed. AF4 preparation is a separate
``python -m af4_flow prepare`` step using the dataset configurations.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import pickle
import pickletools
import sys

import networkx as nx
import numpy as np


REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))

from af4_flow.data import split_indices


class BuiltinsOnlyUnpickler(pickle.Unpickler):
    """Load the Planetoid dict/list/int payload without resolving any globals."""

    def find_class(self, module: str, name: str):
        raise pickle.UnpicklingError(f"Global objects are forbidden: {module}.{name}")

    def persistent_load(self, pid):
        raise pickle.UnpicklingError("Persistent pickle references are forbidden")


def repository_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (REPOSITORY / path).resolve()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def community_graphs(seed: int = 42) -> list[np.ndarray]:
    """Recorded SPECTRE-style two-community recipe; not canonical saved draws."""
    rng = np.random.default_rng(seed)
    graphs = []
    for _ in range(100):
        n_max = int(rng.integers(12, 21))
        size = n_max // 2
        blocks = [nx.gnp_random_graph(size, 0.7, seed=i) for i in range(2)]
        graph = nx.disjoint_union_all(blocks)
        components = [graph.subgraph(nodes).copy() for nodes in nx.connected_components(graph)]
        probability = 0.05 * 2 / size
        for first in range(len(components)):
            for second in range(first + 1, len(components)):
                left, right = list(components[first]), list(components[second])
                added = False
                for u in left:
                    for v in right:
                        if rng.random() < probability:
                            graph.add_edge(u, v)
                            added = True
                if not added:
                    graph.add_edge(left[0], right[0])
        graphs.append(nx.to_numpy_array(graph, nodelist=range(len(graph)), dtype=np.uint8))
    return graphs


def ego_graphs(path: Path, *, remove_self_loops: bool = False) -> tuple[list[np.ndarray], dict]:
    """First 200 radius-one, 4--18-node egos in relabelled Citeseer LCC order."""
    payload = path.read_bytes()
    operations = list(pickletools.genops(payload))
    expected_header = [
        ("PROTO", 2), ("GLOBAL", "collections defaultdict"), ("BINPUT", 1),
        ("GLOBAL", "__builtin__ list"), ("BINPUT", 2), ("TUPLE1", None),
        ("REDUCE", None), ("BINPUT", 3),
    ]
    header = [(operation.name, argument) for operation, argument, _ in operations[:8]]
    normalized_wrapper = header == expected_header
    if normalized_wrapper:
        # This local legacy file wraps the integer adjacency dictionary in
        # defaultdict(list). Replace only its verified constructor prefix with
        # EMPTY_DICT. The numeric/list body has no global or memo-read opcodes;
        # no callable is resolved or invoked, including defaultdict itself.
        allowed_body = {"MARK", "BININT", "BININT1", "BININT2", "LONG1", "LONG4",
                        "EMPTY_LIST", "BINPUT", "LONG_BINPUT", "APPEND", "APPENDS",
                        "SETITEM", "SETITEMS", "STOP"}
        if any(operation.name not in allowed_body for operation, _, _ in operations[8:]):
            raise pickle.UnpicklingError("Unsupported opcode in Citeseer numeric dictionary body")
        payload = payload[:2] + b"}" + payload[operations[7][2]:]
    adjacency = BuiltinsOnlyUnpickler(io.BytesIO(payload), encoding="latin1").load()
    if not isinstance(adjacency, dict) or any(
        type(node) is not int or not isinstance(neighbors, (list, tuple))
        or any(type(neighbor) is not int for neighbor in neighbors)
        for node, neighbors in adjacency.items()
    ):
        raise ValueError("Citeseer payload must be a dict of integer neighbor lists")
    full = nx.from_dict_of_lists(adjacency)
    if not len(full):
        raise ValueError("Citeseer source must be nonempty")
    source_self_loops = list(nx.selfloop_edges(full))
    if source_self_loops and not remove_self_loops:
        raise ValueError(f"Citeseer contains {len(source_self_loops)} self-loops; explicitly pass --remove-citeseer-self-loops for the simple-graph reconstruction")
    if remove_self_loops:
        full.remove_edges_from(source_self_loops)
    largest = max(nx.connected_components(full), key=len)
    graph = nx.convert_node_labels_to_integers(full.subgraph(largest).copy())
    graphs, centers = [], []
    for center in graph:
        ego = nx.ego_graph(graph, center, radius=1)
        if 4 <= len(ego) <= 18:
            graphs.append(nx.to_numpy_array(ego, nodelist=list(ego), dtype=np.uint8))
            centers.append(int(center))
            if len(graphs) == 200:
                break
    if len(graphs) != 200:
        raise ValueError(f"Expected 200 qualifying Citeseer ego graphs, found {len(graphs)}")
    return graphs, {
        "input_path": str(path),
        "input_sha256": file_sha256(path),
        "input_loader": "pickle.Unpickler rejecting all globals and persistent references; dict/list/int payload",
        "verified_defaultdict_list_wrapper_replaced_with_plain_dict": normalized_wrapper,
        "raw_self_loop_count": len(source_self_loops),
        "self_loops_removed": len(source_self_loops) if remove_self_loops else 0,
        "self_loop_preprocessing_explicitly_enabled": remove_self_loops,
        "largest_component_nodes": len(graph),
        "selected_centers_after_lcc_relabel": centers,
    }


def write_numeric_input(destination: Path, name: str, graphs: list[np.ndarray],
                        source: str, split_seed: int, provenance: dict) -> Path:
    """Write safe numeric adjacency arrays and separately record reconstruction."""
    for graph in graphs:
        if graph.ndim != 2 or graph.shape[0] != graph.shape[1] or not len(graph):
            raise ValueError("Every graph must have a nonempty square adjacency matrix")
        if not np.isin(graph, [0, 1]).all() or not np.array_equal(graph, graph.T) or np.diag(graph).any():
            raise ValueError("Every input graph must be binary, undirected, and without self-loops")
        if not nx.is_connected(nx.from_numpy_array(graph)) or not graph.any():
            raise ValueError("Every input graph must be connected and contain an edge")
    split = split_indices(len(graphs), split_seed)
    largest = max(map(len, graphs))
    padded = np.zeros((len(graphs), largest, largest), dtype=np.uint8)
    for idx, graph in enumerate(graphs):
        padded[idx, :len(graph), :len(graph)] = graph
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, adjacency=padded,
                        num_nodes=np.asarray([len(graph) for graph in graphs], dtype=np.int64),
                        dataset=name, source=source,
                        **{f"{key}_indices": indices for key, indices in split.items()})
    manifest = {
        "dataset": name,
        "source": source,
        "status": "reconstructed_inputs_not_original_lost_prepared_bytes",
        "canonical_benchmark_identity_verified": False,
        "graph_count": len(graphs),
        "split_seed": split_seed,
        "split_sizes": {key: len(indices) for key, indices in split.items()},
        "split_method": "af4_flow.data.split_indices; NumPy default_rng permutation; 64/16/20",
        "numpy_version": np.__version__,
        "networkx_version": nx.__version__,
        "output_sha256": file_sha256(destination),
        "orc_computed": False,
        **provenance,
    }
    destination.with_suffix(".rebuild.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return destination


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["all", "community_small", "ego_small"], default="all")
    parser.add_argument("--citeseer", default="../GDSS/dataset/ind.citeseer.graph")
    parser.add_argument("--remove-citeseer-self-loops", action="store_true",
                        help="explicitly remove raw Citeseer self-loops before simple-graph ego extraction; recorded in manifest")
    parser.add_argument("--output-root", default="data/processed")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    names = ["community_small", "ego_small"] if args.dataset == "all" else [args.dataset]
    root = repository_path(args.output_root)
    destinations = {name: root / f"{name}.npz" for name in names}
    # Preflight all destinations before creating either input.
    if not args.overwrite:
        collisions = [str(path) for destination in destinations.values()
                      for path in [destination, destination.with_suffix(".rebuild.json")] if path.exists()]
        if collisions:
            parser.exit(2, "error: refusing to replace existing inputs; use --overwrite explicitly:\n"
                        + "\n".join(collisions) + "\n")
    try:
        citeseer = repository_path(args.citeseer)
        if "ego_small" in names and not citeseer.is_file():
            raise FileNotFoundError(f"Local Citeseer input not found: {citeseer}")
        for name in names:
            if name == "community_small":
                graphs = community_graphs(seed=42)
                source = "reconstructed_SPECTRE_recipe_seed42"
                provenance = {
                    "input_sha256": None,
                    "method": "100 two-community graphs; default_rng(42); n_max in [12,20], each block n_max//2; Gnp(size,.7,seed=0/1); connect every initial-component pair with p=.05*2/size and first-node fallback",
                    "community_seed": 42,
                }
            else:
                graphs, provenance = ego_graphs(citeseer, remove_self_loops=args.remove_citeseer_self_loops)
                source = "reconstructed_GDSS_Citeseer_1hop"
                provenance["method"] = "Largest connected Citeseer component; integer relabel in original insertion order; radius-one egos in center order; retain 4--18 nodes; first 200"
            path = write_numeric_input(destinations[name], name, graphs, source, 1234, provenance)
            print(f"{name}: {len(graphs)} reconstructed graphs -> {path}")
            print(f"manifest: {path.with_suffix('.rebuild.json')}")
    except (OSError, ValueError, pickle.UnpicklingError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
