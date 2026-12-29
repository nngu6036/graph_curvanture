"""Regression checks for the paper's grouped splits, cleaning and Table 4 statistics."""
import hashlib
import pickle
from zipfile import ZipFile

import numpy as np
import pytest

from af4_flow import benchmarks
from af4_flow.categorical_data import load_dataset
from af4_flow.curvature import af4_profile
from af4_flow.data import prepare_dataset, split_indices


def test_grid_groups_and_supplemental_orientations(tmp_path):
    grid = load_dataset(benchmarks.prepare_benchmark("grid", tmp_path))
    small = load_dataset(benchmarks.prepare_benchmark("grid_55", tmp_path))
    assert list(map(len, grid.connected_splits.values())) == [63, 15, 22]
    assert list(map(len, small.connected_splits.values())) == [35, 8, 12]
    assert grid.source_rows.tolist() == list(range(100))
    assert len(grid.node_vocab) == 1 and len(grid.edge_vocab) == 2
    shapes = [(i, j) for i in range(10) for j in range(i, 10)]
    for split, ids in grid.connected_splits.items():
        expected = {shapes[k] for k in small.splits[split]}
        assert {tuple(sorted(divmod(row, 10))) for row in ids} == expected
        for row in ids:
            i, j = divmod(row, 10)
            assert 10 * j + i in ids
            assert len(grid.nodes[row]) == (10 + i) * (10 + j)
    np.testing.assert_array_equal(grid.profiles[42], af4_profile(grid.graphs[42]))


@pytest.mark.parametrize(
    "name,count,nodes,density,leaves,clustering",
    [("community", 1000, 8.00, 0.351, 0.188, 0.313), ("planar", 200, 64.00, 0.088, 0.0, 0.462)],
)
def test_local_populations_match_table4(tmp_path, name, count, nodes, density, leaves, clustering):
    data = load_dataset(benchmarks.prepare_benchmark(name, tmp_path))
    row = benchmarks.table4_row(data)
    assert row["local"] == row["ref"] == count
    assert round(row["nodes"], 2) == nodes
    assert [round(row[k], 3) for k in ("density", "leaves", "clustering")] == [
        density,
        leaves,
        clustering,
    ]
    for key, ids in split_indices(count, 1234).items():
        np.testing.assert_array_equal(data.connected_splits[key], ids)


def test_tu_filter_order_and_isolates(tmp_path, monkeypatch):
    path = tmp_path / "PROTEINS.zip"
    with ZipFile(path, "w") as archive:
        # First row exceeds the size limit. Second contains an isolate, a
        # self-loop and duplicate edges. The rest are two-vertex graphs.
        ids = [1] * 100 + [2] * 3 + [3, 3, 4, 4, 5, 5]
        archive.writestr("PROTEINS/PROTEINS_graph_indicator.txt", "\n".join(map(str, ids)))
        archive.writestr(
            "PROTEINS/PROTEINS_A.txt",
            "1,2\n101,101\n101,102\n102,101\n104,105\n107,106\n109,108\n",
        )
    config = {
        "categorical": {},
        "dataset": {"name": "proteins", "kind": "unlabelled", "path": str(tmp_path / "out.npz")},
    }
    with pytest.raises(ValueError, match="SHA-256"):
        prepare_dataset(config, input_path=path)
    monkeypatch.setitem(
        benchmarks._SHA256, path.name, hashlib.sha256(path.read_bytes()).hexdigest()
    )
    data = load_dataset(prepare_dataset(config, input_path=path))
    assert data.source_rows.tolist() == [1, 2, 3, 4]
    assert sum(data.metadata["self_loops_removed"].values()) == 1
    assert data.nodes[0].tolist() == [0] * 3
    assert data.graphs[0].sum(axis=1).tolist() == [1, 1, 0]
    for key, ids in split_indices(4, 1234).items():
        np.testing.assert_array_equal(data.splits[key], ids)
        np.testing.assert_array_equal(data.connected_splits[key], ids[ids != 0])
    row = benchmarks.table4_row(data)
    assert row["local"] == 4 and row["train"] + row["val"] + row["test"] == 3
    assert row["nodes"] == 2.25


def test_ego_source_id_is_lexicographic_rank_before_filter(tmp_path):
    # Center 2 has rank 4 in [0, 1, 10, 11, 2, ...]. Peripheral vertices
    # see fewer than seven nodes. An additional component is ignored.
    graph = {i: [] for i in range(12)}
    for u, v in [(0, 0), (0, 1), (1, 2), (2, 3), (3, 4), (2, 10), (10, 11), (5, 6)]:
        graph[u].append(v)
    path = tmp_path / "graph"
    path.write_bytes(pickle.dumps(graph))
    ((rank, a),) = benchmarks._egos(path)
    assert rank == 4 and len(a) == 7 and not a.diagonal().any()
