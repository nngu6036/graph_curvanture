"""Fixed-budget screens, pooled motif rates and validation coverage."""

from types import SimpleNamespace

import networkx as nx
import numpy as np

from af4_flow import rewiring_diagnostics as diag
from af4_flow.curvature import af4_profile
from af4_flow.data import GraphDataset


def adjacency(graph):
    return nx.to_numpy_array(graph, nodelist=range(len(graph)), dtype=np.uint8)


def test_main_sorts_source_rows_but_supplement_retains_split_order(monkeypatch):
    # Non-contiguous row IDs and one disconnected training row.
    rows = np.arange(100, 300, 3)[::-1]
    train = np.random.default_rng(1234).permutation(len(rows))
    data = SimpleNamespace(
        source_rows=rows,
        graphs=[adjacency(nx.path_graph(3))] * len(rows),
        splits={"train": train},
        connected_splits={"train": train[1:]},
    )
    seen = []

    def capture(graph, row):
        seen.append(row)
        return {"legal": False}

    monkeypatch.setattr(diag, "_batch_outcomes", capture)
    assert diag.table1_row(data) == {"n": 64, "legal": 0}
    expected = np.random.default_rng(7).permutation(sorted(rows[train[1:]]))[:64]
    np.testing.assert_array_equal(seen, expected)
    seen.clear()
    monkeypatch.setattr(
        diag,
        "_observed_moves",
        lambda graph, row: {
            "edges": 2,
            "triangle_edges": 0,
            "square_edges": 0,
            "move_legal": False,
        },
    )
    assert diag.table6_row(data, "mutag")["n"] == 64
    np.testing.assert_array_equal(seen, np.random.default_rng(7).permutation(train[1:])[:64])


def test_tie_columns_are_independent_and_empty_batches_count_zero():
    # In this seeded batch two candidates tie at C3 despite distinct CF.
    graph = adjacency(
        nx.Graph(
            [
                (0, 3),
                (0, 4),
                (0, 8),
                (1, 9),
                (2, 3),
                (2, 6),
                (2, 7),
                (2, 9),
                (3, 6),
                (3, 8),
                (4, 6),
                (4, 8),
                (4, 9),
                (5, 6),
                (5, 8),
                (6, 8),
                (6, 9),
                (7, 9),
            ]
        )
    )
    data = SimpleNamespace(
        graphs=[graph, adjacency(nx.complete_graph(5))],
        source_rows=np.array([902, 903]),
        connected_splits={"train": np.arange(2)},
        splits={"train": np.arange(2)},
    )
    assert diag.table1_row(data) == {
        "n": 2,
        "legal": 1,
        "varied": 1,
        "tie_cf": 0,
        "tie_c3": 1,
        "oracle_gain": 1,
    }


def test_degree_coverage_counts_graphs_and_not_matching_pairs():
    # K3,3 and a triangular prism are cubic with different AF4 profiles.
    a = adjacency(nx.complete_bipartite_graph(3, 3))
    b = adjacency(nx.circular_ladder_graph(3))
    c = adjacency(nx.path_graph(4))
    graphs = [a, a, b, c, c, a, c, adjacency(nx.star_graph(3)), adjacency(nx.cycle_graph(8))]
    data = SimpleNamespace(
        graphs=graphs,
        profiles=[af4_profile(g) for g in graphs[:5]],
        connected_splits={"train": np.arange(5), "val": np.arange(5, 9)},
    )
    assert diag.table5_row(data) == {
        "train": 5,
        "repeated": 5,
        "ambiguous": 3,
        "val": 4,
        "size_seen": 3,
        "degrees_seen": 2,
    }


def test_edge_weighted_motifs_include_chords_and_move_excludes_failures():
    complete, path = adjacency(nx.complete_graph(4)), adjacency(nx.path_graph(4))
    data = GraphDataset([complete, path], [], {"train": np.arange(2)}, {})
    result = diag.table6_row(data, "ego_small")
    assert result["triangle_pct"] == result["square_pct"] == 100 * 6 / 9
    assert result["move_legal"] == result["exhaustive_legal"] == 1
    assert result["move"] == result["exhaustive_changed"] == result["oracle_gain"] == 0
    data.splits["train"] = np.array([0])
    assert diag.table6_row(data, "ego_small")["move"] is None
