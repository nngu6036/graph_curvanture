"""Behavioral checks for small-graph generation metrics."""
import json
import unittest

import networkx as nx
import numpy as np

from af4_flow.evaluation import evaluate_populations, gaussian_mmd2


def adjacency(graph):
    return nx.to_numpy_array(graph, dtype=np.uint8)


class EvaluationTests(unittest.TestCase):
    def test_isomorphic_duplicate_and_novelty_ignore_vertex_order(self):
        path = adjacency(nx.path_graph(5))
        order = [3, 0, 4, 1, 2]
        relabelled = path[np.ix_(order, order)]
        cycle = adjacency(nx.cycle_graph(5))
        metrics = evaluate_populations([path, relabelled, cycle], [path], [path])
        self.assertAlmostEqual(metrics["unique_fraction"], 2/3)
        self.assertAlmostEqual(metrics["novel_fraction"], 1/3)

    def test_identical_populations_zero_mmd_and_degree_conditions(self):
        graphs = [adjacency(nx.path_graph(4)), adjacency(nx.cycle_graph(5))]
        metrics = evaluate_populations(graphs, graphs, graphs, [a.sum(1) for a in graphs])
        for name in ["degree", "clustering", "spectral", "af4"]:
            self.assertAlmostEqual(metrics[f"{name}_mmd2"], 0.)
        self.assertEqual(metrics["degree_condition_exact_fraction"], 1.)
        self.assertEqual(metrics["degree_condition_mae"], 0.)
        self.assertIsNone(metrics["orbit_mmd2"])
        json.dumps(metrics, allow_nan=False)

    def test_edgeless_output_is_scored_and_not_discarded(self):
        empty, path = np.zeros((4, 4), dtype=np.uint8), adjacency(nx.path_graph(4))
        metrics = evaluate_populations([empty], [path], [path], [path.sum(1)])
        self.assertEqual(metrics["connected_fraction"], 0.)
        self.assertEqual(metrics["degree_condition_exact_fraction"], 0.)
        self.assertGreater(metrics["af4_mmd2"], 0.)
        self.assertGreater(metrics["degree_condition_mae"], 0.)
        json.dumps(metrics, allow_nan=False)

    def test_mmd_is_finite_for_single_graph_and_detects_change(self):
        x, y = np.array([[1., 0.]]), np.array([[0., 1.]])
        self.assertGreater(gaussian_mmd2(x, y), 0)
        self.assertEqual(gaussian_mmd2(x, x), 0)

    def test_invalid_adjacency_and_mismatched_conditions_rejected(self):
        path = adjacency(nx.path_graph(4))
        bad = path.copy()
        bad[0, 0] = 1
        with self.assertRaises(ValueError):
            evaluate_populations([bad], [path], [path])
        with self.assertRaises(ValueError):
            evaluate_populations([path], [path], [path], [])


if __name__ == "__main__":
    unittest.main()
