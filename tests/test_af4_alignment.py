"""Numerical and combinatorial guarantees of the training-time alignment."""

import unittest

import networkx as nx
import numpy as np

from af4_flow.alignment import _degree_blocks, _gw_objective, _solve_degree_gw, align_graphs
from af4_flow.curvature import af4_matrix


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        graph = nx.barbell_graph(4, 2)
        self.source = nx.to_numpy_array(graph)
        self.target = self.source[np.ix_([4, 1, 5, 0, 8, 6, 2, 9, 7, 3], [4, 1, 5, 0, 8, 6, 2, 9, 7, 3])]

    def test_degree_alignment_preserves_fractional_bridge_rows(self):
        for kind in ["degree_random", "degree_gw", "degree_gw_refine"]:
            with self.subTest(kind=kind):
                result = align_graphs(self.source, self.target, {"kind": kind}, np.random.default_rng(31))
                np.testing.assert_array_equal(result.adjacency, self.target[np.ix_(result.permutation, result.permutation)])
                np.testing.assert_array_equal(np.sort(result.permutation), np.arange(len(self.source)))
                np.testing.assert_array_equal(result.adjacency.sum(axis=1), self.source.sum(axis=1))
                for time in [0.0, 0.23, 1.0]:
                    bridge = (1 - time) * self.source + time * result.adjacency
                    np.testing.assert_allclose(bridge.sum(axis=1), self.source.sum(axis=1))
                np.testing.assert_array_equal((result.adjacency - self.source).sum(axis=1), 0)
                self.assertLess(result.diagnostics["row_marginal_error"], 1e-12)
                self.assertLess(result.diagnostics["column_marginal_error"], 1e-12)
                self.assertEqual(result.diagnostics["degree_support_violation"], 0)

    def test_gw_matches_explicit_four_index_loss_and_constraints(self):
        d0 = nx.floyd_warshall_numpy(nx.path_graph(4))
        d1 = nx.floyd_warshall_numpy(nx.star_graph(3))
        plan = np.full((4, 4), 1.0 / 16)
        expected = sum(
            (d0[i, k] - d1[j, ell]) ** 2 * plan[i, j] * plan[k, ell]
            for i in range(4) for k in range(4) for j in range(4) for ell in range(4)
        )
        self.assertAlmostEqual(_gw_objective(d0, d1, plan), expected)
        degree = np.array([1, 2, 2, 1])
        blocks = _degree_blocks(degree, degree)
        solved, diagnostics = _solve_degree_gw(d0, d0, blocks, {}, np.random.default_rng(9))
        np.testing.assert_allclose(solved.sum(axis=0), 0.25)
        np.testing.assert_allclose(solved.sum(axis=1), 0.25)
        self.assertTrue((solved >= -1e-15).all())
        self.assertEqual(np.abs(solved[degree[:, None] != degree[None, :]]).sum(), 0)
        self.assertLessEqual(diagnostics["soft_gw_objective"], diagnostics["initial_soft_gw_objective"] + 1e-12)

    def test_refinement_does_not_worsen_hard_objective(self):
        config = {"kind": "degree_gw_refine", "alpha": 2.0, "beta": 0.5, "refinement_steps": 5}
        result = align_graphs(self.source, self.target, config, np.random.default_rng(17))
        self.assertLessEqual(result.diagnostics["refinement_objective_after"], result.diagnostics["refinement_objective_before"])
        curvature0, curvature1 = af4_matrix(self.source), af4_matrix(result.adjacency)
        common = np.triu((self.source == 1) & (result.adjacency == 1), 1)
        self.assertEqual(result.diagnostics["curvature_common_edge_error"], float(np.sum((curvature0[common] - curvature1[common]) ** 2)))

    def test_identity_permits_unequal_degrees_and_disconnected_source(self):
        empty = np.zeros_like(self.target)
        result = align_graphs(empty, self.target, {"kind": "identity"}, np.random.default_rng(1))
        np.testing.assert_array_equal(result.adjacency, self.target)
        self.assertIsNone(result.diagnostics["hard_gw_objective"])

    def test_rejects_invalid_degree_alignment(self):
        with self.assertRaisesRegex(ValueError, "connected"):
            align_graphs(np.zeros((4, 4)), nx.to_numpy_array(nx.path_graph(4)), {"kind": "degree_gw"}, np.random.default_rng(1))
        with self.assertRaisesRegex(ValueError, "degree multisets"):
            align_graphs(nx.to_numpy_array(nx.cycle_graph(4)), nx.to_numpy_array(nx.path_graph(4)), {"kind": "degree_random"}, np.random.default_rng(1))

    def test_seed_reproducible(self):
        first = align_graphs(self.source, self.target, {"kind": "degree_gw_refine"}, np.random.default_rng(12))
        second = align_graphs(self.source, self.target, {"kind": "degree_gw_refine"}, np.random.default_rng(12))
        np.testing.assert_array_equal(first.permutation, second.permutation)
        self.assertEqual(first.diagnostics["soft_gw_objective"], second.diagnostics["soft_gw_objective"])


if __name__ == "__main__":
    unittest.main()
