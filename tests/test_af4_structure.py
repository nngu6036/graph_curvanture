"""Research-critical motif and degree-fiber invariants."""

import hashlib
import json
import unittest

import networkx as nx
import numpy as np

from af4_flow.curvature import af4_matrix, af4_profile, validate_adjacency
from af4_flow.sources import build_source, degree_preserving_proposals, randomized_havel_hakimi


def adjacency(graph):
    return nx.to_numpy_array(graph, dtype=np.uint8)


class AF4StructureTests(unittest.TestCase):
    def test_hand_counted_motifs_and_chorded_cycles(self):
        np.testing.assert_array_equal(af4_profile(adjacency(nx.path_graph(4))), [0, 1, 1])
        np.testing.assert_array_equal(af4_profile(adjacency(nx.cycle_graph(3))), [3, 3, 3])
        np.testing.assert_array_equal(af4_profile(adjacency(nx.cycle_graph(4))), [2, 2, 2, 2])
        # Every K4 edge belongs to two triangles and two chorded four-cycles.
        np.testing.assert_array_equal(af4_profile(adjacency(nx.complete_graph(4))), [8] * 6)
        np.testing.assert_array_equal(af4_profile(adjacency(nx.star_graph(3))), [0] * 3)

    def test_af4_agrees_with_literal_cycle_formula(self):
        graph = nx.gnp_random_graph(9, 0.45, seed=4)
        matrix = adjacency(graph)
        values = af4_matrix(matrix)
        for u, v in graph.edges:
            triangles = len(set(graph[u]) & set(graph[v]))
            squares = sum(graph.has_edge(a, b) for a in graph[u] if a != v
                          for b in graph[v] if b != u and a != b)
            self.assertEqual(values[u, v], 4 - graph.degree(u) - graph.degree(v)
                             + 3 * triangles + 2 * squares)
        self.assertTrue(np.all(values[matrix == 0] == 0))

    def test_dense_motifs_do_not_overflow_uint8(self):
        n = 20
        expected = 4 - 2 * (n - 1) + 3 * (n - 2) + 2 * (n - 2) * (n - 3)
        self.assertTrue(np.all(af4_profile(adjacency(nx.complete_graph(n))) == expected))

    def test_invalid_graphs_are_rejected(self):
        for matrix in [np.zeros((0, 0)), np.zeros((3, 3)), np.eye(3),
                       np.array([[0, 1], [0, 0]]), np.array([[0, 0.5], [0.5, 0]])]:
            with self.subTest(matrix=matrix), self.assertRaises(ValueError):
                validate_adjacency(matrix)

    def test_hh_preserves_labelled_degrees_and_repairs_disconnected_realization(self):
        degree = np.array([2, 1, 2, 1, 2])
        for seed in range(12):
            result = randomized_havel_hakimi(degree, np.random.default_rng(seed), connected=True)
            np.testing.assert_array_equal(result.sum(axis=1), degree)
            self.assertTrue(nx.is_connected(nx.from_numpy_array(result)))
        with self.assertRaises(ValueError):
            randomized_havel_hakimi(np.array([1, 1, 1, 1]), np.random.default_rng(0))

    def test_batch_candidates_are_distinct_one_step_and_preserve_degrees(self):
        matrix = adjacency(nx.cycle_graph(8))
        candidates, attempts = degree_preserving_proposals(
            matrix, np.random.default_rng(21), batch_size=12, proposal_attempts=1000,
        )
        self.assertGreater(len(candidates), 1)
        self.assertGreaterEqual(attempts, len(candidates))
        self.assertEqual(len({candidate.tobytes() for candidate in candidates}), len(candidates))
        for candidate in candidates:
            np.testing.assert_array_equal(candidate.sum(axis=1), matrix.sum(axis=1))
            self.assertTrue(nx.is_connected(nx.from_numpy_array(candidate)))
            self.assertEqual(np.count_nonzero(np.triu(matrix != candidate, k=1)), 4)

    def test_source_diagnostics_and_no_candidate_case(self):
        graph = adjacency(nx.complete_graph(4))
        result = build_source(graph.sum(axis=1), af4_profile(graph) + 1,
                              {"kind": "af4", "iterations": 5, "proposal_attempts": 16},
                              np.random.default_rng(2))
        self.assertEqual(result.diagnostics["accepted"], 0)
        self.assertEqual(result.diagnostics["valid"], 0)
        self.assertEqual(result.diagnostics["stop_reason"], "no_proposal_found")
        self.assertEqual(result.diagnostics["initial_error"], 1.0)
        self.assertEqual(result.diagnostics["trajectory"][-1]["candidates_scored"], 0)
        self.assertEqual(result.diagnostics["trajectory"][-1]["attempted"], 16)
        self.assertEqual(result.diagnostics["final_adjacency_sha256"],
                         hashlib.sha256(result.adjacency.tobytes()).hexdigest())
        json.dumps(result.diagnostics, allow_nan=False)

    def test_af4_and_random_sources_keep_labelled_degrees(self):
        graph = adjacency(nx.barbell_graph(4, 2))
        target = af4_profile(graph)
        for kind in ["hh", "random_switch", "af4"]:
            result = build_source(graph.sum(axis=1), target,
                                  {"kind": kind, "iterations": 8, "batch_size": 4},
                                  np.random.default_rng(3))
            np.testing.assert_array_equal(result.adjacency.sum(axis=1), graph.sum(axis=1))
            self.assertTrue(nx.is_connected(nx.from_numpy_array(result.adjacency)))
            self.assertLessEqual(result.diagnostics["best_error"], result.diagnostics["initial_error"])
            self.assertEqual(sum(step["attempted"] for step in result.diagnostics["trajectory"]),
                             result.diagnostics["attempted"])
            json.dumps(result.diagnostics, allow_nan=False)

    def test_bernoulli_is_explicitly_unconstrained(self):
        result = build_source(np.array([1, 1, 1, 1]), None,
                              {"kind": "bernoulli", "density": 0.0}, np.random.default_rng(0))
        self.assertFalse(result.adjacency.any())
        self.assertFalse(result.diagnostics["preserves_labelled_degrees"])


if __name__ == "__main__":
    unittest.main()
