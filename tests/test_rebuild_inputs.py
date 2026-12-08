"""Reconstructed input reproducibility and restricted legacy-data loading."""

import io
import pickle
import unittest

import networkx as nx
import numpy as np

from scripts.rebuild_inputs import BuiltinsOnlyUnpickler, community_graphs


class RebuildInputsTests(unittest.TestCase):
    def test_restricted_loader_reads_only_builtin_container_payload(self):
        adjacency = {0: [1, 2], 1: [0], 2: [0]}
        payload = pickle.dumps(adjacency, protocol=2)
        restored = BuiltinsOnlyUnpickler(io.BytesIO(payload)).load()
        self.assertEqual(restored, adjacency)

    def test_restricted_loader_rejects_global_resolution(self):
        # Even this harmless built-in is forbidden as a serialized global.
        payload = pickle.dumps(list, protocol=2)
        with self.assertRaisesRegex(pickle.UnpicklingError, "Global objects are forbidden"):
            BuiltinsOnlyUnpickler(io.BytesIO(payload)).load()

    def test_recorded_community_recipe_is_reproducible_simple_and_connected(self):
        first, second = community_graphs(42), community_graphs(42)
        self.assertEqual(len(first), 100)
        for graph, repeated in zip(first, second):
            np.testing.assert_array_equal(graph, repeated)
            self.assertIn(len(graph), [12, 14, 16, 18, 20])
            self.assertEqual(graph.dtype, np.uint8)
            np.testing.assert_array_equal(graph, graph.T)
            self.assertFalse(np.diag(graph).any())
            self.assertTrue(nx.is_connected(nx.from_numpy_array(graph)))


if __name__ == "__main__":
    unittest.main()
