"""Exact augmented Forman curvature with triangles and all four-cycles.

Proposal equations (2)--(4) include four-cycles with chords. This AF4
convention differs from the Ollivier--Ricci curvature used in other projects.
"""

from __future__ import annotations

import networkx as nx
import numpy as np


def validate_adjacency(adjacency: np.ndarray, connected: bool = False) -> np.ndarray:
    """Copy a nonempty simple undirected graph to uint8 without silent repair."""
    array = np.asarray(adjacency)
    if array.ndim != 2 or array.shape[0] != array.shape[1] or not len(array):
        raise ValueError("Adjacency must be a nonempty square matrix")
    if not np.isin(array, [0, 1]).all():
        raise ValueError("Adjacency must contain only binary 0/1 entries")
    if not np.array_equal(array, array.T):
        raise ValueError("Adjacency must be symmetric (undirected)")
    if np.any(np.diag(array)):
        raise ValueError("Self-loops are not supported")
    if not array.any():
        raise ValueError("Graph must contain at least one edge")
    result = np.array(array, dtype=np.uint8, copy=True)
    if connected and not nx.is_connected(nx.from_numpy_array(result)):
        raise ValueError("Graph must be connected")
    return result


def degrees(adjacency: np.ndarray) -> np.ndarray:
    """Return the labelled degree vector of a validated graph."""
    return validate_adjacency(adjacency).sum(axis=1, dtype=np.int64)


def af4_matrix(adjacency: np.ndarray) -> np.ndarray:
    """Return integer AF4 on edges and zero on nonedges.

    For edge uv, T_uv=(A^2)_uv and Q_uv=(A^3)_uv-d_u-d_v+1. The latter
    removes backtracking walks and includes all chorded four-cycles. Integer
    matrix multiplication uses int64 to avoid overflowing uint8 motif counts.
    """
    array = validate_adjacency(adjacency).astype(np.int64)
    degree = array.sum(axis=1)
    triangles = array @ array
    four_cycles = triangles @ array - degree[:, None] - degree[None, :] + 1
    curvature = 4 - degree[:, None] - degree[None, :] + 3 * triangles + 2 * four_cycles
    return np.where(array, curvature, 0).astype(np.int64)


def af4_profile(adjacency: np.ndarray) -> np.ndarray:
    """Return sorted AF4, one entry per undirected edge."""
    array = validate_adjacency(adjacency)
    return np.sort(af4_matrix(array)[np.triu(array, k=1).astype(bool)])


def _edge(u: int, v: int) -> tuple[int, int]:
    return (u, v) if u < v else (v, u)


class SparseAF4:
    """Exact edge scores under a legal two-switch on a simple graph.

    A switch leaves the degree term unchanged on retained edges. Only motifs
    containing a removed or inserted edge can affect their other edge scores.
    Keep the dense formula above as an independent reference.
    """

    def __init__(self, adjacency: np.ndarray):
        a = validate_adjacency(adjacency)
        self.neighbors = [set(np.flatnonzero(row).tolist()) for row in a]
        self.scores = {}
        for u, left in enumerate(self.neighbors):
            for v in left:
                if u < v:
                    right = self.neighbors[v]
                    triangles = len(left & right)
                    # Count u-x-y-v paths, excluding the return to u.
                    squares = sum(len(self.neighbors[x] & right) - 1 for x in left if x != v)
                    self.scores[u, v] = 4 - len(left) - len(right) + 3*triangles + 2*squares

    def matrix(self) -> np.ndarray:
        n = len(self.neighbors)
        values = np.zeros((n, n), dtype=np.int64)
        for (u, v), value in self.scores.items():
            values[u, v] = values[v, u] = value
        return values

    @staticmethod
    def profile(scores: dict) -> np.ndarray:
        return np.sort(np.fromiter(scores.values(), dtype=np.int64, count=len(scores)))

    def _motifs(self, changed):
        # Identify cycles by their edges, not their vertices. A chorded K4
        # has three distinct squares, and a square may touch both changed edges.
        cycles = set()
        for u, v in changed:
            left, right = self.neighbors[u], self.neighbors[v]
            for x in left & right:
                cycles.add(frozenset(((u, v), _edge(u, x), _edge(v, x))))
            for x in left:
                if x != v:
                    for y in self.neighbors[x] & right:
                        if y != u:
                            cycles.add(frozenset(((u, v), _edge(u, x), _edge(x, y), _edge(y, v))))
        return cycles

    def _switch(self, remove, add):
        for u, v in remove:
            self.neighbors[u].remove(v)
            self.neighbors[v].remove(u)
        for u, v in add:
            self.neighbors[u].add(v)
            self.neighbors[v].add(u)

    def candidate(self, switch: tuple[int, int, int, int]) -> dict:
        """Return candidate scores without advancing the common batch state."""
        u, v, x, y = switch
        remove = (_edge(u, v), _edge(x, y))
        add = (_edge(u, x), _edge(v, y))
        scores = self.scores.copy()
        for cycle in self._motifs(remove):
            for edge in cycle:
                scores[edge] -= 3 if len(cycle) == 3 else 2
        for edge in remove:
            del scores[edge]
        self._switch(remove, add)
        try:
            for i, j in add:
                scores[i, j] = 4 - len(self.neighbors[i]) - len(self.neighbors[j])
            for cycle in self._motifs(add):
                for edge in cycle:
                    scores[edge] += 3 if len(cycle) == 3 else 2
        finally:
            self._switch(add, remove)
        return scores

    def accept(self, switch: tuple[int, int, int, int], scores: dict) -> None:
        u, v, x, y = switch
        self._switch(((u, v), (x, y)), ((u, x), (v, y)))
        self.scores = scores
