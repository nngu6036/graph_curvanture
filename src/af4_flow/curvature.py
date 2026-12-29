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


def _terms(a, u, v):
    """Compute only the terms requested by a policy, in order F, T, Q."""
    d = a.sum(axis=1, dtype=np.int64)
    degree_sum = d[u] + d[v]
    yield 4 - degree_sum
    # BLAS handles the dense TU graphs efficiently. The integer walk counts
    # are bounded by n^2, exactly representable in float64 at benchmark sizes.
    dense = a.astype(np.float64)
    two = dense @ dense
    yield two[u, v].astype(np.int64)
    yield (two @ dense)[u, v].astype(np.int64) - degree_sum + 1


def edge_terms(adjacency: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return F, triangle and four-cycle counts in upper-triangle edge order."""
    a = validate_adjacency(adjacency)
    return tuple(_terms(a, *np.nonzero(np.triu(a, 1))))


def af4_matrix(adjacency: np.ndarray) -> np.ndarray:
    """Return integer AF4 on edges and zero on nonedges, including chorded cycles."""
    a = validate_adjacency(adjacency)
    u, v = np.nonzero(np.triu(a, 1))
    f, t, q = _terms(a, u, v)
    result = np.zeros(a.shape, dtype=np.int64)
    result[u, v] = result[v, u] = f + 3 * t + 2 * q
    return result


def curvature_profile(adjacency: np.ndarray, kind: str = "C4") -> np.ndarray:
    """Sorted ordinary Forman (CF), triangle-augmented (C3) or AF4 (C4) profile."""
    if kind not in ("CF", "C3", "C4"):
        raise ValueError(f"Unknown curvature profile {kind!r}")
    a = validate_adjacency(adjacency)
    terms = _terms(a, *np.nonzero(np.triu(a, 1)))
    values = next(terms)
    if kind != "CF":
        values += 3 * next(terms)
    if kind == "C4":
        values += 2 * next(terms)
    return np.sort(values)


def af4_profile(adjacency: np.ndarray) -> np.ndarray:
    """Return sorted AF4, one entry per undirected edge."""
    return curvature_profile(adjacency)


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
