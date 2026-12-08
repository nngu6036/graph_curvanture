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
