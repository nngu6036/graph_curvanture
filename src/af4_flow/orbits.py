"""Exact sums of node orbit counts for connected induced graphlets of size 2–4."""
from __future__ import annotations

import numpy as np


def orbit_means(adjacency: np.ndarray) -> np.ndarray:
    """Return the 15 ORCA-order orbit totals divided by the number of vertices.

    For distributional evaluation only the sum across vertices is needed.
    Count induced graphlets, then multiply by each orbit's multiplicity.
    Isolates contribute zeros and are included in the denominator.
    """
    a = np.asarray(adjacency)
    if (
        a.ndim != 2
        or not len(a)
        or a.shape[0] != a.shape[1]
        or not np.array_equal(a, a.T)
        or a.diagonal().any()
        or not np.all((a == 0) | (a == 1))
    ):
        raise ValueError("Expected a nonempty simple undirected binary graph")
    a = a.astype(np.int64)
    d = a.sum(axis=1)
    u, v = np.nonzero(np.triu(a, 1))
    common = a @ a
    per_edge = common[u, v]
    per_node = (a * common).sum(axis=1) // 2
    triangles = per_node.sum() // 3
    wedges = (d * (d - 1)).sum() // 2 - 3 * triangles

    # Each K4 has six choices of an edge and its opposite edge. Count
    # edges in the subgraph on the common neighbors of each candidate.
    opposite = 0
    for i, j in zip(u[per_edge >= 2], v[per_edge >= 2]):
        neighbors = np.flatnonzero(a[i] & a[j])
        opposite += a[np.ix_(neighbors, neighbors)].sum() // 2
    cliques = opposite // 6
    diamonds = (per_edge * (per_edge - 1)).sum() // 2 - 6 * cliques

    # Count cycles by opposite pairs, paws by extending a triangle, stars
    # by their center, and paths by their middle edge. Subtract all copies
    # lying in denser induced graphlets on the same four vertices.
    c = np.triu(common, 1)
    squares = (c * (c - 1)).sum() // 4 - diamonds - 3 * cliques
    paws = per_node @ (d - 2) - 4 * diamonds - 12 * cliques
    stars = (d * (d - 1) * (d - 2)).sum() // 6 - paws - 2 * diamonds - 4 * cliques
    paths = ((d[u] - 1) * (d[v] - 1) - per_edge).sum()
    paths -= 4 * squares + 2 * paws + 6 * diamonds + 12 * cliques
    totals = [
        2 * len(u),
        2 * wedges,
        wedges,
        3 * triangles,
        2 * paths,
        2 * paths,
        3 * stars,
        stars,
        4 * squares,
        paws,
        2 * paws,
        paws,
        2 * diamonds,
        2 * diamonds,
        4 * cliques,
    ]
    return np.asarray(totals, dtype=float) / len(a)
