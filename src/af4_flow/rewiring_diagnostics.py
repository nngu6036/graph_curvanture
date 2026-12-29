"""Training-only rewiring screens and validation degree coverage (Tables 1, 5, 6)."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy.sparse.csgraph import connected_components
from threadpoolctl import threadpool_limits

from .curvature import af4_profile, edge_terms
from .sources import degree_preserving_proposals, randomized_havel_hakimi


def _profiles(graph):
    f, t, q = edge_terms(graph)
    return np.sort(f), np.sort(f + 3 * t), np.sort(f + 3 * t + 2 * q)


def _batch_outcomes(graph, row):
    """Score each event once per HH batch. The oracle never selects proposals."""
    hh = randomized_havel_hakimi(graph.sum(1), np.random.default_rng([7, row, 2]))
    batch, _ = degree_preserving_proposals(
        hh, np.random.default_rng([7, row, 3]), batch_size=8, proposal_attempts=256
    )
    if not batch:
        return dict(legal=False, varied=False, tie_cf=False, tie_c3=False, oracle_gain=False)

    candidates = [_profiles(candidate) for candidate in batch]
    keys = [tuple(p.tobytes() for p in profiles) for profiles in candidates]

    def breaks_tie(column):
        return any(a[column] == b[column] and a[2] != b[2] for a, b in combinations(keys, 2))

    target = af4_profile(graph).astype(float)
    baseline = np.sum((af4_profile(hh) - target) ** 2)
    return dict(
        legal=True,
        varied=len({key[2] for key in keys}) > 1,
        tie_cf=breaks_tie(0),
        tie_c3=breaks_tie(1),
        oracle_gain=any(np.sum((c4 - target) ** 2) < baseline for _, _, c4 in candidates),
    )


def _observed_moves(graph, row):
    """Pool motif coverage by edge, and changes by successful first move."""
    _, triangles, squares = edge_terms(graph)
    moves, _ = degree_preserving_proposals(
        graph, np.random.default_rng([7, row, 1]), batch_size=1, proposal_attempts=128
    )
    changed = False
    if moves:
        _, t, q = edge_terms(moves[0])
        changed = not np.array_equal(np.sort(3 * triangles + 2 * squares), np.sort(3 * t + 2 * q))
    return dict(
        edges=len(triangles),
        triangle_edges=np.count_nonzero(triangles),
        square_edges=np.count_nonzero(squares),
        move_legal=bool(moves),
        move_changed=changed,
    )


def _exhaustive(graph):
    """Test both reconnections of every disjoint pair until C4 changes."""
    target = af4_profile(graph)
    legal = False
    for (u, v), (x, y) in combinations(zip(*np.triu(graph, 1).nonzero()), 2):
        if len({u, v, x, y}) < 4:
            continue
        for i, j in ((x, y), (y, x)):
            if graph[u, i] or graph[v, j]:
                continue
            candidate = graph.copy()
            candidate[u, v] = candidate[v, u] = candidate[i, j] = candidate[j, i] = 0
            candidate[u, i] = candidate[i, u] = candidate[v, j] = candidate[j, v] = 1
            if connected_components(candidate, directed=False, return_labels=False) == 1:
                legal = True
                if not np.array_equal(target, af4_profile(candidate)):
                    return True, True
    return legal, False


def _screen(data, *, supplementary):
    # The two reconstructed small datasets use the legacy binary archive,
    # which stores only connected graphs. Packed archives retain all rows.
    train = getattr(data, "connected_splits", data.splits)["train"]
    if not len(train):
        raise ValueError("No connected training graphs for the rewiring screen")
    if not supplementary:
        train = train[np.argsort(data.source_rows[train])]
    selected = np.random.default_rng(7).permutation(train)[:64]
    counts = defaultdict(int)
    with threadpool_limits(limits=1, user_api="blas"):
        for i in selected:
            graph = data.graphs[i]
            # Appendix B retains split order and indexes the stored population.
            # Appendix A uses original source rows (including gaps after filtering).
            row = int(i if supplementary else data.source_rows[i])
            events = _batch_outcomes(graph, row)
            if supplementary:
                events.update(_observed_moves(graph, row))
            for key, value in events.items():
                counts[key] += int(value)
    return dict(n=len(selected), **counts)


def table1_row(data):
    """Appendix A. Sample eligible rows in source order before permutation."""
    return _screen(data, supplementary=False)


def table5_row(data):
    """Count graphs, including every member of a degree-ambiguous group."""

    def degrees(i):
        return tuple(sorted(data.graphs[i].sum(1).tolist()))

    train, val = (data.connected_splits[k] for k in ("train", "val"))
    groups = defaultdict(list)
    for i in train:
        groups[degrees(i)].append(i)
    repeated = ambiguous = 0
    for ids in groups.values():
        if len(ids) > 1:
            repeated += len(ids)
            first = data.profiles[ids[0]]
            if any(not np.array_equal(first, data.profiles[i]) for i in ids[1:]):
                ambiguous += len(ids)
    sizes = {len(d) for d in groups}
    validation = [degrees(i) for i in val]
    return dict(
        train=len(train),
        repeated=repeated,
        ambiguous=ambiguous,
        val=len(val),
        size_seen=sum(len(d) in sizes for d in validation),
        degrees_seen=sum(d in groups for d in validation),
    )


def table6_row(data, name):
    """Appendix B. Report raw counts alongside pooled percentages and Move."""
    row = _screen(data, supplementary=True)
    row.update(
        triangle_pct=100 * row["triangle_edges"] / row["edges"],
        square_pct=100 * row["square_edges"] / row["edges"],
        move=row["move_changed"] / row["move_legal"] if row["move_legal"] else None,
    )
    if name in ("ego_small", "community_small"):
        # Existence is checked over the entire connected training split.
        train = getattr(data, "connected_splits", data.splits)["train"]
        checks = [_exhaustive(data.graphs[i]) for i in train]
        row["exhaustive_legal"] = sum(legal for legal, _ in checks)
        row["exhaustive_changed"] = sum(changed for _, changed in checks)
    return row
