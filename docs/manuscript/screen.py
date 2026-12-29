"""Reproduce the manuscript's training-only structural screen from the project root.

Uses local data/af4 archives and the unmodified TUDataset ZIPs in --tu.
No network, fitting, validation/test metrics, data extraction or model changes.
"""
from pathlib import Path
import argparse
from contextlib import nullcontext
import csv
import hashlib
import itertools
import sys
import zipfile

import networkx as nx
import numpy as np
from scipy.spatial import Delaunay
from scipy.sparse.csgraph import connected_components
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path("src").resolve()))
from af4_flow.categorical_data import load_dataset as categorical
from af4_flow.data import load_dataset as binary, split_indices
from af4_flow.curvature import af4_profile
from af4_flow.sources import degree_preserving_proposals, randomized_havel_hakimi

TU = {
    "IMDB-BINARY": "b291ec8b26d85c70faa2ba0a2433e1f407ed2ef5d0fc072d36b9a95e49a1bb27",
    "COLLAB": "cb5b772bc4f3a4690d0601378a3fc993b092aeafd63e2b0f2330137dda1cdcc6",
    "MUTAG": "c419bdc853c367d2d83da4973c45100954ae15e10f5ae2cddde6ca431f8207f6",
    "PROTEINS": "2da8de15284b88edabca2888ce5444d62f364ed41159260977088c4e53d4d848",
}
SEED = 7


def load_tu(name, directory):
    """Read graph indicators and adjacency only. Stream the large edge lists."""
    path = directory / (name + ".zip")
    if hashlib.sha256(path.read_bytes()).hexdigest() != TU[name]:
        raise ValueError(f"Unexpected archive version for {name}")
    with zipfile.ZipFile(path) as z:
        ids = np.fromstring(z.read(f"{name}/{name}_graph_indicator.txt"), sep=" ", dtype=int) - 1
        assert ids.min() == 0 and (np.diff(ids) >= 0).all()
        sizes = np.bincount(ids)
        offsets = np.r_[0, sizes.cumsum()]
        train = split_indices(len(sizes), 1234)["train"]
        keep = np.zeros(len(sizes), bool)
        keep[train] = True
        graphs = {i: np.zeros((sizes[i], sizes[i]), np.uint8) for i in train}
        with z.open(f"{name}/{name}_A.txt") as lines:
            while chunk := lines.read(2**22):
                buf = (chunk + lines.readline()).replace(b",", b" ")
                pairs = np.fromstring(buf, sep=" ", dtype=np.int64).reshape(-1, 2) - 1
                assert len(pairs) == buf.count(b"\n") + int(not buf.endswith(b"\n"))
                assert pairs.min() >= 0 and pairs.max() < len(ids)
                rows = ids[pairs[:, 0]]
                assert (rows == ids[pairs[:, 1]]).all()
                active = keep[rows]
                rows, pairs = rows[active], pairs[active]
                if not len(rows):
                    continue
                order = np.argsort(rows, kind="stable")
                rows, pairs = rows[order], pairs[order]
                breaks = np.r_[0, np.flatnonzero(np.diff(rows)) + 1, len(rows)]
                for i, j in zip(breaks[:-1], breaks[1:]):
                    row = rows[i]
                    u, v = (pairs[i:j] - offsets[row]).T
                    graphs[row][u, v] = 1
    # Project to simple undirected topology in memory. Record any corrections.
    loops = sum(int(a.trace()) for a in graphs.values())
    asymmetric = sum(np.count_nonzero(a != a.T) // 2 for a in graphs.values())
    print(f"{name}: {loops} distinct loops and {asymmetric} one-way pairs "
          f"in {len(train)} training rows", file=sys.stderr)
    eligible = []
    for i, a in graphs.items():
        np.fill_diagonal(a, 0)
        np.maximum(a, a.T, out=a)
        if a.any() and connected_components(a, directed=False, return_labels=False) == 1:
            eligible.append(i)
    return graphs, np.array(eligible)


def panels(tu):
    for name in ("community_small", "ego_small"):
        d = binary(f"data/af4/{name}.npz")
        yield name, d.graphs, d.splits["train"]
    for name in ("sbm_50", "sbm_100", "sbm_150", "sbm_250", "qm9", "zinc", "peptides"):
        d = categorical(f"data/af4/categorical/{name}.npz")
        yield name, d.graphs, d.connected_splits["train"]
    # Collapse transposed rectangles before splitting. 55 unique, 35 training.
    grid = [nx.to_numpy_array(nx.grid_2d_graph(i, j), dtype=np.uint8)
            for i in range(10, 20) for j in range(i, 20)]
    yield "grid_proxy", grid, split_indices(len(grid), 1234)["train"]
    rng = np.random.default_rng(42)
    planar = []
    for _ in range(200):
        tri = Delaunay(rng.random((64, 2))).simplices
        a = np.zeros((64, 64), np.uint8)
        a[tri, np.roll(tri, 1, axis=1)] = 1
        planar.append(np.maximum(a, a.T))
    yield "planar_proxy", planar, split_indices(len(planar), 1234)["train"]
    for name in TU:
        yield name, *load_tu(name, tu)


def stats(a):
    """Sorted FRC, AF3, AF4 and motif term. Float64 walk counts are exact here."""
    u, v = np.triu(a, 1).nonzero()
    d = a.sum(1, dtype=np.int64)
    assert len(a)**3 < 2**53
    mat = a.astype(float)
    paths = mat @ mat
    t = paths[u, v].astype(np.int64)
    q = (paths @ mat)[u, v].astype(np.int64) - d[u] - d[v] + 1
    f = 4 - d[u] - d[v]
    profiles = tuple(np.sort(x) for x in (f, f + 3*t, f + 3*t + 2*q, 3*t + 2*q))
    return profiles, np.array([len(u), np.count_nonzero(t), np.count_nonzero(q)])


def exhaustive(graphs, ids):
    """Existence of a connected switch and a profile-changing one, no attempt cap."""
    legal = changed = 0
    for i in ids:
        a = graphs[i]
        target = af4_profile(a)
        possible = differs = False
        for (u, v), (x, y) in itertools.combinations(zip(*np.triu(a, 1).nonzero()), 2):
            if len({u, v, x, y}) != 4:
                continue
            for l, r in ((x, y), (y, x)):
                if a[u, l] or a[v, r]:
                    continue
                b = a.copy()
                b[u, v] = b[v, u] = b[l, r] = b[r, l] = 0
                b[u, l] = b[l, u] = b[v, r] = b[r, v] = 1
                if not nx.is_connected(nx.from_numpy_array(b)):
                    continue
                possible = True
                if not np.array_equal(target, af4_profile(b)):
                    differs = True
                    break
            if differs:
                break
        legal += possible
        changed += differs
    return legal, changed


def audit(name, graphs, ids):
    selected = np.random.default_rng(SEED).permutation(ids)[:64]
    totals = np.zeros(3, dtype=np.int64)
    found = af4 = motif = hh_legal = distinct = beyond_f = beyond_t = better = 0
    for i in selected:
        a = graphs[i]
        orig, counts = stats(a)
        totals += counts
        # Independent project reference for a row of every panel.
        if i == selected[0]:
            assert np.array_equal(orig[2], af4_profile(a))
        def rng(stage):
            return np.random.default_rng([SEED, int(i), stage])
        moves, _ = degree_preserving_proposals(a, rng(1), batch_size=1, proposal_attempts=128)
        if moves:
            found += 1
            new, _ = stats(moves[0])
            af4 += not np.array_equal(orig[2], new[2])
            motif += not np.array_equal(orig[3], new[3])
        # Compare eight neighbors of a fresh HH start, without accepting any move.
        d = a.sum(1, dtype=np.int64)
        h = randomized_havel_hakimi(d, rng(2))
        batch, _ = degree_preserving_proposals(h, rng(3), batch_size=8, proposal_attempts=256)
        hh_legal += bool(batch)
        cand = [stats(b)[0] for b in batch]
        keys = [(p[0].tobytes(), p[1].tobytes(), p[2].tobytes()) for p in cand]
        distinct += len({k[2] for k in keys}) >= 2
        def separates(j):
            return any(l[j] == r[j] and l[2] != r[2] for l, r in itertools.combinations(keys, 2))
        beyond_f += separates(0)
        beyond_t += separates(1)
        def loss(p):
            return np.mean((p[2].astype(float) - orig[2])**2)
        start = loss(stats(h)[0])
        better += any(loss(p) < start for p in cand)
    exact = exhaustive(graphs, ids) if name in ("ego_small", "community_small") else ("", "")
    return dict(dataset=name, eligible_train=len(ids), sampled=len(selected), edges=totals[0],
                triangle_edges=totals[1], square_edges=totals[2], legal=found, af4_change=af4,
                motif_change=motif, hh_legal=hh_legal, distinct_af4=distinct,
                same_frc_diff_af4=beyond_f, same_af3_diff_af4=beyond_t,
                oracle_improvement=better, full_legal=exact[0], full_af4_change=exact[1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tu", type=Path, default=Path("tmp/af4_benchmarks"))
    parser.add_argument("--output", type=Path, help="New CSV path, defaults to stdout")
    args = parser.parse_args()
    with threadpool_limits(limits=1), (args.output.open("x", newline="") if args.output else nullcontext(sys.stdout)) as out:
        writer = None
        for name, graphs, ids in panels(args.tu):
            row = audit(name, graphs, ids)
            if writer is None:
                writer = csv.DictWriter(out, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            out.flush()
            print(name, "complete", file=sys.stderr)


if __name__ == "__main__":
    main()
