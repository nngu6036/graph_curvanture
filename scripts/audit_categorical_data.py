#!/usr/bin/env python3
"""Measure graph structure and one-switch AF4 sensitivity on connected training rows."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))

from af4_flow.categorical_data import load_dataset
from af4_flow.config import file_hash, load_config
from af4_flow.curvature import SparseAF4
from af4_flow.sources import degree_preserving_proposals


def _summary(values):
    if not len(values):
        return None
    lo, median, p95, hi = np.percentile(values, [0, 50, 95, 100])
    return dict(
        min=float(lo), median=float(median), p95=float(p95), max=float(hi), mean=float(np.mean(values))
    )


def _edge_stats(a):
    """Recover the counts of all cycles, including the three squares in K4."""
    state = SparseAF4(a)
    uv = np.array(list(state.scores))
    degree = a.sum(1, dtype=np.int64)
    ends = degree[uv]
    baseline = 4 - ends.sum(1)
    af4 = np.fromiter(state.scores.values(), dtype=np.int64)
    triangles = np.fromiter(
        (len(state.neighbors[u] & state.neighbors[v]) for u, v in uv), dtype=np.int64
    )
    squares = (af4 - baseline - 3 * triangles) // 2
    profiles = {
        "af4": np.sort(af4),
        "degree_term": np.sort(baseline),
        "motif_term": np.sort(af4 - baseline),
    }
    return degree, ends, triangles, squares, profiles


def _endpoint_summary(ends):
    # A joint sample containing both orientations of every undirected edge.
    centered = ends - ends.mean()
    variance = float(np.mean(centered**2))
    correlation = float(np.mean(centered[:, 0] * centered[:, 1]) / variance) if variance else None
    pairs, counts = np.unique(np.sort(ends, axis=1), return_counts=True, axis=0)
    return {
        "assortativity": correlation,
        "mean_absolute_difference": float(np.abs(ends[:, 0] - ends[:, 1]).mean()),
        "equal_fraction": float((ends[:, 0] == ends[:, 1]).mean()),
        "unordered_counts_low_high_count": np.column_stack((pairs, counts)).tolist(),
    }


def _prevalence(edge_counts, cycle_size):
    hits = np.array([np.count_nonzero(c) for c in edge_counts])
    return {
        "counts_per_graph": _summary([int(c.sum()) // cycle_size for c in edge_counts]),
        "graph_fraction": float(np.mean(hits > 0)),
        "pooled_edge_fraction": float(hits.sum() / sum(map(len, edge_counts))),
        "edge_fraction_per_graph": _summary(hits / np.array(list(map(len, edge_counts)))),
    }


def _molecular_audit(meta):
    """Read the reconstruction audit recorded at preparation, without decoding test rows."""
    failures = meta["projection_failures"]
    reasons = Counter(item["reason"] for item in failures)
    total = meta["graph_count"]
    unknowns = Counter(
        item["split"]
        for item in meta["unknown_atoms"]
        if item["source_row"] not in meta["disconnected_rows"][item["split"]]
    )
    return {
        "projection": meta["projection"],
        "rdkit_version": meta["rdkit_version"],
        "raw_count": meta["raw_count"],
        "retained_count": total,
        "singleton_exclusions": len(meta["excluded_singleton_rows"]),
        "rows_losing_hydrogen_fragments": (
            len(meta["removed_hydrogen_fragments"]) if "removed_hydrogen_fragments" in meta else None
        ),
        "failure_reasons": dict(reasons),
        "failures_per_split": dict(Counter(item["split"] for item in failures)),
        "sanitized_fraction": 1 - (reasons["decode_failure"] + reasons["sanitization_failure"]) / total,
        "projected_identity_fraction": (total - len(failures)) / total,
        "unknown_atoms": {k: meta["unknown_counts"].get(k, 0) for k in meta["split_counts"]},
        "connected_unknown_atoms": {k: unknowns[k] for k in meta["split_counts"]},
    }


def audit(config, *, limit=64, seed=7, attempts=128):
    if limit < 1 or attempts < 1 or seed < 0:
        raise ValueError("Limit and attempts must be positive and seed must be nonnegative")
    cfg = config["dataset"]
    path = Path(cfg["path"])
    data = load_dataset(path)
    meta = data.metadata
    if meta["name"] != cfg["name"]:
        raise ValueError("Prepared dataset name differs from the audit config")
    eligible = data.connected_splits["train"]
    if not len(eligible):
        raise ValueError("No connected training graphs to audit")
    selected = np.random.default_rng(seed).permutation(eligible)[:limit]
    degrees, endpoints, triangles, squares, attempts_used, changes = [], [], [], [], [], []
    for graph_id in selected:
        a = data.graphs[graph_id]
        d, uv, t, q, profiles = _edge_stats(a)
        if not np.array_equal(profiles["af4"], data.profiles[graph_id]):
            raise ValueError(f"Inconsistent stored AF4 profile for graph {graph_id}")
        degrees.append(d)
        endpoints.append(uv)
        triangles.append(t)
        squares.append(q)
        # One legal move chosen without scoring. Rejections never resample a graph.
        candidates, used = degree_preserving_proposals(
            a,
            np.random.default_rng([seed, int(graph_id), 1]),
            batch_size=1,
            proposal_attempts=attempts,
            connected=True,
        )
        attempts_used.append(used)
        if not candidates:
            continue
        after, _, _, _, moved = _edge_stats(candidates[0])
        if not np.array_equal(d, after):
            raise AssertionError("Switch changed labeled degrees")
        changes.append({key: moved[key] - value for key, value in profiles.items()})
    switches = {
        "attempt_budget_per_graph": attempts,
        "attempts_used": _summary(attempts_used),
        "found_count": len(changes),
        "not_found_count": len(selected) - len(changes),
        "not_found_fraction": (len(selected) - len(changes)) / len(selected),
        "scope": "First legal connected two-switch. A failed search does not prove no move exists.",
        "profile_comparison": "Sorted edge values, conditional on finding a move. Terms sorted separately.",
    }
    for key in ("af4", "degree_term", "motif_term"):
        deltas = [change[key] for change in changes]
        switches[key] = {
            "changed_fraction": float(np.mean([v.any() for v in deltas])) if deltas else None,
            "l1": _summary([np.abs(v).sum() for v in deltas]),
            "mse": _summary([np.mean(v.astype(float) ** 2) for v in deltas]),
        }
    labels, counts = np.unique(np.concatenate(degrees), return_counts=True)
    report = {
        "dataset": meta["name"],
        "dataset_sha256": file_hash(path),
        "split_counts": meta["split_counts"],
        "connected_counts": meta["connected_counts"],
        "disconnected_counts": {k: len(rows) for k, rows in meta["disconnected_rows"].items()},
        "sample": {
            "split": "connected_train",
            "limit": limit,
            "seed": seed,
            "count": len(selected),
            "graph_indices": selected.tolist(),
            "source_rows": data.source_rows[selected].tolist(),
        },
        "nodes_per_graph": _summary(list(map(len, degrees))),
        "edges_per_graph": _summary(list(map(len, endpoints))),
        "degree": {
            "pooled": _summary(np.concatenate(degrees)),
            "pooled_counts": dict(zip(map(str, labels), counts.tolist())),
            "graph_means": _summary([d.mean() for d in degrees]),
        },
        "endpoint_degrees": _endpoint_summary(np.concatenate(endpoints)),
        "triangles": _prevalence(triangles, 3),
        "four_cycles_including_chords": _prevalence(squares, 4),
        "one_switch": switches,
    }
    if meta["molecular"]:
        report["preparation_round_trip_all_splits"] = _molecular_audit(meta)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--attempts", type=int, default=128)
    args = parser.parse_args(argv)
    start = perf_counter()
    try:
        if args.output.exists():
            raise FileExistsError(f"Audit already exists at {args.output}")
        report = audit(
            load_config(args.config), limit=args.limit, seed=args.seed, attempts=args.attempts
        )
        payload = json.dumps(report, indent=2, allow_nan=False)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf8") as handle:
            handle.write(payload + "\n")
        print(
            f"{report['dataset']} | {report['sample']['count']} graphs | "
            f"{perf_counter() - start:.3f} s | {args.output}"
        )
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
