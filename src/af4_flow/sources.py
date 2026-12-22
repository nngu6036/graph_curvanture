"""HH source initialization and exact AF4-guided degree-preserving search.

Each batch contains distinct one-switch neighbors of the same current graph.
Batch-best stochastic acceptance is an optimization heuristic, not a sampler
with a proven stationary law on the degree fiber.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import time

import networkx as nx
import numpy as np

from .curvature import af4_profile, validate_adjacency


@dataclass
class SourceResult:
    adjacency: np.ndarray
    diagnostics: dict


def _degree_vector(degree: np.ndarray) -> np.ndarray:
    vector = np.asarray(degree)
    if vector.ndim != 1 or len(vector) < 2 or not np.isfinite(vector).all():
        raise ValueError("Degrees must be a finite vector with at least two nodes")
    if not np.equal(vector, np.floor(vector)).all():
        raise ValueError("Degrees must be integers")
    if np.any(vector < 0) or np.any(vector >= len(vector)):
        raise ValueError("Degrees must lie in [0, n-1]")
    vector = vector.astype(np.int64)
    if not vector.sum() or not nx.is_graphical(vector.tolist(), method="eg"):
        raise ValueError("Degree vector must be graphical and contain an edge")
    return vector


def _component_edges(graph, component):
    """Match subgraph.edges order without filtering every neighbor on each visit."""
    seen = set()
    edges = []
    for u in graph.subgraph(component):
        # All neighbors already belong to this connected component.
        edges.extend((u, v) for v in graph.neighbors(u) if v not in seen)
        seen.add(u)
    return edges


def _repair_connectivity(adjacency: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Join components by switching a nonbridge edge with another component edge.

    Positive degrees and m>=n-1 ensure that a disconnected realization has a
    cyclic component. Removing its nonbridge edge keeps that component intact;
    two cross edges attach both sides of the other edge even if it is a bridge.
    """
    if _connected(_adjacency_bits(adjacency)):
        return adjacency
    graph = nx.from_numpy_array(adjacency)
    # Every switch merges exactly two components. In a simple graph, bridges
    # are precisely the one-edge biconnected components. One linear scan avoids
    # constructing a chain decomposition on each separate subgraph view.
    while True:
        components = [set(c) for c in nx.connected_components(graph)]
        if len(components) == 1:
            break
        bridges = {frozenset(block[0]) for block in nx.biconnected_component_edges(graph)
                   if len(block) == 1}
        cyclic = []
        for component in components:
            edges = [edge for edge in _component_edges(graph, component)
                     if frozenset(edge) not in bridges]
            if edges:
                cyclic.append((component, edges))
        if not cyclic:
            raise ValueError("Could not repair connectivity with degree-preserving switches")
        component, cycle_edges = cyclic[int(rng.integers(len(cyclic)))]
        others = [c for c in components if c != component]
        other = others[int(rng.integers(len(others)))]
        u, v = cycle_edges[int(rng.integers(len(cycle_edges)))]
        other_edges = _component_edges(graph, other)
        x, y = other_edges[int(rng.integers(len(other_edges)))]
        if rng.random() < 0.5:
            x, y = y, x
        graph.remove_edges_from([(u, v), (x, y)])
        graph.add_edges_from([(u, x), (v, y)])
    return nx.to_numpy_array(graph, nodelist=range(len(adjacency)), dtype=np.uint8)


def randomized_havel_hakimi(
    degree: np.ndarray, rng: np.random.Generator, connected: bool = True,
) -> np.ndarray:
    """Randomize HH ties while retaining each input node's labelled degree."""
    vector = _degree_vector(degree)
    n = len(vector)
    if connected and (np.any(vector == 0) or vector.sum() < 2 * (n - 1)):
        raise ValueError("Degree vector has no connected realization")
    residual = vector.copy()
    adjacency = np.zeros((n, n), dtype=np.uint8)
    while residual.max() > 0:
        order = np.lexsort((rng.random(n), -residual))
        u = int(order[0])
        count = int(residual[u])
        neighbors = order[1:count + 1]
        if len(neighbors) != count or np.any(residual[neighbors] <= 0):
            raise ValueError("Havel--Hakimi failed to realize the degree vector")
        adjacency[u, neighbors] = adjacency[neighbors, u] = 1
        residual[u] = 0
        residual[neighbors] -= 1
    if connected:
        adjacency = _repair_connectivity(adjacency, rng)
    if not np.array_equal(adjacency.sum(axis=1), vector):
        raise RuntimeError("HH initialization changed labelled degrees")
    return validate_adjacency(adjacency, connected=connected)


def degree_preserving_proposals(
    adjacency: np.ndarray, rng: np.random.Generator, *, batch_size: int = 1,
    proposal_attempts: int = 128, connected: bool = True,
) -> tuple[list[np.ndarray], int]:
    """Return distinct legal one-switch neighbors and total proposal attempts.

    A finite attempt budget may find fewer than batch_size candidates. Finding
    none is not proof that no other graph in the degree fiber exists.
    """
    current = validate_adjacency(adjacency, connected=connected)
    if batch_size < 1 or proposal_attempts < 1:
        raise ValueError("batch_size and proposal_attempts must be positive")
    proposals, attempts = _switch_batch(current, rng, batch_size, proposal_attempts, connected)
    return [candidate for candidate, _ in proposals], attempts


def _adjacency_bits(current):
    """Bit i in a row indicates a neighbor at node i, at any graph size."""
    return [int.from_bytes(row, "little") for row in np.packbits(current, axis=1, bitorder="little")]


def _connected(rows):
    """Check reachability on packed adjacency, avoiding per-proposal graph copies."""
    reached = todo = 1  # node 0
    full = (1 << len(rows)) - 1
    while todo and reached != full:
        bit = todo & -todo
        new = rows[bit.bit_length() - 1] & ~reached
        reached |= new
        todo = (todo ^ bit) | new
    return reached == full


def _switch_batch(current, rng, batch_size, proposal_attempts, connected=True):
    """Draw candidates together with their oriented removed edges, uv and xy."""
    edges = np.column_stack(np.nonzero(np.triu(current, k=1)))
    if len(edges) < 2:
        return [], 0
    candidates = []
    rows = _adjacency_bits(current) if connected else None
    seen = set()
    attempts = 0
    for _ in range(proposal_attempts):
        attempts += 1
        first, second = rng.choice(len(edges), size=2, replace=False)
        u, v = (int(i) for i in edges[first])
        x, y = (int(i) for i in edges[second])
        if len({u, v, x, y}) != 4:
            continue
        flipped = rng.random() < 0.5
        if flipped:
            x, y = y, x
        if current[u, x] or current[v, y]:
            continue
        # The deleted edge set and orientation identify the resulting graph.
        key = (min(first, second), max(first, second), flipped)
        if key in seen:
            continue
        if rows is not None:
            trial = rows.copy()
            trial[u] ^= (1 << v) | (1 << x)
            trial[v] ^= (1 << u) | (1 << y)
            trial[x] ^= (1 << y) | (1 << u)
            trial[y] ^= (1 << x) | (1 << v)
            if not _connected(trial):
                continue
        candidate = current.copy()
        candidate[u, v] = candidate[v, u] = candidate[x, y] = candidate[y, x] = 0
        candidate[u, x] = candidate[x, u] = candidate[v, y] = candidate[y, v] = 1
        seen.add(key)
        candidates.append((candidate, (u, v, x, y)))
        if len(candidates) >= batch_size:
            break
    return candidates, attempts


def _profile_error(adjacency: np.ndarray, target: np.ndarray | None) -> float | None:
    if target is None or int(adjacency.sum()) != 2 * len(target):
        return None
    return float(np.mean(np.square(af4_profile(adjacency).astype(float) - target)))


def build_source(
    degrees: np.ndarray, target_profile: np.ndarray | None, config: dict,
    rng: np.random.Generator,
) -> SourceResult:
    """Construct HH, random-switch, AF4-guided, or unconstrained Bernoulli sources.

    AF4 follows Eq. (7), returning its final stochastic state and recording the
    best discrepancy separately. Bernoulli(.5) imposes no degree/connectivity
    condition. Diagnostics record exact search costs and acceptance probabilities.
    """
    start = time.perf_counter()
    vector = _degree_vector(degrees)
    kind = config.get("kind", "af4")
    if kind not in {"hh", "random_switch", "af4", "bernoulli"}:
        raise ValueError(f"Unknown source kind: {kind}")
    target = None
    if target_profile is not None:
        target = np.asarray(target_profile, dtype=float)
        if target.ndim != 1 or len(target) != vector.sum() // 2 or not np.isfinite(target).all():
            raise ValueError("Target profile must be finite with one entry per target edge")
        if np.any(np.diff(target) < 0):
            raise ValueError("Target AF4 profile must be sorted")
    if kind == "af4" and target is None:
        raise ValueError("AF4 source requires a target curvature profile")
    connected = bool(config.get("connected", True))
    if kind == "bernoulli":
        density = float(config.get("density", 0.5))
        if not 0 <= density <= 1:
            raise ValueError("Bernoulli density must lie in [0,1]")
        upper = np.triu((rng.random((len(vector), len(vector))) < density).astype(np.uint8), k=1)
        current = upper + upper.T
    else:
        current = randomized_havel_hakimi(vector, rng, connected=connected)
    initial_fingerprint = hashlib.sha256(current.tobytes()).hexdigest()
    error = _profile_error(current, target)
    initial_error, best_error = error, error
    trajectory = [{"iteration": 0, "error": error, "accepted": False,
                   "error_before": None, "proposed_error": None,
                   "acceptance_probability": None, "candidates_scored": 0, "attempted": 0}]
    attempted = valid = accepted = 0
    stop_reason = "initialization_only"
    if kind in {"af4", "random_switch"}:
        iterations = int(config.get("iterations", 100))
        batch_size = int(config.get("batch_size", 16)) if kind == "af4" else 1
        proposal_attempts = int(config.get("proposal_attempts", max(128, 20 * batch_size)))
        temperature = float(config.get("temperature", 0.1))
        epsilon = float(config.get("epsilon", 1e-8))
        if iterations < 0 or batch_size < 1 or proposal_attempts < 1:
            raise ValueError("Invalid iteration, batch size, or proposal attempt budget")
        if not np.isfinite(temperature) or temperature <= 0 or not np.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("temperature and epsilon must be finite and positive")
        stop_reason = "iteration_budget"
        for iteration in range(1, iterations + 1):
            if kind == "af4" and error == 0:
                stop_reason = "zero_error"
                break
            candidates, attempts = degree_preserving_proposals(
                current, rng, batch_size=batch_size, proposal_attempts=proposal_attempts,
                connected=connected,
            )
            attempted += attempts
            valid += len(candidates)
            if not candidates:
                trajectory.append({"iteration": iteration, "error": error, "accepted": False,
                                   "error_before": error, "proposed_error": None,
                                   "acceptance_probability": None, "candidates_scored": 0,
                                   "attempted": attempts})
                stop_reason = "no_proposal_found"
                break
            errors = [_profile_error(candidate, target) for candidate in candidates]
            index = int(np.argmin(errors)) if kind == "af4" else 0
            candidate_error = errors[index]
            error_before = error
            accept = kind == "random_switch"
            probability = 1.0
            if kind == "af4":
                delta = candidate_error - error
                probability = 1.0 if delta < 0 else float(np.exp(-delta / (temperature * max(error, epsilon))))
                # Improving moves consume no variate. Equal/worse moves use one.
                accept = delta < 0 or rng.random() < probability
            if accept:
                current, error = candidates[index], candidate_error
                accepted += 1
                if error is not None:
                    best_error = error if best_error is None else min(best_error, error)
            trajectory.append({"iteration": iteration, "error": error, "accepted": bool(accept),
                               "error_before": error_before, "proposed_error": candidate_error,
                               "acceptance_probability": probability,
                               "candidates_scored": sum(value is not None for value in errors),
                               "attempted": attempts})
    diagnostics = {
        "kind": kind, "initial_error": initial_error, "final_error": error,
        "best_error": best_error, "trajectory": trajectory,
        "attempted": attempted, "valid": valid, "accepted": accepted,
        "stop_reason": stop_reason, "elapsed_seconds": time.perf_counter() - start,
        "preserves_labelled_degrees": bool(np.array_equal(current.sum(axis=1), vector)),
        "connected": bool(nx.is_connected(nx.from_numpy_array(current))),
        "initial_adjacency_sha256": initial_fingerprint,
        "hh_adjacency_sha256": initial_fingerprint if kind != "bernoulli" else None,
        "final_adjacency_sha256": hashlib.sha256(current.tobytes()).hexdigest(),
    }
    return SourceResult(current, diagnostics)
