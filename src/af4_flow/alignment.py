"""Training-time node alignment for the degree-compatible linear bridge.

The GW solver uses the unregularized squared shortest-path loss in proposal
equation (9). A conditional-gradient step solves its linear subproblem exactly
with one Hungarian assignment per degree block. This is a local solver, not a
certificate of globally optimal graph matching.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import shortest_path

from .curvature import af4_matrix


@dataclass
class AlignmentResult:
    adjacency: np.ndarray
    permutation: np.ndarray
    diagnostics: dict


def _validate_adjacency(value: np.ndarray) -> np.ndarray:
    adjacency = np.asarray(value, dtype=np.float64)
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("Alignment requires square adjacency matrices.")
    if not adjacency.shape[0]:
        raise ValueError("Alignment requires at least one node.")
    if not np.isfinite(adjacency).all() or not np.isin(adjacency, [0, 1]).all():
        raise ValueError("Alignment requires finite binary adjacency matrices.")
    if not np.array_equal(adjacency, adjacency.T) or np.any(np.diag(adjacency)):
        raise ValueError("Alignment requires simple undirected graphs.")
    return adjacency


def _degree_blocks(source_degree: np.ndarray, target_degree: np.ndarray):
    if not np.array_equal(np.sort(source_degree), np.sort(target_degree)):
        raise ValueError("Degree-compatible alignment requires equal degree multisets.")
    return [
        (np.flatnonzero(source_degree == degree), np.flatnonzero(target_degree == degree))
        for degree in np.unique(source_degree)
    ]


def _block_assignment(cost: np.ndarray, blocks) -> np.ndarray:
    """Return target indices for the minimum-cost degree-compatible permutation."""
    permutation = np.empty(cost.shape[0], dtype=np.int64)
    for source_ids, target_ids in blocks:
        row, col = linear_sum_assignment(cost[np.ix_(source_ids, target_ids)])
        permutation[source_ids[row]] = target_ids[col]
    return permutation


def _permutation_plan(permutation: np.ndarray) -> np.ndarray:
    n = len(permutation)
    plan = np.zeros((n, n), dtype=np.float64)
    plan[np.arange(n), permutation] = 1.0 / n
    return plan


def _gw_objective(distance0: np.ndarray, distance1: np.ndarray, plan: np.ndarray) -> float:
    """Squared GW objective, including marginals (also valid off the polytope)."""
    rows, columns = plan.sum(axis=1), plan.sum(axis=0)
    constant = rows @ (distance0**2) @ rows + columns @ (distance1**2) @ columns
    cross = np.sum((distance0 @ plan @ distance1.T) * plan)
    return float(constant - 2.0 * cross)


def _solve_degree_gw(distance0, distance1, blocks, config, rng):
    n = distance0.shape[0]
    max_iterations = int(config.get("max_iterations", 100))
    tolerance = float(config.get("tolerance", 1e-8))
    restarts = int(config.get("restarts", 1))
    if max_iterations < 1 or tolerance < 0 or not np.isfinite(tolerance) or restarts < 0:
        raise ValueError("GW requires max_iterations >= 1, finite tolerance >= 0, restarts >= 0.")
    uniform = np.zeros((n, n), dtype=np.float64)
    for source_ids, target_ids in blocks:
        uniform[np.ix_(source_ids, target_ids)] = 1.0 / (n * len(source_ids))
    starts = [uniform]
    # One random restart by default avoids a symmetric block-uniform stationary
    # point on regular graphs. RNG comes from the experiment's recorded seed.
    for _ in range(restarts):
        permutation = np.empty(n, dtype=np.int64)
        for source_ids, target_ids in blocks:
            permutation[source_ids] = rng.permutation(target_ids)
        starts.append(_permutation_plan(permutation))
    marginal = np.full(n, 1.0 / n)
    constant = ((distance0**2) @ marginal)[:, None] + ((distance1**2) @ marginal)[None, :]
    best = None
    total_iterations = 0
    for start in starts:
        plan = start.copy()
        objective = _gw_objective(distance0, distance1, plan)
        initial_objective = objective
        converged = False
        gap = float("inf")
        for iteration in range(1, max_iterations + 1):
            gradient = 2.0 * constant - 4.0 * (distance0 @ plan @ distance1.T)
            vertex = _permutation_plan(_block_assignment(gradient, blocks))
            direction = vertex - plan
            linear = float(np.sum(gradient * direction))
            gap = max(0.0, -linear)
            if gap <= tolerance * max(1.0, abs(objective)):
                converged = True
                break
            quadratic = -2.0 * float(np.sum((distance0 @ direction @ distance1.T) * direction))
            candidates = [0.0, 1.0]
            if quadratic > 0:
                candidates.append(float(np.clip(-linear / (2.0 * quadratic), 0.0, 1.0)))
            # Checking both endpoints is essential: squared GW is nonconvex.
            step = min(candidates, key=lambda value: linear * value + quadratic * value**2)
            if step == 0:
                break
            plan += step * direction
            objective = _gw_objective(distance0, distance1, plan)
        total_iterations += iteration
        record = {
            "soft_gw_objective": max(0.0, objective),
            "initial_soft_gw_objective": max(0.0, initial_objective),
            "solver_iterations": iteration,
            "solver_converged": converged,
            "solver_frank_wolfe_gap": gap,
        }
        if best is None or objective < best[1]["soft_gw_objective"]:
            best = (plan.copy(), record)
    plan, diagnostics = best
    diagnostics["solver_total_iterations"] = total_iterations
    diagnostics["solver_starts"] = len(starts)
    return plan, diagnostics


def _hard_errors(source, target, curvature0, curvature1, permutation):
    aligned = target[np.ix_(permutation, permutation)]
    curvature_aligned = curvature1[np.ix_(permutation, permutation)]
    common = np.triu((source == 1) & (aligned == 1), k=1)
    adjacency_error = float(np.sum((source - aligned) ** 2))
    curvature_error = float(np.sum((curvature0[common] - curvature_aligned[common]) ** 2))
    return adjacency_error, curvature_error, int(common.sum())


def align_graphs(source: np.ndarray, target: np.ndarray, config: dict, rng: np.random.Generator) -> AlignmentResult:
    """Align target into source order; ``permutation[i]`` is target's node for i.

    ``degree_gw_refine`` performs greedy same-degree target assignment swaps
    using equation (10), always retaining an equal or better hard objective.
    ``identity`` is the conventional-source control and permits unequal degrees
    and disconnected graphs; no finite shortest-path GW score is claimed for
    disconnected inputs.
    """
    total_started = perf_counter()
    source, target = _validate_adjacency(source), _validate_adjacency(target)
    if source.shape != target.shape:
        raise ValueError("Source and target must have the same number of nodes.")
    n = source.shape[0]
    kind = config.get("kind", "degree_gw_refine")
    if kind not in {"identity", "degree_random", "degree_gw", "degree_gw_refine"}:
        raise ValueError(f"Unknown alignment kind: {kind!r}.")
    degree0, degree1 = source.sum(axis=1), target.sum(axis=1)
    started = perf_counter()
    distance0 = shortest_path(source, directed=False, unweighted=True)
    distance1 = shortest_path(target, directed=False, unweighted=True)
    dissimilarity_seconds = perf_counter() - started
    connected = np.isfinite(distance0).all() and np.isfinite(distance1).all()
    if kind != "identity" and not connected:
        raise ValueError("Degree-compatible shortest-path alignment requires connected graphs.")
    blocks = None if kind == "identity" else _degree_blocks(degree0, degree1)
    diagnostics = {
        "kind": kind,
        "solver": "degree_block_frank_wolfe" if "gw" in kind else "none",
        "dissimilarity": "unweighted_shortest_path",
        "dissimilarity_seconds": dissimilarity_seconds,
        "regularization": 0.0,
        "solver_iterations": 0,
        "solver_converged": None,
        "solver_seconds": 0.0,
        "rounding_seconds": 0.0,
        "refinement_seconds": 0.0,
    }
    if "gw" in kind:
        started = perf_counter()
        plan, solver_diagnostics = _solve_degree_gw(distance0, distance1, blocks, config, rng)
        diagnostics.update(solver_diagnostics)
        diagnostics["solver_seconds"] = perf_counter() - started
        started = perf_counter()
        permutation = _block_assignment(-plan, blocks)
        diagnostics["rounding_seconds"] = perf_counter() - started
    else:
        permutation = np.arange(n, dtype=np.int64)
        if kind == "degree_random":
            for source_ids, target_ids in blocks:
                permutation[source_ids] = rng.permutation(target_ids)
        plan = _permutation_plan(permutation)
        diagnostics["soft_gw_objective"] = (
            max(0.0, _gw_objective(distance0, distance1, plan)) if connected else None
        )
    diagnostics["row_marginal_error"] = float(np.max(np.abs(plan.sum(axis=1) - 1.0 / n)))
    diagnostics["column_marginal_error"] = float(np.max(np.abs(plan.sum(axis=0) - 1.0 / n)))
    forbidden = degree0[:, None] != degree1[None, :]
    diagnostics["degree_support_violation"] = float(np.sum(np.abs(plan[forbidden])))
    started = perf_counter()
    # Bernoulli conventional controls can have no edges, hence no AF4 entries.
    curvature0 = af4_matrix(source) if source.any() else np.zeros_like(source)
    curvature1 = af4_matrix(target) if target.any() else np.zeros_like(target)
    diagnostics["curvature_seconds"] = perf_counter() - started
    alpha, beta = float(config.get("alpha", 1.0)), float(config.get("beta", 1.0))
    if not np.isfinite([alpha, beta]).all() or alpha < 0 or beta < 0:
        raise ValueError("Alignment refinement alpha and beta must be finite and nonnegative.")
    before = _hard_errors(source, target, curvature0, curvature1, permutation)
    objective = alpha * before[0] + beta * before[1]
    diagnostics["refinement_objective_before"] = objective
    diagnostics["refinement_accepted_swaps"] = 0
    if kind == "degree_gw_refine":
        steps = int(config.get("refinement_steps", 10))
        if steps < 0:
            raise ValueError("refinement_steps must be nonnegative.")
        started = perf_counter()
        for _ in range(steps):
            best_permutation, best_objective = None, objective
            for source_ids, _target_ids in blocks:
                for offset, first in enumerate(source_ids):
                    for second in source_ids[offset + 1:]:
                        candidate = permutation.copy()
                        candidate[first], candidate[second] = candidate[second], candidate[first]
                        errors = _hard_errors(source, target, curvature0, curvature1, candidate)
                        candidate_objective = alpha * errors[0] + beta * errors[1]
                        if candidate_objective < best_objective - 1e-12:
                            best_permutation, best_objective = candidate, candidate_objective
            if best_permutation is None:
                break
            permutation, objective = best_permutation, best_objective
            diagnostics["refinement_accepted_swaps"] += 1
        diagnostics["refinement_seconds"] = perf_counter() - started
    errors = _hard_errors(source, target, curvature0, curvature1, permutation)
    diagnostics.update({
        "refinement_objective_after": alpha * errors[0] + beta * errors[1],
        "adjacency_squared_error": errors[0],
        "curvature_common_edge_error": errors[1],
        "common_edge_count": errors[2],
        "degree_mismatch_count": int(np.count_nonzero(degree0 != degree1[permutation])),
        "hard_gw_objective": max(0.0, _gw_objective(distance0, distance1, _permutation_plan(permutation))) if connected else None,
    })
    if not np.array_equal(np.sort(permutation), np.arange(n)):
        raise RuntimeError("Alignment rounding did not produce a permutation.")
    if kind != "identity" and diagnostics["degree_mismatch_count"]:
        raise RuntimeError("Alignment rounding violated labelled degree compatibility.")
    aligned = target[np.ix_(permutation, permutation)].copy()
    diagnostics["total_seconds"] = perf_counter() - total_started
    return AlignmentResult(adjacency=aligned, permutation=permutation, diagnostics=diagnostics)
