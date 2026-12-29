"""Training-time node alignment for the degree-compatible linear bridge.

The GW solver uses the unregularized squared shortest-path loss in
equation (10). A conditional-gradient step solves its linear subproblem exactly
with one Hungarian assignment per degree block. This is a local solver, not a
certificate of globally optimal graph matching.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
from threading import Lock
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

from .curvature import SparseAF4, af4_matrix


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


def _gw_objective(distance0: np.ndarray, distance1: np.ndarray, plan: np.ndarray,
                  linear_cost: np.ndarray | None = None) -> float:
    """Squared GW loss plus an optional weighted linear mismatch cost."""
    rows, columns = plan.sum(axis=1), plan.sum(axis=0)
    constant = rows @ (distance0**2) @ rows + columns @ (distance1**2) @ columns
    cross = np.sum((distance0 @ plan @ distance1.T) * plan)
    return float(constant - 2.0 * cross) + _linear_term(plan, linear_cost)


def _linear_term(plan, linear_cost):
    return float(np.sum(linear_cost * plan)) if linear_cost is not None else 0.


def _gw_gradient(distance0, distance1, plan, linear_cost=None, constant=None):
    if constant is None:
        constant = (((distance0**2) @ plan.sum(1))[:, None]
                    + ((distance1**2) @ plan.sum(0))[None, :])
    gradient = 2.0 * constant - 4.0 * (distance0 @ plan @ distance1.T)
    if linear_cost is not None:
        gradient += linear_cost
    return gradient


def _solve_degree_gw(distance0, distance1, blocks, config, rng, linear_cost=None):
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
        objective = _gw_objective(distance0, distance1, plan, linear_cost)
        initial_objective = objective
        initial_gw = objective - _linear_term(plan, linear_cost)
        converged = False
        gap = float("inf")
        for iteration in range(1, max_iterations + 1):
            gradient = _gw_gradient(distance0, distance1, plan, linear_cost, constant)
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
            # The linear term enters the slope only. Its second derivative is zero.
            objective = _gw_objective(distance0, distance1, plan, linear_cost)
        else:
            # The iteration limit can be reached just after updating the plan.
            # Report the gap of the returned iterate, not its predecessor.
            gradient = _gw_gradient(distance0, distance1, plan, linear_cost, constant)
            vertex = _permutation_plan(_block_assignment(gradient, blocks))
            gap = max(0., float(np.sum(gradient * (plan - vertex))))
            converged = gap <= tolerance * max(1., abs(objective))
        total_iterations += iteration
        record = {
            "soft_gw_objective": max(0.0, objective - _linear_term(plan, linear_cost)),
            "initial_soft_gw_objective": max(0.0, initial_gw),
            "initial_soft_objective": max(0.0, initial_objective),
            "soft_objective": max(0.0, objective),
            "solver_iterations": iteration,
            "solver_converged": converged,
            "solver_frank_wolfe_gap": gap,
        }
        if best is None or objective < best[1]["soft_objective"]:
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


def _hard_swap_deltas(source, target, curvature0, curvature1, permutation,
                      alpha, beta, linear_cost=None):
    """Exact change in hard cost for all swaps, with quadratic storage.

    The full adjacency error is a constant minus four times the number
    of common undirected edges. R[i,j] scores matching source row i to
    aligned target row j with every other assignment held fixed.
    """
    ix = np.ix_(permutation, permutation)
    aligned = target[ix].astype(float, copy=False)
    if beta:
        # Expand the common-edge square. AF4 vanishes on nonedges.
        af = curvature1[ix].astype(float)
        a = csr_matrix(source, dtype=float)
        f = csr_matrix(curvature0, dtype=float)
        rows = -4*alpha*(a @ aligned.T)
        rows += beta*(f.multiply(f) @ aligned.T + a @ (af**2).T - 2*(f @ af.T))
        correction = -4*alpha + beta*(curvature0 - af)**2
    else:
        # Table 3(a) omits curvature. Dense BLAS also avoids converting
        # dense collaboration graphs to sparse matrices for each swap.
        rows = -4*alpha*(source @ aligned.T)
        correction = -4*alpha
    if linear_cost is not None:
        rows += linear_cost[:, permutation] / len(permutation)
    delta = rows + rows.T - np.diag(rows)[:, None] - np.diag(rows)[None, :]
    # The i,j edge is unchanged by exchanging its endpoints. Both tentative
    # row matches incorrectly compared it to a diagonal entry.
    delta += 2*source*aligned*correction
    return delta


def _curvature(a):
    if not a.any():
        return np.zeros_like(a)
    if len(a) >= 64 and a.sum() <= 12 * len(a):
        return SparseAF4(a).matrix()
    return af4_matrix(a)


# Only topology-dependent arrays are cached. Labels, source draws and
# permutations always belong to the current presentation.
_TARGETS = OrderedDict()
_CACHE_LOCK = Lock()
_CACHE_BYTES = 0


def _target_cache(key, capacity, matrices=None):
    global _CACHE_BYTES
    with _CACHE_LOCK:
        previous = _TARGETS.pop(key, None)
        if previous is not None:
            _CACHE_BYTES -= sum(a.nbytes for a in previous)
        entry = previous if matrices is None else matrices
        size = sum(a.nbytes for a in entry) if entry is not None else 0
        while _TARGETS and _CACHE_BYTES + min(size, capacity) > capacity:
            _, evicted = _TARGETS.popitem(last=False)
            _CACHE_BYTES -= sum(a.nbytes for a in evicted)
        if entry is not None and size <= capacity:
            for a in entry:
                a.flags.writeable = False
            _TARGETS[key] = entry
            _CACHE_BYTES += size
            return entry
    return None


def align_graphs(source: np.ndarray, target: np.ndarray, config: dict, rng: np.random.Generator,
                 *, category_cost: np.ndarray | None = None) -> AlignmentResult:
    """Align target into source order; ``permutation[i]`` is target's node for i.

    ``degree_gw_refine`` performs greedy same-degree target assignment swaps
    using equation (11), always retaining an equal or better hard objective.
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
    gamma = float(config.get("gamma", 0.))
    if not np.isfinite(gamma) or gamma < 0:
        raise ValueError("FGW gamma must be finite and nonnegative")
    if category_cost is not None:
        category_cost = np.asarray(category_cost, dtype=float)
        if category_cost.shape != source.shape or not np.isin(category_cost, (0, 1)).all():
            raise ValueError("Expected a binary source-to-target category mismatch matrix")
    if gamma and (category_cost is None or "gw" not in kind):
        raise ValueError("A positive gamma requires a GW aligner and source and target categories")
    linear_cost = gamma * category_cost if gamma else None
    budget = float(config.get("target_cache_mb", 0))
    if not np.isfinite(budget) or budget < 0:
        raise ValueError("target_cache_mb must be finite and nonnegative")
    capacity = int(budget * 1024**2)
    started = perf_counter()
    key = hashlib.sha256(target.astype(np.uint8).tobytes()).digest() if capacity else None
    cached = _target_cache(key, capacity) if capacity else None
    distance0 = shortest_path(source, directed=False, unweighted=True)
    distance1 = cached[0] if cached else shortest_path(target, directed=False, unweighted=True)
    dissimilarity_seconds = perf_counter() - started
    connected = np.isfinite(distance0).all() and np.isfinite(distance1).all()
    if kind != "identity" and not connected:
        raise ValueError("Degree-compatible shortest-path alignment requires connected graphs.")
    blocks = None if kind == "identity" else _degree_blocks(degree0, degree1)
    diagnostics = {
        "kind": kind,
        "gamma": gamma,
        "target_cache_hit": cached is not None,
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
        plan, solver_diagnostics = _solve_degree_gw(distance0, distance1, blocks, config, rng, linear_cost)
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
    diagnostics["soft_category_error"] = _linear_term(plan, category_cost)
    started = perf_counter()
    # Bernoulli conventional controls can have no edges, hence no AF4 entries.
    curvature0 = _curvature(source)
    curvature1 = cached[1] if cached else _curvature(target)
    if capacity and not cached:
        _target_cache(key, capacity, (distance1, curvature1))
    diagnostics["curvature_seconds"] = perf_counter() - started
    alpha, beta = float(config.get("alpha", 1.0)), float(config.get("beta", 1.0))
    if not np.isfinite([alpha, beta]).all() or alpha < 0 or beta < 0:
        raise ValueError("Alignment refinement alpha and beta must be finite and nonnegative.")
    def category_mismatch(p):
        return int(category_cost[np.arange(n), p].sum()) if category_cost is not None else 0

    before = _hard_errors(source, target, curvature0, curvature1, permutation)
    diagnostics["adjacency_squared_error_before"] = before[0]
    diagnostics["curvature_common_edge_error_before"] = before[1]
    diagnostics["category_mismatch_before"] = category_mismatch(permutation)
    objective = alpha * before[0] + beta * before[1] + gamma * category_mismatch(permutation)/n
    diagnostics["refinement_objective_before"] = objective
    diagnostics["refinement_accepted_swaps"] = 0
    if kind == "degree_gw_refine":
        steps = int(config.get("refinement_steps", 10))
        if steps < 0:
            raise ValueError("refinement_steps must be nonnegative.")
        started = perf_counter()
        # Keep the existing degree-block order to break ties reproducibly.
        pairs = [ids[np.asarray(np.triu_indices(len(ids), 1))] for ids, _ in blocks if len(ids) > 1]
        if pairs:
            i, j = np.concatenate(pairs, axis=1)
        for _ in range(steps if pairs else 0):
            deltas = _hard_swap_deltas(source, target, curvature0, curvature1, permutation,
                                       alpha, beta, linear_cost)
            which = int(np.argmin(deltas[i, j]))
            first, second = i[which], j[which]
            if deltas[first, second] >= -1e-12:
                break
            permutation[first], permutation[second] = permutation[second], permutation[first]
            diagnostics["refinement_accepted_swaps"] += 1
        diagnostics["refinement_seconds"] = perf_counter() - started
    errors = _hard_errors(source, target, curvature0, curvature1, permutation)
    mismatch = category_mismatch(permutation)
    diagnostics.update({
        "refinement_objective_after": alpha*errors[0] + beta*errors[1] + gamma*mismatch/n,
        "category_mismatch_after": mismatch,
        "adjacency_squared_error": errors[0],
        "curvature_common_edge_error": errors[1],
        "common_edge_count": errors[2],
        "degree_mismatch_count": int(np.count_nonzero(degree0 != degree1[permutation])),
        "hard_gw_objective": max(0.0, _gw_objective(distance0, distance1, _permutation_plan(permutation))) if connected else None,
    })
    if connected:
        diagnostics["hard_objective"] = diagnostics["hard_gw_objective"] + gamma*mismatch/n
    if not np.array_equal(np.sort(permutation), np.arange(n)):
        raise RuntimeError("Alignment rounding did not produce a permutation.")
    if kind != "identity" and diagnostics["degree_mismatch_count"]:
        raise RuntimeError("Alignment rounding violated labelled degree compatibility.")
    aligned = target[np.ix_(permutation, permutation)].copy()
    diagnostics["total_seconds"] = perf_counter() - total_started
    return AlignmentResult(adjacency=aligned, permutation=permutation, diagnostics=diagnostics)
