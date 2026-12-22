"""Independent numerical checks of fused transport and hard swap costs."""

from itertools import combinations
import json

import networkx as nx
import numpy as np
import pytest

from af4_flow import alignment
from af4_flow.categorical import align_pair
from af4_flow.curvature import af4_matrix


def _config(variant, gamma=1.0, **extra):
    return {
        "categorical": {"variant": variant},
        "alignment": {
            "gamma": gamma,
            "max_iterations": 10,
            "restarts": 1,
            "refinement_steps": 3,
            **extra,
        },
    }


def test_fgw_explicit_loss_and_gradient():
    a = nx.floyd_warshall_numpy(nx.path_graph(5))
    b = nx.floyd_warshall_numpy(nx.cycle_graph(5))
    p = np.full((5, 5), 1 / 25)
    c = 2.5 * (np.arange(5)[:, None] % 2 != np.arange(5)[None, :] % 3)
    gw = sum((a[i, k] - b[j, l]) ** 2 * p[i, j] * p[k, l] for i, j, k, l in np.ndindex(5, 5, 5, 5))
    objective = alignment._gw_objective
    assert objective(a, b, p, c) == pytest.approx(gw + (c * p).sum())
    direction = np.eye(5) / 5 - p
    eps = 1e-5
    grad = alignment._gw_gradient(a, b, p, c)
    numerical = (objective(a, b, p + eps * direction, c) - objective(a, b, p - eps * direction, c)) / (
        2 * eps
    )
    assert np.sum(grad * direction) == pytest.approx(numerical, abs=1e-8)


@pytest.mark.parametrize("gamma", [0.0, 1.3])
def test_all_swap_deltas_match_full_rescoring(gamma):
    rng = np.random.default_rng(5)
    for n in (5, 12, 25):
        a, b = [nx.to_numpy_array(nx.gnp_random_graph(n, 0.45, seed=i)) for i in (5, 8)]
        f, g = af4_matrix(a), af4_matrix(b)
        p = rng.permutation(n)
        c = gamma * rng.integers(0, 2, size=(n, n))
        deltas = alignment._hard_swap_deltas(a, b, f, g, p, 0.6, 1.1, c)

        def score(q):
            adj, curv, _ = alignment._hard_errors(a, b, f, g, q)
            return 0.6 * adj + 1.1 * curv + np.mean(c[np.arange(n), q])

        baseline = score(p)
        for i, j in combinations(range(n), 2):
            q = p.copy()
            q[i], q[j] = q[j], q[i]
            assert deltas[i, j] == pytest.approx(score(q) - baseline, abs=1e-9)


def test_category_weight_changes_rounding_and_zero_recovers_gw():
    # Complete graph admits every permutation and every four-cycle has chords.
    n = 6
    e = np.ones((n, n), dtype=np.int64) - np.eye(n, dtype=np.int64)
    x = np.arange(n)
    y = x[::-1].copy()
    gw = align_pair(x, e, y, e, _config("A1"), 18)
    zero = align_pair(x, e, y, e, _config("A2", 0.0), 18)
    assert gw[2]["permutation"] == zero[2]["permutation"]
    assert gw[2]["soft_objective"] == zero[2]["soft_objective"]
    fused, _, diag = align_pair(x, e, y, e, _config("B2", 7.0), 18)
    np.testing.assert_array_equal(fused, x)
    assert diag["category_mismatch_after"] == 0
    assert diag["soft_category_error"] == pytest.approx(0.0)
    assert diag["soft_objective"] == pytest.approx(0.0)


def test_one_permutation_multiple_degrees_mismatched_counts_and_cache():
    a = nx.to_numpy_array(nx.barbell_graph(5, 2), dtype=np.int64)
    n = len(a)
    x = np.arange(n) % 3
    order = np.random.default_rng(3).permutation(n)
    b = a[np.ix_(order, order)]
    y = x[order] % 2  # deliberately fewer target categories than source
    b[y[:, None] != y] *= 2
    cfg = _config("A2", 1.75)
    _, _, first = align_pair(x, a, y, b, cfg, 3)
    aligned, edges, diag = align_pair(x, a, y, b, cfg, 3)
    assert first["permutation"] == diag["permutation"] and diag["target_cache_hit"]
    assert diag["degree_support_violation"] == diag["degree_mismatch_count"] == 0
    assert max(diag["row_marginal_error"], diag["column_marginal_error"]) < 1e-10
    p = diag["permutation"]
    assert sorted(p) == list(range(n))
    np.testing.assert_array_equal(aligned, y[p])
    np.testing.assert_array_equal(edges, b[np.ix_(p, p)])
    np.testing.assert_array_equal(np.count_nonzero(edges, axis=1), a.sum(1))
    assert diag["category_mismatch_after"] == np.count_nonzero(aligned != x)
    assert diag["refinement_objective_after"] <= diag["refinement_objective_before"] + 1e-10
    assert diag["soft_objective"] <= diag["initial_soft_objective"] + 1e-10
    assert diag["soft_objective"] == pytest.approx(
        diag["soft_gw_objective"] + 1.75 * diag["soft_category_error"]
    )
    assert diag["hard_objective"] == pytest.approx(
        diag["hard_gw_objective"] + 1.75 * np.mean(aligned != x)
    )
    json.dumps(diag, allow_nan=False)
    # A smaller budget evicts the cached target without changing the solution.
    _, _, tiny = align_pair(x, a, y, b, _config("A2", 1.75, target_cache_mb=1e-5), 3)
    assert not tiny["target_cache_hit"] and tiny["permutation"] == p
    assert alignment._CACHE_BYTES <= int(1e-5 * 1024**2)
