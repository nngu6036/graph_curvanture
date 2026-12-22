"""Paired source policies, training marginals and incremental AF4 checks."""

import hashlib
import io
import json

import networkx as nx
import numpy as np
import pytest
import torch

from af4_flow.categorical import build_source, fit_priors
from af4_flow.curvature import SparseAF4, af4_matrix, af4_profile
from af4_flow.sources import _adjacency_bits, _connected, _repair_connectivity, _switch_batch


def _config(variant, weight=1.0, sparse=True):
    return {
        "categorical": {"variant": variant, "lambda_mix": weight},
        "source": {"iterations": 8, "batch_size": 5, "trace": True, "sparse_af4": sparse},
    }


def _fixture():
    e = nx.to_numpy_array(nx.circular_ladder_graph(7), dtype=np.int64)
    x = np.arange(len(e)) % 3
    d = e.sum(axis=1)
    e[x[:, None] != x] *= 2
    p = fit_priors([x], [e], 3, 3)
    return d, af4_profile(e > 0) + 0.25, p


def test_training_priors_smoothed_unordered_and_checkpoint_safe():
    # A--B--A--A has one edge of type 1 and two of type 2.
    x = np.array([0, 1, 0, 0])
    e = np.diag([2, 2, 1], 1)
    e = e + e.T
    p = fit_priors([x], [e], 3, 4)
    np.testing.assert_allclose(p["node_probs"][0], [0.75, 0.25, 0])
    np.testing.assert_allclose(p["node_probs"][1], [2.75 / 3, 0.25 / 3, 0])
    np.testing.assert_allclose(p["mixing"][:2], [1 / 3, 2 / 3])
    assert sum(p["mixing"][2:]) == 0
    np.testing.assert_allclose(p["edge_probs"][1], [1 / 9, 8 / 9, 0])
    np.testing.assert_allclose(p["edge_probs"][4], [1 / 3, 2 / 3, 0])
    assert p == fit_priors([x[::-1]], [e[::-1, ::-1]], 3, 4)
    assert p == fit_priors([x], [e], 3, 4, profiles=[af4_profile(e > 0)])
    with pytest.raises(ValueError, match="per edge"):
        fit_priors([x], [e], 3, 4, profiles=[np.zeros(2)])
    buf = io.BytesIO()
    torch.save(p, buf)
    buf.seek(0)
    assert torch.load(buf, weights_only=True) == p
    with pytest.raises(ValueError, match="vocabulary"):
        fit_priors([x], [e], 2, 2)


def test_unseen_degrees_and_no_legal_switch():
    p = fit_priors([np.zeros(3, dtype=int)], [np.ones((3, 3), dtype=int) - np.eye(3, dtype=int)], 2, 3)
    assert p["af4_scale_fallback"] and p["mix_scale_fallback"]
    x, e, diag = build_source([5, 1, 1, 1, 1, 1], np.zeros(5), p, _config("B2"), 7)
    assert diag["node_fallbacks"] == 6
    assert not x.any() and e.max() == 1
    assert diag["stop_reason"] == "no_proposal_found"
    assert diag["accepted"] == diag["valid"] == 0


@pytest.mark.parametrize(
    "graph",
    [
        nx.complete_graph(4),
        nx.cycle_graph(8),
        nx.complete_bipartite_graph(3, 3),
        nx.gnp_random_graph(18, 0.5, seed=91),
        nx.random_regular_graph(6, 70, seed=42),
    ],
)
def test_sparse_candidates_and_commit_match_dense_af4(graph):
    a = nx.to_numpy_array(graph, dtype=np.uint8)
    state = SparseAF4(a)
    rng = np.random.default_rng(8)
    for _ in range(4):
        np.testing.assert_array_equal(state.matrix(), af4_matrix(a))
        batch, _ = _switch_batch(a, rng, 5, 32)
        if not batch:
            break
        for candidate, switch in batch:
            scores = state.candidate(switch)
            truth = af4_matrix(candidate)
            assert scores == {
                (int(i), int(j)): truth[i, j] for i, j in zip(*np.nonzero(np.triu(candidate)))
            }
        np.testing.assert_array_equal(state.matrix(), af4_matrix(a))
        a, switch = batch[-1]
        state.accept(switch, scores)
        np.testing.assert_array_equal(state.matrix(), af4_matrix(a))


@pytest.mark.parametrize("variant", ["A1", "A2", "B1", "B2", "C1", "C2"])
def test_seeded_replay_reference_and_exact_degree(variant):
    d, target, p = _fixture()
    x, e, diag, hh = build_source(d, target, p, _config(variant), 4, return_hh=True)
    assert hashlib.sha256(hh.tobytes()).hexdigest() == diag["hh_adjacency_sha256"]
    assert diag["initial_error"] == np.mean((af4_profile(hh) - target) ** 2)
    replay = hh.copy()
    for step in diag["trajectory"]:
        if step["accepted"]:
            u, v, i, j = step["switch"]
            assert replay[u, v] and replay[i, j] and not replay[u, i] and not replay[v, j]
            replay[u, v] = replay[v, u] = replay[i, j] = replay[j, i] = 0
            replay[u, i] = replay[i, u] = replay[v, j] = replay[j, v] = 1
            np.testing.assert_array_equal(replay.sum(1), d)
            assert nx.is_connected(nx.from_numpy_array(replay))
    np.testing.assert_array_equal(replay, e > 0)
    xx, ee, reference = build_source(d, target, p, _config(variant, sparse=False), 4)
    np.testing.assert_array_equal(xx, x)
    np.testing.assert_array_equal(ee, e)
    assert diag["trajectory"] == reference["trajectory"]
    assert diag["final_score"] == reference["final_score"]
    assert diag["final_error"] == np.mean((af4_profile(e > 0) - target) ** 2)
    u, v = np.nonzero(np.triu(e, 1))
    f = np.bincount(3 * np.minimum(x[u], x[v]) + np.maximum(x[u], x[v]), minlength=9) / len(u)
    assert diag["final_mix_error"] == pytest.approx(np.sum((f - p["mixing"]) ** 2))
    assert np.array_equal(e, e.T) and not e.diagonal().any()
    assert set(np.unique(e)) <= {0, 1, 2}
    assert nx.is_connected(nx.from_numpy_array(e))
    np.testing.assert_array_equal((e > 0).sum(1), d)
    assert diag["attempted"] >= diag["valid"] >= diag["accepted"]
    json.dumps(diag, allow_nan=False)


def test_packed_connectivity_across_word_boundaries():
    a = nx.to_numpy_array(nx.path_graph(250), dtype=np.uint8)
    assert _connected(_adjacency_bits(a))
    for i in (0, 6, 63, 127, 192, 248):
        a[i, i + 1] = a[i + 1, i] = 0
        assert not _connected(_adjacency_bits(a))
        a[i, i + 1] = a[i + 1, i] = 1
    batch, _ = _switch_batch(a, np.random.default_rng(17), 8, 128)
    assert len(batch) == 8
    assert all(nx.is_connected(nx.from_numpy_array(candidate)) for candidate, _ in batch)


def test_hh_repair_matches_seeded_per_component_bridge_reference():
    g = nx.disjoint_union_all(
        [
            nx.barbell_graph(5, 2),
            nx.complete_graph(6),
            nx.cycle_graph(8),
            nx.path_graph(11),
            nx.star_graph(7),
        ]
    )
    a = nx.to_numpy_array(g, dtype=np.uint8)
    for seed in range(8):
        rng = np.random.default_rng(seed)
        p = rng.permutation(len(a))
        permuted = a[np.ix_(p, p)]
        reference = nx.from_numpy_array(permuted)
        replay = np.random.default_rng()
        replay.bit_generator.state = rng.bit_generator.state
        while not nx.is_connected(reference):
            parts = [set(c) for c in nx.connected_components(reference)]
            cyclic = []
            for part in parts:
                sub = reference.subgraph(part)
                bridges = {frozenset(e) for e in nx.bridges(sub)}
                eligible = [e for e in sub.edges if frozenset(e) not in bridges]
                if eligible:
                    cyclic.append((part, eligible))
            component, choices = cyclic[rng.integers(len(cyclic))]
            parts.remove(component)
            other = reference.subgraph(parts[rng.integers(len(parts))])
            u, v = choices[rng.integers(len(choices))]
            i, j = list(other.edges)[rng.integers(other.number_of_edges())]
            if rng.random() < 0.5:
                i, j = j, i
            reference.remove_edges_from([(u, v), (i, j)])
            reference.add_edges_from([(u, i), (v, j)])
        np.testing.assert_array_equal(
            _repair_connectivity(permuted, replay), nx.to_numpy_array(reference)
        )
        assert replay.bit_generator.state == rng.bit_generator.state


def test_constant_mixing_has_no_effect_and_is_reported():
    a = nx.to_numpy_array(nx.circular_ladder_graph(7), dtype=np.int64)
    p = fit_priors([np.zeros(len(a), dtype=int)], [a], 1, 2)
    f = af4_profile(a) + 0.3
    _, _, control = build_source(a.sum(1), f, p, _config("A1"), 9)
    _, _, mixed = build_source(a.sum(1), f, p, _config("B1"), 9)
    assert mixed["mix_constant"] and control["mix_constant"] is None
    assert control["trajectory"] == mixed["trajectory"]


def test_paired_randomness_and_control_independence():
    d, f, p = _fixture()
    x, e, base = build_source(d, f, p, _config("A1"), 47)
    assert base["af4_scored"] and not base["mix_scored"]
    for variant in ("A2", "B1", "B2"):
        y, g, diag = build_source(d, f, p, _config(variant, 0.0), 47)
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(e, g)
        assert diag["trajectory"] == base["trajectory"]
    for variant in ("C1", "C2"):
        y, g, diag = build_source(d, f, p, _config(variant), 47)
        xx, gg, changed = build_source(d, f + 1e4, p, _config(variant), 47)
        assert diag["hh_adjacency_sha256"] == base["hh_adjacency_sha256"]
        assert diag["trajectory"] == changed["trajectory"] and diag["af4_scored"] == 0
        np.testing.assert_array_equal(xx, x)
        np.testing.assert_array_equal(y, x)
        np.testing.assert_array_equal(gg, g)
        common = (e > 0) & (g > 0)
        np.testing.assert_array_equal(e[common], g[common])
        if variant == "C1":
            assert diag["accepted"] == 8 and diag["mix_scored"] == 0
            assert diag["final_score"] is None
        else:
            assert diag["mix_scored"] == diag["valid"]
