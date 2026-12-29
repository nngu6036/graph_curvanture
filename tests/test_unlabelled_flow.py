"""Binary flow, paired guidance ablations and size-conditioned generation."""

import csv
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pytest
import torch

from af4_flow.alignment import _hard_swap_deltas
from af4_flow.benchmarks import prepare_benchmark
from af4_flow.categorical import BINARY_POLICIES, build_source, fit_priors, profile_kind
from af4_flow.categorical_data import load_dataset
from af4_flow.config import load_config
from af4_flow.curvature import curvature_profile, edge_terms
from af4_flow.pipeline import diagnose, generate, train
from af4_flow.sources import degree_preserving_proposals

ROOT = Path(__file__).resolve().parents[1]


def test_profiles_include_each_edge_once_and_keep_multiplicity():
    # K4 has two triangles and two chorded squares through each edge.
    graph = nx.to_numpy_array(nx.complete_graph(4), dtype=np.uint8)
    f, t, q = edge_terms(graph)
    for scores, expected in ((f, -2), (t, 2), (q, 2)):
        np.testing.assert_array_equal(scores, [expected] * 6)
    for kind, value in (("CF", -2), ("C3", 4), ("C4", 8)):
        np.testing.assert_array_equal(curvature_profile(graph, kind), [value] * 6)
    with pytest.raises(ValueError, match="profile"):
        curvature_profile(graph, "other")


def test_binary_refinement_swap_deltas_use_only_adjacency():
    a = nx.to_numpy_array(nx.barbell_graph(4, 1))
    b = nx.to_numpy_array(nx.cycle_graph(len(a)))
    p = np.random.default_rng(11).permutation(len(a))
    deltas = _hard_swap_deltas(a, b, None, None, p, 1.0, 0.0)

    def cost(perm):
        return ((a - b[np.ix_(perm, perm)]) ** 2).sum()

    for i, j in zip(*np.triu_indices(len(a), 1)):
        swapped = p.copy()
        swapped[i], swapped[j] = swapped[j], swapped[i]
        assert deltas[i, j] == cost(swapped) - cost(p)


def test_guided_policies_rank_the_same_first_batch_by_their_own_profile():
    a = nx.to_numpy_array(nx.barbell_graph(5, 3), dtype=np.uint8)
    d = a.sum(1)
    hh = None
    for variant in BINARY_POLICIES:
        kind = profile_kind(variant)
        priors = fit_priors([np.zeros(len(d), dtype=int)], [a], 1, 2, kind=kind)
        cfg = dict(
            categorical=dict(variant=variant),
            source=dict(iterations=1, batch_size=8, proposal_attempts=256, trace=True),
        )
        prediction = curvature_profile(a, kind) + 0.3
        _, edges, info, initial = build_source(d, prediction, priors, cfg, 7, return_hh=True)
        np.testing.assert_array_equal(edges.sum(1), d)
        if variant == "HH":
            hh = initial
            np.testing.assert_array_equal(edges, hh)
            assert info["attempted"] == 0
            continue
        np.testing.assert_array_equal(initial, hh)
        if variant == "random":
            assert info["accepted"] == 1 and info["profile_scored"] == 0
            continue
        rng = np.random.default_rng(np.random.SeedSequence(7).spawn(5)[2])
        batch, _ = degree_preserving_proposals(hh, rng, batch_size=8, proposal_attempts=256)
        best = min(np.mean((curvature_profile(g, kind) - prediction) ** 2) for g in batch)
        variance = np.var(curvature_profile(a, kind))
        assert info["profile_scale"] == pytest.approx(variance)
        assert info["trajectory"][0]["candidate_score"] == pytest.approx(best / variance)


def test_binary_training_sampling_and_profile_isolation(tmp_path):
    path = prepare_benchmark("community", tmp_path)
    data = load_dataset(path)
    cfg = load_config(ROOT / "configs/paper/unlabelled.yaml")
    cfg["dataset"].update(name="community", path=str(path))
    cfg["model"].update(hidden=8, layers=1)
    cfg["training"].update(device="cpu", epochs=1)
    cfg["categorical"].update(train_limit=8, val_limit=2, profile_epochs=1)
    cfg["source"].update(iterations=1, batch_size=2)
    cfg["generation"].update(count=4, steps=2)
    cfg["alignment"].update(beta=5, gamma=5, max_iterations=2)
    predictors, starts = {}, []
    for variant in BINARY_POLICIES:
        kind = profile_kind(variant)
        cfg["categorical"].update(variant=variant, predictor_cache=str(tmp_path / f"{kind}.pt"))
        run = tmp_path / variant
        checkpoint = train(cfg, run)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert state["config"]["alignment"]["beta"] == state["config"]["alignment"]["gamma"] == 0
        assert not any(k.startswith("node_head") for k in state["model_state"])
        train_ids = state["degree_bank_graph_indices"].tolist()
        assert set(train_ids) <= set(data.connected_splits["train"])
        expected = np.concatenate([curvature_profile(data.graphs[i], kind) for i in train_ids])
        assert state["priors"]["profile_scale"] == pytest.approx(expected.var())
        predictor = json.loads((run / "manifest.json").read_text())["predictor_sha256"]
        assert predictors.setdefault(kind, predictor) == predictor
        with (run / "history.csv").open() as log:
            row = next(csv.DictReader(log))
            assert float(row["node_loss"]) == 0
            assert float(row["train_flow_loss"]) == float(row["pair_loss"]) > 0
        samples = generate(checkpoint, run / "draws", device_name="cpu")
        with np.load(samples) as saved:
            starts.append(saved["hh_adjacency"])
            np.testing.assert_array_equal(saved["degrees"], saved["source_edges"].sum(2))
            np.testing.assert_array_equal(saved["edges"], saved["adjacency"])
            assert not saved["nodes"].any()
            assert not saved["edges"].diagonal(axis1=1, axis2=2).any()
    assert len(set(predictors.values())) == 3
    for initial in starts[1:]:
        np.testing.assert_array_equal(initial, starts[0])
    diagnostic = diagnose(tmp_path / "CF/best.pt", path, tmp_path / "cf.json", device_name="cpu")
    report = json.loads(diagnostic.read_text())
    assert report["flow_loss"] == report["pair_loss"]
    sizes = sorted({len(data.nodes[i]) for i in train_ids}) * 2
    saved_path = generate(checkpoint, run / "sizes", overrides={"sizes": sizes}, device_name="cpu")
    recorded = json.loads((saved_path.parent / "manifest.json").read_text())["generation"]
    assert recorded["sizes"] == sizes and recorded["count"] == len(sizes)
    with np.load(saved_path) as saved:
        np.testing.assert_array_equal(saved["num_nodes"], sizes)
        for i, n in zip(saved["degree_graph_indices"], sizes):
            assert i in train_ids and len(data.nodes[i]) == n
    with pytest.raises(ValueError, match="training bank"):
        generate(checkpoint, run / "bad", overrides={"sizes": [250]}, device_name="cpu")
    cfg["categorical"]["predictor_cache"] = str(tmp_path / "CF.pt")
    with pytest.raises(ValueError, match="cache"):
        train(cfg, tmp_path / "wrong_profile")
