"""Flowette fits its source prior on the same connected split as the flow."""
from collections import Counter
from itertools import islice
import os
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest
import torch

from af4_flow import benchmarks, categorical_data
from af4_flow.data import split_indices
from scripts import graph_pipeline
from scripts.baselines.flowette import FlowetteAdapter, FlowetteWrapper, _prune
from scripts.baselines.flowette_priors import fit_prior, resolve_prior, sample_source
from scripts.baselines.wrapper import checkout, upstream_imports
from scripts.collect_evaluations import collect
from scripts.study_worker import schedule


def test_flowette_empirical_priors():
    # Only the four-cycle belongs to training. Its highest-degree node has
    # two incident edges, leaving two out of three possible residual edges.
    data = SimpleNamespace(
        metadata={"name": "mutag"},
        graphs=[nx.to_numpy_array(nx.complete_graph(6)), nx.to_numpy_array(nx.cycle_graph(4))],
        connected_splits={"train": np.array([1])},
    )
    rings = fit_prior(data, "auto", seed=41)
    assert rings["rings"] == {4: [{4: 1}]}
    assert rings["density"] == 4 / 6
    assert fit_prior(data, "hub", seed=41)["densities"] == [2 / 3]
    assert fit_prior(data, "sparse", seed=41)["mean_degree"] == 2
    assert resolve_prior("imdb_binary", "auto") == "hub"
    assert resolve_prior("proteins", "auto") == "sparse"
    assert resolve_prior("ego", "auto") == "ego"
    assert resolve_prior("grid", "rings") == "rings"


def test_flowette_valence_pruning_preserves_all_nodes():
    edges = np.array([[0, 2, 1], [2, 0, 0], [1, 0, 0]])
    _prune(edges, np.array([0.0, 1.0, 2.0]), np.array([2, 2, 1]))
    np.testing.assert_array_equal(edges, [[0, 0, 1], [0, 0, 0], [1, 0, 0]])


def test_flowette_config_and_missing_checkout(tmp_path, monkeypatch):
    monkeypatch.delenv("FLOWETTE", raising=False)
    with pytest.raises(ValueError, match="FLOWETTE"):
        FlowetteWrapper("grid", 41, output=tmp_path).train()
    config = tmp_path / "flowette.yaml"
    for invalid in (
        "model: {prior: unknown}",
        "model: {encoder_dim: 0}",
        "training: {encoder_epochs: -1}",
        "generation: {edge_budget: unknown}",
        "generation: {steps: 0}",
    ):
        config.write_text(invalid, encoding="utf8")
        with pytest.raises(ValueError):
            FlowetteWrapper("grid", 41, config=config, output=tmp_path)


@pytest.mark.skipif(not os.environ.get("FLOWETTE"), reason="Requires the Flowette checkout")
def test_flowette_source_sizes():
    repo, _ = checkout("FLOWETTE", FlowetteWrapper.entry)
    data = SimpleNamespace(
        metadata={"name": "mutag"},
        graphs=[nx.to_numpy_array(nx.cycle_graph(6))],
        connected_splits={"train": np.array([0])},
    )
    with upstream_imports(repo, FlowetteWrapper.packages):
        for mode, n in [("ego", 8), ("rings", 5), ("hub", 9), ("sparse", 15), ("sparse", 110)]:
            g = sample_source(fit_prior(data, mode, seed=41), n)
            assert g.num_nodes == n
            assert g.is_undirected() and not g.has_self_loops()
            graph = nx.empty_graph(n)
            graph.add_edges_from(g.edge_index.T.tolist())
            assert nx.is_connected(graph)


@pytest.mark.skipif(not os.environ.get("FLOWETTE"), reason="Requires the Flowette checkout")
@pytest.mark.parametrize("name", ["community", "sbm_50"])
def test_upstream_flowette_cpu(tmp_path, monkeypatch, name):
    options = {"reuse_archive": False}
    if name == "community":
        graphs = list(islice(benchmarks._communities(), 10))
        # Isolate a vertex in one training graph to exercise the connected filter.
        _, a = graphs[split_indices(len(graphs), 1234)["train"][0]]
        a[0, :] = a[:, 0] = 0
        monkeypatch.setattr(benchmarks, "_communities", lambda: iter(graphs))
    else:
        options["dataset"] = dict(num_nodes=8, count=10, expected_degree=3)
    graph_pipeline.prepare_dataset(name, tmp_path, options)
    data = categorical_data.load_dataset(tmp_path / "data" / name / "targets.npz")
    config = tmp_path / "flowette.yaml"
    generation = "generation: {count: 3, steps: 2, edge_budget: median}\n"
    config.write_text(
        "model: {hidden: 8, layers: 1, encoder_hidden: 8, encoder_dim: 4, "
        "encoder_layers: 1, prior: auto, prior_limit: 10}\n"
        "training: {epochs: 1, batch_size: 2, encoder_epochs: 1, encoder_limit: 4}\n" + generation,
        encoding="utf8",
    )
    settings = dict(config=config, output=tmp_path, device="cpu")
    run = FlowetteWrapper(name, 41, **settings)
    if name == "community":
        with monkeypatch.context() as m:

            def interrupt(self, indices):
                raise InterruptedError()

            m.setattr(FlowetteAdapter, "loss", interrupt)
            with pytest.raises(InterruptedError):
                run.train()
        progress = torch.load(run.model_dir / "progress.pt", weights_only=True)
        assert progress["epoch"] == 0
        monkeypatch.setattr(FlowetteAdapter, "prepare_training", lambda self: pytest.fail("refit"))
    checkpoint = run.train()
    assert checkpoint == tmp_path / f"models/{name}/FLOWETTE/seed41/continuous/epoch_1.pt"
    assert run.train() == checkpoint
    prior = torch.load(checkpoint, map_location="cpu", weights_only=True)["_extra_state"]
    train = data.connected_splits["train"]
    assert prior["topology"]["mode"] == "sbm"
    assert prior["topology"]["fit_count"] == len(train)
    expected = Counter((len(a), int(a.sum()) // 2) for a in (data.graphs[i] for i in train))
    assert Counter((n, m) for n, counts in prior["edge_counts"].items() for m in counts) == expected

    # A separate generation invocation should recover the fitted model from disk.
    config.write_text(generation, encoding="utf8")
    sampler = FlowetteWrapper(name, 41, **settings)
    path = sampler.generate()
    assert sampler.generate() == path
    degrees, ids = schedule(data, [], "test", 10041, 3)
    with np.load(path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["size_graph_indices"], ids)
        np.testing.assert_array_equal(saved["num_nodes"], list(map(len, degrees)))
        x, e = saved["nodes"], saved["edges"]
        assert len(x) == len(e) == 3
        assert 0 <= x.min() <= x.max() < len(data.node_vocab)
        assert 0 <= e.min() <= e.max() < len(data.edge_vocab)
        assert not e.diagonal(axis1=1, axis2=2).any()
        np.testing.assert_array_equal(e, e.transpose(0, 2, 1))

    monkeypatch.delenv("FLOWETTE")
    assert FlowetteWrapper(name, 41, **settings).evaluate() == path.with_name("metrics_test.json")
    (row,) = collect(tmp_path, name, "continuous", "FLOWETTE")
    assert row["network_calls"] == 2
    assert row["generated.generated_count"] == 3
    assert row["generated.reference_count"] == len(data.connected_splits["test"])
