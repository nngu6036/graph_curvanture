"""Behavioral checks for model symmetry, integration, and reproducible inputs."""
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pytest
import torch

from af4_flow.config import load_config
from af4_flow.curvature import af4_profile
from af4_flow.data import load_dataset, prepare_dataset, save_dataset, split_indices
from af4_flow.models import ProfilePredictor, VelocityNetwork, integrate, linear_bridge


def _adjacency(graph):
    return nx.to_numpy_array(graph, dtype=np.uint8)


def _graphs():
    return [_adjacency(nx.path_graph(3)), _adjacency(nx.cycle_graph(4)), _adjacency(nx.path_graph(5))]


def _config(destination: Path):
    return {"dataset": {"name": "unit", "path": str(destination), "split_seed": 17}}


def _save_input_npz(path: Path, graphs, splits=None):
    largest = max(map(len, graphs))
    padded = np.zeros((len(graphs), largest, largest), dtype=np.uint8)
    for i, graph in enumerate(graphs):
        padded[i, :len(graph), :len(graph)] = graph
    payload = {"adjacency": padded, "num_nodes": [len(g) for g in graphs], "source": "legacy_numeric_fixture"}
    if splits is not None:
        payload.update({f"{k}_indices": v for k, v in splits.items()})
    np.savez_compressed(path, **payload)


def test_profile_uses_only_degree_multiset_and_variable_edge_count():
    torch.manual_seed(3)
    model = ProfilePredictor(hidden=8)
    for degrees in [torch.tensor([1., 2., 2., 1.]), torch.tensor([3., 3., 3., 3.])]:
        profile = model(degrees)
        permuted = model(degrees[torch.tensor([2, 0, 3, 1])])
        assert profile.shape == (int(degrees.sum())//2,)
        torch.testing.assert_close(profile, permuted, rtol=0, atol=0)
        assert bool(torch.all(profile[1:] >= profile[:-1]))
        assert bool(torch.isfinite(profile).all())
        profile.square().mean().backward()
    gradients = [p.grad for p in model.parameters()]
    assert all(g is not None and bool(torch.isfinite(g).all()) for g in gradients)
    assert any(bool(g.abs().sum() > 0) for g in gradients)


def test_velocity_is_equivariant_symmetric_hollow_and_trainable():
    torch.manual_seed(4)
    model = VelocityNetwork(hidden=8, layers=2)
    a = torch.tensor(_adjacency(nx.path_graph(5)), dtype=torch.float32)*.7
    degrees, order = torch.tensor([1., 2., 2., 2., 1.]), torch.tensor([3, 0, 4, 1, 2])
    velocity = model(a, .3, degrees)
    permuted = model(a[order][:, order], .3, degrees[order])
    torch.testing.assert_close(permuted, velocity[order][:, order], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(velocity, velocity.T, rtol=0, atol=0)
    torch.testing.assert_close(velocity.diag(), torch.zeros(5), rtol=0, atol=0)
    assert bool(torch.isfinite(velocity).all())
    velocity.square().mean().backward()
    assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters())


def test_linear_bridge_preserves_weighted_degrees_for_distinct_endpoints():
    a0 = torch.tensor(_adjacency(nx.cycle_graph(6)), dtype=torch.float32)
    order = torch.tensor([0, 2, 1, 3, 5, 4])
    a1 = a0[order][:, order]
    assert not torch.equal(a0, a1)
    for time in [0., .23, .8, 1.]:
        bridge, velocity = linear_bridge(a0, a1, time)
        torch.testing.assert_close(bridge.sum(-1), a0.sum(-1))
        torch.testing.assert_close(velocity.sum(-1), torch.zeros(6))


@pytest.mark.parametrize("method", ["euler", "heun"])
def test_zero_velocity_integration_preserves_source_without_mutating_it(method):
    class ZeroVelocity(torch.nn.Module):
        def forward(self, a, t, degrees):
            return torch.zeros_like(a)

    source = torch.tensor(_adjacency(nx.path_graph(4)), dtype=torch.float32)
    original = source.clone()
    result = integrate(ZeroVelocity(), source, source.sum(-1), steps=5, method=method)
    torch.testing.assert_close(result, original, rtol=0, atol=0)
    torch.testing.assert_close(source, original, rtol=0, atol=0)


def test_graph_splits_are_seeded_disjoint_and_cover_every_graph():
    first, repeated, changed = split_indices(100, 17), split_indices(100, 17), split_indices(100, 18)
    assert [len(first[k]) for k in ["train", "val", "test"]] == [64, 16, 20]
    for key in first:
        np.testing.assert_array_equal(first[key], repeated[key])
    assert not np.array_equal(first["train"], changed["train"])
    np.testing.assert_array_equal(np.sort(np.concatenate(list(first.values()))), np.arange(100))


def test_numeric_dataset_roundtrip_keeps_graphs_profiles_splits_and_metadata(tmp_path):
    graphs, splits, path = _graphs(), split_indices(3, 17), tmp_path/"dataset.npz"
    metadata = {"source": "small_hand_built_graphs", "nested": {"seed": 17}}
    save_dataset(path, graphs, splits, metadata)
    loaded = load_dataset(path)
    for original, restored, profile in zip(graphs, loaded.graphs, loaded.profiles):
        np.testing.assert_array_equal(restored, original)
        np.testing.assert_array_equal(profile, af4_profile(original))
    for key, indices in splits.items():
        np.testing.assert_array_equal(loaded.splits[key], indices)
    assert loaded.metadata == metadata
    with np.load(path, allow_pickle=False) as numeric:
        assert all(numeric[k].dtype.kind != "O" for k in numeric.files)


@pytest.mark.parametrize("bad_graph", [
    [[1, 1], [1, 0]], [[0, 1], [0, 0]], [[0, .5], [.5, 0]], [[0, 0], [0, 0]],
])
def test_input_preparation_rejects_invalid_graphs_without_silent_repair(tmp_path, bad_graph):
    source, destination = tmp_path/"input.json", tmp_path/"prepared.npz"
    source.write_text(json.dumps([bad_graph]*3), encoding="utf-8")
    with pytest.raises(ValueError):
        prepare_dataset(_config(destination), input_path=str(source))
    assert not destination.exists()


def test_prepare_refuses_to_overwrite_an_existing_artifact(tmp_path):
    destination = tmp_path/"prepared.npz"
    original = b"existing run data must remain unchanged"
    destination.write_bytes(original)
    with pytest.raises(FileExistsError):
        prepare_dataset(_config(destination))
    assert destination.read_bytes() == original


def test_imported_legacy_numeric_npz_keeps_original_split_indices(tmp_path):
    source, destination = tmp_path/"legacy.npz", tmp_path/"prepared.npz"
    splits = {"train": np.array([2]), "val": np.array([0]), "test": np.array([1])}
    _save_input_npz(source, _graphs(), splits)
    prepare_dataset(_config(destination), input_path=str(source))
    loaded = load_dataset(destination)
    for key in splits:
        np.testing.assert_array_equal(loaded.splits[key], splits[key])
    assert loaded.metadata["split_origin"] == "input"
    assert loaded.metadata["upstream_source"] == "legacy_numeric_fixture"


def test_input_npz_without_splits_records_seeded_split_provenance(tmp_path):
    source, destination = tmp_path/"unpartitioned.npz", tmp_path/"prepared.npz"
    _save_input_npz(source, _graphs())
    prepare_dataset(_config(destination), input_path=str(source))
    loaded = load_dataset(destination)
    assert loaded.metadata["split_origin"] == "seeded_64_16_20"
    expected = split_indices(3, 17)
    for key in expected:
        np.testing.assert_array_equal(loaded.splits[key], expected[key])


def test_input_npz_with_partial_split_metadata_is_rejected(tmp_path):
    source, destination = tmp_path/"partial.npz", tmp_path/"prepared.npz"
    _save_input_npz(source, _graphs(), {"train": np.array([0])})
    with pytest.raises(ValueError):
        prepare_dataset(_config(destination), input_path=str(source))
    assert not destination.exists()


def test_input_npz_with_mismatched_graph_and_size_counts_is_rejected(tmp_path):
    source, destination = tmp_path/"truncated.npz", tmp_path/"prepared.npz"
    _save_input_npz(source, [_adjacency(nx.path_graph(4))]*4)
    with np.load(source, allow_pickle=False) as numeric:
        payload = {k: numeric[k].copy() for k in numeric.files}
    payload["num_nodes"] = payload["num_nodes"][:-1]
    np.savez_compressed(source, **payload)
    with pytest.raises(ValueError):
        prepare_dataset(_config(destination), input_path=str(source))
    assert not destination.exists()


def test_loading_rejects_a_corrupted_stored_af4_profile(tmp_path):
    path = tmp_path/"dataset.npz"
    save_dataset(path, _graphs(), split_indices(3, 17), {})
    with np.load(path, allow_pickle=False) as dataset:
        payload = {k: dataset[k].copy() for k in dataset.files}
    payload["profiles"][0, 0] += 1
    np.savez_compressed(path, **payload)
    with pytest.raises(ValueError, match="AF4"):
        load_dataset(path)


def test_config_extends_is_relative_and_deep_merge_preserves_siblings(tmp_path):
    (tmp_path/"base.yaml").write_text("model:\n  hidden: 8\n  layers: 2\ntrain:\n  seed: 17\n  epochs: 3\n", encoding="utf-8")
    nested = tmp_path/"experiment"
    nested.mkdir()
    (nested/"override.yaml").write_text("extends: ../base.yaml\nmodel:\n  hidden: 16\ntrain:\n  epochs: 5\n", encoding="utf-8")
    config = load_config(nested/"override.yaml")
    assert config == {"model": {"hidden": 16, "layers": 2}, "train": {"seed": 17, "epochs": 5}}
    assert "extends" not in config


def test_configuration_inheritance_cycles_fail_explicitly(tmp_path):
    (tmp_path/"one.yaml").write_text("extends: two.yaml\na: 1\n", encoding="utf-8")
    (tmp_path/"two.yaml").write_text("extends: one.yaml\nb: 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cycle"):
        load_config(tmp_path/"one.yaml")
