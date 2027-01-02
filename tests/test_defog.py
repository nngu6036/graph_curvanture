"""Standalone external stages share the project splits, size schedule and scores."""
from itertools import islice
import json
import os

import numpy as np
import pytest
import torch
import yaml

from af4_flow import benchmarks, categorical_data
from af4_flow.config import file_hash
from scripts import graph_pipeline
from scripts.baselines.defog import DeFoGWrapper
from scripts.collect_evaluations import collect
from scripts.study_worker import schedule


@pytest.fixture
def settings(tmp_path):
    path = tmp_path / "defog.yaml"
    cfg = dict(
        model=dict(hidden=16, layers=1, heads=2),
        training=dict(epochs=1, batch_size=4),
        generation=dict(count=5, steps=3),
    )
    path.write_text(yaml.safe_dump(cfg), encoding="utf8")
    return dict(output=tmp_path, config=path, device="cpu")


@pytest.fixture
def adapter(tmp_path, monkeypatch):
    repo = tmp_path / "DeFoG"
    (repo / "src").mkdir(parents=True)
    (repo / "src/graph_discrete_flow_model.py").touch()
    monkeypatch.setenv("DEFOG", str(repo))
    monkeypatch.chdir(tmp_path)
    communities = benchmarks._communities
    monkeypatch.setattr(benchmarks, "_communities", lambda: islice(communities(), 20))
    seen = []

    class FakeAdapter:
        def __init__(self, data, settings, device):
            self.data = data
            self.model = torch.nn.Linear(1, 1, bias=False).to(device)
            torch.nn.init.zeros_(self.model.weight)
            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.1)

        def loss(self, indices):
            seen.extend(indices)
            return (self.model.weight - 1).square().mean()

        def generate(self, sizes):
            assert not self.model.training and self.model.weight.item() > 0
            draws = []
            for n in sizes:
                x = np.arange(n) % len(self.data.node_vocab)
                e = np.zeros((n, n), dtype=np.int64)
                e[0, 1] = e[1, 0] = len(self.data.edge_vocab) - 1
                draws.append((x, e))
            return draws

    monkeypatch.setattr("scripts.baselines.defog.DeFoGAdapter", FakeAdapter)
    return seen


def prepare_sbm(root):
    path = root / "prepare.yaml"
    path.write_text("dataset: {num_nodes: 8, count: 20, expected_degree: 3}", encoding="utf8")
    graph_pipeline.main(
        "prepare", "test", ["--dataset", "sbm_50", "--config", str(path), "--output", str(root)]
    )


@pytest.mark.parametrize("name", ["community", "sbm_50"])
def test_train_sample_and_replay(tmp_path, monkeypatch, settings, adapter, name):
    if name == "sbm_50":
        prepare_sbm(tmp_path)
    model = DeFoGWrapper(name, 41, **settings)
    checkpoint = model.train()
    assert checkpoint == tmp_path / f"models/{name}/DEFOG/seed41/discrete/epoch_1.pt"
    data = categorical_data.load_dataset(tmp_path / f"data/{name}/targets.npz")
    assert model.train() == checkpoint
    assert sorted(adapter) == sorted(data.connected_splits["train"])

    samples = DeFoGWrapper(name, 41, **settings).generate()
    assert model.generate() == samples
    assert samples.parent.parent == tmp_path / f"samples/{name}/DEFOG/seed41/discrete"
    assert samples.parent.name.startswith("test-") and samples.name == "samples.npz"
    degrees, ids = schedule(data, [], "test", 10041, 5)
    with np.load(samples, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["sample_ids"], np.arange(5))
        np.testing.assert_array_equal(saved["size_graph_indices"], ids)
        np.testing.assert_array_equal(saved["num_nodes"], list(map(len, degrees)))
        np.testing.assert_array_equal(saved["adjacency"], saved["edges"] != 0)
        assert saved["nodes"].max() == len(data.node_vocab) - 1
        assert saved["edges"].max() == len(data.edge_vocab) - 1

    monkeypatch.delenv("DEFOG")
    monkeypatch.setattr("scripts.baselines.defog.DeFoGAdapter", lambda *a, **k: pytest.fail())
    metrics = DeFoGWrapper(name, 41, **settings).evaluate()
    assert metrics == samples.with_name("metrics_test.json")
    (row,) = collect(tmp_path, name, "discrete", "DEFOG")
    assert row["generated.generated_count"] == 5
    assert row["generated.reference_count"] == len(data.connected_splits["test"])
    assert row["checkpoint_sha256"] == file_hash(checkpoint)
    assert row["samples_sha256"] == file_hash(samples)
    with samples.open("ab") as stream:
        stream.write(b"modified")
    with pytest.raises(ValueError):
        model.evaluate()


def test_generation_settings_and_checkpoint_guard(settings, adapter):
    model = DeFoGWrapper("community", 7, **settings)
    checkpoint = model.train()
    samples = model.generate()
    config = settings["config"]
    cfg = yaml.safe_load(config.read_text(encoding="utf8"))
    cfg["generation"]["seed"] = 123
    config.write_text(yaml.safe_dump(cfg), encoding="utf8")
    changed = DeFoGWrapper("community", 7, **settings)
    assert changed.generate() != samples
    validation = DeFoGWrapper("community", 7, split="val", **settings)
    assert validation.generate().parent.name.startswith("val-")
    metrics = json.loads(validation.evaluate().read_text(encoding="utf8"))
    assert metrics["generated"]["reference_count"] == metrics["connected_splits"]["val"]
    cfg["training"]["epochs"] = 2
    config.write_text(yaml.safe_dump(cfg), encoding="utf8")
    with pytest.raises(ValueError, match="Training settings"):
        DeFoGWrapper("community", 7, **settings).train()
    with checkpoint.open("ab") as stream:
        stream.write(b"modified")
    with pytest.raises(ValueError):
        changed.generate()


def test_missing_checkout(tmp_path, settings, monkeypatch):
    prepare_sbm(tmp_path)
    monkeypatch.delenv("DEFOG", raising=False)
    with pytest.raises((ValueError, FileNotFoundError, RuntimeError), match="DEFOG"):
        DeFoGWrapper("sbm_50", 7, **settings).train()


def test_pipeline_defaults_and_partial_overrides(settings):
    for name, epochs, batch, count in (("grid", 100, 8, 1024), ("qm9", 200, 64, 10000)):
        model = DeFoGWrapper(name)
        assert model.seed == 101
        assert model.settings["training"]["epochs"] == epochs
        assert model.settings["training"]["batch_size"] == batch
        assert model.settings["generation"]["count"] == count
        assert model.settings["generation"]["steps"] == 32
    assert DeFoGWrapper("qm9", **settings).settings["training"]["epochs"] == 1
    for invalid in (
        "training: {epoch: 5}",
        "model: {heads: 3}",
        "seed: invalid",
        "generation: {steps: 0}",
    ):
        settings["config"].write_text(invalid, encoding="utf8")
        with pytest.raises(ValueError):
            DeFoGWrapper("grid", **settings)


@pytest.mark.skipif(not os.environ.get("DEFOG"), reason="Requires the upstream DeFoG checkout")
def test_upstream_cpu(tmp_path, settings):
    prepare_sbm(tmp_path)
    model = DeFoGWrapper("sbm_50", 7, **settings)
    assert model.train().is_file()
    assert model.generate().is_file()
    scores = json.loads(model.evaluate().read_text(encoding="utf8"))
    assert scores["generated"]["generated_count"] == 5
