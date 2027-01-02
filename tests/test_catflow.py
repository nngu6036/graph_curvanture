"""CatFlow uses a flat checkout, a continuous ODE and the pipeline's graph sizes."""
from importlib import import_module
from itertools import islice
import os
import sys

import numpy as np
import pytest
import torch

from af4_flow import benchmarks, categorical_data
from scripts import graph_pipeline
from scripts.baselines.catflow import CatFlowAdapter, CatFlowWrapper
from scripts.baselines.wrapper import checkout, pyg_batch, upstream_imports
from scripts.collect_evaluations import collect
from scripts.study_worker import schedule


def test_flat_checkout_and_import_isolation(tmp_path, monkeypatch):
    repo = tmp_path / "VFM_CatFlow"
    (repo / "models").mkdir(parents=True)
    flow = repo / "flow_matching.py"
    model = repo / "models/transformer.py"
    flow.touch()
    model.touch()
    monkeypatch.setenv("CATFLOW", str(repo))

    def digest():
        return checkout(CatFlowWrapper.env, CatFlowWrapper.entry)[1]

    first = digest()
    flow.write_text("# new ODE", encoding="utf8")
    second = digest()
    assert first != second
    model.write_text("# new transformer", encoding="utf8")
    assert digest() != second

    # The upstream models directory lacks __init__.py. A regular package of the
    # same name on the search path must not take precedence over this checkout.
    other = tmp_path / "other"
    (other / "models").mkdir(parents=True)
    (other / "models/__init__.py").touch()
    monkeypatch.syspath_prepend(str(other))
    before = sys.path.copy()
    with upstream_imports(repo, CatFlowWrapper.packages):
        assert import_module("models.transformer").__file__ == str(model)
        assert import_module("flow_matching").__file__ == str(flow)
    assert sys.path == before
    assert "models.transformer" not in sys.modules and "flow_matching" not in sys.modules


def test_catflow_config_and_missing_checkout(tmp_path, monkeypatch):
    monkeypatch.delenv("CATFLOW", raising=False)
    with pytest.raises(ValueError, match="CATFLOW"):
        CatFlowWrapper("grid", 41, output=tmp_path).train()
    config = tmp_path / "catflow.yaml"
    for invalid in ("model: {hidden: 16, heads: 3}", "generation: {steps: 0}"):
        config.write_text(invalid, encoding="utf8")
        with pytest.raises(ValueError):
            CatFlowWrapper("grid", 41, config=config, output=tmp_path)


def check_upstream_loss(run, data):
    """Both implementations must see the same timestep and Gaussian noise."""
    from torch_geometric.loader import DataLoader

    rows = data.connected_splits["train"][:4]
    loader = DataLoader(
        pyg_batch(data, rows).to_data_list(), batch_size=len(rows), generator=torch.Generator()
    )
    repo, _ = checkout(run.env, run.entry)
    with upstream_imports(repo, run.packages + ("train",)), torch.no_grad():
        from train import train_graph_epoch

        adapter = CatFlowAdapter(data, run.settings, torch.device("cpu"))
        adapter.model.eval()
        torch.manual_seed(878)
        loss = adapter.loss(rows).item()
        torch.manual_seed(878)
        _, reference, _, _ = train_graph_epoch(
            train=False,
            model=adapter.model,
            loader=loader,
            optimizer=None,
            lr_scheduler=None,
            warmup_scheduler=None,
            device="cpu",
            max_nodes=max(len(data.nodes[i]) for i in rows),
            mu=8,
            sigma=0,
            ema=None,
            distribution="normal",
            tau_sched="constant",
            loss_function="kld",
            accelerator=None,
        )
        assert loss == pytest.approx(reference, abs=1.0e-6)


@pytest.mark.skipif(not os.environ.get("CATFLOW"), reason="Requires the CatFlow checkout")
@pytest.mark.parametrize("name", ["community", "sbm_50"])
def test_upstream_catflow_cpu(tmp_path, monkeypatch, name):
    # Both fixtures have nine training graphs, so both stages end on a singleton.
    options = {"reuse_archive": False}
    if name == "community":
        communities = benchmarks._communities
        monkeypatch.setattr(benchmarks, "_communities", lambda: islice(communities(), 15))
    else:
        options["dataset"] = dict(num_nodes=8, count=15, expected_degree=3)
    graph_pipeline.prepare_dataset(name, tmp_path, options)
    data = categorical_data.load_dataset(tmp_path / "data" / name / "targets.npz")
    config = tmp_path / "catflow.yaml"
    config.write_text(
        "model: {hidden: 16, layers: 1, heads: 2}\n"
        "training: {epochs: 1, batch_size: 2}\n"
        "generation: {count: 5, steps: 3}\n",
        encoding="utf8",
    )
    run = CatFlowWrapper(name, 41, config=config, output=tmp_path, device="cpu")
    check_upstream_loss(run, data)
    assert run.train().is_file()

    calls = []
    original = CatFlowAdapter.generate

    def counted(self, sizes):
        hook = self.model.register_forward_pre_hook(lambda *_: calls.append(len(sizes)))
        try:
            return original(self, sizes)
        finally:
            hook.remove()

    monkeypatch.setattr(CatFlowAdapter, "generate", counted)
    path = run.generate()
    assert run.generate() == path
    assert calls == [2] * 6 + [1] * 3
    degrees, ids = schedule(data, [], "test", 10041, 5)
    with np.load(path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["size_graph_indices"], ids)
        np.testing.assert_array_equal(saved["num_nodes"], list(map(len, degrees)))
        x, e = saved["nodes"], saved["edges"]
        assert len(x) == len(e) == 5
        assert 0 <= x.min() <= x.max() < len(data.node_vocab)
        assert 0 <= e.min() <= e.max() < len(data.edge_vocab)
        assert not e.diagonal(axis1=1, axis2=2).any()
        np.testing.assert_array_equal(e, e.transpose(0, 2, 1))

    monkeypatch.delenv("CATFLOW")
    assert run.evaluate() == path.with_name("metrics_test.json")
    (row,) = collect(tmp_path, name, "continuous", "CATFLOW")
    assert row["network_calls"] == 3
    assert row["generated.generated_count"] == 5
    assert row["generated.reference_count"] == len(data.connected_splits["test"])
