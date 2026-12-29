"""A single dataset and model can run without a study manifest or baselines."""
import json

import networkx as nx
import numpy as np
import pytest
import torch
import yaml

from af4_flow import categorical, categorical_data as data
from af4_flow.config import file_hash
from af4_flow.curvature import curvature_profile
from af4_flow.models import ProfilePredictor
from scripts import graph_pipeline as pipeline


def command(root, stage, settings=None, *, name="community", seed=101, flow=None):
    args = ["--dataset", name, "--output", str(root)]
    if stage != "prepare":
        args.extend(["--device", "cpu"])
        if seed is not None:
            args.extend(["--seed", str(seed)])
    if settings is not None:
        path = root / (stage + ".yaml")
        path.write_text(yaml.safe_dump(settings), encoding="utf8")
        args.extend(["--config", str(path)])
    if flow is not None:
        args.extend(["--flow", flow])
    pipeline.main(stage, "test", args)


def prepare(root):
    records = []
    graphs = [
        nx.complete_graph(4),
        nx.barbell_graph(3, 1),
        nx.cycle_graph(6),
        nx.path_graph(5),
        nx.wheel_graph(6),
        nx.path_graph(7),
    ]
    for i, g in enumerate(graphs):
        edges = sorted((min(u, v), max(u, v), 1) for u, v in g.edges())
        records.append((i, np.zeros(len(g), dtype=np.int32), np.array(edges, dtype=np.int32), True))
    splits = dict(train=np.array([2, 0, 1]), val=np.array([3]), test=np.array([4, 5]))
    arrays = data._pack(
        records,
        splits,
        ["node"],
        ["none", "edge"],
        dict(name="community", molecular=False, split_seed=1234),
        None,
    )
    original = root / "input.npz"
    np.savez(original, **arrays, content_sha256=data._integrity(arrays))
    command(root, "prepare", dict(archive=str(original)))
    copied = root / "data/community/targets.npz"
    assert file_hash(copied) == file_hash(original)
    return data.load_dataset(copied)


def construction(policy="C4"):
    return dict(
        policy=policy, profile=dict(hidden=11, epochs=1), source=dict(iterations=2, batch_size=2)
    )


@pytest.mark.parametrize("policy", ["HH", "random", "CF", "C3", "C4"])
def test_training_source_uses_exact_target_profile(tmp_path, monkeypatch, policy):
    targets = prepare(tmp_path)
    guides = []
    original = categorical.build_source

    def capture(degrees, guide, *args, **kwargs):
        guides.append((degrees.copy(), guide.copy()))
        return original(degrees, guide, *args, **kwargs)

    monkeypatch.setattr(categorical, "build_source", capture)
    command(tmp_path, "sources", construction(policy), seed=None)
    folder = tmp_path / "data/community/sources" / policy / "seed101"
    assert (tmp_path / "models/community" / policy / "seed101/curvature_mlp.pt").is_file()
    assert len(guides) == 3
    with np.load(folder / "epoch_1.npz", allow_pickle=False) as bank:
        np.testing.assert_array_equal(bank["ids"], targets.connected_splits["train"])
        for (degrees, profile), i in zip(guides, bank["ids"]):
            np.testing.assert_array_equal(degrees, targets.graphs[i].sum(1))
            np.testing.assert_array_equal(
                profile, curvature_profile(targets.graphs[i], categorical.profile_kind(policy))
            )
        diagnostics = json.loads(str(bank["audits"]))
        assert all(row["profile_origin"] == "target" for row in diagnostics.values())
        if policy in ("HH", "random"):
            assert not any(row["profile_scored"] for row in diagnostics.values())


@pytest.mark.parametrize("use_cli", [False, True], ids=["yaml", "cli-overrides-yaml"])
def test_shared_estimator_two_flows_and_generation_guards(tmp_path, monkeypatch, use_cli):
    targets = prepare(tmp_path)
    command(tmp_path, "sources", construction(), seed=41)
    model = tmp_path / "models/community/C4/seed41"
    predictor = model / "curvature_mlp.pt"
    sha = file_hash(predictor)
    weights = torch.load(predictor, map_location="cpu", weights_only=True)["weights"]
    mlp = ProfilePredictor(11).eval()
    mlp.load_state_dict(weights)
    hashes = []
    for flow in ("continuous", "discrete"):
        cli_flow = flow if use_cli else None
        yaml_flow = ("discrete" if flow == "continuous" else "continuous") if use_cli else flow
        settings = dict(
            flow=yaml_flow, training=dict(epochs=2, batch_size=2), model=dict(hidden=8, layers=1)
        )
        with monkeypatch.context() as mp:
            mp.setattr(
                categorical, "build_source", lambda *a, **k: pytest.fail("Must load saved source")
            )
            command(tmp_path, "train", settings, seed=41, flow=cli_flow)
        dest = model / flow
        assert (
            json.loads((dest / "training_pairs.jsonl").read_text().splitlines()[0])["alignment"][
                "transport"
            ]
            == "GW"
        )
        checkpoint = torch.load(dest / "best.pt", map_location="cpu", weights_only=True)
        if flow == "continuous":
            with pytest.raises(SystemExit):
                command(tmp_path, "evaluate", dict(flow="discrete"), seed=41)
        for k in weights:
            torch.testing.assert_close(checkpoint["profile_state"][k], weights[k], rtol=0, atol=0)
        hashes.append(json.loads((dest / "manifest.json").read_text())["pair_sha256"])
        gen = dict(flow=yaml_flow, generation=dict(count=4, steps=3))
        with monkeypatch.context() as mp:
            mp.setattr(pipeline, "_fit", lambda *a, **k: pytest.fail("Unexpected model training"))
            command(tmp_path, "evaluate", gen, seed=41, flow=cli_flow)
            command(tmp_path, "evaluate", gen, seed=41, flow=cli_flow)
        samples = next((tmp_path / "samples/community/C4/seed41" / flow).glob("*/samples.npz"))
        gen_info = json.loads((samples.parent / "manifest.json").read_text())["generation"]
        old_method = "euler" if flow == "continuous" else "categorical"
        legacy = pipeline.hash_json(dict(count=4, steps=3, method=old_method))[:12]
        if flow == "continuous":
            assert gen_info["edge_projection"] == "binary_simplex_v1"
            assert samples.parent.name != f"test-{legacy}"
        else:
            assert "edge_projection" not in gen_info
            assert samples.parent.name == f"test-{legacy}"
        metrics = json.loads((samples.parent / "metrics_test.json").read_text())
        assert metrics["checkpoint_sha256"] == file_hash(dest / "best.pt")
        assert sha == metrics["predictor_file_sha256"] == file_hash(predictor)
        assert metrics["generated"]["generated_count"] == 4
        assert metrics["generated"]["reference_count"] == 2
        assert metrics["network_calls"] == 3 and metrics["flow"] == flow
        with np.load(samples, allow_pickle=False) as z, torch.no_grad():
            assert set(z["degree_graph_indices"]).issubset(set(targets.connected_splits["train"]))
            for i, n in enumerate(z["num_nodes"]):
                d = torch.tensor(z["degrees"][i, :n], dtype=torch.float32)
                pred = mlp(d).numpy()
                np.testing.assert_array_equal(pred, z["predicted_profiles"][i, : len(pred)])
    assert hashes[0] == hashes[1]
    for seed, policy in ((7, "C4"), (41, "C3")):
        with pytest.raises(SystemExit):
            command(tmp_path, "evaluate", dict(policy=policy), seed=seed)
    with (model / "continuous/best.pt").open("ab") as file:
        file.write(b"tampered")
    with pytest.raises(SystemExit):
        command(tmp_path, "evaluate", dict(flow="continuous"), seed=41)
    with predictor.open("ab") as file:
        file.write(b"tampered")
    with pytest.raises(SystemExit):
        command(tmp_path, "evaluate", gen, seed=41, flow=cli_flow)
    with pytest.raises(SystemExit):
        command(tmp_path, "train", settings, seed=41, flow=cli_flow)


def test_nonfinite_continuous_checkpoint_and_draw_diagnostics(tmp_path, monkeypatch):
    prepare(tmp_path)
    command(tmp_path, "sources", construction())
    settings = dict(training=dict(epochs=1), model=dict(hidden=8, layers=1))
    command(tmp_path, "train", settings, flow="continuous")
    path = tmp_path / "models/community/C4/seed101/continuous/best.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    state["model_state"]["embed.0.weight"][0, 0] = torch.nan
    with pytest.raises(FloatingPointError, match="Nonfinite checkpoint tensor model_state.embed"):
        pipeline.cp._restore(state, "cpu")

    def broken_forward(self, state, t, degrees):
        return state[0], torch.full_like(state[1], float("inf"))

    monkeypatch.setattr(pipeline.cp.GraphFlow, "forward", broken_forward)
    message = r"euler step 1/3 .*community C4 continuous/euler seed=101 .*sample=0 .*index=\d+ n=\d+"
    with pytest.raises(FloatingPointError, match=message):
        command(tmp_path, "evaluate", dict(generation=dict(count=2, steps=3)), flow="continuous")
    assert not list((tmp_path / "samples").rglob("samples.npz"))


def test_dataset_config_and_attributed_pipeline(tmp_path):
    name = "sbm_50"
    settings = dict(dataset=dict(num_nodes=8, count=25, expected_degree=3))
    command(tmp_path, "prepare", settings, name=name)
    targets = data.load_dataset(tmp_path / "data" / name / "targets.npz")
    assert len(targets.nodes) == 25 and len(targets.nodes[0]) == 8
    command(tmp_path, "sources", construction(), name=name)
    command(
        tmp_path, "train", dict(training=dict(epochs=1), model=dict(hidden=8, layers=1)), name=name
    )
    command(tmp_path, "evaluate", dict(generation=dict(count=3, steps=2)), name=name)
    report = next((tmp_path / "samples" / name / "B2/seed101/discrete").glob("*/metrics_test.json"))
    assert json.loads(report.read_text())["generated"]["generated_count"] == 3
    with pytest.raises(SystemExit):
        command(tmp_path, "prepare", dict(dataset=dict(count=40)), name=name)
