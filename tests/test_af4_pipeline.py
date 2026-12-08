"""Tiny CPU integration checks for split isolation and target-free sampling."""
import csv
import json
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import networkx as nx
import numpy as np
import pytest
import torch

from af4_flow.config import file_hash, load_config
from af4_flow.data import load_dataset, prepare_dataset, save_dataset
from af4_flow.pipeline import diagnose, evaluate, generate, train


@pytest.fixture(scope="module")
def trained_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("af4_pipeline")
    config = load_config(Path(__file__).resolve().parents[1]/"configs"/"smoke.yaml")
    config["dataset"].update(path=str(root/"data.npz"), count=8, min_nodes=6, max_nodes=6)
    config["model"].update(hidden=8, layers=1)
    config["source"].update(iterations=1, batch_size=2, proposal_attempts=32)
    config["alignment"].update(kind="degree_gw", max_iterations=2, restarts=0)
    config["training"].update(epochs=2, batch_size=2, validation_times=1, device="cpu")
    config["generation"].update(count=3, steps=2, method="euler", seed=23)
    dataset = prepare_dataset(config)
    checkpoint = train(config, root/"train")
    return {"root": root, "config": config, "dataset": dataset, "checkpoint": checkpoint,
            "data": load_dataset(dataset)}


@pytest.fixture(scope="module")
def generated_run(trained_run):
    dataset = trained_run["dataset"]
    original_bytes = dataset.read_bytes()
    dataset.unlink()
    try:
        assert not dataset.exists()
        with patch("af4_flow.pipeline.load_dataset", side_effect=AssertionError("generation read a target dataset")), \
             patch("af4_flow.pipeline.align_graphs", side_effect=AssertionError("generation called target alignment")):
            samples = generate(trained_run["checkpoint"], trained_run["root"]/"generation", device_name="cpu")
    finally:
        dataset.write_bytes(original_bytes)
    return {**trained_run, "samples": samples}


def test_checkpoint_degree_bank_contains_only_training_graphs(trained_run):
    state = torch.load(trained_run["checkpoint"], map_location="cpu", weights_only=True)
    data = trained_run["data"]
    train_indices = data.splits["train"].tolist()
    assert state["degree_bank_graph_indices"] == train_indices
    assert len(state["degree_bank"]) == len(train_indices)
    for degree, index in zip(state["degree_bank"], train_indices):
        np.testing.assert_array_equal(degree.numpy(), data.graphs[index].sum(1))
    assert set(train_indices).isdisjoint(data.splits["val"])
    assert set(train_indices).isdisjoint(data.splits["test"])


def test_training_audits_and_checkpoint_selection_use_train_and_validation_only(trained_run):
    run = trained_run["checkpoint"].parent
    audits = [json.loads(line) for line in (run/"training_pairs.jsonl").read_text(encoding="utf-8").splitlines()]
    training_ids = {a["graph_index"] for a in audits if a.get("split", "train") == "train"}
    validation_ids = {a["graph_index"] for a in audits if a.get("split") == "val"}
    assert training_ids == set(trained_run["data"].splits["train"])
    assert validation_ids == set(trained_run["data"].splits["val"])
    assert (training_ids | validation_ids).isdisjoint(trained_run["data"].splits["test"])
    with (run/"history.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    selected = min(rows, key=lambda row: float(row["val_flow_loss"]))
    state = torch.load(trained_run["checkpoint"], map_location="cpu", weights_only=True)
    assert state["epoch"] == int(selected["epoch"])
    assert state["validation"]["val_flow_loss"] == float(selected["val_flow_loss"])
    assert all("test" not in key for key in state["validation"])
    manifest = json.loads((run/"manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    assert "test unused" in manifest["checkpoint_selection"]


def test_generation_succeeds_without_target_dataset_and_saves_simple_graphs(generated_run):
    with np.load(generated_run["samples"], allow_pickle=False) as samples:
        assert len(samples["num_nodes"]) == 3
        for index, nodes in enumerate(samples["num_nodes"]):
            n = int(nodes)
            a = samples["adjacency"][index, :n, :n]
            source, degree = samples["source_adjacency"][index, :n, :n], samples["degrees"][index, :n]
            np.testing.assert_array_equal(a, a.T)
            np.testing.assert_array_equal(np.diag(a), np.zeros(n))
            assert bool(np.all((a == 0) | (a == 1)))
            np.testing.assert_array_equal(source.sum(1), degree)
            assert int(samples["num_condition_edges"][index]) == int(degree.sum())//2
    audits = [json.loads(line) for line in generated_run["samples"].with_name("samples.jsonl").read_text(encoding="utf-8").splitlines()]
    train_indices = set(generated_run["data"].splits["train"])
    assert all(a["training_degree_graph_index"] in train_indices for a in audits)


def test_existing_training_and_generation_directories_are_not_overwritten(generated_run):
    checkpoint = generated_run["checkpoint"]
    before_checkpoint, before_samples = file_hash(checkpoint), file_hash(generated_run["samples"])
    with pytest.raises(FileExistsError):
        train(generated_run["config"], checkpoint.parent)
    with pytest.raises(FileExistsError):
        generate(checkpoint, generated_run["samples"].parent, device_name="cpu")
    assert file_hash(checkpoint) == before_checkpoint
    assert file_hash(generated_run["samples"]) == before_samples


def test_evaluation_scores_source_and_generated_samples_and_refuses_overwrite(generated_run):
    metrics_path = evaluate(generated_run["dataset"], generated_run["samples"], "val")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["reference_split"] == "val"
    assert metrics["generated"]["generated_count"] == 3
    assert metrics["source_only"]["degree_condition_exact_fraction"] == 1.
    assert metrics["generated"]["orbit_mmd2"] is None
    with pytest.raises(FileExistsError):
        evaluate(generated_run["dataset"], generated_run["samples"], "val")


def test_evaluation_rejects_a_different_dataset_fingerprint(generated_run, tmp_path):
    data, different = generated_run["data"], tmp_path/"different.npz"
    save_dataset(different, data.graphs, data.splits, {"source": "different_preparation"})
    assert file_hash(different) != file_hash(generated_run["dataset"])
    with pytest.raises(ValueError, match="dataset differs"):
        evaluate(different, generated_run["samples"], "test")
    assert not generated_run["samples"].with_name("metrics_test.json").exists()


def test_generation_is_reproducible_for_the_same_checkpoint_and_seed(generated_run, tmp_path):
    repeated = generate(generated_run["checkpoint"], tmp_path/"repeat", device_name="cpu")
    with np.load(generated_run["samples"], allow_pickle=False) as original, np.load(repeated, allow_pickle=False) as rerun:
        for key in original.files:
            np.testing.assert_array_equal(original[key], rerun[key])


def test_diagnostics_use_only_requested_validation_graphs_and_save_motifs_and_sources(trained_run, tmp_path):
    output = diagnose(trained_run["checkpoint"], trained_run["dataset"], tmp_path/"diagnostics.json", split="val", device_name="cpu")
    summary = json.loads(output.read_text(encoding="utf-8"))
    audits = [json.loads(line) for line in output.with_suffix(".jsonl").read_text(encoding="utf-8").splitlines()]
    data = trained_run["data"]
    assert summary["reference_split"] == "val"
    assert summary["dataset_sha256"] == file_hash(trained_run["dataset"])
    assert summary["checkpoint_sha256"] == file_hash(trained_run["checkpoint"])
    assert np.isfinite(summary["flow_frobenius_loss"])
    assert np.isfinite(summary["profile_mse"])
    ids = {a["graph_index"] for a in audits}
    assert ids == set(data.splits["val"])
    assert ids.isdisjoint(data.splits["train"])
    assert ids.isdisjoint(data.splits["test"])
    for audit in audits:
        graph = nx.from_numpy_array(data.graphs[audit["graph_index"]])
        assert audit["num_nodes"] == len(graph)
        assert audit["num_edges"] == graph.number_of_edges()
        assert audit["triangles"] == sum(nx.triangles(graph).values())//3
        four_cycles = 0
        for a, b, c, d in combinations(range(len(graph)), 4):
            for cycle in [(a, b, c, d), (a, b, d, c), (a, c, b, d)]:
                four_cycles += int(all(graph.has_edge(cycle[i], cycle[(i+1)%4]) for i in range(4)))
        assert audit["four_cycles"] == four_cycles
        assert audit["degree_cv"] >= 0
        assert audit["teacher_condition"] is False
        assert len(audit["exact_profile"]) == len(audit["predicted_profile"]) == graph.number_of_edges()
        assert np.isfinite(audit["source"]["final_error"])
        assert audit["source"]["preserves_labelled_degrees"] is True
        assert audit["alignment"]["degree_mismatch_count"] == 0
        assert np.isfinite(audit["alignment"]["hard_gw_objective"])


def test_diagnostics_reject_a_different_dataset_without_writing_outputs(trained_run, tmp_path):
    data, different, output = trained_run["data"], tmp_path/"different.npz", tmp_path/"diagnostics.json"
    save_dataset(different, data.graphs, data.splits, {"source": "other_preparation"})
    with pytest.raises(ValueError, match="dataset differs"):
        diagnose(trained_run["checkpoint"], different, output, split="val", device_name="cpu")
    assert not output.exists()
    assert not output.with_suffix(".jsonl").exists()


def test_diagnostics_refuse_existing_summary_or_jsonl_artifacts(trained_run, tmp_path):
    output = tmp_path/"diagnostics.json"
    diagnose(trained_run["checkpoint"], trained_run["dataset"], output, device_name="cpu")
    before_summary, before_audits = output.read_bytes(), output.with_suffix(".jsonl").read_bytes()
    with pytest.raises(FileExistsError):
        diagnose(trained_run["checkpoint"], trained_run["dataset"], output, device_name="cpu")
    assert output.read_bytes() == before_summary
    assert output.with_suffix(".jsonl").read_bytes() == before_audits
    output.unlink()
    with pytest.raises(FileExistsError):
        diagnose(trained_run["checkpoint"], trained_run["dataset"], output, device_name="cpu")
    assert not output.exists()
    assert output.with_suffix(".jsonl").read_bytes() == before_audits


def test_diagnostics_require_json_summary_suffix_to_avoid_companion_collision(trained_run, tmp_path):
    output = tmp_path/"diagnostics.jsonl"
    with pytest.raises(ValueError):
        diagnose(trained_run["checkpoint"], trained_run["dataset"], output, device_name="cpu")
    assert not output.exists()
