"""Checks for the connected-training structural audit."""
from types import SimpleNamespace
import json

import numpy as np
import pytest
import yaml

from af4_flow.categorical_data import prepare_dataset
from af4_flow.curvature import af4_profile
from scripts import audit_categorical_data as audit


def test_k4_motifs_no_switch_and_train_only_access(tmp_path, monkeypatch):
    # Any attempted access to the disconnected, validation or test graphs would fail.
    graph = np.ones((4, 4), dtype=np.uint8) - np.eye(4, dtype=np.uint8)
    data = SimpleNamespace(
        connected_splits={"train": np.array([2]), "val": np.array([1]), "test": np.array([3])},
        graphs={2: graph},
        profiles={2: af4_profile(graph)},
        source_rows=np.array([7, 9, 10, 15]),
        metadata={
            "name": "fixture",
            "molecular": True,
            "split_counts": {"train": 2, "val": 1, "test": 1},
            "connected_counts": {"train": 1, "val": 1, "test": 1},
            "disconnected_rows": {"train": [7], "val": [], "test": []},
            "projection": "fixture",
            "rdkit_version": "test",
            "raw_count": 4,
            "graph_count": 4,
            "excluded_singleton_rows": [],
            "projection_failures": [{"reason": "field_mismatch", "split": "test"}],
            "unknown_counts": {"train": 1},
            "unknown_atoms": [{"split": "train", "source_row": 7}],
        },
    )
    monkeypatch.setattr(audit, "load_dataset", lambda path: data)
    path = tmp_path / "fixture.npz"
    path.touch()
    result = audit.audit({"dataset": {"path": path, "name": "fixture"}})
    assert result["sample"]["source_rows"] == [10]
    assert result["degree"]["pooled_counts"] == {"3": 4}
    assert result["endpoint_degrees"]["assortativity"] is None
    assert result["triangles"]["counts_per_graph"]["mean"] == 4
    assert result["four_cycles_including_chords"]["counts_per_graph"]["mean"] == 3
    assert result["four_cycles_including_chords"]["pooled_edge_fraction"] == 1
    assert result["one_switch"]["not_found_fraction"] == 1
    assert result["one_switch"]["af4"]["mse"] is None
    audit_info = result["preparation_round_trip_all_splits"]
    assert audit_info["connected_unknown_atoms"]["train"] == 0
    assert audit_info["sanitized_fraction"] == 1
    assert audit_info["projected_identity_fraction"] == 0.75
    assert audit_info["rows_losing_hydrogen_fragments"] is None


def test_bounded_deterministic_audit_and_exclusive_output(tmp_path):
    settings = {
        "dataset": {
            "kind": "categorical_sbm",
            "name": "fixture",
            "count": 10,
            "num_nodes": 50,
            "path": str(tmp_path / "graphs.npz"),
        }
    }
    prepare_dataset(settings)
    config = tmp_path / "test.yaml"
    config.write_text(yaml.safe_dump(settings), encoding="utf8")
    output = tmp_path / "audit.json"
    args = ["--config", str(config), "--output", str(output), "--limit", "4", "--seed", "3"]
    audit.main(args)
    saved = output.read_text(encoding="utf8")
    result = json.loads(saved)
    assert result == audit.audit(settings, limit=4, seed=3)
    assert result["sample"]["count"] == 4
    assert sum(result["degree"]["pooled_counts"].values()) == 200
    assert result["one_switch"]["found_count"] == 4
    assert result["one_switch"]["af4"]["mse"]["mean"] > 0
    with pytest.raises(SystemExit):
        audit.main(args)
    assert output.read_text(encoding="utf8") == saved
