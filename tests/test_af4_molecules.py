"""Small offline fixtures for molecular table projection and split provenance."""
import hashlib
import io
import json

import numpy as np
import pytest

from af4_flow import molecules
from af4_flow.config import load_config
from af4_flow.data import load_dataset, prepare_dataset


def fixture_files(tmp_path, monkeypatch, name, csv_data, test_ids):
    cfg = load_config(f"configs/datasets/{name}.yaml")
    stem, _ = molecules.SOURCES[name]
    path = tmp_path / f"{stem}.csv"
    indices = tmp_path / f"valid_idx_{stem}.json"
    cfg["dataset"].update(input=str(path), path=str(tmp_path / f"{name}.npz"),
                          count=4, validation_count=1)
    for file, content in [(path, csv_data), (indices, json.dumps(test_ids))]:
        # Emulate a Windows checkout of the pinned LF files.
        monkeypatch.setitem(molecules.SHA256, file.name, hashlib.sha256(content.encode()).hexdigest())
        file.write_bytes(content.replace("\n", "\r\n").encode())
    return cfg


def test_qm9_remaps_test_rows_after_singletons_and_keeps_duplicate_topologies(tmp_path, monkeypatch):
    pytest.importorskip("rdkit.Chem")
    cfg = fixture_files(tmp_path, monkeypatch, "qm9",
                        "SMILES1,SMILES2\nC,O\nC#N,C\nC=O,C\nC1CC1,C\n[2H]CCC,C\n",
                        {"valid_idxs": ["000003", "000001"]})
    path = prepare_dataset(cfg)
    data = load_dataset(path)
    assert data.metadata["excluded_singleton_rows"] == [0]
    assert data.metadata["split_sizes"] == {"train": 1, "val": 1, "test": 2}
    assert [len(a) for a in data.graphs] == [2, 2, 3, 3]
    np.testing.assert_array_equal(data.graphs[0], [[0, 1], [1, 0]])
    np.testing.assert_array_equal(data.graphs[1], data.graphs[0])
    np.testing.assert_array_equal(data.profiles[2], [3, 3, 3])
    with np.load(path, allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays["source_rows"], [1, 2, 3, 4])
        np.testing.assert_array_equal(arrays["source_rows"][data.splits["test"]], [3, 1])
    with pytest.raises(FileExistsError):
        prepare_dataset(cfg, download=True)


def test_zinc_uses_local_input_with_integer_ids_and_binary_aromatic_bonds(tmp_path, monkeypatch):
    pytest.importorskip("rdkit.Chem")
    cfg = fixture_files(tmp_path, monkeypatch, "zinc",
                        "smiles\nc1ccccc1\nCCCCCC\nC1CCCCC1\nCCCCC[NH3+]\n", [0])
    local = cfg["dataset"]["input"]
    cfg["dataset"]["input"] = "unused.csv"
    data = load_dataset(prepare_dataset(cfg, input_path=local))
    np.testing.assert_array_equal(data.splits["test"], [0])
    np.testing.assert_array_equal(data.graphs[0].sum(1), [2] * 6)
    assert data.metadata["graph_count"] == 4
    assert data.metadata["excluded_singleton_rows"] == []
    assert data.metadata["smiles_column"] == "smiles"
    assert data.metadata["split_seed"] == 42
    np.testing.assert_array_equal(data.splits["val"], np.random.default_rng(42).permutation([1, 2, 3])[:1])


@pytest.mark.parametrize("ids", [[1, 1], [-1], [5], [0], [2.5], [True], []])
def test_bad_or_excluded_test_rows_fail(ids):
    with pytest.raises(ValueError):
        molecules._split_rows(np.arange(1, 5), 5, ids, 42, 1)


@pytest.mark.parametrize("smiles", ["CC.CC", "invalid", ""])
def test_unsupported_records_are_not_silently_repaired(tmp_path, monkeypatch, smiles):
    pytest.importorskip("rdkit.Chem")
    cfg = fixture_files(tmp_path, monkeypatch, "qm9", f"id,SMILES1\n0,{smiles}\n",
                        {"valid_idxs": ["000001"]})
    with pytest.raises(ValueError, match="zero-based row 0"):
        prepare_dataset(cfg)
    assert not (tmp_path / "qm9.npz").exists()


def test_download_is_opt_in_validated_and_cached(tmp_path, monkeypatch):
    path = tmp_path / "raw" / "qm9.csv"
    payload = b"SMILES1\nC#C\n"
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setitem(molecules.SHA256, path.name, digest)
    calls = []

    def fetch(url, timeout):
        calls.append(url)
        return io.BytesIO(b"truncated" if len(calls) == 1 else payload)

    monkeypatch.setattr(molecules, "urlopen", fetch)
    with pytest.raises(FileNotFoundError, match="--download"):
        molecules._ensure_file(path, path.name, False)
    assert not calls
    with pytest.raises(ValueError, match="SHA-256"):
        molecules._ensure_file(path, path.name, True)
    assert not path.exists()
    assert molecules._ensure_file(path, path.name, True) == digest
    assert molecules._ensure_file(path, path.name, True) == digest
    assert calls == [f"{molecules.BASE_URL}/qm9.csv"] * 2
    path.write_bytes(b"altered")
    with pytest.raises(ValueError, match="SHA-256"):
        molecules._ensure_file(path, path.name, True)
    assert path.read_bytes() == b"altered"


def test_other_configs_cannot_trigger_download(tmp_path):
    with pytest.raises(ValueError, match="--download"):
        prepare_dataset({"dataset": {"name": "toy", "path": str(tmp_path / "toy.npz")}}, download=True)
