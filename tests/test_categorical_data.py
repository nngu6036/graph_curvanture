"""Small, offline checks of categorical storage and molecular projection."""
import gzip
import hashlib
import io
import json
import pickle

import numpy as np
import pytest

from af4_flow import categorical_molecules as cm
from af4_flow.categorical_data import load_dataset, molecular_metrics, prepare_dataset
from af4_flow.config import load_config
from af4_flow.curvature import af4_profile


def fixture_config(tmp_path, name, count):
    cfg = load_config(f"configs/categorical/datasets/{name}.yaml")
    cfg["dataset"].update(path=str(tmp_path / f"{name}.npz"), count=count)
    return cfg


@pytest.mark.parametrize("n", [50, 100, 150, 250])
def test_sbm_packed_symmetric_exact_reproducible(tmp_path, n):
    cfg = fixture_config(tmp_path, f"sbm_{n}", 5)
    cfg["dataset"].update(role_flip=0.0, equal_type_probability=1.0, different_type_probability=0.0)
    path = prepare_dataset(cfg)
    data = load_dataset(path)
    assert data.metadata["molecular"] is False
    assert data.metadata["p_in"] == pytest.approx(6.4 / (n // 2 - 1))
    assert data.metadata["p_out"] == pytest.approx(1.6 / (n // 2))
    assert len(data.nodes) == 5
    assert data.edge_vocab[0] == "none"
    for i, (x, e, a) in enumerate(zip(data.nodes, data.edges, data.graphs)):
        assert len(x) == n and x.sum() == n // 2
        np.testing.assert_array_equal(x, data.latent_blocks[i])
        np.testing.assert_array_equal(a, e != 0)
        np.testing.assert_array_equal(e, e.T)
        assert not e.diagonal().any()
        np.testing.assert_array_equal(e, a * np.where(x[:, None] == x[None, :], 1, 2))
    np.testing.assert_array_equal(data.profiles[0], af4_profile(data.graphs[0]))
    with np.load(path, allow_pickle=False) as packed:
        assert packed["typed_edges"].shape == (packed["num_edges"].sum(), 3)
        assert packed["nodes"].ndim == 1
    with pytest.raises(FileExistsError):
        prepare_dataset(cfg)
    repeated = load_dataset(prepare_dataset(cfg, overwrite=True))
    np.testing.assert_array_equal(data.graph_ids, repeated.graph_ids)
    assert data.metadata["split_sha256"] == repeated.metadata["split_sha256"]
    for key, values in data.splits.items():
        np.testing.assert_array_equal(values, data.connected_splits[key])


@pytest.mark.parametrize("field", ["train_indices", "typed_edges", "nodes", "profiles", "edge_offsets"])
def test_corrupt_archive_is_rejected(tmp_path, field):
    path = prepare_dataset(fixture_config(tmp_path, "sbm_50", 5))
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    if field == "train_indices":
        arrays[field][0] = arrays["val_indices"][0]
    elif field == "typed_edges":
        arrays[field][0, 0] = arrays[field][0, 1]
    else:
        arrays[field][0] += 100
    np.savez(path, **arrays)
    with pytest.raises(ValueError):
        load_dataset(path)


@pytest.mark.parametrize("name", ["qm9", "zinc"])
def test_pinned_gdss_rows_and_projected_fields(tmp_path, monkeypatch, name):
    pytest.importorskip("rdkit.Chem")
    stem, column = cm.gdss.SOURCES[name]
    cfg = fixture_config(tmp_path, name, 5)
    cfg["dataset"].update(validation_count=1)
    # Two actual ZINC250k records with [NH+] and aromatic [nH] (rows 5 and 7).
    examples = (
        ["C", "N1C=CC=C1", "C#N", "N1C=CC=C1", "C#N", "N1C=CC=C1"]
        if name == "qm9"
        else ["CC[NH+](CC)[C@](C)(CC)[C@H](O)c1cscc1Br", "O=C(Nc1nc[nH]n1)c1cccnc1Nc1cccc(F)c1"] * 2
        + ["CCCCCC"]
    )
    path = tmp_path / f"{stem}.csv"
    idx = tmp_path / f"valid_idx_{stem}.json"
    ids = {"valid_idxs": ["000005"]} if name == "qm9" else [4]
    for file, content in [(path, "\n".join([column, *examples, ""])), (idx, json.dumps(ids))]:
        file.write_bytes(content.replace("\n", "\r\n").encode())
        monkeypatch.setitem(cm.gdss.SHA256, file.name, hashlib.sha256(content.encode()).hexdigest())
    data = load_dataset(prepare_dataset(cfg, input_path=path))
    assert data.source_rows.tolist() == list(range(int(name == "qm9"), len(examples)))
    assert data.splits["test"].tolist() == [4]
    assert not data.metadata["projection_failures"]
    assert data.edge_vocab == ["none", "single", "double", "triple", "aromatic"]
    assert ["N", 0, 1] in data.node_vocab
    if name == "zinc":
        assert ["N", 1, 1] in data.node_vocab
    assert 4 in data.edges[0]
    order = np.random.default_rng(10).permutation(len(data.nodes[0]))
    result = molecular_metrics(
        [data.nodes[0][order]], [data.edges[0][np.ix_(order, order)]], data.node_vocab, data.edge_vocab
    )
    assert result["field_consistent_fraction"] == 1


def test_peptides_original_rows_split_exclusions_and_unknowns(tmp_path, monkeypatch):
    pytest.importorskip("rdkit.Chem")
    cfg = fixture_config(tmp_path, "peptides", 5)
    raw, split = cm.PEPTIDES.keys()
    cfg["dataset"]["input"] = str(tmp_path / raw)
    content = {
        raw: gzip.compress(b"smiles\nCC.[HH].[HH]\nCCC\nCC.CCl\nCBr\nCC\n"),
        split: pickle.dumps(
            {
                "train": np.array([0, 1, 2], dtype="<i8"),
                "val": np.array([3], dtype="<i8"),
                "test": np.array([4], dtype="<i8"),
            },
            protocol=4,
        ),
    }
    for filename, payload in content.items():
        monkeypatch.setitem(cm.PEPTIDES, filename, ("test", hashlib.sha256(payload).hexdigest()))
    with pytest.raises(FileNotFoundError):
        prepare_dataset(cfg)
    monkeypatch.setattr(cm, "urlopen", lambda url, timeout: io.BytesIO(b"corrupt"))
    with pytest.raises(ValueError, match="SHA-256"):
        prepare_dataset(cfg, download=True)
    assert not (tmp_path / raw).exists()
    monkeypatch.setattr(
        cm, "urlopen", lambda url, timeout: io.BytesIO(content[url.split("/")[-1].split("?")[0]])
    )
    data = load_dataset(prepare_dataset(cfg, download=True))
    assert data.splits["train"].tolist() == [0, 1, 2]
    assert data.connected_splits["train"].tolist() == [0, 1]
    assert data.metadata["disconnected_rows"]["train"] == [2]
    assert len(data.nodes[2]) == 4
    assert ["Br", 0, 0] not in data.node_vocab
    assert data.metadata["removed_hydrogen_fragments"] == [
        {"source_row": 0, "raw_fragments": 3, "heavy_fragments": 1, "split": "train"}
    ]
    assert data.metadata["unknown_counts"] == {"train": 1, "val": 1, "test": 0}
    assert data.metadata["connected_unknown_counts"] == {"train": 0, "val": 1, "test": 0}
    assert data.metadata["unknown_atoms"][-1]["label"] == ["Br", 0, 0]
    assert data.nodes[3][1] == data.metadata["unknown_node_id"]
    assert data.splits["val"].tolist() == [3]


def test_raw_validity_and_sanitization_do_not_hide_failures():
    pytest.importorskip("rdkit.Chem")
    # Single-bonded ethane, impossible pentavalent C, and a disconnected pair.
    single = np.array([[0, 1], [1, 0]])
    # Kekulé input sanitizes to aromatic bonds, changing the submitted labels.
    benzene = np.zeros((6, 6), dtype=int)
    for i in range(6):
        benzene[i, (i + 1) % 6] = benzene[(i + 1) % 6, i] = 1 + (i % 2)
    report = molecular_metrics(
        [[0, 0], [1, 1], [1, 1], [2] * 6, [3, 0]],
        [single, single, single * 0, benzene, single],
        [["C", 0, 3], ["C", 0, 4], ["C", 0, 1], cm.UNKNOWN],
        cm.BONDS,
    )
    assert report["sample_count"] == 5
    assert report["decode_failures"] == 1
    assert report["sanitization_failures"] == 1
    assert report["sanitized_fraction"] == 3 / 5
    assert report["field_mismatches"] == 1
    assert report["field_consistent_fraction"] == 2 / 5
