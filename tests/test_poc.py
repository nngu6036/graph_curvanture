"""Tests of the fixed POC protocol, including independent graphlet enumeration."""
from itertools import combinations
import json
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest

from af4_flow.categorical_data import prepare_dataset
from af4_flow.categorical_molecules import BONDS, UNKNOWN
from af4_flow.categorical_pipeline import thread_budget, validated
from af4_flow.config import load_config
from af4_flow.orbits import orbit_means
from af4_flow.poc_metrics import (
    distribution_scores,
    molecular_fractions,
    molecular_scores,
    molecule_rows,
    valid_smiles,
)
from af4_flow.poc_report import write_report
from scripts.run_poc import configurations, main, run_one


def _enumerate_orbits(g):
    # For these graphlets the induced degree sequence specifies the graph
    # and each vertex degree identifies its orbit within that graph.
    orbits = {
        (1, 1): (0, 0),
        (1, 1, 2): (1, 1, 2),
        (2, 2, 2): (3, 3, 3),
        (1, 1, 2, 2): (4, 4, 5, 5),
        (1, 1, 1, 3): (6, 6, 6, 7),
        (2, 2, 2, 2): (8, 8, 8, 8),
        (1, 2, 2, 3): (9, 10, 10, 11),
        (2, 2, 3, 3): (12, 12, 13, 13),
        (3, 3, 3, 3): (14, 14, 14, 14),
    }
    totals = np.zeros(15)
    for size in (2, 3, 4):
        for nodes in combinations(g, size):
            sub = g.subgraph(nodes)
            if nx.is_connected(sub):
                sequence = tuple(sorted(d for _, d in sub.degree()))
                np.add.at(totals, list(orbits[sequence]), 1)
    return totals / len(g)


def test_orbit_counter_matches_induced_graphlets():
    graphs = [g for g in nx.graph_atlas_g() if 1 <= len(g) <= 5]
    graphs.extend(nx.gnp_random_graph(9, p, seed=7) for p in (0.05, 0.4, 0.75, 1.0))
    for graph in graphs:
        a = nx.to_numpy_array(graph, dtype=np.uint8)
        np.testing.assert_array_equal(orbit_means(a), _enumerate_orbits(graph))
        np.testing.assert_array_equal(orbit_means(a[::-1, ::-1]), orbit_means(a))
    with pytest.raises(ValueError):
        orbit_means(np.eye(3))


def test_protocol_is_fixed_and_dry_run_creates_nothing(tmp_path, capsys):
    a, b = configurations()
    assert [cfg["dataset"]["name"] for cfg in (a, b)] == ["sbm_50", "qm9"]
    for cfg in (a, b):
        assert cfg["training"]["epochs"] == 200
        assert cfg["generation"]["seed"] == cfg["training"]["seed"] == 7
        assert cfg["categorical"]["variant"] == "B2"
    main(["--output-root", str(tmp_path / "dry")])
    assert "Plan only" in capsys.readouterr().out
    assert not (tmp_path / "dry").exists()


def test_chemical_denominators_and_invalid_attempts():
    pytest.importorskip("rdkit")
    data = SimpleNamespace(
        node_vocab=[["C", 0, 3], ["O", 0, 1], ["C", 0, 4], UNKNOWN], edge_vocab=BONDS
    )
    bond = np.array([[0, 1], [1, 0]])
    rows = molecule_rows(
        [
            ([0, 1], bond),
            ([1, 0], bond),
            ([0, 0], bond),
            ([3, 0], bond),
            ([2, 2], bond),
            ([2, 2], bond * 0),
        ],
        data,
    )
    assert valid_smiles(rows) == ["CO", "CO", "CC"]
    result = molecular_fractions(rows, {"CC"})
    assert result["invalid_reasons"] == dict(
        decode_failure=1, sanitization_failure=1, disconnected=1
    )
    assert result["validity"] == 3 / 6
    assert result["radical_free_validity"] == (3 - result["valid_radical_count"]) / 6
    assert result["uniqueness"] == 2 / 3
    assert result["novelty"] == 1 / 2
    missing = molecular_fractions(rows[3:], {"CC"})
    assert missing["validity"] == 0
    assert missing["uniqueness"] is missing["novelty"] is None


def test_real_chemnet_and_nspdk():
    pytest.importorskip("rdkit")
    pytest.importorskip("eden.graph")
    pytest.importorskip("fcd_torch")
    ref = ["CC", "CO", "CN", "CCO"]
    with thread_budget(configurations()[1]):
        same, different, one, none = distribution_scores(
            [ref, ["C=C", "C#N", "C=O"], ["CC"], []], ref
        )
    assert same["nspdk_mmd2"] == pytest.approx(0.0, abs=1e-12)
    assert same["fcd"] == pytest.approx(0.0, abs=1e-5)
    assert different["nspdk_mmd2"] > 0 and different["fcd"] > 0
    assert one["nspdk_mmd2"] > 0 and one["fcd"] is None
    assert none["nspdk_mmd2"] is none["fcd"] is None


def test_matched_population_uses_draw_order_and_keeps_duplicates(monkeypatch):
    pytest.importorskip("rdkit")
    bond = np.array([[0, 1], [1, 0]])
    data = SimpleNamespace(
        node_vocab=[["C", 0, 3], ["O", 0, 1], ["N", 0, 2]],
        edge_vocab=BONDS,
        nodes=[[0, 1], [0, 0], [0, 2]],
        edges=[bond, bond, bond],
    )
    invalid = ([0, 0], bond * 0)
    cc, co, cn = ([0, 0], bond), ([0, 1], bond), ([0, 2], bond)

    def measure(populations, reference):
        assert reference == ["CC", "CN"]
        assert populations == [["CC", "CC", "CO"], ["CN", "CC"], ["CC", "CC"]]
        return [dict(fcd=i, nspdk_mmd2=i) for i in range(3)]

    monkeypatch.setattr("af4_flow.poc_metrics.distribution_scores", measure)
    monkeypatch.setattr("af4_flow.poc_metrics.version", lambda _: "test")
    scores, _ = molecular_scores(
        [[cc, invalid, cc, co], [invalid, cn, cc, invalid]], data, [0], [1, 2]
    )
    assert scores[0]["novelty"] == 0.5
    assert scores[0]["fcd"] == 0 and scores[0]["matched_valid"]["fcd"] == 2
    assert scores[1]["fcd"] == scores[1]["matched_valid"]["fcd"] == 1
    assert scores[0]["matched_valid"]["count"] == scores[1]["matched_valid"]["count"] == 2


def test_joint_qm9_matching_across_both_policies_and_stages(monkeypatch):
    pytest.importorskip("rdkit")
    bond = np.array([[0, 1], [1, 0]])
    data = SimpleNamespace(node_vocab=[["C", 0, 3], ["O", 0, 1]], edge_vocab=BONDS,
                           nodes=[[0, 1], [0, 0], [0, 1]], edges=[bond] * 3)
    cc, co, invalid = ([0, 0], bond), ([0, 1], bond), ([0, 0], bond*0)
    groups = [[cc, co, co, cc], [cc, invalid, cc, co],
              [co, invalid, invalid, cc], [invalid, co, cc, co]]
    def measure(populations, reference):
        assert reference == ["CC", "CO"]
        assert [len(p) for p in populations[:4]] == [4, 3, 2, 3]
        assert populations[4:] == [["CC", "CO"], ["CC", "CC"], ["CO", "CC"]]
        return [dict(fcd=i, nspdk_mmd2=i) for i in range(len(populations))]
    monkeypatch.setattr("af4_flow.poc_metrics.distribution_scores", measure)
    scores, audits = molecular_scores(groups, data, [0], [1, 2])
    assert [s["matched_valid"]["count"] for s in scores] == [2]*4
    assert [s["matched_valid"]["fcd"] for s in scores] == [4, 5, 2, 6]
    assert [s["radical_free_validity"] for s in scores] == [1., .75, .5, .75]
    assert all(len(audit) == 4 for audit in audits)


def test_reuse_and_guard_against_changed_artifacts(tmp_path):
    cfg = validated(load_config("configs/categorical/smoke_small.yaml"))
    cfg["dataset"]["path"] = str(tmp_path / "data.npz")
    prepare_dataset(cfg)
    run = tmp_path / "sbm_50"
    result = run_one(cfg, run)
    assert json.loads((run / "metrics_val.json").read_text()) == result
    assert result["reference_split"] == "val"
    for key in ("degree", "clustering", "orbit"):
        scores = result["generated"]
        assert scores[key + "_mmd"] ** 2 == pytest.approx(scores[key + "_mmd2"])
    assert run_one(cfg, run) == result
    cfg["training"]["epochs"] += 1
    with pytest.raises(ValueError, match="Training artifacts"):
        run_one(cfg, run)
    cfg["training"]["epochs"] -= 1
    with (run / "generation" / "samples.npz").open("ab") as file:
        file.write(b"changed")
    with pytest.raises(ValueError, match="Generation artifacts"):
        run_one(cfg, run)


def test_panel_handles_undefined_metrics(tmp_path):
    fields = dict(
        reference_split="val",
        seed=7,
        flow="continuous",
        variant="B2",
        epochs=2,
        profile_epochs=1,
        steps=2,
        train_flow_loss=[0.6, 0.3],
        exact_source_copies=1,
        topology_source_copies=2,
    )
    counts = dict(train_count=4, reference_count=2, generated_count=3)
    s = dict(
        **counts,
        degree_mmd=0.1,
        clustering_mmd=0.2,
        orbit_mmd=0.3,
        degree_condition_exact_fraction=1,
        connected_fraction=1,
    )
    m = dict(
        **counts,
        validity=0,
        uniqueness=None,
        novelty=None,
        fcd=None,
        nspdk_mmd2=None,
        valid_count=0,
        unique_count=0,
        novel_count=0,
        valid_radical_count=0,
        valid_without_radicals_count=0,
        matched_valid=dict(count=0),
    )
    results = [
        dict(**fields, dataset="sbm_50", generated=s, source_only=s),
        dict(**fields, dataset="qm9", generated=m, source_only=m),
    ]
    write_report(tmp_path, results)
    assert len((tmp_path / "metrics.csv").read_text().splitlines()) == 9
    assert "N/A" in (tmp_path / "panel.html").read_text(encoding="utf8")
    results[1]["seed"] += 1
    with pytest.raises(ValueError, match="matched validation"):
        write_report(tmp_path, results)
