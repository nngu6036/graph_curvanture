"""Check the paper evaluation against tiny graphs and complete, isolated test runs."""
import csv
import json
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest
import torch

from af4_flow import categorical_data, paper_metrics
from af4_flow.categorical import fit_priors
from af4_flow.categorical_pipeline import stage_seed
from af4_flow.config import write_json
from af4_flow.models import ProfilePredictor
from af4_flow.pipeline import evaluate
from scripts import paper_experiments as experiments
from scripts.paper_tables import POLICIES, SEEDS, assemble, write_tables


def _typed(g):
    return np.zeros(len(g), dtype=int), nx.to_numpy_array(g, dtype=np.uint8)


def test_clustering_uses_the_upper_bin_at_decimal_boundaries():
    graph = nx.star_graph(5)
    graph.add_edges_from([(1, 2), (2, 3), (3, 1)])
    _, a = _typed(graph)
    # The center has 3 of 10 possible neighbor edges and belongs in bin 6.
    hist = paper_metrics._features(a, 6)["clustering"]
    assert hist[5] == 0 and hist[6] == 1 / 6
    assert hist[0] == 2 / 6 and hist[19] == 3 / 6


def test_paired_metrics_include_every_draw_and_use_labelled_degrees():
    x, path = _typed(nx.path_graph(3))
    # Same degree multiset, different labelled degrees. Typed edges count once.
    permutation = [1, 0, 2]
    other = path[np.ix_(permutation, permutation)]
    d = path.sum(1, dtype=int)
    data = SimpleNamespace(graphs=[path], nodes=[x], metadata={"name": "planar"})
    sources = [(x, 2 * path), (x, 2 * path)]
    results = paper_metrics.paired_structure(
        [[(x, other), (x, np.zeros_like(path))], sources], [d, d], data, [0]
    )
    output, source = results
    assert source["degree_condition_exact_fraction"] == 1
    assert source["avg_mmd"] == pytest.approx(0, abs=1e-7)
    assert output["connected_fraction"] == 0.5
    assert output["degree_condition_exact_fraction"] == 0
    assert output["topology_source_copy_fraction"] == 0
    assert output["planar_fraction"] == 1
    # Two-point mixture against the path. Half of a point-mass MMD.
    assert output["degree_mmd"] == pytest.approx(np.sqrt((1 - np.exp(-7 / 9)) / 2))
    assert output["clustering_mmd"] == 0
    assert output["avg_mmd"] == pytest.approx((output["degree_mmd"] + output["spectral_mmd"]) / 3)
    # P3 orbit means are (4/3, 2/3, 1/3) followed by zeros.
    assert output["orbit_mmd"] == pytest.approx(np.sqrt((1 - np.exp(-7 / 5400)) / 2))
    relabel = paper_metrics.paired_structure([[(x + 1, path)], sources[:1]], [d], data, [0])[0]
    assert relabel["topology_source_copy_fraction"] == 1
    assert relabel["exact_source_copy_fraction"] == 0


def test_grid_checks_and_size_restriction():
    _, grid = _typed(nx.grid_2d_graph(10, 11))
    assert paper_metrics._extras([grid[::-1, ::-1]], "grid") == dict(
        mean_squares=90, grid_fraction=1
    )
    data = SimpleNamespace(nodes=[range(n) for n in (4, 6, 5, 6, 4)])
    ids = dict(train=[0, 1], test=[2, 3, 4])
    np.testing.assert_array_equal(paper_metrics.reference_rows(data, ids, "test"), [2, 3, 4])
    np.testing.assert_array_equal(paper_metrics.reference_rows(data, ids, "test", [6, 4]), [3, 4])
    with pytest.raises(ValueError, match="in order"):
        paper_metrics.reference_rows(data, ids, "test", [4, 6])
    assert not len(paper_metrics.supported_rows(data, dict(train=[0], test=[1]), "test"))


def test_source_error_uses_shared_draws_and_target_only_for_scoring(monkeypatch):
    x, a = _typed(nx.cycle_graph(5))
    data = SimpleNamespace(
        connected_splits=dict(train=[0], val=[1], test=[2]),
        graphs=[a] * 3,
        profiles=[np.zeros(5) for _ in range(3)],
    )
    cfg = dict(
        categorical=dict(variant="B2"),
        training=dict(seed=7),
        model=dict(hidden=8),
        source=dict(iterations=1),
    )
    state = dict(
        config=cfg,
        degree_bank_graph_indices=torch.tensor([0]),
        profile_state=ProfilePredictor(8).state_dict(),
        priors=fit_priors([x], [a], 1, 2),
    )
    observed = []
    build = paper_metrics.build_source

    def trace(d, prediction, priors, cfg, seed, **kwargs):
        result = build(d, prediction, priors, cfg, seed, **kwargs)
        observed.append((seed, cfg["categorical"]["variant"], prediction.copy(), result[1]))
        return result

    monkeypatch.setattr(paper_metrics, "build_source", trace)
    correct, _ = paper_metrics.validation_errors(state, data)
    data.profiles[1] = np.full(5, 3)
    changed, rows = paper_metrics.validation_errors(state, data)
    assert correct["HH"] == 0 and changed["HH"] == 9
    assert changed["graphs"] == 1 and rows[0]["index"] == 1
    assert {r[0] for r in observed} == {stage_seed(7, 1, 31)}
    assert [r[1] for r in observed[:4]] == ["C1", "A1", "C2", "B2"]
    for first, second in zip(observed[:4], observed[4:]):
        for i in (2, 3):
            np.testing.assert_array_equal(first[i], second[i])


def test_end_to_end_three_seed_binary_tables(tmp_path, monkeypatch):
    # A three-seed rehearsal with two held-out graphs and just one retained size.
    monkeypatch.setattr(experiments, "BENCHMARKS", tmp_path)
    graphs = [nx.cycle_graph(n) for n in (5, 6, 7, 6, 5, 8)]
    records = []
    for i, g in enumerate(graphs):
        x, a = _typed(g)
        triples = np.array([(u, v, 1) for u, v in g.edges()], dtype=np.int32)
        records.append((i, x, triples, True))
    splits = dict(train=np.array([0, 1, 2]), val=np.array([3]), test=np.array([4, 5]))
    arrays = categorical_data._pack(
        records, splits, ["node"], ["none", "edge"], dict(name="community", molecular=False), None
    )
    dataset = tmp_path / "community.npz"
    np.savez(dataset, **arrays, content_sha256=categorical_data._integrity(arrays))
    config = experiments.unlabelled_config

    def tiny(*args):
        cfg = config(*args)
        cfg["model"].update(hidden=8, layers=1)
        cfg["training"].update(device="cpu", epochs=1)
        cfg["generation"]["steps"] = 2
        cfg["categorical"]["profile_epochs"] = 1
        cfg["source"].update(iterations=1, batch_size=2)
        return cfg

    monkeypatch.setattr(experiments, "unlabelled_config", tiny)
    experiments.main(
        ["--root", str(tmp_path), "unlabelled", "--dataset", "community", "--size-conditioned"]
    )
    results = tmp_path / "results/community"
    table = assemble(tmp_path)
    assert all(v is not None for v in table["3a"][1][4][1:])
    avg = table["3a"][1][4][-1]
    assert table["2a"][1][4][-2] == avg
    assert table["2a"][1][4][1] == 100
    assert table["2a"][1][0][1] is None
    for variant in POLICIES:
        record = json.loads((results / variant / "seed7_by_size.json").read_text())
        assert record["reference_retained_fraction"] == 0.5
        assert record["generated"]["generated_count"] == 1
    path = tmp_path / "runs/community/C4/seed7/generation/samples.npz"
    metrics = json.loads(evaluate(dataset, path, "test").read_text())
    assert metrics["generated"]["reference_count"] == 2
    run = results / "C4/seed7.json"
    measured = json.loads(run.read_text())
    assert measured["generated"] == metrics["generated"]
    measured["degree_hh_sha256"] = "wrong"
    write_json(run, measured)
    with pytest.raises(ValueError, match="HH"):
        assemble(tmp_path)


def test_table_cell_requires_every_seed_and_preserves_undefined(tmp_path):
    dest = tmp_path / "results/qm9/B2"
    dest.mkdir(parents=True)
    for i, seed in enumerate(SEEDS):
        scores = dict(
            degree_condition_exact_fraction=i / 10,
            degree_mmd=i,
            clustering_mmd=i,
            spectral_mmd=i,
            avg_mmd=i,
            orbit_mmd=i,
        )
        mol = dict(
            validity=0.8,
            radical_free_validity=0.5,
            uniqueness=0.4,
            novelty=0.3,
            nspdk_mmd2=i / 10,
            fcd=3,
            matched_valid=dict(nspdk_mmd2=0.2, fcd=None if not i else 2),
        )
        scores["molecular"] = mol
        record = dict(
            dataset="qm9",
            variant="B2",
            seed=seed,
            reference_split="test",
            dataset_sha256="data",
            reference_indices_sha256="refs",
            flow="discrete",
            degree_hh_sha256=str(seed),
            protocol_sha256="protocol",
            generated=scores,
            source_only=scores,
        )
        write_json(dest / f"seed{seed}.json", record)
        if i < 2:
            assert assemble(tmp_path)["2b"][1][0][2] is None
    folder = write_tables(tmp_path)
    with (folder / "table2b.csv").open(newline="") as stream:
        rows = list(csv.reader(stream))
    assert rows[1][:2] == ["QM9", "Source"]
    assert [float(x) for x in rows[1][2:-1]] == pytest.approx([80, 50, 40, 30, 0.1, 3, 0.2])
    assert not rows[1][-1]
    assert rows[2][1] == "After flow"
    assert len((folder / "table2a.tex").read_text().splitlines()) == 15
    assert len((folder / "table6.tex").read_text().splitlines()) == 15
