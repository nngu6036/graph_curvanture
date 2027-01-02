"""Exercise the ablation commands on a real five-graph training split."""
from itertools import islice
import json
from statistics import mean

import pytest
import yaml

from af4_flow import benchmarks, categorical_data
from af4_flow.rewiring_diagnostics import table1_row
from scripts import graph_pipeline, source_ablation


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    communities = benchmarks._communities
    monkeypatch.setattr(benchmarks, "_communities", lambda: islice(communities(), 8))
    root = tmp_path / "pipeline"
    flags = ["--output", str(root), "--dataset", "community", "--no-logs"]
    settings = {
        "construction": dict(profile=dict(hidden=8, epochs=1), source=dict(iterations=1)),
        "train": dict(training=dict(epochs=1), model=dict(hidden=8, layers=1)),
        "generation": dict(generation=dict(count=3, steps=1)),
    }
    for name, config in settings.items():
        path = tmp_path / f"{name}.yaml"
        path.write_text(yaml.safe_dump(config), encoding="utf8")
        flags.extend([f"--{name}-config", str(path)])
    return root, flags


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def community_row(root, table):
    path = root / "tables" / f"{table}_rows.tex"
    lines = path.read_text(encoding="utf8").splitlines()
    assert r"\midrule" in lines
    rows = [line.strip() for line in lines if "&" in line]
    assert [row.split("&")[0].strip() for row in rows] == [
        "Ego",
        "Grid",
        "Community",
        "Planar",
        "COLLAB",
        "IMDB-BINARY",
        "MUTAG",
        "PROTEINS",
    ]
    return rows[2]


def test_two_flows_share_sources_and_only_complete_cells_are_reported(
    experiment, monkeypatch, capsys
):
    root, flags = experiment
    both = [*flags, "--policy", "HH", "Random", "CF", "C3", "C4", "--seed", "101"]
    source_ablation.main(["plan", *both])
    assert "Total pending flow runs: 10" in capsys.readouterr().out
    assert not root.exists()
    source_ablation.main(["run", *both])
    source_ablation.main(["tables", *flags])
    assert community_row(root, "source").count("--") == 10

    paired = set()
    for policy in ("HH", "random", "CF", "C3", "C4"):
        bank = read(root / "data/community/sources" / policy / "seed101/manifest.json")
        for flow in ("discrete", "continuous"):
            folder = root / "samples/community" / policy / "seed101" / flow
            (path,) = folder.glob("test-*/metrics_test.json")
            result = read(path)
            paired.add(result["degree_hh_sha256"])
            assert result["source_bank_sha256"] == bank["fingerprint"]
            assert result["generated"]["generated_count"] == 3
            assert result["network_calls"] == 1
    assert len(paired) == 1

    discrete = ["run", *flags, "--policy", "HH", "--flow", "discrete"]
    source_ablation.main(discrete)
    source_ablation.main(["tables", *flags])
    samples = root / "samples/community/HH"
    paths = sorted(samples.glob("seed*/discrete/test-*/metrics_test.json"))
    scores = [read(path) for path in paths]
    assert [score["seed"] for score in scores] == [101, 102, 103, 104, 105]
    expected = mean(score["generated"]["avg_mmd"] for score in scores)
    row = community_row(root, "source")
    assert row.count("--") == 9 and row.split("&")[1].strip() == f"{expected:.6f}"

    def forbidden(*args, **kwargs):
        pytest.fail("A repeated run scored an existing sample again")

    monkeypatch.setattr(graph_pipeline, "score_draws", forbidden)
    source_ablation.main(discrete)
    paths[0].write_text(json.dumps(dict(scores[0], seed=105)), encoding="utf8")
    with pytest.raises((ValueError, SystemExit)):
        source_ablation.main(["tables", *flags])


def test_rewiring_matches_training_screen(experiment):
    root, _ = experiment
    source_ablation.main(["rewiring", "--output", str(root), "--dataset", "community"])
    data = categorical_data.load_dataset(root / "data/community/targets.npz")
    events = table1_row(data)
    keys = "n legal varied tie_cf tie_c3 oracle_gain".split()
    cells = community_row(root, "rewiring").rstrip("\\ ").split("&")[1:]
    assert [int(cell) for cell in cells] == [events[key] for key in keys]
    assert not (root / "models").exists()
