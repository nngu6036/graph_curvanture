"""Read stage 4 scores without depending on the original models or samples."""

import csv
import json

import pytest

from scripts import collect_evaluations as collector


def save(
    root,
    seed,
    *,
    dataset="grid",
    policy="C4",
    flow="continuous",
    split="test",
    run="abc",
    generated=None,
):
    folder = root / "samples" / dataset / policy / f"seed{seed}" / flow / f"{split}-{run}"
    folder.mkdir(parents=True)
    path = folder / f"metrics_{split}.json"
    scores = dict(
        dataset=dataset,
        variant=policy,
        flow=flow,
        seed=seed,
        reference_split=split,
        samples_sha256="sample-hash",
        network_calls=32,
        generated=generated or dict(avg_mmd=0.123456789123, generated_count=1024),
        source_only=dict(avg_mmd=0.23),
    )
    path.write_text(json.dumps(scores), encoding="utf-8")
    return path


def test_list_all_seeds_runs_and_splits(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "outputs/pipeline"
    for seed in (10, 2):
        path = save(root, seed)
        generation = dict(
            seed=10000 + seed, steps=32, method="euler", edge_projection="binary_simplex_v1"
        )
        path.with_name("manifest.json").write_text(json.dumps(dict(generation=generation)))
    save(root, 2, run="other")
    save(root, 2, split="val")
    save(root, 11, policy="C3")
    save(root, 12, flow="discrete")
    save(root, 13, dataset="community")

    args = ["--dataset", "grid", "--flow", "continuous", "--policy", "C4"]
    collector.main([*args, "--csv", "summary/results.csv"])
    out = capsys.readouterr().out
    assert out.index("seed2") < out.index("seed10")
    assert "test-abc / euler / binary_simplex_v1" in out
    assert "generated.avg_mmd" in out and "source_only.avg_mmd" in out
    with open("summary/results.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [(r["seed"], r["run"]) for r in rows] == [
        ("2", "test-abc"),
        ("2", "test-other"),
        ("2", "val-abc"),
        ("10", "test-abc"),
    ]
    assert rows[0]["generation.seed"] == "10002"
    assert rows[0]["generated.avg_mmd"] == "0.123456789123"
    assert rows[0]["source_only.avg_mmd"] == "0.23"
    assert rows[0]["network_calls"] == "32"

    collector.main([*args, "--split", "val"])
    out = capsys.readouterr().out
    assert "val-abc" in out and "test-" not in out and "seed10" not in out


def test_nested_molecular_metrics_and_missing_values(tmp_path, capsys):
    for seed, metrics in [(101, dict(novelty=None)), (102, dict(invalid_reasons={"valence": 4}))]:
        save(
            tmp_path,
            seed,
            dataset="qm9",
            policy="B2",
            flow="discrete",
            generated=dict(molecular=dict(validity=0.7, **metrics)),
        )
    dest = tmp_path / "qm9.csv"
    collector.main(
        [
            "--dataset",
            "qm9",
            "--flow",
            "discrete",
            "--policy",
            "B2",
            "--output",
            str(tmp_path),
            "--csv",
            str(dest),
        ]
    )
    out = capsys.readouterr().out
    assert "generated.molecular.validity" in out and "N/A" in out
    with dest.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert rows[0]["generated.molecular.novelty"] == ""
    assert rows[1]["generated.molecular.invalid_reasons.valence"] == "4"


def test_bad_reports_are_identified_and_no_matches_is_an_error(tmp_path, capsys):
    save(tmp_path, 1)
    save(tmp_path, 2).write_text("{")
    path = save(tmp_path, 3)
    path.with_name("manifest.json").write_text('{"samples_sha256":"different"}')
    path = save(tmp_path, 4)
    scores = json.loads(path.read_text())
    path.write_text(json.dumps(dict(scores, seed=5)))
    rows = collector.collect(tmp_path, "grid", "continuous", "C4")
    assert [row["seed"] for row in rows] == [1]
    errors = capsys.readouterr().err
    assert "seed2" in errors and "samples_sha256" in errors and "seed=5" in errors
    with pytest.raises(SystemExit) as exc:
        collector.main(
            ["--output", str(tmp_path), "--dataset", "grid", "--flow", "discrete", "--policy", "C4"]
        )
    assert exc.value.code != 0
    assert "No matching evaluations" in capsys.readouterr().err


def test_read_c4_collector_log(tmp_path, capsys):
    counts = dict(train=63, val=15, test=22)
    runs = dict(discrete="test-aaa", continuous="test-bbb")
    for flow, run in runs.items():
        # Some saved commands repeat the wrong CSV name. The table identifies the run.
        print("python scripts/collect_evaluations.py --csv outputs/grid_C4_continuous.csv")
        rows = []
        for seed in (101, 102):
            row = dict(
                dataset="grid",
                policy="C4",
                flow=flow,
                seed=seed,
                run=run,
                size_conditioned=False,
                network_calls=32,
                reference_retained_fraction=1.0,
            )
            row.update(
                {
                    "generated.avg_mmd": (seed - 100) / (10 if flow == "discrete" else 100),
                    "source_only.avg_mmd": 0.8,
                    "generated.generated_count": 1024,
                    "generated.reference_count": 22,
                    "generation.seed": seed + 10000,
                    "generation.steps": 32,
                    "generation.method": "categorical",
                    **{f"connected_splits.{k}": v for k, v in counts.items()},
                }
            )
            if flow == "continuous":
                row["generation.method"] = "euler"
                row["generation.edge_projection"] = "binary_simplex_v1"
            rows.append(row)
        collector.print_tables(rows)
    log = capsys.readouterr().out
    path = tmp_path / "grid.txt"
    path.write_text(log, encoding="utf8")
    assert collector.read_c4_log(path, "grid", runs, counts) == {
        ("discrete", 101): 0.1,
        ("discrete", 102): 0.2,
        ("continuous", 101): 0.01,
        ("continuous", 102): 0.02,
    }

    for bad in (
        log + log,
        log.replace("test-aaa", "val-aaa"),
        log.replace("euler", "categorical"),
        log.replace("1024", "50"),
        log.replace("10101", "10102"),
        log.replace("False", "True"),
        log.replace("generated.avg_mmd", "missing"),
        log.replace("0.01", "nan"),
    ):
        path.write_text(bad, encoding="utf8")
        with pytest.raises(ValueError):
            collector.read_c4_log(path, "grid", runs, counts)
    path.write_text(log, encoding="utf8")
    with pytest.raises(ValueError, match="reference_count"):
        collector.read_c4_log(path, "grid", runs, dict(counts, test=2))
