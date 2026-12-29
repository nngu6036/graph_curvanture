"""Rehearse the protocol on six synthetic graphs without downloading data."""
import csv
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pytest
import torch
import yaml
from filelock import FileLock, Timeout

from af4_flow import categorical_pipeline as cp, categorical_data as cd
from af4_flow.paper_metrics import paired_structure, structure_scores
from scripts.baselines.runtime import save_graphs, read_graphs
from scripts import study_plan as plan, study_worker as worker
from scripts.paper_tables import write_tables
from scripts.rehearse_study import fixture
from scripts.study_report import _tables, export, summarize


def mini(root):
    config = fixture(root / "fixture")
    study = plan.build(config)
    plan.atomic_json(root / "manifest.json", study)
    return plan.load_plan(root)


def test_legacy_matrix_settings_and_no_output(tmp_path):
    spec = plan.experiment(Path("configs/paper/study_v1.yaml"))
    jobs = plan.jobs_for(spec)
    assert len(jobs) == 406
    assert sum(j["phase"] == "validation" for j in jobs) == 116
    assert sum(j["dataset"] == "qm9" for j in jobs) == 14
    assert len({j["id"] for j in jobs}) == len(jobs)
    assert not list(tmp_path.iterdir())
    assert all(
        set(j["epochs"]) == {100, 200, 400}
        for j in jobs
        if j["method"] == "C3" and j["dataset"] == "grid"
    )
    assert spec["molecular"]["training"]["batch_size"] == 64
    assert spec["qm9"]["attempts"] == 10000
    assert {j["method"] for j in jobs if j["dataset"] == "qm9"} == {"B2", "C2"}


def test_bad_protocol_and_manifest_changes(tmp_path):
    config = fixture(tmp_path / "fixture")
    original = yaml.safe_load(config.read_text())
    for key, value in (("reporting_seeds", [37]), ("datasets", {"grid": [2, 2, 3]})):
        config.write_text(yaml.safe_dump(dict(original, **{key: value})))
        with pytest.raises(ValueError):
            plan.build(config)
    config.write_text(yaml.safe_dump(original))
    study = plan.build(config)
    study["jobs"][0]["seed"] += 1
    plan.atomic_json(tmp_path / "manifest.json", study)
    with pytest.raises(ValueError, match="Changed study"):
        plan.load_plan(tmp_path)


def test_validation_to_replay_and_tables(tmp_path, monkeypatch):
    study = mini(tmp_path)
    pilots, final = (plan.phase_jobs(study, p) for p in plan.PHASES)
    with pytest.raises((FileNotFoundError, ValueError)):
        worker.run(tmp_path, study, final[0])
    score = worker.score_draws

    def only_validation(*args, **kwargs):
        assert args[5] == "val"
        return score(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(worker, "score_draws", only_validation)
        for job in pilots:
            run = worker.run(tmp_path, study, job, device="cpu")
            assert len(run["checkpoints"]) == 3
            assert len({row["schedule"] for row in run["rows"]}) == 1
            assert all(r["reference_count"] == 1 for r in run["rows"])
    selected = plan.select(tmp_path, study)
    assert set(selected["epochs"]) == {"community/AF4"}
    values = selected["validation_means"]["community/AF4"]
    assert selected["epochs"]["community/AF4"] == min((1, 2, 3), key=lambda e: (values[str(e)], e))
    assert plan.select(tmp_path, study) == selected
    with pytest.raises(ValueError, match="Missing"):
        export(tmp_path, study)
    preview = export(tmp_path, study, partial=True)
    assert "Incomplete" in (preview / "tables.md").read_text(encoding="utf8")
    for job in final:
        result = worker.run(tmp_path, study, job, device="cpu")
        primary, sens = result["rows"]
        assert primary["mode"] == "test" and primary["count"] == 2
        assert sens["mode"] == "sensitivity" and sens["retained"] == 0.5

    def fail(*args, **kwargs):
        pytest.fail("Unexpected new fit")

    monkeypatch.setattr(worker, "_fit", fail)
    monkeypatch.setattr("scripts.run_poc.generate", fail)
    assert worker.run(tmp_path, study, final[-1], replay=True) == result
    assert worker.run(tmp_path, study, final[-1]) == result
    out = export(tmp_path, study)
    assert (out / "supplement.tex").is_file()
    assert "rehearsal only" in (out / "tables.md").read_text(encoding="utf8")
    before = {file.name: file.read_bytes() for file in out.iterdir()}
    assert write_tables(tmp_path) == out
    assert before == {file.name: file.read_bytes() for file in out.iterdir()}
    with (out / "splits.csv").open() as f:
        splits = list(csv.DictReader(f))
    assert len(splits) == 6
    assert [r["archive_index"] for r in splits if r["sensitivity_eligible"] == "1"] == ["4"]
    with (out / "per_seed.csv").open() as f:
        assert all((out / r["samples"]).is_file() for r in csv.DictReader(f))
    with (out / "paired_seeds.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["contrast"] == "C4-C3"]
    assert len(rows) == 2 and all(row["contrast"] == "C4-C3" for row in rows)
    assert all(float(row["difference"]) == float(row["left"]) - float(row["right"]) for row in rows)
    item = tmp_path / final[0]["id"] / "result.json"
    changed = json.loads(item.read_text())
    changed["rows"][0]["reference_split"] = "val"
    item.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="Changed"):
        export(tmp_path, study)


def test_interruption_preserves_candidate_weights(tmp_path, monkeypatch):
    study = mini(tmp_path)
    job = next(j for j in study["jobs"] if j["method"] == "C3")
    pairs, remaining = cp._pairs, 4

    def interrupt(*args, **kwargs):
        nonlocal remaining
        remaining -= 1
        if not remaining:
            raise InterruptedError
        return pairs(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(cp, "_pairs", interrupt)
        with pytest.raises(InterruptedError):
            worker.run(tmp_path, study, job, device="cpu")
    resumed = worker.run(tmp_path, study, job, device="cpu", resume=True)
    fresh = worker.run(tmp_path / "fresh", study, job, device="cpu")
    for file in fresh["checkpoints"]:

        def weights(base):
            return torch.load(base / job["id"] / file, weights_only=True, map_location="cpu")[
                "model_state"
            ]

        torch.testing.assert_close(weights(tmp_path), weights(tmp_path / "fresh"), rtol=0, atol=0)
    assert [r["generated"] for r in resumed["rows"]] == [r["generated"] for r in fresh["rows"]]


def test_protocol_order_lock_pairing_and_archive_guard(tmp_path):
    study = mini(tmp_path)
    job = study["jobs"][0]
    with FileLock(str(tmp_path / job["id"] / "worker.lock")), pytest.raises(Timeout):
        worker.run(tmp_path, study, job, device="cpu")
    result = worker.run(tmp_path, study, job, device="cpu")
    row = result["rows"][0]
    for key in ("schedule", "degree_hh_sha256"):
        seen = {}
        plan.check_pairing(seen, job, row)
        with pytest.raises(ValueError, match="Unpaired"):
            plan.check_pairing(seen, job, dict(row, **{key: "other"}))
    with (tmp_path / "fixture/community.npz").open("ab") as f:
        f.write(b"tampered")
    with pytest.raises(ValueError, match="Dataset changed"):
        worker.run(tmp_path, study, study["jobs"][1])


def test_shared_metric_parity_isolates_and_size_order(tmp_path):
    study = mini(tmp_path)
    data = cd.load_dataset(study["data"]["community"]["path"])
    draws = [
        np.zeros((5, 5), dtype=np.uint8),
        nx.to_numpy_array(nx.disjoint_union(nx.path_graph(3), nx.path_graph(4)), dtype=np.uint8),
    ]
    path = tmp_path / "draws.npz"
    sizes = [5, 7]
    save_graphs(path, draws, sizes)
    graphs = read_graphs(path, sizes)
    with pytest.raises(ValueError, match="Reordered"):
        read_graphs(path, sizes[::-1])
    refs = data.connected_splits["test"]
    external = structure_scores([graphs], data, refs)[0]
    typed = [(np.zeros(len(a)), a) for a in draws]
    af4 = paired_structure([typed, typed], [a.sum(1) for a in draws], data, refs)[0]
    assert external == {k: af4[k] for k in external}
    assert external["generated_count"] == 2 and external["connected_fraction"] == 0
    assert "degree_condition_mae" not in external
    assert external["size_tv"] == 0.5
    with pytest.raises(ValueError):
        save_graphs(path, draws, [5])
    with pytest.raises(ValueError):
        save_graphs(path, [np.eye(5)], [5])


def test_statistics_and_missing_rows():
    assert summarize([0, 1, 2], 3) == (1, 1)
    assert summarize([0, 1], 3) == (None, None)
    assert summarize([None, 1, 2], 3) == (None, None)


def test_five_seed_paper_panels_and_contrast_units(tmp_path):
    """Known scores exercise the complete table layout without production training."""
    spec = plan.experiment(Path("configs/paper/study_v1.yaml"))
    names = [*spec["datasets"], "qm9"]
    data = {
        name: dict(counts=dict(test=22, sensitivity=0 if name == "grid" else 21)) for name in names
    }
    records = {}
    for i, seed in enumerate(spec["reporting_seeds"]):
        for name in names:
            molecule = name == "qm9"
            methods = (
                spec["qm9"]["policies"] if molecule else [*spec["policies"], *spec["baselines"]]
            )
            for method in methods:
                if molecule:
                    result = dict(radical_free_validity=0.5 + (0.01 * i if method == "B2" else 0))
                else:
                    result = dict(avg_mmd=0.5 - (0.01 * i if method == "C4" else 0))
                item = dict(
                    epoch=10,
                    retained=1.0,
                    training_seconds=1.0,
                    sampling_seconds=1.0,
                    job_id="synthetic",
                    samples="fixture",
                    generated=result,
                )
                records[name, method, seed, "test"] = item
                if not molecule:
                    records[name, method, seed, "sensitivity"] = dict(
                        item, generated=None if name == "grid" else result
                    )
    _tables(tmp_path, dict(spec=spec, data=data), records, [], 100000)

    def rows(key):
        with (tmp_path / (key + ".csv")).open(encoding="utf8") as file:
            return list(csv.DictReader(file))

    assert {r["dataset"] for r in rows("main")} == {"ego", "grid", "collab", "imdb_binary"}
    assert {r["dataset"] for r in rows("supplement")} == {
        "community",
        "planar",
        "mutag",
        "proteins",
    }
    assert len(rows("main")) == len(rows("supplement")) == 28
    assert len(rows("external")) == 16
    assert {r["contrast"] for r in rows("external")} == {"C4-EDGE", "C4-DiGress"}
    ablation = [r for r in rows("ablation") if r["contrast"] == "C4-C3"]
    assert len(ablation) == 8
    assert float(ablation[0]["mean"]) == pytest.approx(-0.02)
    assert float(ablation[0]["sd"]) == pytest.approx(np.std(np.arange(5) / 100, ddof=1))
    assert float(rows("qm9_paired")[0]["mean"]) == pytest.approx(2.0)
    assert len(rows("paired_seeds")) == (8 * 6 + 1) * 5
    grid = [r for r in rows("sensitivity") if r["dataset"] == "grid"]
    assert len(grid) == 7 and all(r["eligible"] == "0" and not r["avg_mmd_mean"] for r in grid)
    assert "100,000 of 100,000" in (tmp_path / "tables.md").read_text(encoding="utf8")


def test_grid_empty_sensitivity_keeps_all_primary_references(tmp_path):
    study = mini(tmp_path)
    info = study["data"]["community"]
    data = cd.load_dataset(info["path"])
    # Both current test sizes (5, 8) lie outside this reduced bank.
    data.connected_splits["train"] = np.array([1, 2])
    info["hashes"]["sensitivity"] = cp.index_hash([])
    row = worker.score_batch(
        tmp_path, None, None, data, {}, info, 1, ("sensitivity", 0, 7, 0), None, None, False
    )
    assert row["generated"] is None and row["retained"] == 0
    requests = list(
        plan.requests(
            dict(phase="reporting", seed=101, dataset="grid"),
            study["spec"],
            {"counts": {"test": 22, "sensitivity": 0}},
        )
    )
    assert [(mode, count) for mode, _, _, count in requests] == [("test", 22), ("sensitivity", 0)]


def test_candidate_order_and_earliest_tie(tmp_path, monkeypatch):
    study = mini(tmp_path)

    def tied(root, plan_, job, files=False):
        return dict(
            fingerprint=job["id"],
            rows=[
                dict(
                    count=1,
                    mode="val",
                    repeat=0,
                    schedule="same",
                    degree_hh_sha256="paired",
                    epoch=epoch,
                    generated=dict(avg_mmd=value),
                )
                for epoch, value in [(3, 0.2), (1, 0.3), (2, 0.2)]
            ],
        )

    monkeypatch.setattr(plan, "check_result", tied)
    assert plan.select(tmp_path, study)["epochs"] == {"community/AF4": 2}


def test_short_baseline_counts_are_rejected(tmp_path):
    cfg = tmp_path / "fixture"
    study = plan.build(fixture(cfg, external=True))
    jobs = plan.phase_jobs(study, "validation")
    assert {j["method"] for j in jobs} == {"EDGE", "DiGress", "C3", "C4", "random", "HH", "CF"}
    job = next(j for j in jobs if j["method"] == "EDGE")
    path = tmp_path / job["id"] / "result.json"
    plan.signed(
        path,
        dict(
            job=job,
            study=study["fingerprint"],
            selection=None,
            checkpoints={f"train/epoch_{e}.pt": "hash" for e in job["epochs"]},
            rows=[],
        ),
    )
    with pytest.raises(ValueError, match="Missing checkpoint"):
        plan.check_result(tmp_path, study, job)
