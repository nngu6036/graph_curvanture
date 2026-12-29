"""End-to-end tests of the four publication stages and the two flow variants."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from af4_flow import categorical, flows
from af4_flow.config import file_hash
from scripts import study_plan as plan, study_stages as stages, study_worker as worker
from scripts.rehearse_study import fixture
from scripts.study_report import _tables

CONFIG = Path("configs/paper/study.yaml")


def test_design_and_budgets():
    spec = plan.experiment(CONFIG)
    jobs = plan.jobs_for(spec)
    assert len({j["id"] for j in jobs}) == len(jobs) == 532
    assert sum(j["phase"] == "validation" for j in jobs) == 152
    assert sum(j["phase"] == "reporting" for j in jobs) == 380
    assert spec["molecular"]["training"]["batch_size"] == 64
    assert spec["molecular"]["training"]["epochs"] == 200
    assert spec["unlabelled"]["generation"]["count"] == 1024
    assert spec["qm9"]["epochs"] == [50, 100, 200]
    assert spec["validation_seeds"] == [37, 47]
    assert spec["reporting_seeds"] == [101, 211, 307, 401, 503]
    counts = dict(test=22, sensitivity=0, val=15)
    totals = {"qm9": 0, "graphs": 0}
    for j in jobs:
        molecule = j["dataset"] == "qm9"
        requests = list(plan.requests(j, spec, dict(counts=counts)))
        if j["phase"] == "validation":
            assert len(requests) == 3 and all(r[0] == "val" and r[3] == 15 for r in requests)
        else:
            totals["qm9" if molecule else "graphs"] += requests[0][3]
            assert requests[0][3] == (10000 if molecule else 1024)
            assert len(requests) == (1 if molecule else 2)
        if j["method"] in plan.METHODS:
            assert "flow" not in j
            continue
        if j["flow"] == "continuous":
            assert j["method"] in (["B2", "C2"] if molecule else ["C3", "C4"])
        cfg = worker.configuration(
            dict(spec=spec, fingerprint="test", data={j["dataset"]: dict(path="unused")}),
            j,
            Path("unused"),
            j["epochs"],
            "cpu",
        )
        assert cfg["generation"]["method"] == (
            "euler" if j["flow"] == "continuous" else "categorical"
        )
        assert cfg["generation"]["steps"] == 32
    assert totals == dict(qm9=200000, graphs=368640)
    assert len(plan.jobs_for(plan.experiment(CONFIG, "qm9"))) == 28
    assert len(plan.jobs_for(plan.experiment(CONFIG, "grid"))) == 63


@pytest.mark.parametrize("method, calls", [("euler", 3), ("heun", 6)])
def test_binary_continuous_has_zero_node_velocity(method, calls):
    model = flows.GraphFlow(1, 2, hidden=8, layers=1, pair_only=True)
    x = torch.ones(4, 1)
    edges = torch.zeros(6, 2)
    edges[:, 0] = 1
    d = torch.ones(4)
    src = (x, edges)
    node_loss, pair_loss = flows.flow_losses(model, src, src, d, 0.25, "continuous")
    assert node_loss.item() == 0
    pair_loss.backward()
    assert model.pair_head[0].weight.grad is not None
    seen = []
    model.register_forward_pre_hook(lambda _, args: seen.append(args[0][0].clone()))
    (nodes, a), number = flows.sample(model, src, d, 3, "continuous", method)
    assert len(seen) == number == calls and all(torch.equal(z, x) for z in seen)
    assert not nodes.any() and not a.diagonal().any() and np.array_equal(a, a.T)


def create_study(root):
    config = fixture(root / "fixture", dual=True)
    stages.main("prepare", "test", ["--root", str(root), "--config", str(config)])
    return plan.load_plan(root)


def read_csv(root, name):
    with (root / "tables" / (name + ".csv")).open(encoding="utf8") as file:
        return list(csv.DictReader(file))


def test_four_commands_share_training_sources_and_keep_references(tmp_path, monkeypatch):
    study = create_study(tmp_path)
    args = ["--root", str(tmp_path), "--device", "cpu"]
    val = plan.phase_jobs(study, "validation")
    with pytest.raises(ValueError, match="Missing training sources"):
        worker.run(tmp_path, study, val[0], stage="train")
    with pytest.raises(ValueError, match="Missing training receipt"):
        worker.run(tmp_path, study, val[0], stage="evaluate")
    with pytest.raises(ValueError, match="selection"):
        stages.main("sources", "test", args + ["--phase", "reporting"])
    for phase in plan.PHASES:
        flags = args + ["--phase", phase]
        stages.main("sources", "test", flags)
        folder = tmp_path / "sources" / phase / "community"
        assert len(list(folder.glob("*/*/manifest.json"))) == 5 * len(
            study["spec"][phase + "_seeds"]
        )

        def forbidden(*args, **kwargs):
            pytest.fail("Unexpected recomputation in a later stage")

        with monkeypatch.context() as mp:
            mp.setattr(categorical, "build_source", forbidden)
            stages.main("train", "test", flags)
        assert not list((tmp_path / phase).rglob("samples.npz"))
        with monkeypatch.context() as mp:
            mp.setattr(worker, "_fit", forbidden)
            stages.main("evaluate", "test", flags)
            mp.setattr("scripts.run_poc.generate", forbidden)
            stages.main("evaluate", "test", flags + ["--replay", "--index", "0", "--no-reduce"])
    assert len(read_csv(tmp_path, "supplement")) == 2
    assert len(read_csv(tmp_path, "source_ablation")) == 7
    assert len(read_csv(tmp_path, "flow")) == 2
    assert len(read_csv(tmp_path, "ablation")) == 5
    assert {r["method"] for r in read_csv(tmp_path, "supplement")} == {"C4-CFM", "C4-DFM"}
    primary = [r for r in read_csv(tmp_path, "per_seed") if r["mode"] == "test"]
    assert all(r["reference_count"] == "2" and r["generated_count"] == "8" for r in primary)
    assert all(r["eligible"] == "1" for r in read_csv(tmp_path, "sensitivity"))
    results = [
        json.loads((tmp_path / j["id"] / "result.json").read_text())
        for j in val
        if j["method"] == "C4"
    ]
    assert len(results) == 2
    a, b = [r["rows"][0] for r in results]
    for k in ("source_sha256", "training_pairs_sha256", "degree_hh_sha256"):
        assert a[k] == b[k]
        seen = {}
        plan.check_pairing(seen, results[0]["job"], a)
        with pytest.raises(ValueError, match="Unpaired"):
            plan.check_pairing(seen, results[1]["job"], dict(b, **{k: "wrong"}))


def test_source_restart_and_tampering(tmp_path, monkeypatch):
    study = create_study(tmp_path)
    job = plan.phase_jobs(study, "validation")[0]
    bank = tmp_path / "sources/validation/community/HH/seed37"
    original = categorical.build_source
    calls = 0

    def interrupt(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 4:
            raise InterruptedError
        return original(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(categorical, "build_source", interrupt)
        with pytest.raises(InterruptedError):
            worker.run(tmp_path, study, job, stage="sources")
    shard = bank / "epoch_1.npz"
    checksum = file_hash(shard)
    worker.run(tmp_path, study, job, stage="sources")
    assert checksum == file_hash(shard) and len(list(bank.glob("*.npz"))) == 3
    with shard.open("ab") as altered:
        altered.write(b"altered")
    with pytest.raises(ValueError, match="Changed source shard"):
        worker.run(tmp_path, study, job, stage="train")


def test_full_table_groups_and_no_pilot_mix(tmp_path):
    spec = plan.experiment(CONFIG)
    layouts = {
        name: dict(counts=dict(test=22, sensitivity=0)) for name in [*spec["datasets"], "qm9"]
    }
    dest = tmp_path / "tables"
    dest.mkdir()
    _tables(dest, dict(spec=spec, data=layouts), {}, ["incomplete"], 0)
    assert len(read_csv(tmp_path, "main")) == len(read_csv(tmp_path, "supplement")) == 16
    assert {r["method"] for r in read_csv(tmp_path, "main")} == {
        "C4-CFM",
        "C4-DFM",
        "DiGress",
        "EDGE",
    }
    assert len(read_csv(tmp_path, "source_ablation")) == 8 * 7
    assert len(read_csv(tmp_path, "external")) == 8 * 4
    assert len(read_csv(tmp_path, "qm9")) == 8
    assert len(read_csv(tmp_path, "qm9_paired")) == 2
    assert len(read_csv(tmp_path, "flow")) == 18
    assert all(not r["mean"] for r in read_csv(tmp_path, "paired"))
    assert "0 of 200,000" in (dest / "tables.md").read_text(encoding="utf8")
