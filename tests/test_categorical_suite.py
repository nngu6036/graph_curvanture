"""Artifact fixtures verify selection and orchestration without fitting models."""
from copy import deepcopy
import json
from pathlib import Path
import shutil

import pytest
import yaml

from scripts import categorical_suite as cat
from scripts import run_experiments as runner
from scripts import select_flow as selector
from scripts import summarize_results as summary


def args(suite, root, **changes):
    from argparse import Namespace

    values = dict(
        suite=str(suite),
        output_root=str(root),
        split="val",
        execute=False,
        source_batch_size=None,
        source_iterations=None,
        ode_steps=None,
        selection=None,
        score_existing=False,
        resume_run=None,
    )
    values.update(changes)
    return Namespace(**values)


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=True), encoding="utf-8")


def fixture_suite(tmp_path, purpose="pilot", seeds=(7, 17, 27), variants=None):
    datasets = []
    for name in ("alpha", "beta"):
        path = tmp_path / f"{name}.yaml"
        cfg = dict(
            extends=str(cat.REPOSITORY / "configs/categorical/base.yaml"),
            dataset=dict(
                kind="categorical_sbm",
                name=name,
                path=str(tmp_path / f"data/{name}.npz"),
                num_nodes=20,
                count=10,
                seed=42,
                split_seed=1234,
            ),
        )
        path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        datasets.append(str(path))
    suite = dict(
        kind="categorical_suite",
        purpose=purpose,
        datasets=datasets,
        variants=variants or ["A1", "B2"],
        seeds=list(seeds),
        overrides=dict(
            categorical=dict(train_limit=4, val_limit=2, profile_epochs=1),
            training=dict(epochs=2, batch_size=2),
            generation=dict(count=4, steps=4),
        ),
    )
    suite["flows" if purpose == "pilot" else "flow"] = (
        list(cat.FLOWS) if purpose == "pilot" else "selected"
    )
    path = tmp_path / "suite.yaml"
    path.write_text(yaml.safe_dump(suite), encoding="utf-8")
    root = tmp_path / "runs"
    selection = None
    if purpose == "main":
        from af4_flow.config import load_config, merge

        selected_cfg = merge(load_config(datasets[0]), suite["overrides"])
        selection = tmp_path / "chosen.json"
        put(
            selection,
            dict(
                reference_split="val",
                selected_flow="continuous",
                frozen_settings=cat.frozen_settings(selected_cfg),
            ),
        )
    plan = runner.make_plan(args(path, root, selection=str(selection) if selection else None))
    return path, root, plan, selection


def populate(plan):
    for item in plan:
        cfg, run = item["config"], item["run_dir"]
        checkpoint = run / "train/best.pt"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(item["name"].encode())
        config_path = checkpoint.with_name("config.yaml")
        config_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        dataset = Path(cfg["dataset"]["path"])
        dataset.parent.mkdir(parents=True, exist_ok=True)
        dataset.write_bytes(cfg["dataset"]["name"].encode())
        dataset_hash = cat.digest(dataset)
        seed, flow, variant = (
            cfg["training"]["seed"],
            cfg["categorical"]["flow"],
            cfg["categorical"]["variant"],
        )
        val_hash = cat.hash_json([cfg["dataset"]["name"], "val"])
        training = dict(
            status="complete",
            dataset_sha256=dataset_hash,
            checkpoint_sha256=cat.digest(checkpoint),
            config_sha256=cat.digest(config_path),
            seed=seed,
            flow=flow,
            variant=variant,
            pair_sha256=cat.hash_json([cfg["dataset"]["name"], variant, seed]),
            predictor_sha256=cat.hash_json([cfg["dataset"]["name"], seed]),
            train_subset_sha256=cat.hash_json([cfg["dataset"]["name"], "train"]),
            val_subset_sha256=val_hash,
            updates=4,
            examples=8,
            parameters=50,
            splits=dict(train=4, val=2, test=2),
            train_seconds=1.0,
            checkpoint_selection="fixed final update",
        )
        put(checkpoint.with_name("manifest.json"), training)
        samples = item["generation_dir"] / "samples.npz"
        samples.parent.mkdir(parents=True)
        samples.write_bytes(item["name"].encode())
        generation = dict(
            checkpoint=str(checkpoint),
            checkpoint_sha256=cat.digest(checkpoint),
            dataset_sha256=dataset_hash,
            samples_sha256=cat.digest(samples),
            generation=cfg["generation"],
            network_evaluations_per_sample=4,
            source_sha256=cat.hash_json([cfg["dataset"]["name"], variant, seed, "source"]),
            hardware="fixture_cpu",
            mean_seconds_per_sample=0.1 if flow == "continuous" else 0.2,
            end_to_end_sampling_seconds=0.4 if flow == "continuous" else 0.8,
        )
        put(samples.with_name("manifest.json"), generation)
        source = {metric: 0.5 for metric in cat.STRUCTURE + cat.CATEGORIES}
        source.update(generated_count=4, reference_count=2, train_count=4)
        generated = {
            metric: 2.0 if flow == "continuous" else 1.0 for metric in cat.STRUCTURE + cat.CATEGORIES
        }
        generated.update(generated_count=4, reference_count=2, train_count=4)
        put(
            samples.with_name("metrics_val.json"),
            dict(
                reference_split="val",
                dataset_sha256=dataset_hash,
                val_indices_sha256=val_hash,
                generated=generated,
                source_only=source,
                timing=dict(
                    mean_seconds_per_sample=generation["mean_seconds_per_sample"],
                    end_to_end_sampling_seconds=generation["end_to_end_sampling_seconds"],
                    network_evaluations_per_sample=4,
                ),
            ),
        )


@pytest.fixture
def pilot(tmp_path):
    suite, root, plan, _ = fixture_suite(tmp_path)
    populate(plan)
    runner._suite_manifest(plan)
    return suite, root, plan


def test_declared_main_has_42_jobs_per_seed_and_dry_runs_do_not_write(tmp_path):
    from af4_flow.config import load_config, merge

    pilot_cfg = yaml.safe_load((cat.REPOSITORY / "configs/categorical/pilot.yaml").read_text())
    cfg = merge(load_config(cat.REPOSITORY / pilot_cfg["datasets"][0]), pilot_cfg["overrides"])
    selection = tmp_path / "selection.json"
    put(
        selection,
        dict(
            reference_split="val",
            selected_flow="continuous",
            frozen_settings=cat.frozen_settings(cfg),
            suite_sha256=cat.digest(cat.REPOSITORY / "configs/categorical/pilot.yaml"),
        ),
    )
    output = tmp_path / "main"
    call = args(cat.REPOSITORY / "configs/categorical/main.yaml", output, selection=str(selection))
    first, repeated = runner.make_plan(call), runner.make_plan(call)
    assert len(first) == 126
    assert len({p["name"] for p in first}) == 126
    assert [p["name"] for p in first] == [p["name"] for p in repeated]
    for seed in (7, 17, 27):
        assert sum(p["config"]["training"]["seed"] == seed for p in first) == 42
    assert not output.exists()


def test_pilot_grid_shared_predictor_cache_and_call_budgets(tmp_path):
    suite, root, plan, _ = fixture_suite(tmp_path)
    assert len(plan) == 24
    caches = {}
    for item in plan:
        cfg = item["config"]
        key = cfg["dataset"]["name"], cfg["training"]["seed"]
        caches.setdefault(key, set()).add(cfg["categorical"]["predictor_cache"])
        assert cfg["generation"]["method"] == (
            "euler" if cfg["categorical"]["flow"] == "continuous" else "categorical"
        )
        assert cfg["generation"]["steps"] == 4
    assert all(len(paths) == 1 for paths in caches.values())
    assert not root.exists()
    assert (
        len(
            runner.make_plan(
                args(cat.REPOSITORY / "configs/categorical/pilot_smoke.yaml", tmp_path / "smoke")
            )
        )
        == 8
    )


def test_main_requires_resolved_selection_and_frozen_protocol(tmp_path):
    suite, root, plan, selection = fixture_suite(tmp_path, "main", seeds=(7,))
    with pytest.raises(ValueError, match="requires --selection"):
        runner.make_plan(args(suite, root))
    value = cat.read_json(selection)
    value["selected_flow"] = None
    put(selection, value)
    with pytest.raises(ValueError, match="resolved flow"):
        runner.make_plan(args(suite, root, selection=str(selection)))
    value["selected_flow"] = "continuous"
    value["frozen_settings"]["generation"]["steps"] += 1
    put(selection, value)
    with pytest.raises(ValueError, match="frozen pilot"):
        runner.make_plan(args(suite, root, selection=str(selection)))


def test_balanced_selection_matches_worked_example_and_preserves_raw_differences(pilot):
    suite, root, plan = pilot
    for item in plan:
        path = item["generation_dir"] / "metrics_val.json"
        metrics = cat.read_json(path)
        continuous = item["config"]["categorical"]["flow"] == "continuous"
        for group, won in ((cat.STRUCTURE, 3), (cat.CATEGORIES, 1)):
            for i, name in enumerate(group):
                metrics["generated"][name] = 1.0 if (i < won) == continuous else 2.0
        put(path, metrics)
    selected, table = selector.select(root, suite)
    assert selected["selected_flow"] == "continuous"
    assert selected["scores"]["continuous"] == pytest.approx(0.5 * 3 / 4 + 0.5 / 3)
    assert selected["comparison_count"] == 12
    assert selected["flow_fit_count"] == 24
    assert len(table) == 84
    assert all(row["discrete_minus_continuous"] == row["discrete"] - row["continuous"] for row in table)


def test_quality_tie_uses_timing_and_reports_unresolved_tie(pilot):
    suite, root, plan = pilot
    for item in plan:
        path = item["generation_dir"] / "metrics_val.json"
        value = cat.read_json(path)
        for name in cat.STRUCTURE + cat.CATEGORIES:
            value["generated"][name] = 1.0
        put(path, value)
    result, _ = selector.select(root, suite)
    assert result["selected_flow"] == "continuous"
    assert "median" in result["reason"]
    for item in plan:
        path = item["generation_dir"] / "manifest.json"
        value = cat.read_json(path)
        value["mean_seconds_per_sample"] = 0.1
        put(path, value)
    result, _ = selector.select(root, suite)
    assert result["selected_flow"] is None


@pytest.mark.parametrize(
    "problem",
    [
        "missing",
        "duplicate",
        "test",
        "budget",
        "pair",
        "source",
        "hardware",
        "nonfinite",
        "checkpoint_rule",
    ],
)
def test_selection_rejects_invalid_comparisons(pilot, problem):
    suite, root, plan = pilot
    item = next(p for p in plan if p["config"]["categorical"]["flow"] == "discrete")
    path = item["generation_dir"] / "metrics_val.json"
    if problem == "missing":
        path.unlink()
    elif problem == "duplicate":
        shutil.copytree(item["run_dir"], root / "duplicate")
    elif problem in {"test", "nonfinite"}:
        value = cat.read_json(path)
        if problem == "test":
            value["reference_split"] = "test"
        else:
            value["generated"]["node_type_mmd2"] = float("nan")
        put(path, value)
    elif problem in {"pair", "checkpoint_rule"}:
        path = item["run_dir"] / "train/manifest.json"
        value = cat.read_json(path)
        value["pair_sha256" if problem == "pair" else "checkpoint_selection"] = "changed"
        put(path, value)
    else:
        path = item["generation_dir"] / "manifest.json"
        value = cat.read_json(path)
        key = {
            "budget": "network_evaluations_per_sample",
            "source": "source_sha256",
            "hardware": "hardware",
        }[problem]
        value[key] = 99 if problem == "budget" else "changed"
        put(path, value)
    with pytest.raises(ValueError):
        selector.select(root, suite)


def test_selection_files_are_immutable_and_do_not_change_inputs(pilot, tmp_path):
    suite, root, plan = pilot
    artifacts = [p["run_dir"] / "train/best.pt" for p in plan] + [
        p["generation_dir"] / "samples.npz" for p in plan
    ]
    before = [cat.digest(p) for p in artifacts]
    output = tmp_path / "selection.json"
    selector.write_selection(root, suite, output)
    assert output.with_suffix(".comparisons.csv").exists()
    saved = output.read_bytes()
    with pytest.raises(FileExistsError):
        selector.write_selection(root, suite, output)
    assert output.read_bytes() == saved
    assert [cat.digest(p) for p in artifacts] == before


def test_summaries_keep_seed_groups_and_export_paired_source_and_final_metrics(pilot, tmp_path):
    suite, root, plan = pilot
    rows, names = summary.collect(root, "val")
    groups = summary.aggregate(rows, names)
    assert len(groups) == 8
    assert all(row["seed_count"] == 3 for row in groups)
    pairs, missing = summary.categorical_pairs(root, "val")
    assert len(pairs) == 12 * 7 * 2
    assert {row["population"] for row in pairs} == {"source_only", "generated"}
    assert not missing
    destination = tmp_path / "summary"
    summary.main(["--output-root", str(root), "--destination", str(destination)])
    assert all(
        (destination / name).exists()
        for name in (
            "runs.csv",
            "aggregate.csv",
            "paired_differences.csv",
            "missing_runs.csv",
            "missing_pairs.csv",
        )
    )
    with pytest.raises(SystemExit) as error:
        summary.main(["--output-root", str(root), "--destination", str(destination)])
    assert error.value.code == 2


def test_main_contrasts_and_missing_runs_are_explicit(tmp_path):
    suite, root, plan, selection = fixture_suite(
        tmp_path, "main", seeds=(7,), variants=list(cat.VARIANTS)
    )
    populate(plan)
    runner._suite_manifest(plan)
    pairs, absent_pairs = summary.categorical_pairs(root, "val")
    assert {row["contrast"] for row in pairs} == {name for name, _, _ in cat.CONTRASTS}
    assert not absent_pairs
    (plan[0]["generation_dir"] / "metrics_val.json").unlink()
    rows, _ = summary.collect(root, "val")
    absent = summary.missing_runs(root, rows, "val")
    assert len(absent) == 1 and absent[0]["name"] == plan[0]["name"]


def test_score_existing_never_calls_train_or_generate_and_refuses_second_score(tmp_path, monkeypatch):
    suite, root, plan, selection = fixture_suite(tmp_path, "main", seeds=(7,))
    populate(plan)
    call = args(suite, root, selection=str(selection), score_existing=True, split="test")
    planned = runner.make_plan(call)
    import af4_flow.pipeline as pipeline

    def forbidden(*unused, **kwargs):
        raise AssertionError("Final scoring must not train or generate")

    monkeypatch.setattr(pipeline, "train", forbidden)
    monkeypatch.setattr(pipeline, "generate", forbidden)
    calls = []

    def evaluate(dataset, samples, split):
        calls.append((dataset, samples, split))
        output = Path(samples).with_name(f"metrics_{split}.json")
        put(output, {"reference_split": split})
        return output

    monkeypatch.setattr(pipeline, "evaluate", evaluate)
    runner.score_existing(planned)
    assert len(calls) == 4 and all(call[2] == "test" for call in calls)
    assert all((item["run_dir"] / "final_evaluation_test.json").exists() for item in plan)
    with pytest.raises(FileExistsError):
        runner.score_existing(planned)
    assert len(calls) == 4


def test_explicit_resume_reuses_completed_stages_without_modifying_artifacts(pilot, monkeypatch):
    suite, root, plan = pilot
    item = plan[0]
    item["resume"] = True
    output = item["run_dir"] / "diagnostics_val.json"
    put(output, dict(dataset_sha256=cat.digest(Path(item["config"]["dataset"]["path"]))))
    output.with_suffix(".jsonl").write_text("{}\n")
    import af4_flow.pipeline as pipeline

    def forbidden(*unused, **kwargs):
        raise AssertionError("Completed stages must not run again")

    for name in ("train", "generate", "evaluate", "diagnose"):
        monkeypatch.setattr(pipeline, name, forbidden)
    sample_hash = cat.digest(item["generation_dir"] / "samples.npz")
    runner.execute_categorical([item])
    assert cat.digest(item["generation_dir"] / "samples.npz") == sample_hash


def test_resume_selects_only_explicit_run_ids_in_a_partly_completed_suite(pilot):
    suite, root, plan = pilot
    selected = runner.make_plan(args(suite, root, resume_run=[plan[0]["name"]]))
    assert [item["name"] for item in selected] == [plan[0]["name"]]
    assert len(selected[0]["suite_runs"]) == 24
    runner._suite_manifest(selected)


def test_suite_tolerances_cannot_change_after_pilot_declaration(pilot):
    suite, root, _ = pilot
    value = yaml.safe_load(suite.read_text())
    value["selection"] = {"metric_tolerance": 100.0}
    suite.write_text(yaml.safe_dump(value))
    with pytest.raises(ValueError, match="changed after declaration"):
        selector.select(root, suite)


def test_prepared_synthetic_data_must_match_generator_configuration(tmp_path):
    import numpy as np

    cfg = {
        "dataset": dict(
            kind="categorical_sbm", name="tiny", path=str(tmp_path / "data.npz"), count=8, num_nodes=20
        )
    }
    metadata = dict(name="tiny", generator=deepcopy(cfg["dataset"]))
    with Path(cfg["dataset"]["path"]).open("wb") as stream:
        np.savez(stream, metadata=json.dumps(metadata))
    runner._check_prepared(cfg)
    cfg["dataset"]["num_nodes"] = 50
    with pytest.raises(ValueError, match="synthetic settings differ"):
        runner._check_prepared(cfg)


def test_reported_source_and_alignment_follow_the_actual_variant():
    assert cat.policy("B2") == ("af4+category_mixing", "FGW")
    assert cat.policy("C1") == ("random_legal_switches", "GW")
    assert cat.policy("C2") == ("category_mixing", "FGW")


def test_explicit_resume_recovers_a_running_training_stage(pilot, monkeypatch):
    suite, root, plan = pilot
    item = plan[0]
    manifest_path = item["run_dir"] / "train/manifest.json"
    manifest = cat.read_json(manifest_path)
    manifest["status"] = "running"
    put(manifest_path, manifest)
    selected = runner.make_plan(args(suite, root, resume_run=[item["name"]]))
    import af4_flow.pipeline as pipeline

    calls = []

    def train(config, directory, *, resume=False):
        calls.append((config, directory, resume))
        manifest["status"] = "complete"
        put(manifest_path, manifest)
        return Path(directory) / "best.pt"

    def forbidden(*unused, **kwargs):
        raise AssertionError("Completed generation/scoring stages must not run again")

    monkeypatch.setattr(pipeline, "train", train)
    for name in ("generate", "evaluate", "diagnose"):
        monkeypatch.setattr(pipeline, name, forbidden)
    put(item["run_dir"] / "diagnostics_val.json", {"dataset_sha256": manifest["dataset_sha256"]})
    runner.execute_categorical(selected)
    assert len(calls) == 1 and calls[0][2] is True


def test_resume_refuses_mismatched_completed_siblings(pilot):
    suite, root, plan = pilot
    manifest = plan[1]["generation_dir"] / "manifest.json"
    value = cat.read_json(manifest)
    value["samples_sha256"] = "changed"
    put(manifest, value)
    with pytest.raises(ValueError, match="Sample fingerprint"):
        runner.make_plan(args(suite, root, resume_run=[plan[0]["name"]]))


def test_main_rejects_selection_from_a_diagnostic_pilot(tmp_path):
    suite, root, plan, selection = fixture_suite(tmp_path, "main", seeds=(7,))
    value = yaml.safe_load(suite.read_text())
    required_pilot = cat.REPOSITORY / "configs/categorical/pilot.yaml"
    value["required_pilot"] = str(required_pilot)
    suite.write_text(yaml.safe_dump(value))
    record = cat.read_json(selection)
    record["suite_sha256"] = cat.digest(cat.REPOSITORY / "configs/categorical/pilot_smoke.yaml")
    put(selection, record)
    with pytest.raises(ValueError, match="required frozen pilot"):
        runner.make_plan(args(suite, root, selection=str(selection)))
    record["suite_sha256"] = cat.digest(required_pilot)
    put(selection, record)
    assert len(runner.make_plan(args(suite, root, selection=str(selection)))) == 4
