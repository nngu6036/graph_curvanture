#!/usr/bin/env python3
"""Plan or execute experiment/seed combinations without shell commands."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import re
import sys

import yaml

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))
sys.path.insert(0, str(REPOSITORY))

from af4_flow.config import load_config, merge
from scripts import categorical_suite as cat


def repository_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (REPOSITORY / path).resolve()


def make_plan(args: argparse.Namespace) -> list[dict]:
    suite_path = repository_path(args.suite)
    suite = yaml.safe_load(suite_path.read_text(encoding="utf-8"))
    if isinstance(suite, dict) and suite.get("kind") == "categorical_suite":
        return categorical_plan(args, suite_path)
    if not isinstance(suite, dict) or not isinstance(suite.get("configs"), list) or not suite["configs"]:
        raise ValueError("Suite must contain a nonempty configs list")
    seeds = suite.get("seeds")
    if not isinstance(seeds, list) or not seeds or any(type(seed) is not int or seed < 0 for seed in seeds):
        raise ValueError("Suite must contain nonnegative integer seeds")
    if args.source_batch_size is not None and args.source_batch_size < 1:
        raise ValueError("--source-batch-size must be positive")
    if args.source_iterations is not None and args.source_iterations < 0:
        raise ValueError("--source-iterations must be nonnegative")
    if args.ode_steps is not None and args.ode_steps < 1:
        raise ValueError("--ode-steps must be positive")
    output_root = repository_path(args.output_root)
    plan, names = [], set()
    datasets: dict[Path, dict] = {}
    for config_name in suite["configs"]:
        path = repository_path(config_name)
        base = load_config(path)
        for field in ("path", "input"):
            if base["dataset"].get(field):
                base["dataset"][field] = str(repository_path(base["dataset"][field]))
        dataset_path = Path(base["dataset"]["path"])
        if dataset_path in datasets and datasets[dataset_path] != base["dataset"]:
            raise ValueError(f"Different dataset settings share prepared path {dataset_path}")
        datasets[dataset_path] = base["dataset"]
        if args.source_batch_size is not None:
            base["source"]["batch_size"] = args.source_batch_size
        if args.source_iterations is not None:
            base["source"]["iterations"] = args.source_iterations
        if args.ode_steps is not None:
            base["generation"]["steps"] = args.ode_steps
        for seed in seeds:
            config = deepcopy(base)
            config["training"]["seed"] = seed
            config["generation"]["seed"] = seed + 10000
            batch = int(config["source"]["batch_size"])
            iterations = int(config["source"]["iterations"])
            steps = int(config["generation"]["steps"])
            name = f"{path.stem}_seed{seed}_B{batch}_K{iterations}_steps{steps}"
            if name in names:
                raise ValueError(f"Duplicate run name: {name}")
            names.add(name)
            run = output_root / name
            plan.append({"name": name, "config": config, "config_path": path,
                         "run_dir": run, "split": args.split,
                         "generation_dir": run / f"generation_seed{seed + 10000}"})
    collisions = [str(item["run_dir"]) for item in plan if item["run_dir"].exists()]
    if collisions:
        raise FileExistsError("Run paths already exist; choose a fresh --output-root:\n" + "\n".join(collisions))
    return plan


def categorical_plan(args: argparse.Namespace, suite_path: Path) -> list[dict]:
    suite = cat.load_suite(suite_path)
    selected = None
    selection_path = getattr(args, "selection", None)
    if suite["purpose"] == "main":
        if not selection_path:
            raise ValueError("Main categorical suite requires --selection from validation pilot results")
        selection_path = repository_path(selection_path)
        selected = cat.read_json(selection_path)
        if selected.get("reference_split") != "val" or selected.get("selected_flow") not in cat.FLOWS:
            raise ValueError("Selection must name a resolved flow chosen on validation only")
        if suite.get("required_pilot"):
            required_pilot = repository_path(suite["required_pilot"])
            if selected.get("suite_sha256") != cat.digest(required_pilot):
                raise ValueError(f"Selection is not from the required frozen pilot: {required_pilot}")
        flows = [selected["selected_flow"]]
    else:
        flows = suite.get("flows")
        if not isinstance(flows, list) or set(flows) != set(cat.FLOWS) or len(flows) != 2:
            raise ValueError("Pilot must compare continuous and discrete flows exactly once")
        if args.split != "val":
            raise ValueError("Pilot flow selection uses validation references only")
    if args.split == "test" and not getattr(args, "score_existing", False):
        raise ValueError("Categorical test scoring requires --score-existing; it never trains or regenerates")
    output_root = repository_path(args.output_root)
    plan, names, datasets = [], set(), {}
    for config_name in suite["datasets"]:
        path = repository_path(config_name)
        base = merge(load_config(path), suite.get("overrides", {}))
        if base["dataset"].get("kind") not in {"categorical_sbm", "categorical_molecules"}:
            raise ValueError(f"Categorical suite requires a categorical dataset: {path}")
        for field in ("path", "input"):
            if base["dataset"].get(field):
                base["dataset"][field] = str(repository_path(base["dataset"][field]))
        dataset_path = Path(base["dataset"]["path"])
        if dataset_path in datasets and datasets[dataset_path] != base["dataset"]:
            raise ValueError(f"Different dataset settings share prepared path {dataset_path}")
        datasets[dataset_path] = deepcopy(base["dataset"])
        dataset_name = base["dataset"]["name"]
        if not isinstance(dataset_name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", dataset_name):
            raise ValueError("Dataset names must be safe, distinct filename components")
        for flag, section, key, minimum in (("source_batch_size", "source", "batch_size", 1),
                                           ("source_iterations", "source", "iterations", 0),
                                           ("ode_steps", "generation", "steps", 1)):
            value = getattr(args, flag, None)
            if value is not None:
                if value < minimum:
                    raise ValueError(f"--{flag.replace('_', '-')} must be at least {minimum}")
                base[section][key] = value
        if suite["purpose"] == "pilot":
            for field in ("train_limit", "val_limit"):
                if type(base.get("categorical", {}).get(field)) is not int or base["categorical"][field] < 1:
                    raise ValueError(f"Pilot requires positive categorical.{field}")
        elif selected.get("frozen_settings") != cat.frozen_settings(base):
            raise ValueError(f"Main settings differ from frozen pilot protocol: {path}")
        for variant in suite["variants"]:
            for seed in suite["seeds"]:
                for flow in flows:
                    config = deepcopy(base)
                    categorical = config.setdefault("categorical", {})
                    categorical.update(flow=flow, variant=variant,
                        predictor_cache=str(output_root/"predictors"/dataset_name/f"seed{seed}.pt"))
                    if selected is not None:
                        categorical["selection_sha256"] = cat.digest(selection_path)
                    config["training"]["seed"] = seed
                    config["generation"].update(seed=seed+10000, method="euler" if flow == "continuous" else "categorical")
                    config.setdefault("experiment", {}).update(name=f"{dataset_name}_{variant}_{flow}", suite=suite["purpose"])
                    name = (f"{dataset_name}_{variant}_{flow}_seed{seed}_B{config['source']['batch_size']}"
                            f"_K{config['source']['iterations']}_steps{config['generation']['steps']}")
                    if name in names:
                        raise ValueError(f"Duplicate run name: {name}")
                    names.add(name)
                    run = output_root/name
                    plan.append({"kind": "categorical", "purpose": suite["purpose"], "name": name,
                        "config": config, "config_path": path, "suite_path": suite_path,
                        "run_dir": run, "split": args.split,
                        "generation_dir": run/f"generation_seed{seed+10000}",
                        "selection_path": selection_path, "resume": False})
    resumes = set(getattr(args, "resume_run", None) or [])
    if resumes - names:
        raise ValueError(f"Unknown --resume-run IDs: {sorted(resumes-names)}")
    expected_runs = [{"name": p["name"], "dataset": p["config"]["dataset"]["name"],
        "variant": p["config"]["categorical"]["variant"], "flow": p["config"]["categorical"]["flow"],
        "seed": p["config"]["training"]["seed"], "config_sha256": cat.hash_json(p["config"])} for p in plan]
    if resumes and not getattr(args, "score_existing", False):
        for item in plan:
            if item["name"] in resumes or not item["run_dir"].exists():
                continue
            metrics = item["generation_dir"]/"metrics_val.json"
            if not metrics.exists():
                raise ValueError(f"Another existing run is incomplete; include its explicit --resume-run ID: {item['name']}")
            completed = cat.checked_run(metrics, "val")
            if completed["config"] != item["config"]:
                raise ValueError(f"Completed run config differs from suite: {item['name']}")
        plan = [item for item in plan if item["name"] in resumes]
    for item in plan:
        item["suite_runs"] = expected_runs
        item["resume"] = item["name"] in resumes
        if item["run_dir"].exists() and not (item["resume"] or getattr(args, "score_existing", False)):
            raise FileExistsError(f"Run exists: {item['run_dir']}; use a fresh root or explicit --resume-run ID")
        if getattr(args, "score_existing", False) and not item["run_dir"].exists():
            raise FileNotFoundError(f"Missing completed run for --score-existing: {item['run_dir']}")
    return plan


def _suite_manifest(plan: list[dict]) -> None:
    root = plan[0]["run_dir"].parent
    path = root/"suite_manifest.json"
    record = {"schema_version": 1, "purpose": plan[0]["purpose"],
        "suite_path": str(plan[0]["suite_path"]), "suite_sha256": cat.digest(plan[0]["suite_path"]),
        "selection_sha256": cat.digest(plan[0]["selection_path"]) if plan[0]["selection_path"] else None,
        "expected_runs": plan[0].get("suite_runs") or [{"name": p["name"], "dataset": p["config"]["dataset"]["name"],
            "variant": p["config"]["categorical"]["variant"], "flow": p["config"]["categorical"]["flow"],
            "seed": p["config"]["training"]["seed"], "config_sha256": cat.hash_json(p["config"])} for p in plan]}
    if path.exists():
        if cat.read_json(path) != record:
            raise ValueError("Existing suite manifest has different settings; choose a fresh output root")
    else:
        root.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def execute_categorical(plan: list[dict]) -> None:
    from af4_flow.categorical_data import prepare_dataset
    from af4_flow.pipeline import diagnose, evaluate, generate, train
    _suite_manifest(plan)
    for number, item in enumerate(plan, 1):
        config, run = item["config"], item["run_dir"]
        dataset = Path(config["dataset"]["path"])
        print(f"[{number}/{len(plan)}] {item['name']}", flush=True)
        if not dataset.exists():
            prepare_dataset(config, overwrite=False)
        elif not item["resume"]:
            _check_prepared(config)
        checkpoint = run/"train"/"best.pt"
        if (run/"train").exists():
            if not item["resume"]:
                raise FileExistsError(run/"train")
            training = cat.read_json(run/"train"/"manifest.json")
            saved_config = yaml.safe_load((run/"train"/"config.yaml").read_text(encoding="utf-8"))
            if saved_config != config:
                raise ValueError(f"Resume config mismatch: {run}")
            if training.get("status") == "running":
                checkpoint = train(config, run/"train", resume=True)
            elif training.get("status") != "complete" or training.get("checkpoint_sha256") != cat.digest(checkpoint):
                raise ValueError(f"Resume status/checkpoint mismatch: {run}")
        else:
            checkpoint = train(config, run/"train")
        samples = item["generation_dir"]/"samples.npz"
        if item["generation_dir"].exists():
            if not item["resume"]:
                raise FileExistsError(item["generation_dir"])
            generation = cat.read_json(item["generation_dir"]/"manifest.json")
            if generation.get("samples_sha256") != cat.digest(samples) or generation.get("checkpoint_sha256") != cat.digest(checkpoint):
                raise ValueError(f"Resume samples/checkpoint mismatch: {run}")
            if generation.get("generation") != config["generation"]:
                raise ValueError(f"Resume generation budget mismatch: {run}")
        else:
            samples = generate(checkpoint, item["generation_dir"], device_name=config["training"]["device"])
        metrics = samples.parent/f"metrics_{item['split']}.json"
        if metrics.exists() and item["resume"]:
            cat.checked_run(metrics, item["split"])
        else:
            evaluate(dataset, samples, item["split"])
        output = run/f"diagnostics_{item['split']}.json"
        if output.exists() and item["resume"]:
            if cat.read_json(output).get("dataset_sha256") != cat.digest(dataset):
                raise ValueError(f"Resume diagnostics fingerprint mismatch: {output}")
        else:
            diagnose(checkpoint, dataset, output, split=item["split"], device_name=config["training"]["device"])


def _check_prepared(config: dict) -> None:
    """Refuse an old synthetic draw at a reused path with changed generator settings."""
    import numpy as np
    cfg = config["dataset"]
    with np.load(cfg["path"], allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"]))
    if metadata.get("name") != cfg["name"]:
        raise ValueError(f"Prepared dataset name differs from config: {cfg['path']}")
    if cfg["kind"] == "categorical_sbm":
        actual, expected = deepcopy(metadata.get("generator")), deepcopy(cfg)
        if not isinstance(actual, dict):
            raise ValueError("Prepared synthetic data lacks generator provenance")
        for value in (actual, expected):
            for key in ("path", "input"):
                if value.get(key):
                    value[key] = str(repository_path(value[key]))
        if actual != expected:
            raise ValueError(f"Prepared synthetic settings differ: {cfg['path']}; explicitly prepare matching inputs or use a new path")


def score_existing(plan: list[dict]) -> None:
    """Validate every saved run before scoring; never train or generate here."""
    from af4_flow.pipeline import evaluate
    checked = []
    for item in plan:
        metrics = item["generation_dir"]/"metrics_val.json"
        run = cat.checked_run(metrics, "val")
        saved = yaml.safe_load((item["run_dir"]/"train"/"config.yaml").read_text(encoding="utf-8"))
        if saved != item["config"]:
            raise ValueError(f"Saved run differs from frozen suite: {item['run_dir']}")
        dataset = Path(item["config"]["dataset"]["path"])
        if cat.digest(dataset) != run["training"]["dataset_sha256"]:
            raise ValueError(f"Prepared dataset changed: {dataset}")
        dest = item["generation_dir"]/f"metrics_{item['split']}.json"
        receipt = item["run_dir"]/f"final_evaluation_{item['split']}.json"
        if dest.exists() or receipt.exists():
            raise FileExistsError(f"Final evaluation already exists: {dest}")
        checked.append((item, run, dataset, receipt))
    for item, run, dataset, receipt in checked:
        before = {"checkpoint_sha256": cat.digest(run["checkpoint"]), "samples_sha256": cat.digest(run["samples_path"])}
        output = evaluate(dataset, run["samples_path"], item["split"])
        if before != {"checkpoint_sha256": cat.digest(run["checkpoint"]), "samples_sha256": cat.digest(run["samples_path"])}:
            raise RuntimeError("Final scoring changed a checkpoint or samples")
        receipt.write_text(json.dumps({"schema_version": 1, "reference_split": item["split"],
            "metrics_path": str(output.resolve()), "metrics_sha256": cat.digest(output),
            "dataset_sha256": cat.digest(dataset), "selection_sha256": cat.digest(item["selection_path"]),
            **before, "training_or_generation_performed": False}, indent=2)+"\n", encoding="utf-8")


def execute(plan: list[dict]) -> None:
    if plan and plan[0].get("kind") == "categorical":
        return execute_categorical(plan)
    # Dry-run imports only configuration code, and creates no directories.
    from af4_flow.data import prepare_dataset
    from af4_flow.pipeline import diagnose, evaluate, generate, train

    for number, item in enumerate(plan, start=1):
        config = item["config"]
        dataset = Path(config["dataset"]["path"])
        print(f"[{number}/{len(plan)}] {item['name']}", flush=True)
        if not dataset.exists():
            prepare_dataset(config, overwrite=False)
        checkpoint = train(config, item["run_dir"] / "train")
        samples = generate(checkpoint, item["generation_dir"],
                           overrides={"seed": config["generation"]["seed"]},
                           device_name=config["training"]["device"])
        metrics = evaluate(dataset, samples, item["split"])
        diagnostics = diagnose(checkpoint, dataset,
                               item["run_dir"] / f"diagnostics_{item['split']}.json",
                               split=item["split"], device_name=config["training"]["device"])
        print(f"metrics: {metrics}", flush=True)
        print(f"held-out diagnostics: {diagnostics}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", default="configs/suite.yaml")
    parser.add_argument("--output-root", default="outputs/af4/suite")
    parser.add_argument("--execute", action="store_true", help="execute; default is a read-only dry-run")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--source-batch-size", type=int)
    parser.add_argument("--source-iterations", type=int)
    parser.add_argument("--ode-steps", type=int)
    parser.add_argument("--selection", help="validation-only selection.json required by the categorical main suite")
    parser.add_argument("--score-existing", action="store_true", help="score saved samples only; never train or generate")
    parser.add_argument("--resume-run", action="append", help="explicit run ID whose completed stages may be reused")
    args = parser.parse_args(argv)
    try:
        if args.score_existing and args.execute:
            raise ValueError("Use --score-existing without --execute")
        if args.score_existing and args.split != "test":
            raise ValueError("--score-existing is the final --split test path")
        plan = make_plan(args)
        for item in plan:
            cfg = item["config"]
            state = "present" if Path(cfg["dataset"]["path"]).exists() else "prepare if executing"
            categorical = cfg.get("categorical", {})
            extra = f"flow={categorical.get('flow')} variant={categorical.get('variant')} | " if categorical else ""
            source, alignment = cat.policy(categorical["variant"]) if categorical else (cfg["source"]["kind"], cfg["alignment"]["kind"])
            print(f"{item['name']} | dataset={cfg['dataset']['name']} ({state}) | {extra}"
                  f"source={source} alignment={alignment} | "
                  f"split={args.split} | output={item['run_dir']}")
        print(f"{len(plan)} runs planned. " + ("Scoring saved samples." if args.score_existing else "Executing." if args.execute else "Dry-run only; no files changed."))
        if args.score_existing:
            if not plan or plan[0].get("purpose") != "main":
                raise ValueError("--score-existing requires the categorical main suite")
            score_existing(plan)
        elif args.execute:
            execute(plan)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
