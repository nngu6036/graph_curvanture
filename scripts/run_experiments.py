#!/usr/bin/env python3
"""Plan or execute experiment/seed combinations without shell commands."""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import sys

import yaml

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))

from af4_flow.config import load_config


def repository_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (REPOSITORY / path).resolve()


def make_plan(args: argparse.Namespace) -> list[dict]:
    suite_path = repository_path(args.suite)
    suite = yaml.safe_load(suite_path.read_text(encoding="utf-8"))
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


def execute(plan: list[dict]) -> None:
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
    args = parser.parse_args(argv)
    try:
        plan = make_plan(args)
        for item in plan:
            cfg = item["config"]
            state = "present" if Path(cfg["dataset"]["path"]).exists() else "prepare if executing"
            print(f"{item['name']} | dataset={cfg['dataset']['name']} ({state}) | "
                  f"source={cfg['source']['kind']} alignment={cfg['alignment']['kind']} | "
                  f"split={args.split} | output={item['run_dir']}")
        print(f"{len(plan)} runs planned. " + ("Executing." if args.execute else "Dry-run only; no files changed."))
        if args.execute:
            execute(plan)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
