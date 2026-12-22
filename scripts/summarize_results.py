#!/usr/bin/env python3
"""Export run metrics and seed means/std without mixing experiment settings."""
from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

import yaml

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY))
from scripts import categorical_suite as cat


def repository_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (REPOSITORY / path).resolve()


def finite_scalars(value: object, prefix: str = "") -> dict[str, float]:
    """Flatten numeric metrics; skip undefined values and descriptive text."""
    result: dict[str, float] = {}
    if isinstance(value, dict):
        for key, child in value.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            result.update(finite_scalars(child, name))
    elif isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        result[prefix] = float(value)
    return result


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def collect(root: Path, split: str) -> tuple[list[dict], list[str]]:
    rows = []
    metric_names: set[str] = set()
    for metrics_path in sorted(root.rglob(f"metrics_{split}.json")):
        metrics = read_json(metrics_path)
        generation_manifest = read_json(metrics_path.parent / "manifest.json")
        checkpoint = Path(generation_manifest["checkpoint"])
        if not checkpoint.is_absolute():
            checkpoint = repository_path(checkpoint)
        train_path = checkpoint.parent
        config = yaml.safe_load((train_path / "config.yaml").read_text(encoding="utf-8"))
        categorical = config.get("categorical")
        if categorical:
            cat.checked_run(metrics_path, split)
        training_manifest = read_json(train_path / "manifest.json")
        if training_manifest.get("status") != "complete":
            raise ValueError(f"Training manifest is not complete: {train_path}")
        dataset_hash = metrics["dataset_sha256"]
        if dataset_hash != generation_manifest["dataset_sha256"] or dataset_hash != training_manifest["dataset_sha256"]:
            raise ValueError(f"Dataset fingerprints disagree: {metrics_path}")
        generation = generation_manifest["generation"]
        # Keep all resolved settings and actual generation overrides, removing
        # only replicate RNG seeds. Dataset-generation/split seeds remain.
        grouping_config = deepcopy(config)
        grouping_config["training"].pop("seed", None)
        grouping_config["generation"].pop("seed", None)
        if grouping_config.get("categorical"):
            grouping_config["categorical"].pop("predictor_cache", None)
        actual_generation = {k: v for k, v in generation.items() if k != "seed"}
        key = {"config": grouping_config, "generation": actual_generation,
               "dataset_sha256": dataset_hash, "split": split}
        group_id = hashlib.sha256(json.dumps(key, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        source, alignment = cat.policy(categorical["variant"]) if categorical else (config["source"]["kind"], config["alignment"]["kind"])
        row = {
            "run": str(train_path.parent), "metrics_path": str(metrics_path),
            "variant": categorical["variant"] if categorical else config["experiment"]["name"],
            "flow": categorical["flow"] if categorical else "topology",
            "dataset": config["dataset"]["name"],
            "dataset_sha256": dataset_hash, "training_seed": int(training_manifest["seed"]),
            "generation_seed": int(generation["seed"]), "source": source,
            "alignment": alignment,
            "source_batch_size": int(config["source"]["batch_size"]),
            "source_iterations": int(config["source"]["iterations"]),
            "ode_steps": int(generation["steps"]), "ode_method": generation["method"],
            "split": split, "group_id": group_id,
        }
        scalars = finite_scalars(metrics)
        diagnostics_path = train_path.parent / f"diagnostics_{split}.json"
        if diagnostics_path.exists():
            diagnostics = read_json(diagnostics_path)
            if diagnostics.get("dataset_sha256") != dataset_hash:
                raise ValueError(f"Held-out diagnostics fingerprint disagrees: {diagnostics_path}")
            scalars.update(finite_scalars(diagnostics, "heldout"))
        for field in ("train_seconds", "best_validation_flow_loss", "predictor_seconds", "updates", "examples", "parameters", "peak_cuda_bytes"):
            scalars.update(finite_scalars(training_manifest.get(field), f"training.{field}"))
        row.update(scalars)
        metric_names.update(scalars)
        rows.append(row)
    return rows, sorted(metric_names)


def aggregate(rows: list[dict], metric_names: list[str]) -> list[dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row["group_id"]].append(row)
    results = []
    labels = ["group_id", "variant", "flow", "dataset", "dataset_sha256", "source", "alignment",
              "source_batch_size", "source_iterations", "ode_steps", "ode_method", "split"]
    for group_id in sorted(groups):
        group = groups[group_id]
        seeds = [row["training_seed"] for row in group]
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"Repeated training seed in group {group_id}; select one generation per checkpoint")
        result = {key: group[0][key] for key in labels}
        result.update(seed_count=len(seeds), training_seeds=";".join(str(seed) for seed in sorted(seeds)))
        for name in metric_names:
            values = [row[name] for row in group if name in row]
            result[f"{name}.n"] = len(values)
            result[f"{name}.mean"] = statistics.mean(values) if values else ""
            result[f"{name}.std"] = statistics.stdev(values) if len(values) > 1 else ""
        results.append(result)
    return results


def categorical_pairs(root: Path, split: str) -> tuple[list[dict], list[dict]]:
    """Paired treatment-minus-control values, retaining both sources and outputs."""
    contexts = defaultdict(dict)
    for run in cat.discover(root, split):
        config = deepcopy(run["config"])
        config["experiment"].pop("name", None)
        config["categorical"].pop("variant", None)
        config["categorical"].pop("flow", None)
        config["categorical"].pop("predictor_cache", None)
        config["generation"].pop("method", None)
        generation = {k: v for k, v in run["generation"]["generation"].items() if k != "method"}
        context = (run["dataset"], run["seed"], cat.hash_json({"config": config, "generation": generation,
                    "dataset_sha256": run["training"]["dataset_sha256"], "split": split}))
        key = run["variant"], run["flow"]
        if key in contexts[context]:
            raise ValueError(f"Duplicate categorical run for paired summary: {context}/{key}")
        contexts[context][key] = run
    table, missing = [], []
    for (dataset, seed, protocol), runs in sorted(contexts.items()):
        main = any(v in {"A2", "B1", "C1", "C2"} for v, _ in runs)
        comparisons = []
        for variant in sorted({v for v, _ in runs}):
            if (variant, "continuous") in runs or (variant, "discrete") in runs:
                if not main:
                    comparisons.append(("flow", (variant, "discrete"), (variant, "continuous")))
        if main:
            for flow in sorted({f for _, f in runs}):
                comparisons.extend((name, (t, flow), (c, flow)) for name, t, c in cat.CONTRASTS)
        for name, treatment_key, control_key in comparisons:
            if treatment_key not in runs or control_key not in runs:
                missing.append(dict(dataset=dataset, training_seed=seed, protocol=protocol, contrast=name,
                    treatment="/".join(treatment_key), control="/".join(control_key), status="missing paired run"))
                continue
            treatment, control = runs[treatment_key], runs[control_key]
            if name == "flow":
                cat.verify_pair(control, treatment)
            else:
                for key in ("dataset_sha256", "predictor_sha256", "train_subset_sha256", "val_subset_sha256", "updates", "examples", "parameters"):
                    cat.require_equal(key, cat.required(treatment["training"], key, "training manifest"),
                                      cat.required(control["training"], key, "training manifest"))
                for key in ("network_evaluations_per_sample", "hardware"):
                    cat.require_equal(key, treatment["generation"][key], control["generation"][key])
            for population in ("source_only", "generated"):
                t = finite_scalars(treatment["metrics"][population])
                c = finite_scalars(control["metrics"][population])
                for metric in sorted(set(t)&set(c)):
                    if metric.startswith("histogram_support.") or metric in {"generated_count", "reference_count", "train_count", "mmd_bandwidth"}:
                        continue
                    table.append(dict(contrast=name, dataset=dataset, dataset_sha256=treatment["training"]["dataset_sha256"],
                        training_seed=seed, generation_seed=treatment["generation"]["generation"]["seed"], protocol=protocol,
                        treatment="/".join(treatment_key), control="/".join(control_key), population=population,
                        metric=metric, treatment_value=t[metric], control_value=c[metric], difference=t[metric]-c[metric],
                        network_evaluations_per_sample=treatment["generation"]["network_evaluations_per_sample"]))
    return table, missing


def missing_runs(root: Path, rows: list[dict], split: str) -> list[dict]:
    manifest = root/"suite_manifest.json"
    if not manifest.exists():
        return []
    expected = cat.read_json(manifest).get("expected_runs", [])
    actual = {(r["dataset"], r["variant"], r["training_seed"], r["flow"]) for r in rows}
    return [{**item, "status": f"missing metrics_{split}.json"} for item in expected
            if (item["dataset"], item["variant"], item["seed"], item["flow"]) not in actual]


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default="outputs/af4/suite", help="root containing completed runs")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--destination", help="defaults to <output-root>/summary_<split>")
    args = parser.parse_args(argv)
    root = repository_path(args.output_root)
    dest = repository_path(args.destination) if args.destination else root / f"summary_{args.split}"
    try:
        rows, metrics = collect(root, args.split)
        absent = missing_runs(root, rows, args.split)
        if not rows and not absent:
            raise ValueError(f"No metrics_{args.split}.json found under {root}")
        aggregates = aggregate(rows, metrics)
        paired, missing_pairs = categorical_pairs(root, args.split)
        files = [dest / name for name in ("runs.csv", "aggregate.csv", "paired_differences.csv", "missing_runs.csv", "missing_pairs.csv")]
        if any(path.exists() for path in files):
            raise FileExistsError(f"Summary outputs already exist; choose a fresh --destination: {dest}")
        metadata_fields = [key for key in rows[0] if key not in metrics] if rows else ["run", "variant", "flow", "dataset", "training_seed", "split"]
        aggregate_fields = [key for key in aggregates[0] if not any(key.endswith(f".{suffix}") for suffix in ("n", "mean", "std"))] if aggregates else ["group_id", "variant", "flow", "dataset", "seed_count"]
        aggregate_fields += [f"{name}.{suffix}" for name in metrics for suffix in ("n", "mean", "std")]
        dest.mkdir(parents=True, exist_ok=True)
        write_csv(files[0], rows, metadata_fields + metrics)
        write_csv(files[1], aggregates, aggregate_fields)
        write_csv(files[2], paired, list(paired[0]) if paired else ["contrast", "dataset", "training_seed", "population", "metric", "difference"])
        write_csv(files[3], absent, list(absent[0]) if absent else ["name", "dataset", "variant", "flow", "seed", "status"])
        write_csv(files[4], missing_pairs, list(missing_pairs[0]) if missing_pairs else ["dataset", "training_seed", "contrast", "treatment", "control", "status"])
        print(f"Exported {len(rows)} runs in {len(aggregates)} groups")
        for path in files:
            print(path)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
