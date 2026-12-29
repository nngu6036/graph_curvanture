#!/usr/bin/env python3
"""Run the two single-seed validation experiments from the repository root."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from af4_flow.categorical_data import load_dataset, prepare_dataset
from af4_flow.categorical_evaluation import _read_samples
from af4_flow.categorical_pipeline import (
    index_hash, sampling_settings, subset, thread_budget, validated,
)
from af4_flow.config import file_hash, load_config, write_json
from af4_flow.pipeline import generate, train
from af4_flow.poc_metrics import molecular_backends, molecular_scores, synthetic_scores


def configurations():
    configs = [
        validated(load_config(ROOT / f"configs/poc/{name}.yaml")) for name in ("sbm_50", "qm9")
    ]
    seeds = {cfg[stage]["seed"] for cfg in configs for stage in ("training", "generation")}
    if len(seeds) != 1 or any(cfg["training"]["epochs"] != 200 for cfg in configs):
        raise ValueError("The POC requires one shared seed and 200 flow epochs")
    return configs


def _manifest(directory):
    return json.loads((directory / "manifest.json").read_text(encoding="utf8"))


def _fit(cfg, directory, resume):
    archive = Path(cfg["dataset"]["path"])
    checkpoint = directory / "best.pt"
    if not directory.exists():
        train(cfg, directory)
    elif _manifest(directory)["status"] == "running":
        if not resume:
            raise ValueError(f"Unfinished fit at {directory}. For a stopped job use --resume.")
        train(cfg, directory, resume=True)
    manifest = _manifest(directory)
    if (
        manifest["status"] != "complete"
        or manifest["dataset_sha256"] != file_hash(archive)
        or manifest["config_sha256"] != file_hash(directory / "config.yaml")
        or validated(yaml.safe_load((directory / "config.yaml").read_text(encoding="utf8"))) != cfg
        or manifest["checkpoint_sha256"] != file_hash(checkpoint)
    ):
        raise ValueError(f"Training artifacts do not match {directory}. Use a new --output-root.")
    with (directory / "history.csv").open(encoding="utf8", newline="") as file:
        history = list(csv.DictReader(file))
    if [int(row["epoch"]) for row in history] != list(range(1, cfg["training"]["epochs"] + 1)):
        raise ValueError("Incomplete training history")
    return checkpoint, manifest, [float(row["train_flow_loss"]) for row in history]


def _sample(cfg, directory, checkpoint, fit, *, overrides=None):
    expected = sampling_settings(cfg, {**cfg["generation"], **(overrides or {})})
    if not directory.exists():
        # A stopped sampler should never look like a finished generation.
        with tempfile.TemporaryDirectory(dir=directory.parent) as temporary:
            staging = Path(temporary) / "generation"
            generate(checkpoint, staging, overrides=overrides, device_name=cfg["training"]["device"])
            staging.rename(directory)
    manifest = _manifest(directory)
    samples = directory / "samples.npz"
    if (
        manifest["checkpoint_sha256"] != fit["checkpoint_sha256"]
        or manifest["dataset_sha256"] != fit["dataset_sha256"]
        or manifest["samples_sha256"] != file_hash(samples)
        or manifest["generation"] != expected
    ):
        raise ValueError(f"Generation artifacts do not match {directory}. Use a new --output-root.")
    return samples, manifest


def run_one(cfg, directory, resume=False):
    checkpoint, fit, losses = _fit(cfg, directory / "train", resume)
    samples, gen = _sample(cfg, directory / "generation", checkpoint, fit)
    data = load_dataset(cfg["dataset"]["path"])
    ids = subset(data, cfg)
    if (
        data.node_vocab != gen["node_vocab"]
        or data.edge_vocab != gen["edge_vocab"]
        or index_hash(ids["train"]) != fit["train_subset_sha256"]
        or index_hash(ids["val"]) != fit["val_subset_sha256"]
        or np.intersect1d(ids["train"], ids["val"]).size
    ):
        raise ValueError("Dataset, vocabulary or validation split mismatch")
    groups, conditions = _read_samples(samples, gen)
    with np.load(samples, allow_pickle=False) as archive:
        if not np.isin(archive["degree_graph_indices"], ids["train"]).all():
            raise ValueError("Degree conditions must come from the fitted training subset")
    print(
        f"Scoring {len(conditions)} pairs against {len(ids['val'])} validation graphs", flush=True
    )
    with thread_budget(cfg):
        if data.metadata["molecular"]:
            scores, audits = molecular_scores(groups, data, ids["train"], ids["val"])
            with (directory / "molecules.csv").open("w", encoding="utf8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=["population", *audits[0][0]])
                writer.writeheader()
                for name, rows in zip(("generated", "source_only"), audits):
                    writer.writerows(dict(population=name, **row) for row in rows)
        else:
            scores = synthetic_scores(groups, conditions, data, ids["train"], ids["val"])
    labeled = sum(
        np.array_equal(x, x0) and np.array_equal(e, e0) for (x, e), (x0, e0) in zip(*groups)
    )
    topology = sum(np.array_equal(e > 0, e0 > 0) for (_, e), (_, e0) in zip(*groups))
    result = dict(
        dataset=cfg["dataset"]["name"],
        reference_split="val",
        seed=fit["seed"],
        flow=fit["flow"],
        variant=fit["variant"],
        profile_epochs=cfg["categorical"]["profile_epochs"],
        epochs=len(losses),
        steps=gen["generation"]["steps"],
        device=fit["device"],
        training_seconds=fit["train_seconds"],
        generation_seconds=gen["end_to_end_sampling_seconds"],
        train_flow_loss=losses,
        dataset_sha256=fit["dataset_sha256"],
        checkpoint_sha256=fit["checkpoint_sha256"],
        samples_sha256=gen["samples_sha256"],
        config_sha256=fit["config_sha256"],
        train_indices_sha256=fit["train_subset_sha256"],
        val_indices_sha256=fit["val_subset_sha256"],
        exact_source_copies=labeled,
        topology_source_copies=topology,
        generated=scores[0],
        source_only=scores[1],
    )
    write_json(directory / "metrics_val.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/poc"))
    parser.add_argument(
        "--execute", action="store_true", help="Run the plan, reusing verified artifacts"
    )
    parser.add_argument("--download", action="store_true", help="Fetch missing verified QM9 inputs")
    parser.add_argument("--resume", action="store_true", help="Resume a stopped training job")
    args = parser.parse_args(argv)
    configs = configurations()
    for cfg in configs:
        t, s, g = cfg["training"], cfg["categorical"], cfg["generation"]
        print(
            f"{cfg['dataset']['name']} | seed {t['seed']} | {t['epochs']} epochs | "
            f"{s['train_limit']} train | {g['count']} draws | validation | {s['variant']} {s['flow']}"
        )
    if not args.execute:
        print("Plan only. Add --execute to run both datasets.")
        return
    from af4_flow.poc_report import write_report

    molecular_backends()
    for cfg in configs:
        dataset = cfg["dataset"]
        if not Path(dataset["path"]).is_file():
            prepare_dataset(
                cfg, download=args.download and dataset["kind"] == "categorical_molecules"
            )
    results = [
        run_one(cfg, args.output_root / cfg["dataset"]["name"], args.resume) for cfg in configs
    ]
    write_report(args.output_root, results)
    print((args.output_root / "panel.html").resolve())


if __name__ == "__main__":
    main()
