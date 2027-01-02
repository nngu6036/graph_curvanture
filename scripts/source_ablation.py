#!/usr/bin/env python3
"""Run the matched source-policy ablation and export both manuscript tables."""

import argparse
import csv
from itertools import product
import math
from pathlib import Path
from statistics import mean
import sys

from filelock import FileLock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from af4_flow.categorical import BINARY_POLICIES as POLICIES
from af4_flow.categorical_data import load_dataset
from af4_flow.categorical_pipeline import sampling_settings
from af4_flow.config import file_hash, load_config
from af4_flow.rewiring_diagnostics import table1_row
from scripts import graph_pipeline as pipeline
from scripts.categorical_suite import read_json
from scripts.collect_evaluations import read_c4_log
from scripts.paper_tables import LABELS
from scripts.study_plan import archive_record

DATASETS = ("ego", "grid", "community", "planar", "collab", "imdb_binary", "mutag", "proteins")
FLOWS = ("discrete", "continuous")
SEEDS = tuple(range(101, 106))
COLUMNS = tuple(product(FLOWS, POLICIES))
EVENTS = ("n", "legal", "varied", "tie_cf", "tie_c3", "oracle_gain")


def _archive(root, name, *, prepare=False, download=False):
    """Planning and reporting can use the benchmark before stage 1 has run."""
    prepared = root / "data" / name / "prepared.json"
    if prepare and not prepared.is_file():
        opts = pipeline.pipeline_options("dataset", None, name)
        pipeline.prepare_dataset(name, root, opts, download)
    if prepared.is_file():
        saved = pipeline.prepared_dataset(name, root)
        standard = saved["options"] == pipeline.pipeline_options("dataset", None, name)
        return dict(saved["archive"], standard=standard)
    path = Path("data/af4/benchmarks") / f"{name}.npz"
    return archive_record(path, name) if path.is_file() else None


def _diagnostic(root, name, archive, *, compute=False):
    path = root / "diagnostics" / f"{name}.json"
    if compute and not path.exists():
        row = table1_row(load_dataset(Path(archive["path"])))
        pipeline._save(path, dataset=name, dataset_sha256=archive["sha256"], table1=row)
    if not path.exists():
        return [None] * len(EVENTS)
    record = pipeline._read(path)
    if not archive or record["dataset"] != name or record["dataset_sha256"] != archive["sha256"]:
        raise ValueError(f"Rewiring results do not match the dataset at {path}")
    return [record["table1"][field] for field in EVENTS]


def _local_score(args, archive, name, policy, seed, flow, path):
    """Check the exact test population, fit, source bank and sampling budget."""
    if not archive:
        raise ValueError(f"Missing benchmark for {path}")
    metrics = read_json(path)
    manifest = read_json(path.with_name("manifest.json"))
    gen = args.sampling[flow]
    expected = dict(
        dataset=name,
        variant=policy,
        seed=seed,
        flow=flow,
        reference_split="test",
        dataset_sha256=archive["sha256"],
        reference_indices_sha256=archive["hashes"]["test"],
        size_conditioned=False,
        network_calls=gen["steps"],
    )
    generated = metrics["generated"]
    value = generated["avg_mmd"]
    if (
        any(metrics.get(k) != v for k, v in expected.items())
        or any(
            manifest[k] != metrics[k]
            for k in ("dataset_sha256", "variant", "flow", "samples_sha256", "checkpoint_sha256")
        )
        or any(manifest["generation"].get(k) != v for k, v in dict(gen, seed=seed + 10000).items())
        or generated["generated_count"] != gen["count"]
        or generated["reference_count"] != archive["counts"]["test"]
        or not math.isfinite(value)
        or value < 0
        or not math.isclose(
            value, mean(generated[k + "_mmd"] for k in ("degree", "clustering", "spectral"))
        )
    ):
        raise ValueError(f"Unexpected test run or generated.avg_mmd in {path}")

    bank = Path(policy) / f"seed{seed}"
    source = pipeline._read(args.output / "data" / name / "sources" / bank / "construction.json")
    model = args.output / "models" / name / bank / flow
    trained = pipeline._read(model / "trained.json")
    fit = read_json(model / "manifest.json")
    config = load_config(model / "config.yaml")
    if (
        source["settings"] != dict(args.settings["sources"], policy=policy, seed=seed)
        or source["bank"] != metrics["source_bank_sha256"]
        or trained["fit_sha256"] != file_hash(model / "manifest.json")
        or fit["config_sha256"] != file_hash(model / "config.yaml")
        or trained["checkpoint_sha256"] != metrics["checkpoint_sha256"]
        or any(
            config[section].get(k) != v
            for section in ("model", "training", "alignment")
            for k, v in args.settings["train"][section].items()
        )
    ):
        raise ValueError(f"Different construction or training settings for {path}. Check --output.")
    return value, metrics["degree_hh_sha256"]


def _scores(args, name, archive):
    """Prefer local observations. Never combine rounded logs and local scores in a mean."""
    scores, initial = {}, {}
    for flow, policy in COLUMNS:
        for seed in SEEDS:
            base = args.output / "samples" / name / policy / f"seed{seed}" / flow
            path = base / args.runs[flow] / "metrics_test.json"
            if not path.is_file():
                continue
            value, digest = _local_score(args, archive, name, policy, seed, flow, path)
            if initial.setdefault(seed, digest) != digest:
                raise ValueError(f"Unpaired degree draws or initial HH graphs in {path}")
            scores[flow, policy, seed] = value, path

    log = Path("data/experiments") / f"{name}.txt"
    missing = [f for f in FLOWS if not any((f, "C4", s) in scores for s in SEEDS)]
    if args.use_logs and missing and archive and archive.get("standard", True) and log.is_file():
        saved = read_c4_log(log, name, args.runs, archive["counts"])
        for flow in missing:
            if all((flow, s) in saved for s in SEEDS):
                for seed in SEEDS:
                    scores[flow, "C4", seed] = saved[flow, seed], log
    return scores


def _jobs(args, scores):
    for policy, seed in product(args.policy, args.seed):
        flows = [f for f in args.flow if (f, policy, seed) not in scores]
        if flows:
            yield policy, seed, flows


def _run(args):
    total = 0
    for name in args.dataset:
        archive = _archive(
            args.output, name, prepare=args.command != "plan", download=args.download
        )
        if args.command != "plan":
            _diagnostic(args.output, name, archive, compute=True)
        if args.command == "rewiring":
            continue
        jobs = list(_jobs(args, _scores(args, name, archive)))
        count = sum(len(flows) for _, _, flows in jobs)
        total += count
        print(f"{name}: {count} pending flow runs across {len(jobs)} policy/seed pairs", flush=True)
        if args.command == "plan":
            continue
        for policy, seed, flows in jobs:
            job = argparse.Namespace(
                dataset=name, seed=seed, output=args.output, device=args.device
            )
            pipeline.execute("sources", job, settings=dict(args.settings["sources"], policy=policy))
            for flow in flows:
                print(f"Running {name} {policy} seed {seed} {flow}", flush=True)
                job.flow = flow
                for stage in ("train", "evaluate"):
                    pipeline.execute(stage, job, settings=dict(args.settings[stage], policy=policy))
    if args.command == "plan":
        print(f"Total pending flow runs: {total}")


def _table(folder, title, columns, rows):
    with (folder / f"{title}.csv").open("w", encoding="utf8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["dataset", *columns])
        writer.writerows(rows)
    with (folder / f"{title}_rows.tex").open("w", encoding="utf8") as out:
        for name, *values in rows:
            if name == "collab":
                print(r"\midrule", file=out)
            cells = [
                "--" if v is None else f"{v:.6f}" if title == "source" else str(v) for v in values
            ]
            print(" & ".join([LABELS[name], *cells]) + r" \\", file=out)


def _tables(args):
    folder = args.output / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    source, rewiring, observations = [], [], []
    with FileLock(str(folder / "ablation.lock")):
        for name in DATASETS:
            archive = _archive(args.output, name)
            scores = _scores(args, name, archive)
            row = [name]
            for flow, policy in COLUMNS:
                values = []
                for seed in SEEDS:
                    if (flow, policy, seed) in scores:
                        value, path = scores[flow, policy, seed]
                        values.append(value)
                        observations.append((name, flow, policy, seed, value, path))
                row.append(mean(values) if len(values) == len(SEEDS) else None)
            source.append(row)
            rewiring.append([name, *_diagnostic(args.output, name, archive)])
        _table(folder, "source", [f"{f}_{p}" for f, p in COLUMNS], source)
        _table(folder, "rewiring", EVENTS, rewiring)
        with (folder / "ablation_runs.csv").open("w", encoding="utf8", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["dataset", "flow", "policy", "seed", "generated.avg_mmd", "path"])
            writer.writerows(observations)
    print(
        f"Saved {folder} with {len(observations)} of {len(DATASETS)*len(COLUMNS)*len(SEEDS)} scores"
    )


def _policy(value):
    return "random" if value.lower() == "random" else value.upper()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("plan", "run", "rewiring", "tables"), nargs="?", default="plan"
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/pipeline"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--download", action="store_true", help="Fetch missing benchmark inputs")
    parser.add_argument("--no-logs", action="store_true", help="Ignore data/experiments C4 reports")
    parser.add_argument("--dataset", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--policy", nargs="+", type=_policy, choices=POLICIES, default=POLICIES)
    parser.add_argument("--seed", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--flow", nargs="+", choices=FLOWS, default=FLOWS)
    for config in ("construction", "train", "generation"):
        parser.add_argument(f"--{config}-config", type=Path)
    args = parser.parse_args(argv)
    args.output = args.output.resolve()
    for field in ("dataset", "policy", "seed", "flow"):
        setattr(args, field, tuple(dict.fromkeys(getattr(args, field))))
    args.settings = {}
    args.use_logs = not args.no_logs
    for stage in ("sources", "train", "evaluate"):
        config = pipeline.STAGES[stage]
        path = getattr(args, f"{config}_config")
        args.use_logs &= path is None
        args.settings[stage] = pipeline.pipeline_options(config, path, None, strict_sections=True)
    opts = args.settings["evaluate"]
    gen = opts["generation"]
    if (
        opts["split"] != "test"
        or gen["method"] != "auto"
        or any(type(gen[k]) is not int or gen[k] < 1 for k in ("count", "steps"))
    ):
        parser.error("Use the test split, method auto and positive generation count and steps")
    args.sampling = {
        f: sampling_settings(dict(dataset=dict(kind="unlabelled"), categorical=dict(flow=f)), gen)
        for f in FLOWS
    }
    args.runs = {f: pipeline.sampling_run("test", args.sampling[f]) for f in FLOWS}
    if args.command != "tables":
        _run(args)
    if args.command != "plan":
        _tables(args)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError) as error:
        sys.exit(f"source_ablation: {error}")
