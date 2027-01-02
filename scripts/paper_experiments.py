#!/usr/bin/env python3
"""Run the paper diagnostics, fixed validation comparison and paired test experiments."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from af4_flow import categorical_data, data as binary_data
from af4_flow.benchmarks import UNLABELLED, SUPPLEMENTARY, prepare_benchmark, table4_row
from af4_flow.categorical import profile_kind
from af4_flow.categorical_evaluation import _read_samples
from af4_flow.categorical_pipeline import (
    index_hash,
    subset,
    thread_budget,
    update_digest,
    validated,
)
from af4_flow.config import file_hash, load_config, write_json
from af4_flow.paper_metrics import (
    paired_structure,
    reference_rows,
    structure_scores,
    supported_rows,
    validation_errors,
)
from af4_flow.poc_metrics import molecule_rows, molecular_fractions, molecular_scores
from af4_flow.rewiring_diagnostics import table1_row, table5_row, table6_row
from scripts import categorical_suite as suite
from scripts.paper_tables import ATTRIBUTED, MOLECULES, POLICIES, SCREEN, SEEDS, write_tables
from scripts.run_experiments import categorical_plan
from scripts.run_poc import _fit, _sample, configurations

BENCHMARKS = Path("data/af4/benchmarks")
SMALL = ("ego_small", "community_small")
POPULATIONS = UNLABELLED + SUPPLEMENTARY + ATTRIBUTED + SMALL


def prepare(name, download=False):
    if name in UNLABELLED + SUPPLEMENTARY:
        path = BENCHMARKS / f"{name}.npz"
        if not path.exists():
            prepare_benchmark(name, BENCHMARKS, download=download)
    else:
        folder = "datasets" if name in SMALL else "categorical/datasets"
        cfg = load_config(ROOT / f"configs/{folder}/{name}.yaml")
        path = Path(cfg["dataset"]["path"])
        if not path.exists():
            if name in SMALL and not Path(cfg["dataset"]["input"]).exists():
                from scripts import rebuild_inputs
                from af4_flow.benchmarks import _raw_file

                flags = ["--dataset", name]
                if name == "ego_small":
                    raw, _ = _raw_file("ind.citeseer.graph", None, download)
                    flags.extend(["--citeseer", str(raw), "--remove-citeseer-self-loops"])
                rebuild_inputs.main(flags)
            binary_data.prepare_dataset(
                cfg, download=download and cfg["dataset"]["kind"] == "categorical_molecules"
            )
    return path


def diagnostics(root, name, download=False):
    path = prepare(name, download)
    loader = binary_data if name in SMALL else categorical_data
    data = loader.load_dataset(path)
    if data.metadata["name"] != name:
        raise ValueError(f"Dataset mismatch at {path}")
    record = dict(dataset=name, dataset_sha256=file_hash(path))
    if name in UNLABELLED:
        record.update(table1=table1_row(data), table4=table4_row(data), table5=table5_row(data))
    if name in SCREEN:
        record.update(table6=table6_row(data, name))
    write_json(root / "diagnostics" / f"{name}.json", record)


def validation(root, poc, cfg, resume):
    name = cfg["dataset"]["name"]
    checkpoint, fit, _ = _fit(cfg, poc / name / "train", resume)
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    data = categorical_data.load_dataset(cfg["dataset"]["path"])
    if state["config"] != cfg or state["dataset_sha256"] != fit["dataset_sha256"]:
        raise ValueError("Incompatible validation checkpoint")
    with thread_budget(cfg):
        summary, rows = validation_errors(state, data)
    write_json(
        root / "validation" / f"{name}.json",
        dict(
            dataset=name,
            dataset_sha256=fit["dataset_sha256"],
            reference_split="val",
            checkpoint_sha256=fit["checkpoint_sha256"],
            seed=fit["seed"],
            reference_indices_sha256=index_hash(data.connected_splits["val"]),
            table3b=summary,
            rows=rows,
        ),
    )
    print(name, summary, flush=True)


def _protocol(cfg):
    # These fields are intentionally varied between matched runs.
    settings = deepcopy(cfg)
    for section, keys in (
        ("categorical", ("variant", "predictor_cache")),
        ("training", ("seed",)),
        ("generation", ("seed",)),
    ):
        for key in keys:
            settings[section].pop(key, None)
    return suite.hash_json(settings)


def score_test(cfg, data, samples, gen, fit):
    """Score only saved draws, preserving both the sampling order and reference set."""
    return score_draws(cfg, data, samples, gen, fit, "test")


def score_populations(groups, data, ids, refs, split, *, conditions=None, joint_qm9=False):
    """Score typed draws, with paired source diagnostics only for conditioned models."""
    name = data.metadata["name"]
    if name in MOLECULES and split == "val":
        # Selection uses radical-free validity only. No test references or
        # expensive distribution estimates enter the pilot.
        scores = []
        keys = ("generated_count", "validity", "radical_free_validity")
        for group in groups:
            fractions = molecular_fractions(molecule_rows(group, data), set())
            scores.append({"molecular": {k: fractions[k] for k in keys}})
        return scores
    if conditions is None:
        scores = structure_scores([[e != 0 for _, e in group] for group in groups], data, refs)
    else:
        scores = paired_structure(groups, conditions, data, refs)
        if scores[1]["degree_condition_exact_fraction"] != 1:
            raise ValueError("A source changed its requested degrees")
    if name in MOLECULES and split == "test" and not joint_qm9:
        molecules, _ = molecular_scores(groups, data, ids["train"], refs)
        for stage, metrics in zip(scores, molecules):
            stage["molecular"] = metrics
    return scores


def score_draws(cfg, data, samples, gen, fit, split, *, joint_qm9=False):
    """The publication pilot explicitly passes val. Only sensitivity supplies sizes."""
    if split not in {"val", "test"}:
        raise ValueError("Expected val or test references")
    ids = subset(data, cfg)
    sizes = gen["generation"].get("sizes")
    refs = reference_rows(data, ids, split, sizes)
    name = cfg["dataset"]["name"]
    if (
        name != data.metadata["name"]
        or fit["train_subset_sha256"] != index_hash(ids["train"])
        or fit["dataset_sha256"] != gen["dataset_sha256"]
        or data.node_vocab != gen["node_vocab"]
        or data.edge_vocab != gen["edge_vocab"]
    ):
        raise ValueError("Training subset, dataset or vocabulary mismatch")
    groups, conditions = _read_samples(samples, gen)
    digest = hashlib.sha256()
    with np.load(samples, allow_pickle=False) as saved:
        train_rows = saved["degree_graph_indices"]
        if not np.isin(train_rows, ids["train"]).all():
            raise ValueError("A degree condition was drawn outside the training bank")
        for idx, d in zip(train_rows, conditions):
            if not np.array_equal(np.sort(data.graphs[idx].sum(1)), np.sort(d)):
                raise ValueError("A requested degree sequence differs from its training row")
        if sizes is not None and not np.array_equal(saved["num_nodes"], sizes):
            raise ValueError("Requested sizes differ from the sampled graph orders")
        update_digest(
            digest, train_rows, saved["num_nodes"], saved["degrees"], saved["hh_adjacency"]
        )
        if name == "qm9":
            update_digest(digest, saved["source_nodes"])
    with thread_budget(cfg):
        scores = score_populations(
            groups, data, ids, refs, split, conditions=conditions, joint_qm9=joint_qm9
        )
    return dict(
        dataset=name,
        seed=fit["seed"],
        flow=fit["flow"],
        variant=fit["variant"],
        reference_split=split,
        reference_indices_sha256=index_hash(refs),
        size_conditioned=sizes is not None,
        reference_retained_fraction=len(refs) / len(ids[split]),
        protocol_sha256=_protocol(cfg),
        dataset_sha256=fit["dataset_sha256"],
        checkpoint_sha256=fit["checkpoint_sha256"],
        samples_sha256=gen["samples_sha256"],
        connected_splits={k: len(v) for k, v in ids.items()},
        degree_hh_sha256=digest.hexdigest(),
        training_seconds=fit["train_seconds"],
        sampling_seconds=gen["end_to_end_sampling_seconds"],
        network_calls=gen["network_evaluations_per_sample"],
        generated=scores[0],
        source_only=scores[1],
    )


def unlabelled_config(name, seed, variant, count, root):
    cfg = load_config(ROOT / "configs/paper/unlabelled.yaml")
    cfg["dataset"].update(name=name, path=str(BENCHMARKS / f"{name}.npz"))
    # On larger sparse graphs update only the affected cycles per proposal.
    if name in ("grid", "planar"):
        cfg["source"]["sparse_af4"] = True
    profile = profile_kind(variant)
    cache = root / "predictors" / name / f"{profile}_seed{seed}.pt"
    cfg["categorical"].update(variant=variant, predictor_cache=str(cache))
    cfg["training"]["seed"] = seed
    cfg["generation"].update(count=count, seed=seed + 10000)
    return validated(cfg)


def unlabelled(args, name):
    data = categorical_data.load_dataset(prepare(name, args.download))
    ids = data.connected_splits
    sizes = [len(data.nodes[i]) for i in supported_rows(data, ids, "test")]
    for seed in args.seed or SEEDS:
        for variant in args.policy or POLICIES:
            cfg = unlabelled_config(name, seed, variant, len(ids["test"]), args.root)
            run = args.root / "runs" / name / variant / f"seed{seed}"
            print(run, flush=True)
            checkpoint, fit, _ = _fit(cfg, run / "train", args.resume)
            dest = args.root / "results" / name / variant
            dest.mkdir(parents=True, exist_ok=True)
            samples, gen = _sample(cfg, run / "generation", checkpoint, fit)
            result = score_test(cfg, data, samples, gen, fit)
            write_json(dest / f"seed{seed}.json", result)
            if args.size_conditioned:
                if sizes:
                    samples, gen = _sample(
                        cfg,
                        run / "by_size",
                        checkpoint,
                        fit,
                        overrides=dict(sizes=sizes, count=len(sizes)),
                    )
                    sensitivity = score_test(cfg, data, samples, gen, fit)
                else:
                    sensitivity = dict(
                        dataset=name,
                        variant=variant,
                        seed=seed,
                        reference_retained_fraction=0,
                        generated=None,
                        source_only=None,
                    )
                write_json(dest / f"seed{seed}_by_size.json", sensitivity)


def attributed(args, names):
    # Reuse the existing validation-only pilot selection and frozen main-suite
    # checks. No model selection, fitting or generation occurs during testing.
    options = argparse.Namespace(
        output_root=args.main_root, selection=args.selection, split="test", score_existing=True
    )
    plan = categorical_plan(options, ROOT / "configs/categorical/main.yaml")
    for item in plan:
        cfg = item["config"]
        name = cfg["dataset"]["name"]
        if name not in names or cfg["categorical"]["variant"] != "B2":
            continue
        if args.seed and cfg["training"]["seed"] not in args.seed:
            continue
        print(item["name"], flush=True)
        run = suite.checked_run(item["generation_dir"] / "metrics_val.json")
        path = cfg["dataset"]["path"]
        if (
            run["config"] != cfg
            or file_hash(path) != run["training"]["dataset_sha256"]
            or run["generation"]["generation"] != cfg["generation"]
        ):
            raise ValueError(f"Main suite or sample budget mismatch in {item['name']}")
        data = categorical_data.load_dataset(path)
        record = score_test(cfg, data, run["samples_path"], run["generation"], run["training"])
        dest = args.root / "results" / name / "B2"
        dest.mkdir(parents=True, exist_ok=True)
        write_json(dest / f"seed{run['seed']}.json", record)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/paper"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("tables", help="Export CSV, Markdown and LaTeX rows from measured results")
    for command, names in (
        ("prepare", POPULATIONS),
        ("diagnostics", POPULATIONS),
        ("validation", ("sbm_50", "qm9")),
        ("unlabelled", UNLABELLED),
        ("attributed", ATTRIBUTED),
    ):
        sub = commands.add_parser(command)
        sub.add_argument("--dataset", action="append", choices=names)
        sub.set_defaults(defaults=names)
        if command != "attributed":
            sub.add_argument("--download", action="store_true")
        if command in ("unlabelled", "validation"):
            sub.add_argument("--resume", action="store_true")
        if command in ("unlabelled", "attributed"):
            sub.add_argument("--seed", type=int, action="append", choices=SEEDS)
        if command == "unlabelled":
            sub.add_argument("--policy", action="append", choices=POLICIES)
            sub.add_argument("--size-conditioned", action="store_true")
        if command == "validation":
            sub.add_argument("--poc-root", type=Path, default=Path("outputs/poc"))
        if command == "attributed":
            sub.add_argument("--main-root", type=Path, default=Path("outputs/categorical/main"))
            sub.add_argument("--selection", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "tables":
        print(write_tables(args.root))
        return
    names = args.dataset or args.defaults
    if args.command == "attributed":
        attributed(args, names)
    else:
        if args.command in ("diagnostics", "validation"):
            (args.root / args.command).mkdir(parents=True, exist_ok=True)
        for name in names:
            print(f"{args.command} {name}", flush=True)
            if args.command == "prepare":
                print(prepare(name, args.download))
            elif args.command == "diagnostics":
                diagnostics(args.root, name, args.download)
            elif args.command == "validation":
                prepare(name, args.download)
                cfg = next(c for c in configurations() if c["dataset"]["name"] == name)
                validation(args.root, args.poc_root, cfg, args.resume)
            elif args.command == "unlabelled":
                unlabelled(args, name)
    if args.command != "prepare":
        print(write_tables(args.root))


if __name__ == "__main__":
    main()
