#!/usr/bin/env python3
"""Select one flow from a complete, matched validation pilot; never fit models."""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
import json
import math
from pathlib import Path
import statistics
import sys

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY))
sys.path.insert(0, str(REPOSITORY / "src"))

from af4_flow.config import load_config, merge
from scripts import categorical_suite as cat


def _expected(suite: dict, root: Path) -> dict:
    result = {}
    for path in suite["datasets"]:
        config = merge(load_config(cat.repository_path(path)), suite.get("overrides", {}))
        name = config["dataset"]["name"]
        for field in ("path", "input"):
            if config["dataset"].get(field):
                config["dataset"][field] = str(cat.repository_path(config["dataset"][field]))
        for variant in suite["variants"]:
            for seed in suite["seeds"]:
                for flow in cat.FLOWS:
                    cfg = deepcopy(config)
                    cfg["categorical"].update(
                        flow=flow,
                        variant=variant,
                        predictor_cache=str(root / "predictors" / name / f"seed{seed}.pt"),
                    )
                    cfg["training"]["seed"] = seed
                    cfg["generation"].update(
                        seed=seed + 10000, method="euler" if flow == "continuous" else "categorical"
                    )
                    cfg.setdefault("experiment", {}).update(
                        name=f"{name}_{variant}_{flow}", suite="pilot"
                    )
                    key = (name, variant, seed, flow)
                    if key in result:
                        raise ValueError(f"Duplicate pilot identity: {key}")
                    result[key] = cfg
    return result


def select(root: Path, suite_path: Path) -> tuple[dict, list[dict]]:
    root, suite_path = Path(root).resolve(), Path(suite_path).resolve()
    suite = cat.load_suite(suite_path)
    if suite["purpose"] != "pilot" or set(suite.get("flows", [])) != set(cat.FLOWS):
        raise ValueError("Flow selection requires a two-flow pilot suite")
    declaration_path = root / "suite_manifest.json"
    if not declaration_path.exists():
        raise ValueError("Missing suite_manifest.json: execute a declared pilot suite before selection")
    declaration = cat.read_json(declaration_path)
    if declaration.get("purpose") != "pilot" or declaration.get("suite_sha256") != cat.digest(
        suite_path
    ):
        raise ValueError(
            "Pilot suite changed after declaration; tolerances and budgets must be frozen before fitting"
        )
    tolerances = {"metric_tolerance": 1.0e-8, "score_tolerance": 1.0e-12, "time_tolerance": 1.0e-8}
    tolerances.update(suite.get("selection", {}))
    for name, value in tolerances.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"Invalid declared {name}")
    expected = _expected(suite, root)
    declared = {
        (item["dataset"], item["variant"], item["seed"], item["flow"]): item["config_sha256"]
        for item in declaration.get("expected_runs", [])
    }
    if declared != {key: cat.hash_json(value) for key, value in expected.items()}:
        raise ValueError("Declared pilot run identities/settings differ from current configuration")
    runs, by_id = cat.discover(root, "val"), {}
    for run in runs:
        key = cat.identity(run)
        if key in by_id:
            raise ValueError(f"Duplicate pilot run: {key}")
        if key not in expected:
            raise ValueError(f"Unexpected pilot run: {key}")
        if run["config"] != expected[key]:
            raise ValueError(f"Pilot resolved settings differ from declared suite: {key}")
        if run["training"].get("checkpoint_selection") != "fixed final update":
            raise ValueError("Pilot checkpoints must use the fixed final update")
        by_id[key] = run
    missing = sorted(set(expected) - set(by_id))
    if missing:
        raise ValueError(f"Incomplete pilot; missing {len(missing)} runs: {missing}")
    comparisons, table, provenance = [], [], []
    scores = {flow: [] for flow in cat.FLOWS}
    seconds = {flow: [] for flow in cat.FLOWS}
    frozen = None
    for dataset, variant, seed in sorted({key[:3] for key in expected}):
        c, d = by_id[(dataset, variant, seed, "continuous")], by_id[(dataset, variant, seed, "discrete")]
        cat.verify_pair(c, d)
        projection = cat.frozen_settings(c["config"])
        if frozen is not None and frozen != projection:
            raise ValueError(
                "Pilot uses different model/source/alignment/sampling protocols across comparisons"
            )
        frozen = projection
        group_scores = {}
        for group, names in (("structure", cat.STRUCTURE), ("categories", cat.CATEGORIES)):
            wins = []
            for name in names:
                a, b = cat.finite_metric(c, name), cat.finite_metric(d, name)
                win = cat.winner_score(a, b, tolerances["metric_tolerance"])
                wins.append(win)
                # Same raw inputs and references must also give the same source statistics.
                if (
                    abs(
                        cat.finite_metric(c, name, "source_only")
                        - cat.finite_metric(d, name, "source_only")
                    )
                    > tolerances["metric_tolerance"]
                ):
                    raise ValueError(f"Paired source metrics differ: {dataset}/{variant}/{seed}/{name}")
                table.append(
                    dict(
                        dataset=dataset,
                        variant=variant,
                        seed=seed,
                        population="generated",
                        group=group,
                        metric=name,
                        continuous=a,
                        discrete=b,
                        discrete_minus_continuous=b - a,
                        continuous_score=win,
                        discrete_score=1 - win,
                    )
                )
            group_scores[group] = statistics.mean(wins)
        score = 0.5 * group_scores["structure"] + 0.5 * group_scores["categories"]
        scores["continuous"].append(score)
        scores["discrete"].append(1 - score)
        comparison = dict(
            dataset=dataset,
            variant=variant,
            seed=seed,
            continuous_score=score,
            discrete_score=1 - score,
            continuous_structure_score=group_scores["structure"],
            continuous_categories_score=group_scores["categories"],
        )
        for flow, run in (("continuous", c), ("discrete", d)):
            seconds[flow].append(float(run["generation"]["mean_seconds_per_sample"]))
            comparison[f"{flow}_seconds_per_sample"] = seconds[flow][-1]
            provenance.append(
                dict(
                    dataset=dataset,
                    variant=variant,
                    seed=seed,
                    flow=flow,
                    metrics_path=str(run["metrics_path"].resolve()),
                    metrics_sha256=cat.digest(run["metrics_path"]),
                    training_manifest_sha256=cat.digest(run["training_path"]),
                    generation_manifest_sha256=cat.digest(run["generation_path"]),
                    checkpoint_sha256=cat.digest(run["checkpoint"]),
                    samples_sha256=cat.digest(run["samples_path"]),
                )
            )
        comparisons.append(comparison)
    averages = {flow: statistics.mean(values) for flow, values in scores.items()}
    medians = {flow: statistics.median(values) for flow, values in seconds.items()}
    if abs(averages["continuous"] - averages["discrete"]) > tolerances["score_tolerance"]:
        selected = max(averages, key=averages.get)
        reason = "balanced validation metric score"
    elif abs(medians["continuous"] - medians["discrete"]) > tolerances["time_tolerance"]:
        selected = min(medians, key=medians.get)
        reason = "tied quality score; lower median end-to-end seconds per sample at matched calls and hardware"
    else:
        selected, reason = None, "unresolved quality and timing tie"
    record = dict(
        schema_version=1,
        reference_split="val",
        selected_flow=selected,
        reason=reason,
        scores=averages,
        median_seconds_per_sample=medians,
        tolerances=tolerances,
        weights={"structure": 0.5, "categories": 0.5},
        metrics={"structure": list(cat.STRUCTURE), "categories": list(cat.CATEGORIES)},
        comparison_count=len(comparisons),
        flow_fit_count=len(runs),
        comparisons=comparisons,
        frozen_settings=frozen,
        frozen_settings_sha256=cat.hash_json(frozen),
        suite_path=str(suite_path),
        suite_sha256=cat.digest(suite_path),
        provenance=provenance,
        interpretation="Matched dataset/variant/seed comparisons are replicates; the seven correlated metrics are not independent replicates.",
    )
    return record, table


def write_selection(root: Path, suite: Path, output: Path) -> dict:
    output = Path(output)
    if output.suffix != ".json":
        raise ValueError("Selection output must have a .json suffix")
    table_path = output.with_suffix(".comparisons.csv")
    if output.exists() or table_path.exists():
        raise FileExistsError(f"Selection outputs already exist: {output}")
    record, table = select(root, suite)
    output.parent.mkdir(parents=True, exist_ok=True)
    with table_path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(record, indent=2, allow_nan=False) + "\n")
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--suite", default="configs/categorical/pilot.yaml")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        record = write_selection(
            cat.repository_path(args.root),
            cat.repository_path(args.suite),
            cat.repository_path(args.output),
        )
        print(f"Selected flow: {record['selected_flow'] or 'unresolved tie'} ({record['reason']})")
        print(cat.repository_path(args.output))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
