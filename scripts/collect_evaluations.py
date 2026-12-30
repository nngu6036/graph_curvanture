#!/usr/bin/env python3
"""List saved stage 4 evaluations across training seeds, optionally exporting CSV."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import sys


def _flatten(values, prefix=""):
    for key, value in values.items():
        name = prefix + key
        if isinstance(value, dict):
            yield from _flatten(value, name + ".")
        else:
            yield name, value


def _read(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path.name}")
    return data


def _row(path, dataset, flow, policy, seed, split):
    scores = _read(path)
    identity = dict(dataset=dataset, flow=flow, variant=policy, seed=seed, reference_split=split)
    for key, expected in identity.items():
        if key in scores and scores[key] != expected:
            raise ValueError(f"{key}={scores[key]!r} disagrees with the directory")
    if not isinstance(scores.get("generated"), dict) or not scores["generated"]:
        raise ValueError("Missing generated metrics")

    row = dict(
        dataset=dataset, flow=flow, policy=policy, seed=seed, split=split, run=path.parent.name
    )
    # Metrics alone are sufficient when results are copied off the training server.
    manifest_path = path.with_name("manifest.json")
    if manifest_path.is_file():
        manifest = _read(manifest_path)
        for key in ("flow", "variant", "samples_sha256", "checkpoint_sha256", "dataset_sha256"):
            expected = identity.get(key, scores.get(key))
            if key in manifest and expected is not None and manifest[key] != expected:
                raise ValueError(f"{key} disagrees with manifest.json")
        generation = manifest.get("generation", {})
        if not isinstance(generation, dict):
            raise ValueError("Invalid generation settings in manifest.json")
        for key in ("seed", "method", "steps", "edge_projection"):
            if key in generation:
                row[f"generation.{key}"] = generation[key]

    for key, value in _flatten(scores):
        if key not in identity and key not in row:
            row[key] = value
    row["metrics_path"] = str(path)
    return row


def collect(output, dataset, flow, policy, split="all"):
    base = Path(output) / "samples" / dataset / policy
    rows = []
    for part in ("test", "val") if split == "all" else (split,):
        for path in base.glob(f"seed[0-9]*/{flow}/{part}-*/metrics_{part}.json"):
            seed = path.parents[2].name.removeprefix("seed")
            if not seed.isdecimal():
                continue
            try:
                rows.append(_row(path, dataset, flow, policy, int(seed), part))
            except (OSError, ValueError) as error:
                print(f"Skipping {path} ({error})", file=sys.stderr)
    if not rows:
        raise ValueError(f"No matching evaluations under {base}/seed*/{flow} (split={split})")
    return sorted(rows, key=lambda r: (r["seed"], r["split"], r["run"]))


def _display(value):
    if value is None:
        return "N/A"
    return f"{value:.8g}" if isinstance(value, float) else str(value)


def _metric_order(key):
    if key.startswith("generated."):
        return 0, key
    if key.startswith("source_only."):
        return 1, key
    return 2, key


def print_tables(rows):
    groups = defaultdict(list)
    for row in rows:
        # A seed can have several draw budgets, solvers or evaluation splits.
        groups[row["run"]].append(row)
    first = rows[0]
    print(
        f"{first['dataset']} / {first['flow']} / {first['policy']}   "
        f"Seeds {len({r['seed'] for r in rows})}   Evaluations {len(rows)}"
    )
    for run, group in sorted(groups.items()):
        common = []
        for key in ("generation.method", "generation.edge_projection"):
            values = {r.get(key) for r in group}
            if len(values) == 1 and None not in values:
                common.append(key)
        print("\n" + " / ".join([run, *(str(group[0][k]) for k in common)]))
        keys = {
            key
            for row in group
            for key, value in row.items()
            if key != "seed"
            and key not in common
            and (value is None or isinstance(value, (int, float)) or key.startswith("generation."))
        }
        table = [["Metric", *(f"seed{r['seed']}" for r in group)]]
        for key in sorted(keys, key=_metric_order):
            table.append([key, *(_display(r.get(key, "-")) for r in group)])
        widths = [max(map(len, col)) for col in zip(*table)]
        for line in table:
            print(
                "  ".join(
                    v.rjust(w) if i else v.ljust(w) for i, (v, w) in enumerate(zip(line, widths))
                )
            )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=str.lower)
    parser.add_argument("--flow", required=True, choices=("continuous", "discrete"))
    parser.add_argument(
        "--policy",
        "--construction-policy",
        required=True,
        help="Construction policy, e.g. C4 for Grid or B2 for QM9",
    )
    parser.add_argument("--split", choices=("test", "val", "all"), default="all")
    parser.add_argument(
        "--output",
        "--output-dir",
        "--root",
        type=Path,
        default=Path("outputs/pipeline"),
        help="Pipeline output directory",
    )
    parser.add_argument(
        "--csv", type=Path, help="Also export one full-precision row per evaluation"
    )
    args = parser.parse_args(argv)
    policy = "random" if args.policy.lower() == "random" else args.policy.upper()
    try:
        rows = collect(args.output, args.dataset, args.flow, policy, args.split)
        print_tables(rows)
        if args.csv:
            args.csv.parent.mkdir(parents=True, exist_ok=True)
            labels = ["dataset", "flow", "policy", "seed", "split", "run"]
            fields = {key for row in rows for key in row} - set(labels)
            with args.csv.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=labels + sorted(fields, key=_metric_order))
                writer.writeheader()
                writer.writerows(rows)
            print(f"\nSaved {args.csv}")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
