"""Assemble manuscript rows. Never pool draws across seeds or impute missing results."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean

from af4_flow.benchmarks import UNLABELLED
from af4_flow.categorical import BINARY_POLICIES as POLICIES

ATTRIBUTED = ("sbm_50", "sbm_100", "sbm_150", "sbm_250", "peptides", "qm9", "zinc")
MOLECULES = ("qm9", "zinc")
SCREEN = (
    "ego_small",
    "grid_55",
    "collab",
    "imdb_binary",
    "community_small",
    "planar",
    "mutag",
    "proteins_full",
    *ATTRIBUTED[:4],
    *MOLECULES,
    "peptides",
)
LABELS = dict(
    zip(
        UNLABELLED + ATTRIBUTED,
        (
            "Ego",
            "Grid",
            "COLLAB",
            "IMDB-BINARY",
            "Community",
            "Planar",
            "MUTAG",
            "PROTEINS",
            "SBM-50",
            "SBM-100",
            "SBM-150",
            "SBM-250",
            "Peptides",
            "QM9",
            "ZINC250k",
        ),
    )
)
LABELS.update(
    ego_small="Ego-small",
    grid_55="Grid-55",
    community_small="Community-small",
    proteins_full="PROTEINS (full)",
)
SEEDS = (7, 17, 27)
STAGES = {"source_only": "Source", "generated": "After flow"}


def read(path):
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else {}


def _mean(runs, *keys):
    values = []
    for run in runs:
        for k in keys:
            run = run[k]
        if run is None:
            return None
        values.append(run)
    return mean(values) if len(values) == len(SEEDS) else None


def _percent(value):
    return value * 100 if value is not None else None


def _runs(root, name, variants):
    """Check policy pairing within seed and common references across all fits."""
    by_policy = {}
    common, draws = None, {}
    for variant in variants:
        records = []
        for seed in SEEDS:
            path = root / "results" / name / variant / f"seed{seed}.json"
            if not path.exists():
                continue
            record = read(path)
            if (
                record["dataset"],
                record["variant"],
                record["seed"],
                record["reference_split"],
            ) != (name, variant, seed, "test") or record.get("size_conditioned"):
                raise ValueError(f"Unexpected experiment identity in {path}")
            inputs = tuple(
                record[k]
                for k in ("dataset_sha256", "reference_indices_sha256", "protocol_sha256", "flow")
            )
            if common is not None and common != inputs:
                raise ValueError(f"Inconsistent training or reference protocol in {path}")
            common = inputs
            pairing = record["degree_hh_sha256"]
            if draws.setdefault(seed, pairing) != pairing:
                raise ValueError(f"Mismatched degrees or HH initializations in {path}")
            records.append(record)
        by_policy[variant] = records
    return by_policy


def assemble(root):
    """Return a header and ordered rows for every measured table or panel."""
    diagnostic = {
        name: read(root / "diagnostics" / f"{name}.json")
        for name in dict.fromkeys(UNLABELLED + SCREEN)
    }
    tables = {}
    for number, datasets, fields, header in (
        (
            "1",
            UNLABELLED,
            "n legal varied tie_cf tie_c3 oracle_gain",
            ["N", "Legal", "Varied", "Tie CF", "Tie C3", "Oracle gain"],
        ),
        (
            "4",
            UNLABELLED,
            "ref local nodes density leaves clustering splits",
            ["Ref.", "Local", "Nodes", "Density", "Leaves", "Clust.", "Train/Val/Test"],
        ),
        (
            "5",
            UNLABELLED,
            "train repeated ambiguous val size_seen degrees_seen",
            ["Train", "Repeated", "Ambiguous", "Val", "Size seen", "Degrees seen"],
        ),
        (
            "6",
            SCREEN,
            "n triangle_pct square_pct move varied tie_cf tie_c3 oracle_gain",
            ["N", "T (%)", "Q (%)", "Move", "Var.", "Tie CF", "Tie C3", "Gain"],
        ),
    ):
        rows = []
        for name in datasets:
            row = diagnostic[name].get("table" + number, {})
            if number == "4" and row:
                row["splits"] = "/".join(str(row[k]) for k in ("train", "val", "test"))
            rows.append([LABELS[name], *(row.get(k) for k in fields.split())])
        tables[number] = (["Dataset", *header], rows)

    structural, molecular, ablation, validation = [], [], [], []
    for name in UNLABELLED + ATTRIBUTED:
        variants = POLICIES if name in UNLABELLED else ("B2",)
        runs = _runs(root, name, variants)
        guided = runs[variants[-1]]
        row = [LABELS[name]]
        for stage, label in STAGES.items():
            row.append(_percent(_mean(guided, stage, "degree_condition_exact_fraction")))
            row.extend(
                _mean(guided, stage, metric + "_mmd")
                for metric in ("degree", "clustering", "spectral", "avg", "orbit")
            )
            if name in MOLECULES:
                rates = [
                    _percent(_mean(guided, stage, "molecular", k))
                    for k in ("validity", "radical_free_validity", "uniqueness", "novelty")
                ]
                distances = [
                    _mean(guided, stage, "molecular", *prefix, k)
                    for prefix in ((), ("matched_valid",))
                    for k in ("nspdk_mmd2", "fcd")
                ]
                molecular.append([LABELS[name], label, *rates, *distances])
        structural.append(row)
        if name in UNLABELLED:
            ablation.append(
                [LABELS[name], *(_mean(runs[v], "generated", "avg_mmd") for v in POLICIES)]
            )
        if name in ("sbm_50", "qm9"):
            record = read(root / "validation" / f"{name}.json")
            if record and (record["dataset"], record["seed"], record["reference_split"]) != (
                name,
                7,
                "val",
            ):
                raise ValueError(f"Invalid Table 3(b) protocol for {name}")
            summary = record.get("table3b", {})
            validation.append(
                [
                    LABELS[name],
                    *(
                        summary.get(k)
                        for k in ("graphs", "predictor", "HH", "C1", "A1", "C2", "B2")
                    ),
                ]
            )
    tables["2a"] = (
        ["Dataset"]
        + [
            f"{stage} {key}"
            for stage in STAGES.values()
            for key in ("Exact (%)", "Deg.", "Clust.", "Spec.", "Avg.", "Orbit")
        ],
        structural,
    )
    tables["2b"] = (
        [
            "Dataset",
            "Stage",
            "Valid (%)",
            "Radical-free (%)",
            "Unique (%)",
            "Novel (%)",
            "NSPDK",
            "FCD",
            "Matched NSPDK",
            "Matched FCD",
        ],
        molecular,
    )
    tables["3a"] = (["Dataset", "HH", "Random rewiring", "CF", "C3", "C4"], ablation)
    tables["3b"] = (
        [
            "Dataset",
            "Graphs",
            "Predictor",
            "HH",
            "Random (C1)",
            "AF4 (A1)",
            "Mixing (C2)",
            "Both (B2)",
        ],
        validation,
    )
    return tables


def _display(value):
    if value is None:
        return "--"
    return f"{value:.5g}" if isinstance(value, float) else str(value)


def write_tables(root: Path):
    # Publication studies carry their own phase, seed and dataset contract.
    # Keep historical three-seed runs and diagnostics readable at their old roots.
    if (root / "manifest.json").is_file() and "jobs" in read(root / "manifest.json"):
        from scripts.study_plan import load_plan
        from scripts.study_report import export
        return export(root, load_plan(root))
    tables = assemble(root)
    target = root / "tables"
    target.mkdir(parents=True, exist_ok=True)
    report = [
        "# AF4 experiments",
        "",
        "Test cells require all three seeds. Dashes indicate pending or undefined measurements.",
        "Table 3(b) uses the separate seed-7 validation comparison.",
        "",
    ]
    for key, (header, rows) in sorted(tables.items()):
        path = target / f"table{key}"
        with path.with_suffix(".csv").open("w", encoding="utf8", newline="") as handle:
            csv.writer(handle).writerows([header, *rows])
        report.extend(
            [f"## Table {key}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        )
        with path.with_suffix(".tex").open("w", encoding="utf8") as handle:
            for row in rows:
                cells = list(map(_display, row))
                if key == "4" and row[3] is not None:
                    cells[3:7] = [f"{row[3]:.2f}", *(f"{v:.3f}" for v in row[4:7])]
                report.append("| " + " | ".join(cells) + " |")
                handle.write(" & ".join(cells) + r" \\" + "\n")
        report.append("")
    (target / "tables.md").write_text("\n".join(report), encoding="utf8")
    return target
