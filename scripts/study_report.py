"""Single-writer reduction of frozen study receipts. No model execution."""
from __future__ import annotations

import csv
from statistics import mean, stdev

import numpy as np
from filelock import FileLock

from af4_flow.categorical_data import load_dataset
from af4_flow.categorical_evaluation import _read_samples
from af4_flow.categorical_pipeline import index_hash, thread_budget
from af4_flow.config import file_hash
from af4_flow.poc_metrics import molecular_scores
from scripts.categorical_suite import read_json
from scripts.paper_tables import LABELS
from scripts.study_plan import (
    METHODS,
    arms,
    atomic_json,
    check_pairing,
    check_result,
    chosen,
    model_key,
    phase_jobs,
    select,
)

STRUCTURE = dict(
    degree_mmd="Degree",
    clustering_mmd="Clustering",
    spectral_mmd="Spectral",
    avg_mmd="Avg",
    orbit_mmd="Orbit",
    connected_fraction="Connected",
    size_tv="Size TV",
)
CHEM = dict(
    radical_free_validity="Radical-free",
    validity="Valid",
    uniqueness="Unique",
    novelty="Novel",
    nspdk_mmd2="NSPDK MMD²",
    fcd="FCD",
    matched_nspdk_mmd2="Matched MMD²",
    matched_fcd="Matched FCD",
)
DIAGNOSTICS = dict(
    avg_mmd="Avg",
    degree_condition_exact_fraction="Exact degree",
    degree_condition_mae="Degree MAE",
    topology_source_copy_fraction="Source copy",
    mean_squares="Squares",
    grid_fraction="Grid",
    planar_fraction="Planar",
)
PRIMARY = ("ego", "grid", "collab", "imdb_binary")


def _csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _split_ids(target, plan):
    """Preserve archive order and original graph identities for every method."""
    with (target / "splits.csv").open("w", encoding="utf8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "dataset",
                "split",
                "archive_index",
                "source_row",
                "graph_id",
                "nodes",
                "connected",
                "sensitivity_eligible",
            ]
        )
        for name, info in plan["data"].items():
            with np.load(info["path"], allow_pickle=False) as f:
                ids, sources = f["graph_ids"], f["source_rows"]
                sizes, connected = f["num_nodes"], f["connected"]
                train = f["train_indices"]
                supported = set(sizes[train[connected[train]]])
                for split in ("train", "val", "test"):
                    order = f[split + "_indices"]
                    if index_hash(order[connected[order]]) != info["hashes"][split]:
                        raise ValueError("Archived graph IDs no longer match the study")
                    for i in order:
                        eligible = split == "test" and connected[i] and sizes[i] in supported
                        writer.writerow(
                            [
                                name,
                                split,
                                i,
                                sources[i],
                                ids[i].decode("ascii"),
                                sizes[i],
                                int(connected[i]),
                                int(eligible),
                            ]
                        )


def _molecular(root, plan, records, target):
    """Match valid counts across both policies, stages and flows within a seed."""
    spec = plan["spec"]
    if not spec.get("qm9"):
        return 0
    attempts = 0
    info = plan["data"]["qm9"]
    if file_hash(info["path"]) != info["sha256"]:
        raise ValueError("QM9 archive changed")
    data = load_dataset(info["path"])
    ids = data.connected_splits
    methods = [model_key(*arm) for arm in arms(spec, "qm9")]
    for seed in spec["reporting_seeds"]:
        pair = [records.get(("qm9", method, seed, "test")) for method in methods]
        if not all(pair):
            continue
        groups, outputs, labels = [], [], []
        for method, row in zip(methods, pair):
            path = root / row["job_id"] / row["samples"]
            receipt = read_json(path.parent / "manifest.json")
            if (
                receipt["samples_sha256"] != row["samples_sha256"]
                or receipt["dataset_sha256"] != info["sha256"]
                or data.node_vocab != receipt["node_vocab"]
                or data.edge_vocab != receipt["edge_vocab"]
            ):
                raise ValueError("QM9 metadata mismatch")
            draws, _ = _read_samples(path, receipt)
            if len(draws) != 2 or any(len(group) != spec["qm9"]["attempts"] for group in draws):
                raise ValueError("Wrong number of QM9 attempts or unpaired sources")
            groups.extend(draws)
            for stage in ("generated", "source_only"):
                outputs.append(row[stage])
                labels.append((method, stage))
        with thread_budget(spec["molecular"]):
            scores, audits = molecular_scores(groups, data, ids["train"], ids["test"])
        if (
            len(audits) != len(labels)
            or len(scores) != len(labels)
            or any(len(a) != spec["qm9"]["attempts"] for a in audits)
            or any(s["generated_count"] != spec["qm9"]["attempts"] for s in scores)
        ):
            raise ValueError("QM9 audit lost attempts")
        attempts += sum(
            len(audit) for (_, stage), audit in zip(labels, audits) if stage == "generated"
        )
        _csv(
            target / f"molecules_seed{seed}.csv",
            [
                dict(method=method, stage=stage, **attempt)
                for (method, stage), audit in zip(labels, audits)
                for attempt in audit
            ],
        )
        for result, stats in zip(outputs, scores):
            result.update({k: stats[k] for k in CHEM if k in stats})
            result.update({"matched_" + k: v for k, v in stats["matched_valid"].items()})
        atomic_json(
            target / f"qm9_seed{seed}.json",
            dict(
                groups=[list(label) for label in labels],
                scores=scores,
                samples=[row["samples_sha256"] for row in pair],
            ),
        )
    return attempts


def summarize(values, expected):
    """Never silently average a subset of seeds or discard undefined statistics."""
    if len(values) != expected or any(v is None for v in values):
        return None, None
    return mean(values), stdev(values) if len(values) > 1 else None


def _cell(avg, sd):
    if avg is None:
        return "NA"
    return f"{avg:.5f}" + (f" ± {sd:.5f}" if sd is not None else "")


def _tex(value):
    return (
        str(value)
        .replace("_", r"\_")
        .replace("²", "$^2$")
        .replace("±", r"$\pm$")
        .replace("%", r"\%")
        .replace("&", r"\&")
    )


def _panel(target, report, title, key, headers, rows):
    if not rows:
        return
    report.extend(
        ["", "## " + title, "", "| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    )
    tex = [r"\begin{tabular}{" + "l" * len(headers) + "}"]
    for i, fields in enumerate([headers, *rows]):
        tex.append(" & ".join(map(_tex, fields)) + r" \\")
        if i:
            report.append("| " + " | ".join(map(str, fields)) + " |")
        else:
            tex.append(r"\hline")
    tex.append(r"\end{tabular}")
    (target / (key + ".tex")).write_text("\n".join(tex) + "\n", encoding="utf8")


def _comparisons(spec, name):
    """Use only observed arms and keep flow effects separate from source effects."""
    molecule = name == "qm9"
    cfg = spec["qm9"] if molecule else spec
    main = "B2" if molecule else "C4"
    for flow in ["discrete", "continuous"] if spec["schema"] == 2 else [None]:
        policies = cfg["continuous_policies" if flow == "continuous" else "policies"]
        left = model_key(main, flow)
        for other in policies:
            if other != main:
                yield "qm9_paired" if molecule else "ablation", left, model_key(other, flow)
        if not molecule:
            for baseline in spec["baselines"]:
                yield "external", left, baseline
    for policy in cfg.get("continuous_policies", []):
        yield "flow", model_key(policy, "continuous"), model_key(policy, "discrete")


def _tables(target, plan, records, missing, attempts):
    spec = plan["spec"]
    seeds = spec["reporting_seeds"]
    title = "# AF4 rehearsal only" if spec.get("rehearsal") else "# AF4 publication study"
    report = [
        title,
        "",
        f"Mean ± sample SD over {len(seeds)} reporting seeds. Rates use fractions.",
        "Lower MMD and FCD are better. NA indicates an unavailable measurement.",
        "The sensitivity panel uses only supported reference sizes.",
        "",
        "[Settings](../manifest.json) · [Graph IDs and splits](splits.csv) · "
        "[Validation decisions](../selection.json) · "
        "[Run files, versions and timing](runs.csv) · [Per-seed results](per_seed.csv) · "
        "[Paired differences](paired_seeds.csv)",
    ]
    if spec["schema"] == 2:
        report.extend(
            [
                "",
                "Ours-CFM and Ours-DFM both use C4. CFM denotes continuous flow matching "
                "and DFM denotes discrete flow matching.",
            ]
        )
        if spec["datasets"]:
            report.append(
                f"Each primary unlabelled run generates {spec['primary_samples']:,} graphs."
            )
    if spec.get("qm9"):
        expected = spec["qm9"]["attempts"] * len(list(arms(spec, "qm9"))) * len(seeds)
        report.extend(
            [
                "",
                f"QM9 paired audit covers {attempts:,} of {expected:,} generated attempts. "
                "Each attempt has a corresponding source.",
            ]
        )
    if "grid" in plan["data"] and not plan["data"]["grid"]["counts"]["sensitivity"]:
        report.extend(
            [
                "",
                "Grid has no test sizes in training. All Grid test graphs remain in the primary comparison.",
            ]
        )
    if missing:
        report.append(
            f"**Incomplete.** {len(missing)} reporting fits are missing. See missing.json."
        )
    rows = []
    for (dataset, method, seed, mode), r in records.items():
        for stage in ("generated", "source_only"):
            if not r.get(stage):
                continue
            rows.append(
                dict(
                    dataset=dataset,
                    method=method,
                    seed=seed,
                    mode=mode,
                    stage=stage,
                    epoch=r["epoch"],
                    reference_retained=r["retained"],
                    training_seconds=r["training_seconds"],
                    sampling_seconds=r["sampling_seconds"],
                    samples="../" + r["job_id"] + "/" + r["samples"],
                    **r[stage],
                )
            )
    _csv(target / "per_seed.csv", rows)
    diffs, diff_rows, summary, kinds = [], [], [], []
    panels = [
        ("main", "Main benchmarks", PRIMARY, "test", STRUCTURE),
        (
            "supplement",
            "Supplementary benchmarks",
            tuple(d for d in spec["datasets"] if d not in PRIMARY),
            "test",
            STRUCTURE,
        ),
        ("sensitivity", "Size sensitivity", tuple(spec["datasets"]), "sensitivity", STRUCTURE),
        ("sources", "Source diagnostics", tuple(spec["datasets"]), "test", DIAGNOSTICS),
        ("qm9", "QM9 appendix", ("qm9",), "test", CHEM),
    ]
    if spec["schema"] == 2:
        panels.insert(
            2,
            (
                "source_ablation",
                "Source construction ablation",
                tuple(spec["datasets"]),
                "test",
                STRUCTURE,
            ),
        )
    for key, title, datasets, mode, metrics in panels:
        panel, numeric = [], []
        for name in datasets:
            if name not in plan["data"]:
                continue
            info = plan["data"][name]["counts"]
            for policy, flow in arms(spec, name):
                if key in ("sources", "source_ablation") and policy in METHODS:
                    continue
                if (
                    spec["schema"] == 2
                    and key in ("main", "supplement")
                    and policy != "C4"
                    and policy not in METHODS
                ):
                    continue
                method = model_key(policy, flow)
                stages = (
                    ("generated", "source_only") if key in {"sources", "qm9"} else ("generated",)
                )
                group = [records.get((name, method, s, mode), {}) for s in seeds]
                for stage in stages:
                    row = dict(
                        dataset=name,
                        method=method,
                        stage=stage,
                        eligible=info[mode],
                        test=info["test"],
                        seeds=sum(bool(r) for r in group),
                    )
                    if spec["schema"] == 2:
                        row.update(policy=policy if flow else None, flow=flow)
                    label = method
                    if policy == "C4" and flow and key in ("main", "supplement"):
                        label = model_key("Ours", flow)
                    label += " source" if stage == "source_only" else ""
                    cells = [LABELS.get(name, name), label]
                    if mode == "sensitivity":
                        cells.append(f"{info[mode]}/{info['test']}")
                    for metric in metrics:
                        vals = [(r.get(stage) or {}).get(metric) for r in group]
                        avg, sd = summarize(vals, len(seeds))
                        row[metric + "_mean"], row[metric + "_sd"] = avg, sd
                        cells.append(_cell(avg, sd))
                    panel.append(cells)
                    numeric.append(row)
        if numeric:
            _csv(target / (key + ".csv"), numeric)
        headers = ["Dataset", "Method"] + (["Retained"] if mode == "sensitivity" else [])
        _panel(target, report, title, key, [*headers, *metrics.values()], panel)

    for name in plan["data"]:
        molecule = name == "qm9"
        metric = "radical_free_validity" if molecule else "avg_mmd"
        for kind, a, b in _comparisons(spec, name):
            kinds.append(kind)
            values = []
            for seed in seeds:
                left, right = (
                    records.get((name, m, seed, "test"), {}).get("generated", {}) for m in (a, b)
                )
                x, y = left.get(metric), right.get(metric)
                delta = None if None in (x, y) else (x - y) * (100 if molecule else 1)
                values.append(delta)
                diffs.append(
                    dict(
                        dataset=name,
                        contrast=f"{a}-{b}",
                        seed=seed,
                        metric=metric,
                        left=x,
                        right=y,
                        difference=delta,
                    )
                )
            avg, sd = summarize(values, len(seeds))
            unit = "Radical-free validity (pp)" if molecule else "Avg MMD"
            summary.append(dict(dataset=name, contrast=f"{a}-{b}", unit=unit, mean=avg, sd=sd))
            diff_rows.append([LABELS.get(name, name), f"{a} - {b}", unit, _cell(avg, sd)])
    _csv(target / "paired_seeds.csv", diffs)
    _csv(target / "paired.csv", summary)
    headers = ["Dataset", "Contrast", "Metric", "Difference"]
    for key, title in (
        ("ablation", "Controlled ablation"),
        ("external", "External comparisons"),
        ("qm9_paired", "QM9 paired difference"),
        ("flow", "Continuous minus discrete flow matching"),
    ):
        selected = [i for i, comparison in enumerate(kinds) if comparison == key]
        if selected:
            _panel(target, report, title, key, headers, [diff_rows[i] for i in selected])
            _csv(target / (key + ".csv"), [summary[i] for i in selected])
    # One combined LaTeX include for manuscripts that put all contrasts together.
    _panel(target, [], "Paired differences", "paired", headers, diff_rows)
    report.extend(
        [
            "",
            "Differences use the first method minus the second. Negative Avg MMD differences "
            "and positive radical-free validity differences favor the first method. "
            "Validity differences use percentage points.",
        ]
    )
    (target / "tables.md").write_text("\n".join(report) + "\n", encoding="utf8")


def export(root, plan, *, partial=False):
    selection = chosen(root, plan)
    # Recompute the decisions from the immutable validation receipts, without training.
    if select(root, plan) != selection:
        raise ValueError("Selection changed")
    missing, seen, records, provenance, runs = [], {}, {}, {}, []
    for job in phase_jobs(plan, "reporting"):
        if not (root / job["id"] / "result.json").exists():
            missing.append(job["id"])
            continue
        run = check_result(root, plan, job, selection, files=True)
        method = model_key(job["method"], job.get("flow"))
        provenance[job["id"]] = run["fingerprint"]
        info = plan["data"][job["dataset"]]
        runs.append(
            dict(
                dataset=job["dataset"],
                method=method,
                seed=job["seed"],
                result="../" + job["id"] + "/result.json",
                archive_sha256=info["sha256"],
                train_hash=info["hashes"]["train"],
                test_hash=info["hashes"]["test"],
                device=run["device"],
                hardware=run.get("hardware"),
                peak_device_bytes=run["peak_device_bytes"],
                train_seconds=run["train_seconds"],
                shared_source_seconds=run.get("source_seconds"),
                training_device=run.get("training_device", run["device"]),
                elapsed_seconds=run["elapsed"],
                **run["versions"],
            )
        )
        for row in run["rows"]:
            check_pairing(seen, job, row)
            records[job["dataset"], method, job["seed"], row["mode"]] = dict(
                row, job_id=job["id"], training_seconds=run["train_seconds"]
            )
    if missing and not partial:
        raise ValueError(
            f"Missing {len(missing)} final fits, first {missing[0]}. Use --partial for a preview"
        )
    target = root / ("preview" if partial else "tables")
    with FileLock(str(root / "export.lock"), timeout=0):
        target.mkdir(parents=True, exist_ok=True)
        atomic_json(target / "missing.json", {"jobs": missing})
        _split_ids(target, plan)
        attempts = _molecular(root, plan, records, target)
        _csv(target / "runs.csv", runs)
        _tables(target, plan, records, missing, attempts)
        atomic_json(
            target / "provenance.json",
            dict(
                study=plan["fingerprint"],
                selection=selection["fingerprint"],
                results=provenance,
                qm9_paired_attempts=attempts,
            ),
        )
    return target
