"""Immutable inputs and checkpoint decisions for the publication experiment."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from statistics import mean

import numpy as np
from filelock import FileLock

from af4_flow.categorical import BINARY_POLICIES
from af4_flow.categorical_pipeline import index_hash, stage_seed
from af4_flow.config import file_hash, load_config
from scripts.categorical_suite import hash_json, read_json

PHASES = ("validation", "reporting")
METHODS = ("EDGE", "DiGress")
FLOW_LABELS = {"discrete": "DFM", "continuous": "CFM"}
DEFAULT_ROOT = Path("outputs/study-target")


def atomic_json(path, value, *, immutable=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    with FileLock(str(path) + ".lock", timeout=10):
        if immutable and path.exists():
            if read_json(path) != value:
                raise ValueError(f"Conflicting {path}. Use a new study directory")
            return
        fd, name = tempfile.mkstemp(dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf8", newline="\n") as out:
                out.write(raw)
            os.replace(name, path)
        finally:
            Path(name).unlink(missing_ok=True)


def _epochs(values):
    if (
        not isinstance(values, list)
        or len(values) != 3
        or any(type(e) is not int or e < 1 for e in values)
        or sorted(set(values)) != values
    ):
        raise ValueError("Expected three distinct increasing positive checkpoint epochs")
    return values


def experiment(config, dataset=None):
    """Resolve all inherited settings before calculating the experiment identity."""
    config = Path(config)
    spec = load_config(config)
    if spec["schema"] not in (1, 2):
        raise ValueError("Unknown study version")
    for key in ("unlabelled", "molecular"):
        spec[key] = load_config(config.parent / spec[key])
        if "training_guidance" in spec:
            if spec["training_guidance"] not in ("target", "predicted"):
                raise ValueError("Unknown source guidance")
            spec[key]["source"]["training_guidance"] = spec["training_guidance"]
    seeds = spec["validation_seeds"] + spec["reporting_seeds"]
    if (
        not all(spec[k + "_seeds"] for k in PHASES)
        or len(seeds) != len(set(seeds))
        or any(type(s) is not int or s < 0 for s in seeds)
    ):
        raise ValueError("Seeds must be distinct within and across phases")
    if spec["validation_batches"] < 1:
        raise ValueError("Missing validation batches")
    if spec["datasets"] and set(spec["policies"]) != set(BINARY_POLICIES):
        raise ValueError("Expected all five AF4 policies")
    if spec.get("qm9") and (spec["qm9"]["policies"] != ["B2", "C2"] or spec["qm9"]["attempts"] < 1):
        raise ValueError("QM9 requires paired B2 and C2 with positive sampling budget")
    if set(spec["baselines"]) - set(METHODS):
        raise ValueError("Unverified external method")
    if spec["schema"] == 2:
        if type(spec["primary_samples"]) is not int or spec["primary_samples"] < 1:
            raise ValueError("Expected positive primary sample count")
        if spec["continuous_policies"] != ["C3", "C4"]:
            raise ValueError("Continuous unlabelled policies must be C3 and C4")
        if spec.get("qm9") and spec["qm9"]["continuous_policies"] != ["B2", "C2"]:
            raise ValueError("Both QM9 flows must use B2 and C2")
        for key, count in (
            ("unlabelled", spec["primary_samples"]),
            ("molecular", spec.get("qm9", {}).get("attempts")),
        ):
            if count is not None:
                spec[key]["generation"]["count"] = count
            if key == "molecular" and spec.get("qm9"):
                spec[key]["training"]["epochs"] = max(_epochs(spec["qm9"]["epochs"]))
    if dataset is not None:
        if dataset == "qm9" and spec.get("qm9"):
            spec["datasets"] = {}
        elif dataset in spec["datasets"]:
            spec["datasets"] = {dataset: spec["datasets"][dataset]}
            spec.pop("qm9", None)
        else:
            raise ValueError(f"Dataset is outside this study: {dataset}")
    for cfg in (spec["molecular"], spec["unlabelled"]):
        if any(cfg["categorical"].get(k) is not None for k in ("train_limit", "val_limit")):
            raise ValueError("The study must use complete archived splits")
    return spec


def arms(spec, name):
    """Ordered (source policy or external method, flow) pairs for one dataset."""
    cfg = spec["qm9"] if name == "qm9" else spec
    for method in cfg["policies"]:
        yield method, "discrete" if spec["schema"] == 2 else None
    for method in cfg.get("continuous_policies", []):
        yield method, "continuous"
    if name != "qm9":
        for method in spec["baselines"]:
            yield method, None


def model_key(method, flow=None):
    return f"{method}-{FLOW_LABELS[flow]}" if flow else method


def jobs_for(spec):
    jobs = []
    for phase in PHASES:
        for name in [*spec["datasets"], *(["qm9"] if spec.get("qm9") else [])]:
            if not name.isidentifier():
                raise ValueError("Invalid dataset identifier")
            qm = name == "qm9"
            for method, flow in arms(spec, name):
                epochs = spec["qm9"]["epochs"] if qm else spec["datasets"][name]
                if method in spec["baselines"]:
                    external = spec["baselines"][method]
                    epochs = external.get("epochs_by_dataset", {}).get(name, external["epochs"])
                for seed in spec[phase + "_seeds"]:
                    jobs.append(
                        dict(
                            id=f"{phase}/{name}/{model_key(method, flow)}/seed{seed}",
                            phase=phase,
                            dataset=name,
                            method=method,
                            seed=seed,
                            epochs=_epochs(epochs),
                            **({"flow": flow} if flow else {}),
                        )
                    )
    if not jobs or len({j["id"] for j in jobs}) != len(jobs):
        raise ValueError("Empty or duplicate job matrix")
    return jobs


def archive_record(path, name):
    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(str(f["metadata"]))
        if meta["name"] != name:
            raise ValueError(f"Wrong archive for {name}")
        connected = f["connected"]
        raw = [f[k + "_indices"] for k in ("train", "val", "test")]
        if not np.array_equal(np.sort(np.concatenate(raw)), np.arange(len(connected))):
            raise ValueError("Splits overlap or omit rows")
        ids = {k: a[connected[a]] for k, a in zip(("train", "val", "test"), raw)}
        if any(not len(v) for v in ids.values()):
            raise ValueError("Empty connected split")
        sizes = f["num_nodes"]
        support = ids["test"][np.isin(sizes[ids["test"]], sizes[ids["train"]])]
        ids["sensitivity"] = support
        return dict(
            path=path.as_posix(),
            sha256=file_hash(path),
            hashes={k: index_hash(v) for k, v in ids.items()},
            counts={k: len(v) for k, v in ids.items()},
        )


def build(config, dataset=None):
    spec = experiment(config, dataset)
    jobs = jobs_for(spec)
    data = {}
    for name in sorted({j["dataset"] for j in jobs}):
        path = (
            Path(spec["molecular"]["dataset"]["path"])
            if name == "qm9"
            else Path(spec["benchmarks"]) / (name + ".npz")
        )
        data[name] = archive_record(path, name)
    plan = dict(spec=spec, jobs=jobs, data=data)
    return dict(plan, fingerprint=hash_json(plan))


def load_plan(root):
    plan = read_json(root / "manifest.json")
    fp = plan.pop("fingerprint")
    if fp != hash_json(plan):
        raise ValueError("Changed study manifest")
    plan["fingerprint"] = fp
    return plan


def phase_jobs(plan, phase):
    return [j for j in plan["jobs"] if j["phase"] == phase]


def group(job):
    name, method = job["dataset"], job["method"]
    return name + "/" + (method if method in METHODS else "AF4")


def signed(path, body):
    record = dict(body, fingerprint=hash_json(body))
    atomic_json(path, record, immutable=True)
    return record


def checked(path, plan):
    record = read_json(path)
    fingerprint = record.pop("fingerprint")
    if fingerprint != hash_json(record) or record.get("study") != plan["fingerprint"]:
        raise ValueError(f"Changed or unrelated record: {path}")
    record["fingerprint"] = fingerprint
    return record


def chosen(root, plan):
    if not (root / "selection.json").exists():
        raise ValueError("Reporting requires a frozen validation selection. Run select first.")
    selection = checked(root / "selection.json", plan)
    expected = {group(j): j["epochs"] for j in phase_jobs(plan, "validation")}
    if (
        selection["split"] != "val"
        or set(selection["epochs"]) != set(expected)
        or set(selection["evidence"]) != {j["id"] for j in phase_jobs(plan, "validation")}
        or any(selection["epochs"][k] not in v for k, v in expected.items())
    ):
        raise ValueError("Unresolved or incorrect validation selection")
    return selection


def requests(job, spec, info):
    """Every checkpoint uses identical requests. Reporting gets fresh seeds."""
    if job["phase"] == "validation":
        for i in range(spec["validation_batches"]):
            yield "val", i, stage_seed(job["seed"], 600, i), info["counts"]["val"]
    else:
        count = (
            spec["qm9"]["attempts"]
            if job["dataset"] == "qm9"
            else spec.get("primary_samples", info["counts"]["test"])
        )
        yield "test", 0, stage_seed(job["seed"], 601), count
        if job["dataset"] != "qm9":
            yield "sensitivity", 0, stage_seed(job["seed"], 602), info["counts"]["sensitivity"]


def check_result(root, plan, job, selection=None, *, files=False):
    path = root / job["id"]
    record = checked(path / "result.json", plan)
    if record["job"] != job or record["selection"] != (selection and selection["fingerprint"]):
        raise ValueError(f"Wrong run or phase at {path}")
    val = job["phase"] == "validation"
    if val != (selection is None):
        raise ValueError("Validation and reporting cannot be mixed")
    info = plan["data"][job["dataset"]]
    epochs = job["epochs"] if val else [selection["epochs"][group(job)]]
    expected = [(e, *req) for e in epochs for req in requests(job, plan["spec"], info)]
    checkpoints = (
        {f"train/epoch_{e}.pt" for e in epochs}
        if val or job["method"] in METHODS
        else {"train/best.pt"}
    )
    if set(record["checkpoints"]) != checkpoints:
        raise ValueError("Unexpected checkpoint set")
    rows = record["rows"]
    if len(rows) != len(expected):
        raise ValueError("Missing checkpoint or draw batch")
    for row, (e, mode, repeat, seed, count) in zip(rows, expected):
        if (row["epoch"], row["mode"], row["repeat"], row["draw_seed"], row["count"]) != (
            e,
            mode,
            repeat,
            seed,
            count,
        ):
            raise ValueError("Wrong checkpoint or sampling request")
        if (
            row["reference_hash"] != info["hashes"][mode]
            or row["reference_count"] != info["counts"][mode]
            or row["reference_split"] != ("val" if val else "test")
        ):
            raise ValueError("Wrong scoring split")
        if not count:
            if mode != "sensitivity" or row["generated"] is not None:
                raise ValueError("Undefined sensitivity cannot have a score")
            continue
        g = row["generated"]
        if g.get("generated_count", g.get("molecular", {}).get("generated_count")) != count:
            raise ValueError("Output count mismatch")
        if row["samples"] != f"epoch_{e}_{mode}_{repeat}/samples.npz":
            raise ValueError("Wrong sample location")
        if files and file_hash(path / row["samples"]) != row["samples_sha256"]:
            raise ValueError("Changed generated samples")
    if files:
        for key, value in record["checkpoints"].items():
            if file_hash(path / key) != value:
                raise ValueError("Changed checkpoint")
        if plan["spec"]["schema"] == 2:
            trained = checked(path / "trained.json", plan)
            if (
                trained["job"] != job
                or trained["selection"] != record["selection"]
                or trained["fit_sha256"] != file_hash(path / "train" / "manifest.json")
            ):
                raise ValueError("Training receipt mismatch")
    return record


def check_pairing(seen, job, row):
    if not row["count"]:
        return
    key = (job["dataset"], job["seed"], row["mode"], row["repeat"])
    targets = {"sizes": row["schedule"]}
    if job["method"] not in METHODS:
        targets["inputs"] = row["degree_hh_sha256"]
        if job.get("flow"):
            targets["source_" + job["method"]] = row["source_sha256"]
            targets["training_pairs_" + job["method"]] = row["training_pairs_sha256"]
    for field, value in targets.items():
        if not value or seen.setdefault((*key, field), value) != value:
            raise ValueError(f"Unpaired {field} for {key}")


def select(root, plan):
    observations, seen, evidence = {}, {}, {}
    for archive in plan["data"].values():
        if file_hash(archive["path"]) != archive["sha256"]:
            raise ValueError("Dataset changed since validation")
    for job in phase_jobs(plan, "validation"):
        result = check_result(root, plan, job, files=True)
        evidence[job["id"]] = result["fingerprint"]
        for row in result["rows"]:
            check_pairing(seen, job, row)
            g = row["generated"]
            metric = (
                g["molecular"]["radical_free_validity"] if job["dataset"] == "qm9" else g["avg_mmd"]
            )
            if not np.isfinite(metric):
                raise ValueError("Nonfinite validation metric")
            observations.setdefault(group(job), {}).setdefault(row["epoch"], []).append(metric)
    scores = {
        g: {str(e): mean(vals) for e, vals in epochs.items()} for g, epochs in observations.items()
    }
    winners = {}
    for g, values in scores.items():
        sign = -1 if g.startswith("qm9/") else 1
        winners[g] = int(min(values, key=lambda e: (sign * values[e], int(e))))
    return signed(
        root / "selection.json",
        dict(
            study=plan["fingerprint"],
            split="val",
            epochs=winners,
            validation_means=scores,
            evidence=evidence,
        ),
    )
